"""HTTP API and static files for the web app.

There is no login, so the server only answers requests addressed to this computer and refuses
changes requested by other websites.
"""

from __future__ import annotations

import logging
import shutil
import uuid
from datetime import datetime
from pathlib import Path
from typing import Annotated
from urllib.parse import urlsplit

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.middleware.trustedhost import TrustedHostMiddleware

from ..app import ClipLens
from ..faces.people import FaceService
from ..frames import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS, FrameError
from ..llm import LlmError
from ..models import Clip
from .jobs import Job, JobQueue
from .watcher import FolderWatcher, scan

log = logging.getLogger(__name__)

STATIC = Path(__file__).parent / "static"
LOCAL_HOSTS = ["localhost", "127.0.0.1"]
CONTENT_POLICY = (
    "default-src 'self'; img-src 'self' blob:; media-src 'self' blob:; object-src 'none'; "
    "base-uri 'none'; frame-ancestors 'none'"
)


class SearchRequest(BaseModel):
    query: str


class NameRequest(BaseModel):
    name: str


class WatchRequest(BaseModel):
    folder: str
    room: str = ""
    camera: str = ""
    include_existing: bool = False


def create_server(lens: ClipLens) -> FastAPI:
    api = FastAPI(title="ClipLens", docs_url=None, redoc_url=None, openapi_url=None)
    # Load shared state up front: building it lazily from two requests could create it twice.
    lens.index  # noqa: B018
    faces_error = ""
    try:
        lens.faces  # noqa: B018
    except FileNotFoundError as e:
        faces_error = str(e)
        log.warning("Face recognition is off: %s", e)
    jobs = JobQueue(lens)
    watcher = FolderWatcher(jobs, lens.settings.paths.watch_json, recognize_faces=not faces_error)
    watcher.start()
    for problem in lens.llm.problems():
        log.warning("%s", problem)

    api.add_middleware(TrustedHostMiddleware, allowed_hosts=LOCAL_HOSTS)

    @api.middleware("http")
    async def protect(request: Request, call_next):
        origin = request.headers.get("origin")
        foreign = origin is not None and urlsplit(origin).netloc != request.headers.get("host")
        if foreign and request.method not in ("GET", "HEAD"):
            return JSONResponse({"detail": "Requests from other sites are not allowed"}, 403)
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = CONTENT_POLICY
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
        if not request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    def on_error(status: int):
        def handler(request: Request, e: Exception) -> JSONResponse:
            return JSONResponse({"detail": str(e.args[0]) if e.args else str(e)}, status)

        return handler

    for error, status in ((LlmError, 503), (FrameError, 400), (ValueError, 400), (KeyError, 404)):
        api.add_exception_handler(error, on_error(status))

    def faces() -> FaceService:
        if faces_error:
            raise HTTPException(503, faces_error)
        return lens.faces

    def find_clip(clip_id: str) -> Clip:
        clip = next((c for c in lens.clips() if c.clip_id == clip_id), None)
        if clip is None:
            raise HTTPException(404, "That clip no longer exists")
        return clip

    def clip_json(clip: Clip) -> dict:
        # Leaves out the path: the browser has no use for it.
        data = clip.to_dict() | {"media": lens.media.kind(clip)}
        del data["video_path"]
        return data

    @api.get("/api/status")
    def status() -> dict:
        return {"problems": [*lens.llm.problems(), *([faces_error] if faces_error else [])]}

    @api.get("/api/clips")
    def list_clips() -> list[dict]:
        # The index holds the cleaned-up tags, camera and room.
        return [clip_json(lens.index.clips.get(c.clip_id, c)) for c in lens.clips()]

    @api.delete("/api/clips/{clip_id}", status_code=204)
    def delete_clip(clip_id: str) -> None:
        lens.delete_clip(clip_id)

    @api.get("/api/clips/{clip_id}/thumbnail")
    def thumbnail(clip_id: str) -> FileResponse:
        return _file(lens.media.thumbnail(find_clip(clip_id)))

    @api.get("/api/clips/{clip_id}/media")
    def media(clip_id: str) -> FileResponse:
        return _file(lens.media.playable(find_clip(clip_id)))

    @api.post("/api/search")
    def search(request: SearchRequest) -> dict:
        result = lens.search(request.query)
        return {
            "query": result.query,
            "answer": result.answer,
            "filters": result.filters,
            "cited": result.cited_clip_ids,
            "hits": [clip_json(hit.clip) for hit in result.hits],
        }

    @api.post("/api/videos", status_code=202)
    def add_video(
        file: UploadFile,
        camera: Annotated[str, Form()] = "",
        room: Annotated[str, Form()] = "",
        start: Annotated[str, Form()] = "",
        recognize_faces: Annotated[bool, Form()] = True,
        two_stage: Annotated[bool, Form()] = False,
    ) -> dict:
        # Browsers may send a path; keep only the last part.
        name = Path((file.filename or "").replace("\\", "/")).name
        if Path(name).suffix.lower() not in VIDEO_EXTENSIONS | IMAGE_EXTENSIONS:
            raise HTTPException(400, f"{name or 'This file'} is not a supported video or image")
        try:
            started = datetime.fromisoformat(start) if start else None
        except ValueError:
            raise HTTPException(400, "Recording start is not a valid date and time") from None
        target = lens.settings.paths.uploads_dir / uuid.uuid4().hex / name
        _save_upload(file, target)
        job = Job(target, camera.strip(), room.strip(), started, recognize_faces and not faces_error, two_stage)
        return jobs.add(job).to_dict()

    @api.get("/api/jobs")
    def list_jobs() -> list[dict]:
        return [job.to_dict() for job in jobs.list()]

    @api.post("/api/jobs/{job_id}/retry", status_code=202)
    def retry_job(job_id: str) -> dict:
        return jobs.retry(job_id).to_dict()

    @api.delete("/api/jobs/{job_id}", status_code=204)
    def dismiss_job(job_id: str) -> None:
        jobs.dismiss(job_id)

    @api.get("/api/watch")
    def watch_status() -> dict:
        return watcher.status()

    @api.put("/api/watch")
    def watch(request: WatchRequest) -> dict:
        folder = _folder(request.folder)
        if folder.is_relative_to(lens.settings.paths.data_dir.resolve()):
            raise HTTPException(400, "ClipLens keeps its own data in this folder. Choose another one.")
        watcher.watch(
            folder,
            room=request.room.strip(),
            camera=request.camera.strip(),
            include_existing=request.include_existing,
        )
        return watcher.status()

    @api.delete("/api/watch", status_code=204)
    def stop_watching() -> None:
        watcher.stop()

    @api.get("/api/folders")
    def list_folders(path: str = "") -> dict:
        """What the folder picker shows: browsers do not reveal real paths themselves."""
        folder = _folder(path)
        try:
            names = [p.name for p in folder.iterdir() if not p.name.startswith(".") and p.is_dir()]
            videos = len(scan(folder))
        except OSError as e:
            raise HTTPException(400, f"Cannot read {folder}: {e.strerror}") from None
        return {
            "path": str(folder),
            "parent": str(folder.parent) if folder.parent != folder else "",
            "folders": [{"name": n, "path": str(folder / n)} for n in sorted(names, key=str.casefold)],
            "videos": videos,
        }

    @api.get("/api/people")
    def list_people() -> list[dict]:
        people = faces().people
        return [
            {"name": name, "faces": count, "photo": people.thumbnail(name) is not None}
            for name, count in people.names().items()
        ]

    @api.post("/api/people", status_code=201)
    def enroll(name: Annotated[str, Form()], photos: Annotated[list[UploadFile], File()]) -> dict:
        folder = lens.settings.paths.uploads_dir / f"photos-{uuid.uuid4().hex}"
        try:
            names = {}
            for i, photo in enumerate(photos):
                path = folder / str(i)
                _save_upload(photo, path)
                names[path] = photo.filename or f"photo {i + 1}"
            name, added, skipped = lens.enroll_person(name, list(names))
            return {"name": name, "added": added, "skipped": [names[p] for p in skipped]}
        finally:
            shutil.rmtree(folder, ignore_errors=True)

    @api.post("/api/photo-check")
    def check_photo(photo: UploadFile, pose: Annotated[str, Form()]) -> dict:
        """Tell the camera dialog at once whether a photo is good. Nothing is stored."""
        problem = faces().photo_problem(photo.file.read(), pose)
        log.info("Photo check, %s: %s", pose, problem or "good")
        return {"problem": problem}

    @api.get("/api/people/{name}/photo")
    def person_photo(name: str) -> FileResponse:
        return _file(faces().people.thumbnail(name))

    @api.delete("/api/people/{name}", status_code=204)
    def remove_person(name: str) -> None:
        if not lens.remove_person(name):
            raise HTTPException(404, f"Nobody named {name} is enrolled")

    @api.get("/api/faces")
    def list_faces() -> list[dict]:
        return [
            {"id": f.id, "clip_id": f.clip_id, "detected_at": f.detected_at} for f in faces().pending.list()
        ]

    @api.get("/api/faces/{face_id}/crop")
    def face_crop(face_id: str) -> FileResponse:
        return _file(Path(faces().pending.get(face_id)[0].crop_path))

    @api.post("/api/faces/{face_id}/name")
    def name_face(face_id: str, request: NameRequest) -> dict:
        name, clip_ids = lens.name_face(face_id, request.name)
        return {"name": name, "clip_ids": clip_ids}

    @api.delete("/api/faces/{face_id}", status_code=204)
    def delete_face(face_id: str) -> None:
        if not lens.delete_faces([face_id]):
            raise HTTPException(404, "That face no longer exists")

    api.mount("/", StaticFiles(directory=STATIC, html=True))
    return api


def _folder(path: str) -> Path:
    folder = Path(path.strip() or "~").expanduser()
    if not folder.is_absolute() or not folder.is_dir():
        raise HTTPException(400, f"There is no folder {path}")
    return folder.resolve()


def _file(path: Path | None) -> FileResponse:
    if path is None or not path.is_file():
        raise HTTPException(404, "File not found")
    return FileResponse(path)


def _save_upload(upload: UploadFile, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        with target.open("wb") as out:
            shutil.copyfileobj(upload.file, out, 1 << 20)
    except OSError:
        shutil.rmtree(target.parent, ignore_errors=True)
        raise
