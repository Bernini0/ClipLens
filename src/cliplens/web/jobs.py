"""Background video processing, one job at a time."""

from __future__ import annotations

import logging
import queue
import shutil
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from ..app import ClipLens
from ..frames import FrameError
from ..llm import LlmError

log = logging.getLogger(__name__)


@dataclass
class Job:
    video: Path
    camera: str
    room: str
    start: datetime | None
    recognize_faces: bool
    two_stage: bool
    requested_id: str = ""
    automatic: bool = False  # came from the watched folder
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    status: str = "queued"  # queued, running, done, failed
    stage: str = ""
    clip_id: str = ""
    error: str = ""

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.video.name,
            "status": self.status,
            "stage": self.stage,
            "clip_id": self.clip_id,
            "error": self.error,
        }


class JobQueue:
    """Jobs live in memory: restarting the server forgets them, but not finished clips."""

    def __init__(self, app: ClipLens):
        self._uploads = app.settings.paths.uploads_dir.resolve()
        self._app = app
        self._jobs: dict[str, Job] = {}
        self._queue: queue.Queue[Job] = queue.Queue()
        self._lock = threading.Lock()
        # Daemon, so Ctrl-C does not wait for the model.
        threading.Thread(target=self._work, daemon=True, name="video-jobs").start()

    def list(self) -> list[Job]:
        with self._lock:
            return list(self._jobs.values())

    def add(self, job: Job) -> Job:
        with self._lock:
            self._jobs[job.id] = job
        log.info("Queued %s%s", job.video.name, " from the watched folder" if job.automatic else "")
        self._queue.put(job)
        return job

    def retry(self, id: str) -> Job:
        with self._lock:
            job = self._get(id)
            if job.status != "failed":
                raise ValueError("Only failed videos can be retried")
            job.status, job.stage, job.error = "queued", "", ""
        self._queue.put(job)
        return job

    def dismiss(self, id: str) -> None:
        """Remove a finished job. The upload of a failed one is deleted: no clip refers to it.

        Videos from the watched folder are the user's own files and are never deleted.
        """
        with self._lock:
            job = self._get(id)
            if job.status not in ("done", "failed"):
                raise ValueError("This video is still being processed")
            del self._jobs[id]
        if job.status == "failed" and job.video.resolve().parent.parent == self._uploads:
            shutil.rmtree(job.video.parent, ignore_errors=True)

    def discard(self, job: Job) -> None:
        """Drop a job from the list, if it is still there."""
        with self._lock:
            self._jobs.pop(job.id, None)

    def _get(self, id: str) -> Job:
        if id not in self._jobs:
            raise KeyError("That job no longer exists")
        return self._jobs[id]

    def _work(self) -> None:
        while True:
            self._run(self._queue.get())

    def _run(self, job: Job) -> None:
        job.status = "running"
        started = time.perf_counter()
        log.info("Processing %s", job.video.name)
        try:
            clip, _, _ = self._app.process_video(
                job.video,
                camera=job.camera,
                room=job.room,
                start=job.start,
                clip_id=job.requested_id,
                recognize_faces=job.recognize_faces,
                two_stage=job.two_stage,
                on_stage=lambda stage: setattr(job, "stage", stage),
            )
            job.clip_id, job.status = clip.clip_id, "done"
            log.info("Finished %s in %.1fs", job.video.name, time.perf_counter() - started)
            if job.automatic:  # nobody is waiting for it, so do not ask anyone to dismiss it
                self.discard(job)
        except Exception as e:  # the worker must survive any bad video
            expected = isinstance(e, (LlmError, FrameError))
            log.error("Processing %s failed: %s", job.video.name, e, exc_info=not expected)
            job.error, job.status = str(e) or type(e).__name__, "failed"
