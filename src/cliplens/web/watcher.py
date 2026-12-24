"""Queues videos that appear in a folder the user chose.

Polls instead of using file system events: those do not fire on network drives, and a new file must
be watched for a while anyway to know that it is completely written.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from ..fileio import read_json, write_json
from ..frames import VIDEO_EXTENSIONS
from .jobs import Job, JobQueue

log = logging.getLogger(__name__)

POLL_SECONDS = 2.0
# A file counts as complete once its size and date have not changed for this long.
SETTLE_SECONDS = 5.0

Signature = list[int]  # size, modification time in ns


class FolderWatcher:
    def __init__(
        self,
        jobs: JobQueue,
        state_path: Path,
        *,
        recognize_faces: bool = True,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._jobs = jobs
        self._state_path = state_path
        self._recognize_faces = recognize_faces
        self._clock = clock
        self._lock = threading.Lock()
        state = read_json(state_path, {})
        self._folder = state.get("folder", "")
        self._room = state.get("room", "")
        self._camera = state.get("camera", "")
        # Files that need no more work. Saved, so videos that arrive while the app is closed are
        # picked up at the next start, and those already handled are not.
        self._seen: dict[str, Signature] = state.get("seen", {})
        self._reset()

    def _reset(self) -> None:
        self._error = ""
        self._settling: dict[str, tuple[Signature, float]] = {}
        self._submitted: dict[str, tuple[Signature, Job]] = {}

    def start(self) -> None:
        if self._folder:
            log.info("Watching %s", self._folder)
        threading.Thread(target=self._run, daemon=True, name="folder-watcher").start()

    def status(self) -> dict:
        with self._lock:
            return {
                "folder": self._folder,
                "room": self._room,
                "camera": self._camera,
                "error": self._error,
            }

    def watch(self, folder: Path, *, room: str = "", camera: str = "", include_existing: bool = False) -> None:
        """Watch ``folder`` instead of the current one."""
        try:
            present = scan(folder)
        except OSError as e:
            raise ValueError(f"Cannot read {folder}: {e.strerror}") from e
        with self._lock:
            self._folder, self._room, self._camera = str(folder), room, camera
            self._seen = {} if include_existing else present
            self._reset()
            self._save()
        log.info(
            "Watching %s (%d videos already there, %s)",
            folder, len(present), "adding them" if include_existing else "skipping them",
        )  # fmt: skip

    def stop(self) -> None:
        with self._lock:
            log.info("Stopped watching %s", self._folder)
            self._folder = self._room = self._camera = ""
            self._seen = {}
            self._reset()
            self._save()

    def check(self) -> None:
        """Queue every new video that is completely written."""
        with self._lock:
            if not self._folder:
                return
            self._collect_finished()
            try:
                files = scan(Path(self._folder))
            except OSError as e:  # for example an unplugged drive; keep trying
                error = f"Cannot read this folder: {e.strerror}"
                if error != self._error:  # once, not at every check
                    log.warning("%s: %s", self._folder, error)
                self._error = error
                return
            if self._error:
                log.info("%s can be read again", self._folder)
            self._error = ""
            for name, signature in sorted(files.items(), key=lambda item: item[1][1]):
                if self._seen.get(name) != signature and self._is_settled(name, signature):
                    self._submit(name, signature)

    def _is_settled(self, name: str, signature: Signature) -> bool:
        known = self._settling.get(name)
        if known is None or known[0] != signature:
            log.debug("%s is new or still changing (%d bytes)", name, signature[0])
            self._settling[name] = (signature, self._clock())
            return False
        return self._clock() - known[1] >= SETTLE_SECONDS

    def _submit(self, name: str, signature: Signature) -> None:
        if name in self._submitted:
            old_signature, old = self._submitted[name]
            if old_signature == signature or old.status != "failed":
                return
            # The file changed after it failed, for example because a slow copy went on.
            self._jobs.discard(old)
        video = Path(self._folder) / name
        start = datetime.fromtimestamp(signature[1] / 1e9).astimezone()
        job = Job(
            video,
            self._camera,
            self._room,
            start,
            self._recognize_faces,
            two_stage=False,
            # Named after the file: two videos of one camera may have the same date.
            requested_id=f"{video.stem}_{start:%Y_%m_%d_%H_%M_%S}",
            automatic=True,
        )
        self._submitted[name] = (signature, self._jobs.add(job))

    def _collect_finished(self) -> None:
        """Remember videos that succeeded, or that failed and were dismissed by the user."""
        listed = {job.id for job in self._jobs.list()}
        finished = [
            name
            for name, (_, job) in self._submitted.items()
            if job.status == "done" or (job.status == "failed" and job.id not in listed)
        ]
        for name in finished:
            self._seen[name] = self._submitted.pop(name)[0]
            self._settling.pop(name, None)
        if finished:
            self._save()

    def _save(self) -> None:
        state = {"folder": self._folder, "room": self._room, "camera": self._camera, "seen": self._seen}
        write_json(self._state_path, state)

    def _run(self) -> None:
        while True:
            try:
                self.check()
            except Exception:  # the watcher must survive, for example a full disk
                log.exception("Checking the watched folder failed")
            time.sleep(POLL_SECONDS)


def scan(folder: Path) -> dict[str, Signature]:
    """Videos directly inside ``folder``. Empty and hidden files are skipped."""
    found = {}
    for path in folder.iterdir():
        if path.name.startswith(".") or path.suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        try:
            info = path.stat()
        except FileNotFoundError:  # moved away meanwhile, or a dangling link
            continue
        if path.is_file() and info.st_size:
            found[path.name] = [info.st_size, info.st_mtime_ns]
    return found
