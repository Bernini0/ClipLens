import os

import pytest
from fastapi.testclient import TestClient

from cliplens.web.jobs import JobQueue
from cliplens.web.server import create_server
from cliplens.web.watcher import SETTLE_SECONDS, FolderWatcher


class HeldQueue(JobQueue):
    """Keeps jobs queued until the test finishes them."""

    def _work(self):
        pass


@pytest.fixture
def folder(tmp_path):
    path = tmp_path / "camera"
    path.mkdir()
    return path


@pytest.fixture
def jobs(app):
    return HeldQueue(app)


@pytest.fixture
def make(jobs, tmp_path):
    now = [0.0]

    def new():
        watcher = FolderWatcher(jobs, tmp_path / "watch.json", clock=lambda: now[0])

        def settle():
            watcher.check()
            now[0] += SETTLE_SECONDS
            watcher.check()

        watcher.settle = settle
        return watcher

    return new


def names(jobs):
    return [job.video.name for job in jobs.list()]


def test_only_new_complete_videos_are_queued_once(make, jobs, folder):
    (folder / "old.mp4").write_bytes(b"x")
    watcher = make()
    watcher.watch(folder, room="hall")
    video = folder / "new.MP4"
    for name in ("new.MP4", ".hidden.mp4", "notes.txt"):
        (folder / name).write_bytes(b"x")
    (folder / "empty.mp4").touch()
    (folder / "sub.mp4").mkdir()
    watcher.check()
    video.write_bytes(b"xx")  # still being copied
    watcher.check()
    assert names(jobs) == []
    watcher.settle()
    watcher.settle()
    assert names(jobs) == ["new.MP4"]
    (job,) = jobs.list()
    assert job.room == "hall" and job.requested_id.startswith("new_20")


def test_existing_videos_on_request(make, jobs, folder):
    (folder / "old.mp4").write_bytes(b"x")
    watcher = make()
    watcher.watch(folder, include_existing=True)
    watcher.settle()
    assert names(jobs) == ["old.mp4"]


def test_restart_resumes_unfinished_and_skips_finished(make, jobs, folder):
    watcher = make()
    watcher.watch(folder)
    for name in ("a.mp4", "b.mp4"):
        (folder / name).write_bytes(b"x")
    watcher.settle()
    done = next(job for job in jobs.list() if job.video.name == "a.mp4")
    done.status = "done"
    watcher.check()
    for job in jobs.list():
        jobs.discard(job)
    (folder / "while_closed.mp4").write_bytes(b"x")
    make().settle()
    assert sorted(names(jobs)) == ["b.mp4", "while_closed.mp4"]


def test_failed_video_is_kept_on_dismiss_and_retried_when_it_changes(make, jobs, folder):
    watcher = make()
    watcher.watch(folder)
    video = folder / "a.mp4"
    video.write_bytes(b"x")
    watcher.settle()
    jobs.list()[0].status = "failed"
    video.write_bytes(b"xyz")
    watcher.settle()
    (job,) = jobs.list()
    assert job.status == "queued"
    job.status = "failed"
    jobs.dismiss(job.id)
    watcher.settle()
    assert jobs.list() == [] and video.exists()


def test_missing_folder_is_reported_and_recovers(make, jobs, folder):
    watcher = make()
    watcher.watch(folder)
    os.rename(folder, folder.with_name("away"))
    watcher.check()
    assert "Cannot read" in watcher.status()["error"]
    os.rename(folder.with_name("away"), folder)
    watcher.check()
    assert watcher.status()["error"] == ""


def test_api(app, folder, tmp_path):
    client = TestClient(create_server(app), base_url="http://localhost")
    (folder / "inner").mkdir()
    (folder / "a.mp4").write_bytes(b"x")
    listing = client.get("/api/folders", params={"path": str(folder)}).json()
    assert [f["name"] for f in listing["folders"]] == ["inner"] and listing["videos"] == 1
    assert client.get("/api/folders").status_code == 200
    assert client.get("/api/folders", params={"path": "/no/such"}).status_code == 400
    # In these tests the data folder is tmp_path itself.
    assert client.put("/api/watch", json={"folder": str(folder)}).status_code == 400
    app.settings.paths.data_dir = tmp_path / "data"
    assert client.put("/api/watch", json={"folder": str(folder)}).json()["folder"] == str(folder.resolve())
    assert client.delete("/api/watch").status_code == 204
    assert client.get("/api/watch").json()["folder"] == ""
