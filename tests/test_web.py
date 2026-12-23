import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from cliplens.models import Clip, UnknownFace
from cliplens.web.server import create_server


@pytest.fixture
def client(app):
    return TestClient(create_server(app), base_url="http://localhost")


@pytest.fixture
def photo():
    return cv2.imencode(".png", np.full((60, 80, 3), 90, np.uint8))[1].tobytes()


def upload(client, photo, name="cat.png", **data):
    return client.post("/api/videos", files={"file": (name, photo)}, data={"recognize_faces": "false", **data})


def finished_job(client):
    for _ in range(200):
        job = client.get("/api/jobs").json()[0]
        if job["status"] in ("done", "failed"):
            return job
        time.sleep(0.02)
    raise AssertionError("job did not finish")


def test_upload_search_play_delete(client, app, photo):
    app.llm.answers = ["TITLE: Cat Naps\nSUMMARY: A cat sleeps.", "cat", "kitten", "A cat sleeps [cam1_2026_03_06_10_20_00]."]
    response = upload(client, photo, camera="cam1", start="2026-03-06T10:20:00")
    assert response.status_code == 202
    job = finished_job(client)
    assert (job["status"], job["name"], job["clip_id"]) == ("done", "cat.png", "cam1_2026_03_06_10_20_00")

    (clip,) = client.get("/api/clips").json()
    assert (clip["title"], clip["media"], clip["tags"]) == ("Cat Naps", "image", ["cat"])
    assert "video_path" not in clip
    url = f"/api/clips/{clip['clip_id']}"
    assert client.get(f"{url}/thumbnail").headers["content-type"] == "image/jpeg"
    assert client.get(f"{url}/media", headers={"range": "bytes=0-9"}).status_code == 206

    found = client.post("/api/search", json={"query": "cat"}).json()
    assert found["cited"] == [clip["clip_id"]] and found["hits"][0]["title"] == "Cat Naps"

    assert client.delete(url).status_code == 204
    assert client.get("/api/clips").json() == []
    assert client.delete(url).status_code == 404
    assert list(app.settings.paths.uploads_dir.iterdir()) == []


def test_failed_job_can_be_retried_and_dismissed(client, app, photo):
    app.llm.answers = [""]
    upload(client, photo)
    job = finished_job(client)
    assert job["status"] == "failed" and "no summary" in job["error"]
    app.llm.answers = [""]
    assert client.post(f"/api/jobs/{job['id']}/retry").status_code == 202
    assert finished_job(client)["status"] == "failed"
    assert client.delete(f"/api/jobs/{job['id']}").status_code == 204
    assert client.get("/api/jobs").json() == []
    assert list(app.settings.paths.uploads_dir.iterdir()) == []


def test_bad_uploads(client, photo, app):
    assert upload(client, photo, name="notes.txt").status_code == 400
    assert upload(client, photo, start="soon").status_code == 400
    assert not app.settings.paths.uploads_dir.exists()
    app.llm.answers = ["TITLE: T\nSUMMARY: S.", ""]
    assert upload(client, photo, name="../../evil.png").json()["name"] == "evil.png"
    finished_job(client)


def test_name_and_delete_faces(client, app, unit):
    app._store([Clip("c1", "Someone waits", unknown_person_count=1)])
    crop = np.zeros((8, 8, 3), np.uint8)
    a, b = app.faces.pending.add("c1", [UnknownFace("Unknown_1", unit(i), crop, 0) for i in (0, 9)])
    assert client.get(f"/api/faces/{a.id}/crop").status_code == 200
    assert client.post(f"/api/faces/{a.id}/name", json={"name": "a/b"}).status_code == 400
    named = client.post(f"/api/faces/{a.id}/name", json={"name": "Alice"}).json()
    assert named == {"name": "Alice", "clip_ids": ["c1"]}
    assert client.delete(f"/api/faces/{b.id}").status_code == 204
    assert client.get("/api/faces").json() == []
    assert client.get("/api/people").json() == [{"name": "Alice", "faces": 1, "photo": True}]
    assert client.get("/api/people/Alice/photo").status_code == 200
    assert client.delete("/api/people/Alice").status_code == 204
    assert client.delete("/api/people/Alice").status_code == 404


def test_other_hosts_and_sites_are_refused(client):
    assert client.get("/api/clips", headers={"host": "evil.example"}).status_code == 400
    evil = {"origin": "http://evil.example"}
    assert client.post("/api/search", json={"query": ""}, headers=evil).status_code == 403
    assert client.post("/api/search", json={"query": ""}, headers={"origin": "http://localhost"}).status_code == 200
    assert "default-src 'self'" in client.get("/").headers["content-security-policy"]


def test_media_that_does_not_exist(client, app):
    app._store([Clip("c1", "Imported without a file")])
    assert client.get("/api/clips").json()[0]["media"] == ""
    assert client.get("/api/clips/c1/thumbnail").status_code == 404
    assert client.get("/api/clips/nope/media").status_code == 404
