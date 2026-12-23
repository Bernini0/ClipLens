from pathlib import Path

import numpy as np
import pytest

from cliplens.app import ClipLens
from cliplens.cli import main
from cliplens.config import FaceOptions, Paths, Settings
from cliplens.faces.people import FaceService, PendingFaces, PeopleDatabase
from cliplens.models import Clip, UnknownFace

from test_rag import FakeModel


@pytest.fixture
def app(tmp_path):
    app = ClipLens(Settings(paths=Paths(tmp_path)))
    app.llm = FakeModel()
    faces = FaceService.__new__(FaceService)  # no ONNX weights needed
    faces.options = FaceOptions()
    faces.people = PeopleDatabase(tmp_path / "people", 512)
    faces.pending = PendingFaces(tmp_path / "pending_faces", 512)
    app.faces = faces
    return app


def test_naming_a_face_updates_earlier_clips(app, unit):
    app._store([Clip("c1", "An unidentified person waits", unknown_person_count=2), Clip("c2", "Rain")])
    crop = np.zeros((8, 8, 3), np.uint8)
    a, _ = app.faces.pending.add(
        "c1", [UnknownFace("Unknown_1", unit(0), crop, 0), UnknownFace("Unknown_2", unit(9), crop, 0)]
    )
    assert app.name_face(a.id, "Alice") == ("Alice", ["c1"])
    c1 = app.clips()[0]
    assert (c1.known_persons, c1.unknown_person_count, c1.tags) == (["Alice"], 1, ["alice"])
    assert app.index.clips["c1"].tags == ["alice"]
    assert len(app.faces.pending.list()) == 1
    assert app.faces.people.match(unit(0), 0.4)[0] == "Alice"


def test_import_tolerates_bom_nulls_and_extra_fields(app, tmp_path):
    source = tmp_path / "summaries.json"
    source.write_text(
        '\ufeff[{"clip_id": "cam1_x", "summary": "A dog", "camera_id": null, "extra": 1}]', encoding="utf-8"
    )
    assert app.import_clips(source).total == 1
    assert app.index.clips["cam1_x"].camera_id == "cam1"
    assert app.import_clips(source).embedded == 0


def test_cli_reports_errors_without_traceback(tmp_path, capsys):
    assert main(["--data", str(tmp_path), "process", str(tmp_path / "no.mp4"), "--no-faces"]) == 1
    assert "No such file" in capsys.readouterr().err
    assert main(["--data", str(tmp_path), "import", str(Path("missing.json"))]) == 1


def test_deleting_a_clip_removes_uploads_but_not_the_users_own_file(app, tmp_path, unit):
    own = tmp_path / "own.mp4"
    upload = tmp_path / "uploads" / "u1" / "up.mp4"
    upload.parent.mkdir(parents=True)
    for path in (own, upload):
        path.write_bytes(b"x")
    app._store([Clip("c1", "Rain", video_path=str(own)), Clip("c2", "Dog", video_path=str(upload.resolve()))])
    app.faces.pending.add("c2", [UnknownFace("Unknown_1", unit(0), np.zeros((8, 8, 3), np.uint8), 0)])
    app.delete_clip("c1")
    app.delete_clip("c2")
    assert own.exists() and not upload.parent.exists()
    assert app.clips() == [] and app.index.clips == {} and app.faces.pending.list() == []
    with pytest.raises(KeyError):
        app.delete_clip("c1")
