"""The face's switches file (rd_face/face_settings.py). No ROS."""
import pytest

from rd_face import face_settings


def test_file_keeps_the_switch_and_survives_a_bad_one(tmp_path, monkeypatch):
    f = tmp_path / "data" / "face_settings.yaml"
    monkeypatch.setenv("RD_FACE_SETTINGS", str(f))
    assert face_settings.file_path() == f and face_settings.load() == {}          # no file: face.yaml's values stand
    assert face_settings.save({"greeting_enabled": False}) == {"greeting_enabled": False}
    assert face_settings.load() == {"greeting_enabled": False} and not list(f.parent.glob("*.tmp"))
    assert face_settings.save({"greeting_enabled": True}) == {"greeting_enabled": True}
    for values in ({"greeting_enabled": "no"}, {"wave_enabled": False}):
        with pytest.raises(ValueError):
            face_settings.save(values)
    assert face_settings.load() == {"greeting_enabled": True}
    f.write_text("greeting_enabled: maybe\nother: 1\n")                         # by hand, and wrong
    assert face_settings.load() == {}
    f.write_text(": not yaml [")
    assert face_settings.load() == {}
