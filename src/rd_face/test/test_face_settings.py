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
    for values in ({"greeting_enabled": "no"}, {"eyes_enabled": False}):
        with pytest.raises(ValueError):
            face_settings.save(values)
    assert face_settings.load() == {"greeting_enabled": True}
    f.write_text("greeting_enabled: maybe\nother: 1\n")                         # by hand, and wrong
    assert face_settings.load() == {}
    f.write_text(": not yaml [")
    assert face_settings.load() == {}


def test_the_other_switches_and_the_gestures_left_out(tmp_path, monkeypatch):
    f = tmp_path / "face_settings.yaml"
    monkeypatch.setenv("RD_FACE_SETTINGS", str(f))
    face_settings.save({"wink_enabled": False, "mouth_gestures_off": "hum,shocked"})
    assert face_settings.save({"wave_enabled": False, "wled_enabled": True}) == {"wink_enabled": False, "wave_enabled": False, "wled_enabled": True,
                                                                                 "mouth_gestures_off": "hum,shocked"}
    assert face_settings.load() == {"wink_enabled": False, "wave_enabled": False, "wled_enabled": True, "mouth_gestures_off": "hum,shocked"}
    assert face_settings.save({"mouth_gestures_off": ""})["mouth_gestures_off"] == ""
    for bad in ({"mouth_gestures_off": ["hum"]}, {"mouth_gestures_off": 'a"b'}, {"mouth_gestures_off": "a: b"}):
        with pytest.raises(ValueError):
            face_settings.save(bad)


def test_the_idle_mouth_leaves_out_what_is_switched_off():
    import random

    from rd_face import mouth_gestures as mg
    rng = random.Random(3)
    off = [g for g in mg.GESTURES if g not in ("grin", "puzzled")]
    assert {mg.pick_gesture(rng, exclude=off)[0] for _ in range(60)} == {"grin", "puzzled"}
    assert mg.pick_gesture(rng, exclude=list(mg.GESTURES)) == (None, 1)
    assert mg.pick_gesture(rng)[0] in mg.GESTURES
    for g in mg.GESTURES:                                # a line to draw for every one, inside the mouth's box
        pts = mg.thumbnail(g)
        assert len(pts) >= 2 and all(-1.01 <= x <= 1.01 and -2.0 <= y <= 2.0 for x, y in pts)
    assert mg.thumbnail("grin")[0][1] < -0.5 < mg.thumbnail("grin")[24][1], "a grin curls up at the ends"
