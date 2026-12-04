"""The door pass's settings (rd_nav/door_config.py): their limits and the file that keeps them. No ROS."""
import pytest

from rd_nav import door_config
from rd_nav.door_pass import PassParams


def test_defaults_are_the_nodes_own(monkeypatch):
    monkeypatch.setenv("RD__base__door_pass", "false")
    d = door_config.defaults()
    assert d["door_pass"] is False                                           # robot.yaml's switch, here through its env override
    assert (d["door_run_up"], d["door_speed"]) == (PassParams().run_up, PassParams().v)
    assert set(d) == set(door_config.KEYS) and [s["key"] for s in door_config.describe()] == list(door_config.KEYS)
    for s in door_config.describe():                                         # every default is inside its own limits
        if s["type"] == "number":
            assert s["min"] <= s["default"] <= s["max"] and s["step"] > 0 and s["unit"]


def test_check_names_what_is_wrong():
    assert door_config.check({"door_pass": "on", "door_speed": "0.1", "door_run_up": 2}) == {"door_pass": True, "door_speed": 0.1, "door_run_up": 2.0}
    for values, part in (({"door_speed": 0.5}, "speed through: 0.5 m/s is outside 0.07 to 0.2 m/s"), ({"door_run_up": "far"}, "run-up: 'far' is not a number"),
                         ({"door_speed": float("nan")}, "speed through"), ({"door_timeout_sec": True}, "time limit: 'True' is not a number"),
                         ({"door_pass": "maybe"}, "door pass: 'maybe' is neither on nor off"), ({"door_blind_ahead": 0.5}, "not a door setting: door_blind_ahead")):
        with pytest.raises(ValueError, match=part):
            door_config.check(values)


def test_file_keeps_what_is_saved_and_survives_a_bad_one(tmp_path, monkeypatch):
    monkeypatch.setenv("RD__base__door_pass", "false")
    f = tmp_path / "data" / "door_pass.yaml"
    monkeypatch.setenv("RD_DOOR_CONFIG", str(f))
    assert door_config.file_path() == f and door_config.load() == door_config.defaults()      # no file yet
    now = door_config.save({"door_pass": True, "door_speed": 0.1})
    assert now == {**door_config.defaults(), "door_pass": True, "door_speed": 0.1} and door_config.load() == now
    assert door_config.save({"door_run_up": 1.5})["door_speed"] == 0.1                        # the rest stays as saved
    with pytest.raises(ValueError):
        door_config.save({"door_speed": 3})
    assert door_config.load()["door_speed"] == 0.1 and not list(f.parent.glob("*.tmp"))       # a refused save changes nothing
    f.write_text("door_speed: 9\ndoor_run_up: 1.2\ndoor_pass: [1]\nsomething: else\n")        # by hand, half of it wrong
    assert door_config.load() == {**door_config.defaults(), "door_run_up": 1.2}
    f.write_text(": not yaml [")
    assert door_config.load() == door_config.defaults()
