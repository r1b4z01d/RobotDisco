"""The door pass's settings: what they are, their limits, and the file on the robot that keeps them.

    door_pass          on / off: off = every goal goes to Nav2 as it is
    door_max_opening   m: openings up to this wide (as the MAP has them) are taken by the door pass
    door_run_up        m before the door line where the robot starts lining up
    door_speed         m/s through the door
    door_timeout_sec   s for one door, line-ups included

Each is a parameter of the landmark server (rd_nav/door_navigator.py) under the same name. The values are kept in a
small YAML file on the robot's data disk (robot.yaml base.door_file), not in the repository: the console's Backdoor
page writes it on the robot, and a deploy must not put old numbers back. navigation.launch.py hands the file's values
to the node when it starts; the page also sets them on the running node, so a save is in use at the next door.

Nothing here needs ROS: the manager and the launch file both import it.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

ENV_PATH = "RD_DOOR_CONFIG"
DEFAULT_FILE = "/mnt/data/door_pass.yaml"

# key (the node's parameter), type, default, lowest, highest, step, unit, label, what it is
SETTINGS = (
    ("door_pass", bool, True, None, None, None, "", "door pass",
     "take doorways straight on: the robot lines up on the door's axis before it and drives through holding the "
     "middle, on what the lidars see of the two jambs. Off: Nav2 takes doors as it finds them"),
    ("door_max_opening", float, 0.85, 0.70, 1.20, 0.05, "m", "widest opening",
     "openings up to this wide are taken by the door pass, as the map has them (a map's walls are fat: a real door "
     "is 10 to 20 cm wider). Wider ones are left to Nav2, which has room there"),
    ("door_run_up", float, 1.9, 0.6, 2.5, 0.1, "m", "run-up",
     "how far before the door line the robot starts lining up (its centre). Per door it is lengthened where the "
     "route is narrow and shortened where the map shows something in the way"),
    ("door_speed", float, 0.12, 0.07, 0.20, 0.01, "m/s", "speed through",
     "the speed through the door"),
    ("door_timeout_sec", float, 180.0, 30.0, 600.0, 10.0, "s", "time limit",
     "the longest one door may take, line-ups included, before it is given back to Nav2"),
)
KEYS = tuple(s[0] for s in SETTINGS)


def file_path() -> Path:
    """The settings file: $RD_DOOR_CONFIG (the tests), else robot.yaml base.door_file."""
    p = os.environ.get(ENV_PATH)
    if p:
        return Path(p)
    try:
        from rd_bringup import config
        return Path(str(config.get("base.door_file", DEFAULT_FILE)))
    except Exception:  # noqa: BLE001 - no robot.yaml (a bare test): the usual place
        return Path(DEFAULT_FILE)


def defaults() -> dict:
    """What the door pass uses with no file: the values above, and robot.yaml base.door_pass for the switch."""
    out = {key: default for key, _, default, *_ in SETTINGS}
    try:
        from rd_bringup import config
        out["door_pass"] = _as_bool(config.get("base.door_pass", out["door_pass"]))
    except Exception:  # noqa: BLE001
        pass
    return out


def _as_bool(v) -> bool:
    if isinstance(v, str):
        if v.strip().lower() in ("true", "on", "yes", "1"):
            return True
        if v.strip().lower() in ("false", "off", "no", "0"):
            return False
        raise ValueError(f"'{v}' is neither on nor off")
    if isinstance(v, (bool, int)):
        return bool(v)
    raise ValueError(f"'{v}' is neither on nor off")


def check(values: dict) -> dict:
    """The given settings as the node takes them (a bool and floats, inside their limits), or ValueError naming the
    one that is wrong. Settings not given are left out; a name that is not a setting is an error."""
    unknown = sorted(set(values) - set(KEYS))
    if unknown:
        raise ValueError(f"not a door setting: {', '.join(unknown)}")
    out = {}
    for key, kind, _, lo, hi, _, unit, label, _ in SETTINGS:
        if key not in values:
            continue
        v = values[key]
        if kind is bool:
            try:
                out[key] = _as_bool(v)
            except ValueError as e:
                raise ValueError(f"{label}: {e}") from None
            continue
        try:
            if isinstance(v, bool):
                raise TypeError
            f = float(v)
        except (TypeError, ValueError):
            raise ValueError(f"{label}: '{v}' is not a number") from None
        if not lo <= f <= hi:                      # also false for nan
            raise ValueError(f"{label}: {f:g} {unit} is outside {lo:g} to {hi:g} {unit}")
        out[key] = round(f, 3)
    return out


def load(path: Optional[Path] = None) -> dict:
    """Every setting: the file's value where it has a good one, else the default (the navigation must come up
    whatever the file holds)."""
    out = defaults()
    try:
        import yaml
        with open(path or file_path()) as f:
            d = yaml.safe_load(f) or {}
        if not isinstance(d, dict):
            return out
    except Exception:  # noqa: BLE001 - no file, or not YAML
        return out
    for key in KEYS:
        if key in d:
            try:
                out.update(check({key: d[key]}))
            except ValueError:
                pass
    return out


def save(values: dict, path: Optional[Path] = None) -> dict:
    """Check the given settings, write them over what the file has, and return every setting as it now stands."""
    new = check(values)
    path = Path(path or file_path())
    now = {**load(path), **new}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        f.write("# The door pass's settings (rd_nav/door_config.py), written by the console's Backdoor page.\n")
        f.write("# navigation.launch.py hands them to the landmark server when the navigation starts.\n")
        for key, kind, *_ in SETTINGS:
            f.write(f"{key}: {('true' if now[key] else 'false') if kind is bool else format(now[key], 'g')}\n")
    os.replace(tmp, path)
    return now


def describe() -> list:
    """The settings for a page to draw: [{key, type, default, min, max, step, unit, label, help}]."""
    d = defaults()
    return [{"key": key, "type": "bool" if kind is bool else "number", "default": d[key], "min": lo, "max": hi, "step": step,
             "unit": unit, "label": label, "help": text} for key, kind, _, lo, hi, step, unit, label, text in SETTINGS]
