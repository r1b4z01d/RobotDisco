"""The face's switches that are set from the console and kept across restarts.

    greeting_enabled   say hello to the people the robot knows (with the wave, the wink and the heart that go with it)

Each is a parameter of the face node under the same name. The node reads it at every use, so the console's Backdoor
page sets it on the running face at once; it also writes it here, a small YAML file on the robot's data disk, which
face.launch.py hands to the node when it starts (over config/face.yaml), so the choice is still there after a restart.

Nothing here needs ROS: the manager and the launch file both import it.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

ENV_PATH = "RD_FACE_SETTINGS"
KEYS = ("greeting_enabled",)


def file_path() -> Path:
    """The settings file: $RD_FACE_SETTINGS (the tests), else face_settings.yaml on the data disk."""
    p = os.environ.get(ENV_PATH)
    if p:
        return Path(p)
    try:
        from rd_bringup import config
        return config.data_dir() / "face_settings.yaml"
    except Exception:  # noqa: BLE001 - no robot.yaml (a bare test)
        return Path("/mnt/data/face_settings.yaml")


def load(path: Optional[Path] = None) -> dict:
    """The switches the file sets ({} with no file or a file that is not one): only real on / off values."""
    try:
        import yaml
        with open(path or file_path()) as f:
            d = yaml.safe_load(f) or {}
    except Exception:  # noqa: BLE001
        return {}
    return {k: d[k] for k in KEYS if isinstance(d, dict) and isinstance(d.get(k), bool)}


def save(values: dict, path: Optional[Path] = None) -> dict:
    """Write the given switches over what the file has; returns what it then holds. ValueError for one that is not
    a switch or not on / off."""
    for k, v in values.items():
        if k not in KEYS:
            raise ValueError(f"not a face setting: {k}")
        if not isinstance(v, bool):
            raise ValueError(f"{k}: on or off")
    path = Path(path or file_path())
    now = {**load(path), **values}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        f.write("# The face's switches (rd_face/face_settings.py), written by the console's Backdoor page.\n")
        for k in KEYS:
            if k in now:
                f.write(f"{k}: {'true' if now[k] else 'false'}\n")
    os.replace(tmp, path)
    return now
