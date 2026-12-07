"""The one place addresses, ports and device paths come from: config/robot.yaml at the workspace root.

    from rd_bringup import config
    cfg = config.load()                     # the whole file as a dict (cached)
    config.get("arm.ip")                    # the UR's address
    config.get("hand.ports.udp", 8766)      # with a default
    config.get("robot.ports.manager", as_type=int)

Where the file is, in order: $RD_ROBOT_CONFIG; a `config/robot.yaml` found walking up from this module (the
source tree with --symlink-install, or the install tree, both sit under the workspace root); then
`/home/rd/RobotDisco/config/robot.yaml`. Any value can be overridden for one process with an environment
variable spelled RD__<path with __ for dots>, e.g. RD__arm__ip=127.0.0.1 — that is how the rig points the
packages at mocks without editing the file.

`rd_config arm.ip` prints a value from the shell (launch files and supervisor units use it).

Values changed on the console's Backdoor page (Settings, "Robot File") are kept beside the data, not in the
repository: <data>/settings/robot.yaml, a flat list of `dotted.key: value`. `load()` lays them over the file, so
every program that reads robot.yaml has them at its next start. Only a key the file already has, with a value of the
same kind, is taken; anything else in that file is passed over, and a file that cannot be read changes nothing.
`base()` is the file as it is in the workspace. $RD_ROBOT_OVERLAY names another file, "" switches it off, and under
pytest it is off unless that variable is set.
"""
from __future__ import annotations

import functools
import os
import sys
from pathlib import Path
from typing import Any

import yaml

ENV_PATH = "RD_ROBOT_CONFIG"
ENV_PREFIX = "RD__"
ENV_OVERLAY = "RD_ROBOT_OVERLAY"
# never laid over: where the kept values themselves are found
FIXED = ("robot.data",)
FALLBACK = Path("/home/rd/RobotDisco/config/robot.yaml")

_MISSING = object()


def path() -> Path:
    """The config file in use (raises FileNotFoundError when none exists)."""
    p = os.environ.get(ENV_PATH)
    if p:
        return Path(p)
    here = Path(__file__).resolve()
    for parent in here.parents:
        cand = parent / "config" / "robot.yaml"
        if cand.is_file():
            return cand
    if FALLBACK.is_file():
        return FALLBACK
    raise FileNotFoundError(f"no config/robot.yaml: set {ENV_PATH}")


@functools.lru_cache(maxsize=4)
def _load(p: str, mtime: float) -> dict:
    with open(p) as f:
        return yaml.safe_load(f) or {}


def base(reload: bool = False) -> dict:
    """The file itself, with nothing kept from the console laid over it."""
    p = path()
    mtime = p.stat().st_mtime if not reload else -1.0
    if reload:
        _load.cache_clear()
        _laid_over.cache_clear()
        mtime = p.stat().st_mtime
    return _load(str(p), mtime)


def overlay_path(of: dict | None = None) -> Path | None:
    """Where the console keeps changed robot.yaml values, or None when switched off."""
    env = os.environ.get(ENV_OVERLAY)
    if env is not None:
        return Path(env) if env.strip() else None
    if "PYTEST_CURRENT_TEST" in os.environ:
        return None
    of = of if of is not None else base()
    return Path(os.environ.get("RD_DATA_DIR") or (of.get("robot") or {}).get("data") or "/mnt/data") / "settings" / "robot.yaml"


def same_kind(own: Any, new: Any) -> bool:
    """May `new` stand in for the file's `own` value? A switch for a switch, a number for a number (a whole one only
    for a whole one), text for text, a list for a list of the same kind and length-free; never for a section."""
    if isinstance(own, bool) or isinstance(new, bool):
        return isinstance(own, bool) and isinstance(new, bool)
    if isinstance(own, int):
        return isinstance(new, int)
    if isinstance(own, float):
        return isinstance(new, (int, float))
    if isinstance(own, str):
        return isinstance(new, str)
    if isinstance(own, list):
        return isinstance(new, list) and bool(own) and bool(new) and all(not isinstance(o, (dict, list)) for o in own) \
            and all(same_kind(own[0], n) for n in new)
    return False


def overlay(of: dict | None = None) -> dict:
    """{dotted.key: value} kept from the console: only keys the file has, with values of the same kind."""
    of = of if of is not None else base()
    try:
        op = overlay_path(of)
        raw = yaml.safe_load(op.read_text()) if op is not None and op.is_file() else None
    except (OSError, yaml.YAMLError):
        return {}
    out = {}
    for key, value in (raw.items() if isinstance(raw, dict) else ()):
        own: Any = of
        for part in str(key).split("."):
            own = own.get(part, _MISSING) if isinstance(own, dict) else _MISSING
        if own is not _MISSING and str(key) not in FIXED and same_kind(own, value):
            out[str(key)] = float(value) if isinstance(own, float) else value
    return out


def save_overlay(values: dict) -> None:
    """Write {dotted.key: value}; with nothing left the file is removed. OSError when switched off."""
    op = overlay_path()
    if op is None:
        raise OSError("kept robot.yaml values are switched off here")
    if not values:
        op.unlink(missing_ok=True)
    else:
        op.parent.mkdir(parents=True, exist_ok=True)
        tmp = op.with_name(op.name + ".tmp")
        tmp.write_text("# Kept from the console's Backdoor page (Settings, Robot File): laid over config/robot.yaml.\n"
                       + yaml.safe_dump(dict(sorted(values.items())), default_flow_style=None, sort_keys=False, allow_unicode=True))
        os.replace(tmp, op)
    _laid_over.cache_clear()


@functools.lru_cache(maxsize=4)
def _laid_over(p: str, mtime: float, op: str, omtime: float) -> dict:
    import copy
    of = _load(p, mtime)
    kept = overlay(of)
    if not kept:
        return of
    out = copy.deepcopy(of)
    for key, value in kept.items():
        *parents, leaf = key.split(".")
        at = out
        for part in parents:
            at = at[part]
        at[leaf] = value
    return out


def load(reload: bool = False) -> dict:
    """robot.yaml with the values kept from the console laid over it."""
    of = base(reload)
    try:
        op = overlay_path(of)
        if op is not None and op.is_file():
            p = path()
            return _laid_over(str(p), p.stat().st_mtime, str(op), op.stat().st_mtime)
    except Exception:  # noqa: BLE001  a kept file must never be why a program cannot read its configuration
        pass
    return of


def data_dir() -> Path:
    """Where datasets, checkpoints, evals, maps and galleries live: $RD_DATA_DIR, else robot.yaml's robot.data
    (/mnt/data, the robot's NVMe). The GPU box sets RD_DATA_DIR to its mirror of the robot's data."""
    return Path(os.environ.get("RD_DATA_DIR") or get("robot.data", "/mnt/data"))


def get(key: str, default: Any = _MISSING, as_type: type | None = None) -> Any:
    """Dotted lookup with env override. KeyError when absent and no default given."""
    env = os.environ.get(ENV_PREFIX + key.replace(".", "__"))
    if env is not None:
        value: Any = env
    else:
        value = load()
        for part in key.split("."):
            if not isinstance(value, dict) or part not in value:
                if default is _MISSING:
                    raise KeyError(f"robot.yaml has no '{key}'")
                return default
            value = value[part]
    if as_type is not None and not isinstance(value, as_type):
        if as_type is bool and isinstance(value, str):
            return value.strip().lower() in ("1", "true", "yes", "on")
        return as_type(value)
    return value


def camera_squares_file() -> Path:
    return data_dir() / "outputs" / "camera_squares.json"


def camera_squares() -> dict:
    """{camera: fraction or None}: where each policy camera's square is cut along the upright frame's long axis.
    robot.yaml sensors.usb_cameras.<cam>.square, overridden by the file the teleop page's crop sliders write
    (<data>/outputs/camera_squares.json), so a crop chosen for a new dataset survives a restart."""
    import json
    cams = get("sensors.usb_cameras", {}) or {}
    out = {name: (float(c["square"]) if c.get("square") is not None else None)
           for name, c in cams.items() if isinstance(c, dict) and "port" in c}
    try:
        for name, v in json.loads(camera_squares_file().read_text()).items():
            if name in out and out[name] is not None and v is not None:
                out[name] = min(1.0, max(0.0, float(v)))
    except (OSError, ValueError, TypeError):
        pass
    return out


def ur_kinematics_arg() -> str:
    """' ur_kinematics:=<file>' for the xacro when this arm's own calibration has been extracted (robot.yaml
    arm.kinematics_file exists), else '': the model then uses ur_description's nominal UR5e. Every launch that
    expands the robot xacro appends it, so the driver, robot_state_publisher and MoveIt agree."""
    p = str(get("arm.kinematics_file", "") or "")
    return f" ur_kinematics:={p}" if p and os.path.isfile(p) else ""


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help"):
        print("usage: rd_config <dotted.key> [default]   # prints the value;  rd_config --path", file=sys.stderr)
        return 2
    if argv[0] == "--path":
        print(path())
        return 0
    try:
        v = get(argv[0]) if len(argv) < 2 else get(argv[0], argv[1])
    except KeyError as e:
        print(e, file=sys.stderr)
        return 1
    print(yaml.safe_dump(v, default_flow_style=True).strip() if isinstance(v, (dict, list)) else v)
    return 0


if __name__ == "__main__":
    sys.exit(main())
