"""Settings kept from the console: parameter values changed on the Backdoor page's Settings section, in force for every
node the next time its service starts (Bryan, 2026-12-06: "Include all configurable stuff. nav2 collision etc").

One file on the data disk, <data>/settings/params.yaml, holds every kept value as an ordinary ROS parameters file:

    /controller_server:
      ros__parameters:
        FollowPath.max_vel_x: 0.3
    /voice:
      ros__parameters:
        follow_up_seconds: 8.0

It reaches the nodes without a launch file knowing of it: `KeptParams` below is a launch_ros node-action extension
(setup.py's `launch_ros.node_action` entry point), so every node any `ros2 launch` starts on this machine is handed
the file LAST on its command line, after its package's own parameter files. The last one wins: a kept value stands
over the repository's. A node takes only the section with its own name. A deploy does not touch the file, and with
no file (or an empty one) nothing at all is added.

Proved by starting real nodes (2026-12-06): a kept value wins over a package's YAML file and over a launch file's own
dictionary, for Python and C++ nodes, in a namespace, for Nav2's collision monitor and for a ros2_control controller
(the base's diff_cont). Two kinds of node the file does NOT reach this way:
  - a component loaded into a container (the Isaac ROS nodes, cuMotion): it takes only what its launch entry gives it.
    Those entries end with `*kept_params.overlay('/its_name')`, which hands over the same kept values.
  - a program no launch file starts (the console, rd_manager).

A value of the wrong type stops a node at its start (ROS refuses to declare an integer parameter from a string), so
whoever writes the file must keep each value's type: the manager does (rd_manager/param_settings.py). Text is always
written in quotes: unquoted, ROS would read "1e5" or "true" as a number or a switch. A file that holds anything but
plain values (a hand edit gone wrong) is handed to nobody: every node on the robot gets this one file, and one bad
line must not stop them all. To go back to the repository's values by hand: delete the file and restart the service.

$RD_KEPT_PARAMS names another file; set to "" it switches the whole thing off. Under pytest it is off unless that
variable names a file: a test must never start nodes with the values kept on the machine it runs on.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import yaml

ENV = "RD_KEPT_PARAMS"
SECTION = "ros__parameters"


def file() -> Optional[Path]:
    """Where the kept values are, or None when switched off."""
    env = os.environ.get(ENV)
    if env is not None:
        return Path(env) if env.strip() else None
    if "PYTEST_CURRENT_TEST" in os.environ:
        return None
    from . import config
    return config.data_dir() / "settings" / "params.yaml"


def plain(value) -> bool:
    """Is this a value a ROS parameter can hold: a switch, a whole number, a number, text, or a list of one of those
    (not empty, all of one kind)?"""
    def kind(v):
        return bool if isinstance(v, bool) else int if isinstance(v, int) else float if isinstance(v, float) else str if isinstance(v, str) else None
    if isinstance(value, list):
        kinds = {kind(v) for v in value}
        return bool(value) and len(kinds) == 1 and None not in kinds
    if isinstance(value, float) and value != value:
        return False
    return kind(value) is not None


def _read(p: Path):
    """(what is good in the file, is all of it good). Missing or empty: ({}, True)."""
    try:
        text = Path(p).read_text()
    except FileNotFoundError:
        return {}, True
    except OSError:
        return {}, False
    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError:
        return {}, False
    if raw is None:
        return {}, True
    if not isinstance(raw, dict):
        return {}, False
    out, good = {}, True
    for node, body in raw.items():
        params = body.get(SECTION) if isinstance(body, dict) else None
        if not (isinstance(node, str) and node.startswith("/") and isinstance(body, dict) and set(body) == {SECTION} and isinstance(params, dict)):
            good = False
            continue
        keep = {k: v for k, v in params.items() if isinstance(k, str) and plain(v)}
        good = good and len(keep) == len(params)
        if keep:
            out[node] = keep
    return out, good


def load(path: Optional[Path] = None) -> dict:
    """{node's full name: {parameter: value}}: what is good in the file. Missing, empty or not of that shape: {}."""
    p = path if path is not None else file()
    return _read(Path(p))[0] if p is not None else {}


def sound(path: Optional[Path] = None) -> bool:
    """False when the file is there but holds something that is not a plain kept value: then no node is handed it."""
    p = path if path is not None else file()
    return _read(Path(p))[1] if p is not None else True


class _Quoted(yaml.SafeDumper):
    """Every text value in quotes (keys stay as they are)."""


def _text(dumper, value):
    return dumper.represent_scalar("tag:yaml.org,2002:str", value, style="'")


_Quoted.add_representer(str, _text)


class _Key(str):
    pass


def _key(dumper, value):
    """A name as it is, unless YAML would read it back as something else (a parameter called "on" or "1")."""
    try:
        same = yaml.safe_load(str(value)) == str(value)
    except yaml.YAMLError:
        same = False
    return dumper.represent_scalar("tag:yaml.org,2002:str", str(value), style=None if same else "'")


_Quoted.add_representer(_Key, _key)


def save(data: dict, path: Optional[Path] = None) -> None:
    """Write {node: {parameter: value}}; with nothing left to keep the file is removed (ROS will not read an empty one)."""
    p = path if path is not None else file()
    if p is None:
        raise OSError("kept settings are switched off here")
    p = Path(p)
    for node, params in data.items():
        for name, value in params.items():
            if not plain(value):
                raise ValueError(f"{node} {name}: {value!r} is not a value a parameter can hold")
    body = {_Key(node): {_Key(SECTION): {_Key(n): v for n, v in sorted(params.items())}} for node, params in sorted(data.items()) if params}
    if not body:
        try:
            p.unlink()
        except FileNotFoundError:
            pass
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text("# Kept from the console's Backdoor page (Settings). In force at each service's next start.\n"
                   + yaml.dump(body, Dumper=_Quoted, default_flow_style=False, sort_keys=False, allow_unicode=True, width=1000))
    os.replace(tmp, p)


def usable(path: Optional[Path] = None) -> Optional[Path]:
    """The file, when it is there, holds at least one node's values and nothing but plain values. Else None."""
    p = path if path is not None else file()
    if p is None or not Path(p).is_file():
        return None
    data, good = _read(Path(p))
    return Path(p) if data and good else None


def overlay(node: str) -> list:
    """For a component's launch entry, which the file cannot reach: `parameters=[{...}, *kept_params.overlay('/apriltag')]`.
    The kept values of that node as one more dictionary, or nothing. Never raises."""
    try:
        p = usable()
        values = load(p).get(node) if p is not None else None
        return [dict(values)] if values else []
    except Exception:  # noqa: BLE001
        return []


try:
    from launch_ros.actions.node import NodeActionExtension
except ImportError:                                           # no launch_ros here: nothing to extend
    NodeActionExtension = object


class KeptParams(NodeActionExtension):
    """Hands every launched node the kept values, last on its command line. Never the reason a launch fails."""

    def prepare_for_execute(self, context, ros_specific_arguments, node_action):
        try:
            p = usable()
            if p is not None:
                from launch.substitutions import TextSubstitution
                return [[TextSubstitution(text="--params-file")], [TextSubstitution(text=str(p))]], ros_specific_arguments
        except Exception:  # noqa: BLE001
            pass
        return [], ros_specific_arguments
