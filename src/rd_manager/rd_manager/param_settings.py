"""Every setting of every running node, for the Backdoor page's Settings section (Bryan, 2026-12-06: "Include all
configurable stuff. nav2 collision etc").

Nothing is listed by hand: the nodes are asked for their own parameters (name, value, type, description, limits), so
what a package adds or drops shows up by itself, Nav2's and the collision monitor's included. What is by hand is only
where a node is shown: GROUPS puts each one under a heading and names the service that starts it.

A change does two things:
  now    it is set on the running node. A node that listens for changes (most of Nav2 does) uses it at once; a node
         that read the value once at its start will not, and nothing can tell the two apart from outside.
  kept   it is written to <data>/settings/params.yaml (rd_bringup/kept_params.py), which every node is handed at its
         start, over its package's own files. So after its service restarts the value is in force, whatever the node.
A value the running node refuses is NOT kept: the node's own check said no, and the same value at its next start
could stop it (for the base, at boot). A setting that is read only while the node runs is kept without being set.
A node the kept file does not reach (NOT_KEPT: the console itself, a component container) is set live only.
"Reset" drops the kept value: the repository's own comes back at the service's next start.

"Robot File" is config/robot.yaml, shown as one more entry (ROBOT_FILE): its values are read by the programs when
they start, so a change there is kept only (<data>/settings/robot.yaml, laid over the file by rd_bringup.config).

Secrets and what says where the house is are neither shown nor changed here (UNSEEN). A kept value keeps its
parameter's type: a node handed an integer where it wants a number with a decimal point refuses to start.

Pure but for the three calls it is given: `node_names()`, `read(node) -> [param dict]`, `write(node, name, type, value)
-> (ok, reason)`. The ROS side of those is in ros_bridge.py.
"""
from __future__ import annotations

import fnmatch
import math
import re
from pathlib import Path
from typing import Callable, Optional

from rd_bringup import config as robot_config
from rd_bringup import kept_params

# rcl_interfaces/msg/ParameterType
NOT_SET, BOOL, INTEGER, DOUBLE, STRING, BYTE_ARRAY, BOOL_ARRAY, INTEGER_ARRAY, DOUBLE_ARRAY, STRING_ARRAY = range(10)
TYPE_NAMES = {NOT_SET: "not set", BOOL: "bool", INTEGER: "integer", DOUBLE: "number", STRING: "text", BYTE_ARRAY: "bytes",
              BOOL_ARRAY: "list of bool", INTEGER_ARRAY: "list of integers", DOUBLE_ARRAY: "list of numbers", STRING_ARRAY: "list of text"}

# heading, the service (supervisor unit) that starts these nodes, node name patterns (full names, shell wildcards).
# First match wins. A node no line names is shown under "Other" with no service named.
GROUPS = [
    ("Voice & Sound", "rd_voice", ["/voice"]),
    ("Voice & Sound", "rd_audio", ["/say_server", "/tempo"]),
    ("Face & People", "rd_face", ["/face"]),
    ("Arm & Hand", "rd_arm", ["/arm_power", "/arm_stream", "/freedrive", "/hand", "/hand_mirror", "/wave_server", "/ur5e/*",
                              "/move_group", "/move_group/*", "/moveit_simple_controller_manager",
                              "/static_planning_scene_server", "/cumotion_planner", "/cumotion_container"]),
    ("Driving: Base & Collision", "rd_base", ["/collision_monitor", "/lifecycle_manager_collision_monitor", "/diff_cont", "/controller_manager",
                                              "/joint_broad", "/twist_mux", "/joy_node", "/joy_guard", "/teleop_node", "/arm_guard",
                                              "/hardware_watchdog", "/odom_check", "/battery_monitor", "/robot_state_publisher", "/realrobot"]),
    ("Driving: Navigation", "rd_slam", ["/slam_toolbox"]),
    ("Driving: Navigation", "rd_nav", ["/controller_server", "/planner_server", "/behavior_server", "/bt_navigator", "/smoother_server",
                                       "/velocity_smoother", "/waypoint_follower", "/local_costmap/local_costmap", "/global_costmap/global_costmap",
                                       "/amcl", "/map_server", "/filter_mask_server", "/costmap_filter_info_server", "/lifecycle_manager_*",
                                       "/go_to_landmark", "/tag_corrector", "/scan_to_cloud"]),
    ("Sensors", "rd_perception", ["/camera/*", "/cameras/*", "/apriltag", "/isaac_container", "/rectify_color", "/tag_adapter",
                                  "/laserscan_to_flatscan", "/occupancy_grid_localizer", "/visual_slam",
                                  "/hokuyo_front_node", "/front_lidar_*", "/rplidar_*", "/rp_*_filter", "/scan_merger", "/velodyne_*"]),
    ("Skills", "rd_vla", ["/policy_runner", "/vla_teleop"]),
    ("Outside", "rd_gps", ["/gps/gps_driver", "/gps_status"]),
    ("Console", "rd_manager", ["/rd_manager", "/rd_manager_tf"]),
]
ROBOT_FILE, ROBOT_GROUP = "robot.yaml", "Robot File"
ORDER = list(dict.fromkeys(g for g, _u, _p in GROUPS)) + ["Other", ROBOT_GROUP]

# the kept file does not reach these at their start: the console is not started by a launch file, and a container
# hands its own command line to none of the components in it (those take kept values from their launch entries)
NOT_KEPT = re.compile(r"^/(rd_manager|rd_manager_tf|isaac_container|cumotion_container)$")

# helpers a library starts beside the real node: nothing of the robot's to set in them
HIDDEN = re.compile(r"(^|/)(transform_listener_impl_|launch_ros_|_ros2cli|moveit_\d+$)|_private_\d+$|_rclcpp_node$|/moveit$"
                    r"|^/(isaac|cumotion)_container$")       # a container has no settings of its own and serves none
# never shown, never changed here: logins, tokens and keys (the GPS's corrections login and caster among them), where
# the house is (the weather's place), and the addresses of the household's other services
UNSEEN = re.compile(r"(passw|token|secret|credential|api_?key|ntrip|login|(^|[._])(user|username|key)$"
                    r"|latitude|longitude|(^|[._])(lat|lon|lng|zip)($|[._])|weather_place|location_name|rtk_settings|(^|[._])caster($|[._])|mountpoint"
                    r"|hass_|plex_server|plexamp_url|serial_n[or]|^site\.|^gps\.rtk\.)", re.I)
SECRET = UNSEEN
# robot.yaml keys the page shows but does not change, with why
ROBOT_FIXED = {"robot.data": "the kept values themselves are found through it",
               "arm.tool_voltage": "the hand takes 12 V, never 24: change it in the file, on purpose"}
# node parameters the page shows but does not change, whatever the node: the same voltage as a node has it (/arm_power)
FIXED = re.compile(r"(^|[._])tool_voltage$")
FIXED_WHY = "the hand takes 12 V, never 24: not changed from this page"
# every node has these; they are not the robot's settings
PLUMBING = re.compile(r"^/?(use_sim_time$|start_type_description_service$|qos_overrides\.|bond_|diagnostic_updater\.)")


def sendable(value):
    """A value as the page can be sent it: a number that is not one (ros2_control's NaN for "no limit", an infinity)
    goes as the word, which JSON has no number for. Sent as it was, the console answered with an error for the whole
    node (the robot's diff_cont and the arm's trajectory controllers, 2026-12-07)."""
    if isinstance(value, float) and not math.isfinite(value):
        return "nan" if value != value else ("inf" if value > 0 else "-inf")
    if isinstance(value, list):
        return [sendable(v) for v in value]
    return value


def place(node: str) -> tuple:
    """(heading, service) for a node's full name."""
    for group, unit, patterns in GROUPS:
        if any(fnmatch.fnmatchcase(node, p) for p in patterns):
            return group, unit
    return "Other", ""


def shown(node: str) -> bool:
    return not HIDDEN.search(node)


def coerce(value, kind: int):
    """What the page sent, as the parameter's own type. ValueError says why not, in words for the page."""
    def number(v):
        if isinstance(v, bool) or not isinstance(v, (int, float, str)):
            raise ValueError("a number is wanted")
        try:
            f = float(v)
        except ValueError:
            raise ValueError(f"{v!r} is not a number")
        if not math.isfinite(f):
            raise ValueError("a finite number is wanted")
        return f

    def integer(v):
        f = number(v)
        if f != int(f):
            raise ValueError("a whole number is wanted")
        return int(f)

    def boolean(v):
        if isinstance(v, bool):
            return v
        if isinstance(v, str) and v.strip().lower() in ("true", "false"):
            return v.strip().lower() == "true"
        raise ValueError("true or false is wanted")

    def listed(v, one):
        if isinstance(v, str):
            import json
            try:
                v = json.loads(v)
            except ValueError:
                raise ValueError('a list is wanted, written like [1, 2, 3] or ["a", "b"]')
        if not isinstance(v, list):
            raise ValueError("a list is wanted")
        return [one(x) for x in v]

    def text(v):
        if not isinstance(v, str):
            raise ValueError("text is wanted")
        return v
    if kind == BOOL:
        return boolean(value)
    if kind == INTEGER:
        return integer(value)
    if kind == DOUBLE:
        return number(value)
    if kind == STRING:
        return text(value)
    if kind == BOOL_ARRAY:
        return listed(value, boolean)
    if kind == INTEGER_ARRAY:
        return listed(value, integer)
    if kind == DOUBLE_ARRAY:
        return listed(value, number)
    if kind == STRING_ARRAY:
        return listed(value, text)
    raise ValueError(f"a {TYPE_NAMES.get(kind, 'value of this kind')} cannot be changed here")


def kind_of(value) -> int:
    """The parameter kind of a robot.yaml value (NOT_SET for a section, an empty or a mixed list)."""
    if isinstance(value, bool):
        return BOOL
    if isinstance(value, int):
        return INTEGER
    if isinstance(value, float):
        return DOUBLE
    if isinstance(value, str):
        return STRING
    if isinstance(value, list) and value:
        kinds = {kind_of(v) for v in value}
        one = kinds.pop() if len(kinds) == 1 else None
        return {BOOL: BOOL_ARRAY, INTEGER: INTEGER_ARRAY, DOUBLE: DOUBLE_ARRAY, STRING: STRING_ARRAY}.get(one, NOT_SET)
    return NOT_SET


def flat(tree: dict, prefix: str = ""):
    """robot.yaml as (dotted.key, value) leaves; a list is a leaf."""
    for key, value in tree.items():
        if isinstance(value, dict) and value:
            yield from flat(value, f"{prefix}{key}.")
        else:
            yield f"{prefix}{key}", value


class RobotFile:
    """config/robot.yaml as one entry of the page: `own()` the file, `kept()`/`keep(values)` what is laid over it."""

    def __init__(self, own: Callable[[], dict] = robot_config.base, kept: Callable[[], dict] = robot_config.overlay,
                 keep: Callable[[dict], None] = robot_config.save_overlay):
        self.own, self.kept, self.keep = own, kept, keep

    def rows(self) -> list:
        kept = self.kept()
        out = []
        for key, value in sorted(flat(self.own())):
            kind = kind_of(value)
            row = {"name": key, "kind": kind, "type": TYPE_NAMES[kind] if kind else "in the file only", "description": ROBOT_FIXED.get(key, ""),
                   "read_only": kind == NOT_SET or key in ROBOT_FIXED, "fixed": kind == NOT_SET or key in ROBOT_FIXED}
            if UNSEEN.search(key):
                row.update(secret=True, value=None)
            else:
                row["value"] = value
                if key in kept:
                    row["kept"] = kept[key]
            out.append(row)
        return out

    def set(self, key: str, value) -> dict:
        own = dict(flat(self.own()))
        if key not in own:
            raise LookupError(f"robot.yaml has no {key}")
        if UNSEEN.search(key):
            raise PermissionError("that one is not changed from this page")
        if key in ROBOT_FIXED:
            raise ValueError(f"{key} is not changed here: {ROBOT_FIXED[key]}")
        kind = kind_of(own[key])
        if kind == NOT_SET:
            raise ValueError(f"{key} is changed in the file only (it is not one plain value or list)")
        value = coerce(value, kind)
        if isinstance(value, list) and not value:
            raise ValueError("an empty list cannot be kept")
        kept = dict(self.kept())
        if value == own[key]:
            kept.pop(key, None)                          # back at the file's own value: nothing to keep
        else:
            kept[key] = value
        self.keep(kept)
        return {"ok": True, "live": False, "kept": key in kept, "value": value, "unit": "",
                "message": "kept: the programs that read robot.yaml use it after their services restart"
                           if key in kept else "the file's own value: nothing kept"}

    def reset(self, key: str) -> dict:
        kept = dict(self.kept())
        had = key in kept
        kept.pop(key, None)
        if had:
            self.keep(kept)
        return {"ok": True, "was_kept": had, "unit": "",
                "message": "no longer kept: the file's own value is back after the services restart" if had else "it was not kept"}


class Settings:
    def __init__(self, node_names: Callable[[], list], read: Callable[[str], list], write: Callable[[str, str, int, object], tuple],
                 file: Optional[Callable[[], Optional[Path]]] = None, robot: Optional[RobotFile] = None):
        self.node_names, self.read, self.write = node_names, read, write
        self.file = file or kept_params.file
        self.robot = robot

    def kept(self) -> dict:
        return kept_params.load(self.file())

    def _robot_kept(self) -> dict:
        try:
            return {k: v for k, v in self.robot.kept().items() if not UNSEEN.search(k)} if self.robot else {}
        except Exception:  # noqa: BLE001  no robot.yaml here
            return {}

    def overview(self) -> dict:
        """The headings with their nodes: {groups: [{name, nodes: [{node, unit, running, kept}]}], kept: how many in all}.
        A node with kept values that is not running now is listed too (its values wait for it)."""
        kept = self.kept()
        running = {n for n in self.node_names() if shown(n)}
        groups: dict = {g: [] for g in ORDER}
        for node in sorted(running | set(kept)):
            group, unit = place(node)
            groups[group].append({"node": node, "unit": unit, "running": node in running, "kept": len(kept.get(node, {}))})
        robot_kept = self._robot_kept()
        if self.robot:
            groups[ROBOT_GROUP].append({"node": ROBOT_FILE, "unit": "", "running": True, "kept": len(robot_kept)})
        f = self.file()
        return {"groups": [{"name": g, "nodes": groups[g]} for g in ORDER if groups[g]],
                "kept": sum(len(v) for v in kept.values()) + len(robot_kept), "file": str(f) if f else None,
                # False: the file was changed by hand into something the nodes cannot be handed; none of it is in force
                "file_ok": kept_params.sound(f) if f else True}

    def node(self, node: str) -> dict:
        """One node's settings: {node, group, unit, running, params: [{name, type, kind, value, kept?, description,
        read_only, range?, secret?}]}. LookupError: the node does not answer."""
        if node == ROBOT_FILE and self.robot:
            return {"node": node, "group": ROBOT_GROUP, "unit": "", "running": True, "kept_at_start": True, "params": self.robot.rows()}
        if not shown(node):
            raise LookupError(node)
        group, unit = place(node)
        kept = self.kept().get(node, {})
        try:
            params, running = self.read(node), True
        except LookupError:
            if not kept:
                raise
            params, running = [], False                 # not running: only what waits for it can be shown
        out, seen = [], set()
        for p in sorted(params, key=lambda p: p["name"]):
            name = p["name"]
            seen.add(name)
            if PLUMBING.search(name):
                continue
            row = {"name": name, "kind": p["kind"], "type": TYPE_NAMES.get(p["kind"], "?"), "description": p.get("description", ""),
                   "read_only": bool(p.get("read_only")),
                   **({"range": {k: sendable(v) for k, v in p["range"].items()}} if p.get("range") else {})}
            if SECRET.search(name):
                row.update(secret=True, value=None)
            else:
                row["value"] = sendable(p.get("value"))
                if name in kept:
                    row["kept"] = kept[name]
            if FIXED.search(name):
                row.update(fixed=True, description=FIXED_WHY)
            out.append(row)
        for name, value in sorted(kept.items()):        # kept for a parameter the node does not have (now)
            if name not in seen and not SECRET.search(name):
                out.append({"name": name, "kind": NOT_SET, "type": "kept", "value": None, "kept": value, "description": "", "read_only": True, "absent": True})
        return {"node": node, "group": group, "unit": unit, "running": running, "kept_at_start": not NOT_KEPT.search(node), "params": out}

    def set(self, node: str, name: str, value) -> dict:
        """Set it on the running node and keep it. {ok, live, kept, value, message}. ValueError: not a value for it;
        LookupError: no such node or parameter; PermissionError: a secret."""
        if node == ROBOT_FILE and self.robot:
            return self.robot.set(name, value)
        if SECRET.search(name) or not shown(node):
            raise PermissionError("that one is not changed from this page")
        if FIXED.search(name):
            raise ValueError(f"{name} is not changed here: {FIXED_WHY}")
        cur = next((p for p in self.read(node) if p["name"] == name), None)
        if cur is None:
            raise LookupError(f"{node} has no parameter {name}")
        kind = cur["kind"]
        if kind == NOT_SET:                              # declared with no value yet: the kind of what was typed
            kind = BOOL if isinstance(value, bool) else INTEGER if isinstance(value, int) else DOUBLE if isinstance(value, float) else STRING
        value = coerce(value, kind)
        if isinstance(value, list) and not value:
            raise ValueError("an empty list cannot be kept (ROS cannot tell what it is a list of)")
        r = cur.get("range")
        if r and isinstance(value, (int, float)) and not isinstance(value, bool) and r["from"] == r["from"] and r["to"] == r["to"] \
                and not (r["from"] <= value <= r["to"]):
            raise ValueError(f"{name} goes from {r['from']} to {r['to']}")
        keeps = not NOT_KEPT.search(node)
        _group, unit = place(node)
        after = f"after {unit} restarts" if unit else "after its service restarts"
        live = False
        if cur.get("read_only"):
            if not keeps:
                raise ValueError(f"{name} is read only while the node runs, and {node} is not handed kept values at its start: change it where it is started")
        else:
            live, why = self.write(node, name, kind, value)
            if not live:                                 # the node's own check said no: the same value could stop it at its next start
                raise ValueError(f"the node refused it ({why or 'no reason given'}): not set, not kept")
        if keeps:
            kept = self.kept()
            kept.setdefault(node, {})[name] = value
            kept_params.save(kept, self.file())
        message = (f"set on the running node and kept; a node that reads it only at its start uses it {after}" if live and keeps
                   else "set on the running node only: this one is not handed kept values at its start, so it lasts until it restarts" if live
                   else f"kept, in force {after} (it is read only while the node runs)")
        return {"ok": True, "live": bool(live), "kept": keeps, "value": value, "unit": unit, "message": message}

    def reset(self, node: str, name: str) -> dict:
        """Drop a kept value. The repository's own value is back when the node's service next starts."""
        if node == ROBOT_FILE and self.robot:
            return self.robot.reset(name)
        kept = self.kept()
        had = name in kept.get(node, {})
        if had:
            del kept[node][name]
            kept_params.save(kept, self.file())
        _group, unit = place(node)
        return {"ok": True, "was_kept": had, "unit": unit,
                "message": (f"no longer kept: its own value is back after {unit or 'its service'} restarts" if had else "it was not kept")}

    def changed(self) -> list:
        """Everything kept, for the "what have I changed" list: [{node, group, unit, name, value}]."""
        out = []
        for node, params in sorted(self.kept().items()):
            group, unit = place(node)
            out += [{"node": node, "group": group, "unit": unit, "name": n, "value": v} for n, v in sorted(params.items()) if not SECRET.search(n)]
        out += [{"node": ROBOT_FILE, "group": ROBOT_GROUP, "unit": "", "name": n, "value": v} for n, v in sorted(self._robot_kept().items())]
        return out
