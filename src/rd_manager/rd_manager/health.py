"""The console's health summary: one level for the header's indicator and a checklist behind it, in plain words.

Pure: `summarize` takes what the manager already knows (the arm's status, the arm guard, the lidars, the hand, the battery, the
cameras, the pose, the supervisor's units, the GPS) and returns `{level, headline, items}`. Each item is
`{key, name, level, text, detail, actions}`:

- level: "ok" (green), "warn" (amber: needs attention), "bad" (red: a fault) or "off" (grey: not in use, not a problem)
- text: what is the matter, in plain words; detail: the raw message it was read from, for one click further
- actions: `{label, do}`: `do` names something the console's page knows how to do (stow, override, end_override,
  open:<view>[#section])

A part the manager could not ask about (None) is left out, so the rig without ROS shows a short list, not faults.
"""
from __future__ import annotations

from typing import Optional

RANK = {"off": 0, "ok": 1, "warn": 2, "bad": 3}
ON_DEMAND = {"rd_slam", "plexamp", "vla_infer_server"}       # units that are started when wanted: stopped is not a fault
STALE_ARM_S = 30.0            # the arm's status is asked for every few seconds: older than this, nothing is answering
STALE_BATTERY_S = 10.0        # the monitor reports about once a second (the header's chip uses the same limit)
STALE_LIDAR_S = 3.0           # the lidars scan ten times a second; the collision monitor stops the base without them
LIDAR_GRACE_S = 10.0          # after the console's start: a lidar not heard yet is not called silent before this


def _item(key: str, name: str, level: str, text: str, detail: str = "", actions: Optional[list] = None) -> dict:
    return {"key": key, "name": name, "level": level, "text": text, "detail": detail or "", "actions": actions or []}


def _ago(seconds: float) -> str:
    return f"{seconds:.0f} s" if seconds < 120 else f"{seconds / 60:.0f} min" if seconds < 7200 else f"{seconds / 3600:.0f} h"


def _clock(seconds: float) -> str:
    seconds = int(seconds)
    return f"{seconds // 60}:{seconds % 60:02d}"


def arm_item(status: Optional[dict], joints: bool) -> Optional[dict]:
    if not status:                       # nothing heard from the arm's status yet (None: no ROS here)
        return None
    ur = [{"label": "UR5e controls", "do": "open:backdoor#arm"}]
    age = status.get("age")
    if isinstance(age, (int, float)) and age > STALE_ARM_S:          # an old answer is not an answer: never green on it
        return _item("arm", "Arm", "bad", "No answer about the arm's state: its service (rd_arm) is not responding.",
                     f"last answer from /arm/power {age:.0f} s ago" if not status.get("pending") else "no answer from /arm/power yet",
                     [{"label": "Services", "do": "open:services"}] + ur)
    if status.get("pending"):                                        # asked a moment ago, not answered yet
        return None
    mode, safety = str(status.get("robot_mode") or ""), str(status.get("safety_status") or "")
    raw = " / ".join(x for x in (mode, safety, str(status.get("message") or "")) if x)
    if safety and safety not in ("NORMAL", "REDUCED"):
        words = {"PROTECTIVE_STOP": "Protective stop: something stopped the arm. Clear the cause, then unlock it.",
                 "ROBOT_EMERGENCY_STOP": "Emergency stop is pressed.", "SYSTEM_EMERGENCY_STOP": "Emergency stop is pressed."}
        return _item("arm", "Arm", "bad", words.get(safety, f"Safety stop ({safety.replace('_', ' ').lower()})."), raw, ur)
    if mode == "RUNNING":
        if not status.get("program_running", True):
            return _item("arm", "Arm", "warn", "On, but its control program is not running: it will not take moves.", raw, ur)
        return _item("arm", "Arm", "ok", "Running.", raw)
    if mode in ("POWER_OFF", "IDLE", "POWER_ON", "BOOTING"):
        text = {"POWER_OFF": "Powered off.", "IDLE": "Powered, brakes on.", "POWER_ON": "Powering on.", "BOOTING": "Starting up."}[mode]
        return _item("arm", "Arm", "warn", text, raw, ur)
    if not mode and not joints:
        return _item("arm", "Arm", "bad", "Not responding: the arm's control box does not answer. Check that it is switched on.", raw, ur)
    return _item("arm", "Arm", "warn", f"State not clear ({mode.replace('_', ' ').lower() or 'no mode reported'}).", raw, ur)


RECONNECTS = ("s2e",)                     # lidars whose driver comes back without a restart of the service


def silent_lidars(lidars: Optional[list]) -> list:
    """The lidars of ros_bridge.lidar_state() that are not sending."""
    out = []
    for li in lidars or []:
        age = li.get("age")
        if (age is None and float(li.get("listening_s") or 0.0) > LIDAR_GRACE_S) or (isinstance(age, (int, float)) and age > STALE_LIDAR_S):
            out.append(li)
    return out


def drive_item(guard: Optional[dict], lidars: Optional[list] = None) -> Optional[dict]:
    quiet = silent_lidars(lidars)
    if quiet:                            # before the arm guard: with a lidar quiet the base does not move at all
        names = " and the ".join(str(li.get("name") or li.get("key")) for li in quiet)
        detail = "; ".join(f"no scan on {li.get('topic')} " + (f"for {_ago(li['age'])}" if li.get("age") is not None else "since the console started")
                           for li in quiet)
        one = len(quiet) == 1
        # the back lidar's driver leaves when it gets no scan and is started again (rd_perception lidars.launch.py)
        after = ("Its driver reconnects by itself once the lidar is back: restart rd_perception if the scans have not returned half a minute later."
                 if one and quiet[0].get("key") in RECONNECTS else "Then restart rd_perception.")
        return _item("drive", "Driving", "bad", f"Held still: no scans from the {names}. The base will not move without "
                     f"{'it' if one else 'them'}. Check {'its' if one else 'their'} power and cable. {after}",
                     detail, [{"label": "Services", "do": "open:services"}])
    if not guard or not guard.get("running"):
        return None
    note = str(guard.get("note") or "")
    over = int(guard.get("override_s") or 0)
    if over > 0:
        return _item("drive", "Driving", "bad", f"The arm guard is overridden for {_clock(over)} more: the base can drive with the arm out, and the planner does not know the arm is there.",
                     note, [{"label": "End override", "do": "end_override"}])
    if not guard.get("locked"):
        return _item("drive", "Driving", "ok", "Free to drive: the arm is over the base.", note)
    if not guard.get("known"):
        return _item("drive", "Driving", "bad", "Locked: the arm's position is not known, so the base will not drive.", note,
                     [{"label": "Drive anyway (10 min)", "do": "override"}])
    cm = round(float(guard.get("by_m") or 0.0) * 100)
    return _item("drive", "Driving", "warn", f"Locked: the {guard.get('part') or 'arm'} is {cm} cm outside the base. A Go stows the arm first.", note,
                 [{"label": "Stow arm", "do": "stow"}, {"label": "Drive anyway (10 min)", "do": "override"}])


def hand_item(hand: Optional[dict]) -> Optional[dict]:
    if hand is None:
        return None
    if hand.get("alive"):
        return _item("hand", "Hand", "ok", "Answering.")
    return _item("hand", "Hand", "bad", "Not answering: it is off, restarting, or off the Wi-Fi.", str(hand.get("error") or ""),
                 [{"label": "Hand controls", "do": "open:backdoor#hand"}])


def battery_item(batt: Optional[dict]) -> Optional[dict]:
    if batt is None:
        return None
    pct = batt.get("percentage")
    age = batt.get("age")
    if isinstance(age, (int, float)) and age > STALE_BATTERY_S:      # the monitor went quiet: its last number is not the battery's now
        return _item("battery", "Battery", "warn", f"No reading from the battery monitor for {_ago(age)}.", f"last message {age:.0f} s ago" + (f", it said {float(pct) * (100.0 if float(pct) <= 1.0 else 1.0):.0f}%" if pct is not None else ""))
    if not batt.get("present") or pct is None:
        return _item("battery", "Battery", "warn", "No reading from the battery monitor.", f"the monitor says present: {bool(batt.get('present'))}, percentage: {pct}; its last message was {batt.get('age')} s ago" if batt.get("age") is not None else "nothing heard from the monitor")
    pct = float(pct) * (100.0 if float(pct) <= 1.0 else 1.0)
    raw = " · ".join(f"{batt[k]:.1f} {u}" for k, u in (("voltage", "V"), ("current", "A"), ("temperature", "°C")) if isinstance(batt.get(k), (int, float)))
    charging = isinstance(batt.get("current"), (int, float)) and batt["current"] > 0.2
    text = f"{pct:.0f}%" + (", charging." if charging else ".")
    if pct < 10:
        return _item("battery", "Battery", "bad", f"{pct:.0f}%: nearly flat. The arm faults below about 8%." + (" Charging." if charging else " Charge it now."), raw)
    if pct < 20:
        return _item("battery", "Battery", "warn", f"{pct:.0f}%: low." + (" Charging." if charging else " Charge it soon."), raw)
    return _item("battery", "Battery", "ok", text, raw)


def cameras_item(cams: Optional[list]) -> Optional[dict]:
    if cams is None:
        return None
    dead = [c.get("label") or c.get("name") for c in cams if not c.get("alive")]
    if not cams:
        return _item("cameras", "Cameras", "off", "None configured.")
    if not dead:
        return _item("cameras", "Cameras", "ok", f"All {len(cams)} sending pictures.")
    level = "bad" if len(dead) == len(cams) else "warn"
    return _item("cameras", "Cameras", level, f"No pictures from: {', '.join(dead)}.", "no frames on " + ", ".join(c.get("topic", "?") for c in cams if not c.get("alive")),
                 [{"label": "Services", "do": "open:services"}])


def map_item(has_pose: Optional[bool], mapping: bool, nav_unit: str = "") -> Optional[dict]:
    if has_pose is None:
        return None
    if mapping:
        return _item("map", "Map", "warn", "Mapping (SLAM) is running: the map is being drawn, not used.", "", [{"label": "Maps", "do": "open:maps"}])
    if nav_unit and nav_unit != "RUNNING":
        return _item("map", "Map", "bad", "Navigation is not running.", f"rd_nav: {nav_unit}", [{"label": "Services", "do": "open:services"}])
    if not has_pose:
        return _item("map", "Map", "warn", "The robot does not know where it is on the map. Set its position on Live (Initial Pose).", "no map -> base_link transform",
                     [{"label": "Live", "do": "open:map"}])
    return _item("map", "Map", "ok", "It knows where it is.")


def services_item(sv: Optional[dict]) -> Optional[dict]:
    if sv is None:
        return None
    go = [{"label": "Services", "do": "open:services"}]
    if not sv.get("reachable"):
        return _item("services", "Services", "bad", "The service manager (supervisor) does not answer.", str(sv.get("error") or ""), go)
    units = sv.get("services") or []
    faults = [u for u in units if u["state"] in ("FATAL", "BACKOFF", "EXITED", "UNKNOWN")]
    down = [u for u in units if u["state"] in ("STOPPED", "STOPPING") and u["name"] not in ON_DEMAND]
    moving = [u for u in units if u["state"] == "STARTING"]
    running = sum(1 for u in units if u["state"] == "RUNNING")
    raw = ", ".join(f"{u['name']} {u['state']}" for u in units if u["state"] != "RUNNING")
    if faults:
        return _item("services", "Services", "bad", "Failed: " + ", ".join(u["name"] for u in faults) + ".", raw, go)
    if down or moving:
        return _item("services", "Services", "warn", ("Stopped: " + ", ".join(u["name"] for u in down) + ". " if down else "")
                     + ("Starting: " + ", ".join(u["name"] for u in moving) + "." if moving else ""), raw, go)
    return _item("services", "Services", "ok", f"{running} running." + (" Stopped until wanted: " + ", ".join(sorted(u["name"] for u in units if u["state"] == "STOPPED")) + "."
                                                                    if any(u["state"] == "STOPPED" for u in units) else ""), raw)


def gps_item(gps: Optional[dict]) -> Optional[dict]:
    if gps is None:
        return None
    if not gps.get("receiver"):
        return _item("gps", "GPS", "off", "No receiver heard.", str(gps.get("error") or ""))
    if gps.get("fix") in (None, "none"):
        seen = gps.get("visible")
        return _item("gps", "GPS", "off", "No fix" + (f" ({seen} satellites in view)" if seen else "") + ": normal indoors.")
    err = gps.get("h_err")
    return _item("gps", "GPS", "ok", f"{gps.get('label') or 'Fix'}, {gps.get('satellites')} satellites" + (f", about ±{err:.0f} m." if isinstance(err, (int, float)) else "."))


def summarize(arm_status: Optional[dict] = None, joints: bool = False, guard: Optional[dict] = None, hand: Optional[dict] = None,
              battery: Optional[dict] = None, cameras: Optional[list] = None, has_pose: Optional[bool] = None, mapping: bool = False,
              services: Optional[dict] = None, gps: Optional[dict] = None, lidars: Optional[list] = None) -> dict:
    nav_unit = next((u["state"] for u in (services or {}).get("services") or [] if u["name"] == "rd_nav"), "")
    items = [i for i in (drive_item(guard, lidars), arm_item(arm_status, joints), hand_item(hand), battery_item(battery), cameras_item(cameras),
                         map_item(has_pose, mapping, nav_unit), services_item(services), gps_item(gps)) if i]
    level = max((i["level"] for i in items), key=lambda lv: RANK[lv], default="off")
    if level == "off":
        level = "ok" if items else "off"
    problems = sorted((i for i in items if RANK[i["level"]] >= RANK["warn"]), key=lambda i: -RANK[i["level"]])
    if not items:
        headline = "No robot"
    elif not problems:
        headline = "All good"
    else:
        short = {"drive": {"bad": "Base locked", "warn": "Base locked"}, "arm": {"bad": "Arm offline", "warn": "Arm not ready"},
                 "hand": {"bad": "Hand offline"}, "battery": {"bad": "Battery flat", "warn": "Battery low"},
                 "cameras": {"bad": "No cameras", "warn": "Camera down"}, "map": {"bad": "Navigation down", "warn": "Not localised"},
                 "services": {"bad": "Service failed", "warn": "Service stopped"}}
        if any(i["key"] == "drive" and "overridden" in i["text"] for i in problems):
            short["drive"]["bad"] = "Arm guard overridden"
        if any(i["key"] == "drive" and "no scans" in i["text"] for i in problems):
            short["drive"]["bad"] = "Lidar silent"
        if any(i["key"] == "battery" and "No reading" in i["text"] for i in problems):
            short["battery"]["warn"] = "No battery reading"
        if any(i["key"] == "map" and "Mapping" in i["text"] for i in problems):
            short["map"]["warn"] = "Mapping"
        first = problems[0]
        headline = short.get(first["key"], {}).get(first["level"], first["name"])
        if len(problems) > 1:
            headline += f" +{len(problems) - 1}"
    return {"level": level, "headline": headline, "problems": len(problems), "items": items}
