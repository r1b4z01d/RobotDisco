"""Plays the panel expressions (rd_face/panel_art.py) on the WLED matrix panels: on a trigger from the console, and by
themselves at their moments, each with its own switch.

    PanelShow(url, settings, signals)      the player: one thread, whole frames by DDP
      .trigger(name)                       show it now, whatever its switch says (the Backdoor page's button)
      .event(name)                         one of its moments has come: shown if its switch is on
      .enable(name, on)                    the switch, kept in a small file on the data disk
      .yield_to(who, seconds | True | False)   somebody else is drawing on the panels (the face's heart, the tree)
    choose(signals, enabled, now)          which lasting expression the robot's state asks for, if any
    ActionWatch                            a drive or an arm task ending well or badly, from the actions' status topics

A realtime frame only covers the panels' own effect while frames keep arriving, and a zero-timeout packet hands them
back at once, so nothing is saved or restored and a stopped manager cannot leave a picture up.

The frames go by DDP (port 4048), not the DNRGB realtime packets the heart uses: a frame of the 3072 LEDs is seven
packets, and the WLED redraws after every DNRGB packet but only at a DDP frame's last one (its "push" flag). A redraw
takes it about 46 ms (two outputs of 1536 LEDs), so with DNRGB a moving picture was shown part old and part new,
further behind with every frame: it tore (Bryan, 2026-12-04). 15 frames a second leaves room for one redraw each.

No ROS in here: the manager's bridge fills `signals` and feeds ActionWatch.
"""
from __future__ import annotations

import json
import os
import re
import socket
import threading
import time
import urllib.request
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import urlparse

from rd_face import panel_art
from rd_face.wled_panels import DDP_PORT, UDP_PORT

# switched on unless said otherwise. The disco ball starts off: while music plays the panels already run their own
# sound-reactive effect (rd_voice/wled.py), which the ball would cover.
DEFAULT_OFF = ("disco",)
# What the panels do while music plays is one of three, picked on the Backdoor page (radio buttons): "sound", their own
# sound-reactive effect (nothing of ours is drawn); "tree", the Christmas tree whose lights follow the music (the
# manager's server starts and stops it); "disco", the ball. Kept in the settings file as "music".
MUSIC = ("sound", "tree", "disco")
ZZZ_AFTER = 600.0            # s with nothing going on
BATTERY_LOW = 0.15           # of full
MOVING = 0.02                # m/s at a wheel


def choose(sig: dict, enabled: dict, now: float) -> Optional[tuple]:
    """(name, arguments) of the lasting expression the robot's state asks for, the most pressing first, or None.
    sig: blocked (something is inside the collision monitor's stop polygon), voice, wheels (left, right m/s), moving
    (the wheels are turning or were a moment ago; left out: by wheels), battery (0..1), music, idle_for (s); any may be
    missing."""
    def on(name):
        return bool(enabled.get(name))
    if on("stop") and sig.get("blocked"):
        return ("stop", {})
    if on("listening") and sig.get("voice") == "listening":
        return ("listening", {})
    if on("thinking") and sig.get("voice") == "thinking":
        return ("thinking", {})
    left, right = sig.get("wheels") or (0.0, 0.0)
    if on("arrows") and sig.get("moving", abs(left) > MOVING or abs(right) > MOVING):
        return ("arrows", {"wheels": (left, right)})
    level = sig.get("battery")
    if on("battery") and level is not None and level <= BATTERY_LOW and now % 60.0 < 5.0:
        return ("battery", {"level": level})
    if on("disco") and sig.get("music"):
        return ("disco", {})
    if on("zzz") and (sig.get("idle_for") or 0.0) >= ZZZ_AFTER:
        return ("zzz", {})
    return None


def reply_expression(reply: str) -> Optional[tuple]:
    """The expression that goes with something the voice assistant says: (name, arguments), or None for most of it.
    Not understood: the question mark. Its battery (rd_voice's "My battery is at 28 percent, ..."): the battery, at
    the level it names."""
    said = (reply or "").strip().lower()
    if said.startswith(("sorry", "i'm sorry", "i am sorry", "i don't know", "i do not know", "i'm not sure", "i didn't catch")):
        return ("question", {})                       # the language model words it its own way every time
    if said.startswith("my battery is at"):
        m = re.search(r"(\d+(?:\.\d+)?)\s*percent", said)
        return ("battery", {"level": min(1.0, float(m.group(1)) / 100.0)} if m else {})
    return None


def arrow_ways(names, wheels, full: float = 0.06) -> list:
    """For the arrows, which way each panel's chevrons run across its picture and how bright (-1 .. 1): the way that
    side of the robot is moving, at full brightness from `full` m/s. names: the panels' names in the order of their
    boxes; wheels: (left, right) in m/s.

    The panels are named as somebody facing the robot sees them: the one called Left is on the robot's own right
    side. Seen from outside, the robot's front is to the picture's right on that one and to the left on the other.
    (The first version took the names for the robot's own sides, and on a drive the arrows ran backwards, while
    nothing was mirrored: Bryan, 2026-12-04.)"""
    left, right = wheels
    out = []
    for n in names:
        named_left = "left" in str(n).lower()
        v = right if named_left else left                   # the panel called Left shows the robot's right side
        way = max(-1.0, min(1.0, v / full))
        out.append(way if named_left else -way)
    return out


class ArrowMotion:
    """Keeps the arrows steady while the wheels' command wanders: each side's speed is smoothed (so a side that
    reverses fades out and comes back the other way instead of flipping), and how far the chevrons have run is
    counted up here at one speed, so nothing the wheels do makes them jump."""

    def __init__(self, smooth: float = 0.25):
        self.smooth, self.v, self.shift, self.t = smooth, [0.0, 0.0], 0.0, None

    def step(self, wheels, now: float) -> tuple:
        """((left, right) smoothed m/s, LEDs run so far)."""
        import math
        dt = 0.0 if self.t is None else max(0.0, min(0.25, now - self.t))
        self.t = now
        k = 1.0 - math.exp(-dt / self.smooth) if dt > 0 else 0.0
        self.v = [vf + (float(v) - vf) * k for vf, v in zip(self.v, wheels)]
        self.shift += panel_art.ARROW_SPEED * dt
        return (self.v[0], self.v[1]), self.shift


def stop_polygon(config_file) -> Optional[dict]:
    """The collision monitor's stop polygon from its own parameter file (rd_base/config/collision_monitor.yaml):
    {frame, points [[x, y], ...], min_points, scans [topics]}, or None when the file does not hold one. The monitor
    publishes the polygon only while the robot is being driven, so a standing robot has to read it here."""
    try:
        import yaml
        with open(config_file) as f:
            p = (yaml.safe_load(f) or {})["collision_monitor"]["ros__parameters"]
        for name in p.get("polygons", []):
            poly = p.get(name) or {}
            if poly.get("action_type") == "stop" and poly.get("type") == "polygon" and poly.get("enabled", True):
                pts = poly["points"]
                pts = json.loads(pts) if isinstance(pts, str) else [[pts[i], pts[i + 1]] for i in range(0, len(pts), 2)]
                scans = [p[s]["topic"] for s in p.get("observation_sources", []) if (p.get(s) or {}).get("type") == "scan" and p[s].get("enabled", True)]
                return {"frame": str(p.get("base_frame_id", "base_footprint")), "points": [[float(x), float(y)] for x, y in pts],
                        "min_points": int(poly.get("min_points", 4)), "scans": scans}
    except Exception:  # noqa: BLE001 - no file, or not the monitor's
        pass
    return None


def scan_points(ranges, angle_min: float, angle_increment: float, range_min: float, range_max: float, translation, quaternion):
    """A laser scan's valid returns as (N, 2) x, y in another frame: `translation` (x, y, z) and `quaternion`
    (x, y, z, w) are the scan's frame in that one. The whole rotation is applied, not the yaw alone: one of the
    robot's lidars is mounted upside down."""
    import numpy as np
    r = np.asarray(ranges, dtype=float)
    ang = angle_min + np.arange(len(r)) * angle_increment
    ok = np.isfinite(r) & (r >= range_min) & (r <= (range_max or 1e9))
    r, ang = r[ok], ang[ok]
    px, py = r * np.cos(ang), r * np.sin(ang)
    x, y, z, w = quaternion
    # the first two rows of the rotation matrix, applied to (px, py, 0)
    ox = (1 - 2 * (y * y + z * z)) * px + 2 * (x * y - z * w) * py + translation[0]
    oy = 2 * (x * y + z * w) * px + (1 - 2 * (x * x + z * z)) * py + translation[1]
    return np.stack([ox, oy], 1)


def count_inside(pts, poly) -> int:
    """How many of the (N, 2) points are inside the polygon [[x, y], ...] (even-odd rule)."""
    import numpy as np
    if pts is None or len(pts) == 0 or len(poly) < 3:
        return 0
    x, y = pts[:, 0], pts[:, 1]
    inside = np.zeros(len(pts), dtype=bool)
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        cond = (y1 > y) != (y2 > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            xi = (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1
        inside ^= cond & (x < xi)
    return int(inside.sum())


class ActionWatch:
    """Tells when a drive or an arm task ends: feed(action, [(goal id, status)]) with every message of an action's
    status topic gives "tick" (succeeded), "cross" (aborted) or None. A goal already over when first seen says
    nothing (the topic keeps old goals), and neither does a cancelled one. `inner` actions are the legs a `parents`
    action drives with: while a parent has a goal running, or just ended one, its legs are not reported."""

    ACTIVE, SUCCEEDED, ABORTED = (1, 2, 3), 4, 6

    def __init__(self, parents=("go_to_landmark", "navigate_with_doors", "follow_waypoints"), inner=("navigate_to_pose",), grace: float = 2.0):
        self.parents, self.inner, self.grace = tuple(parents), tuple(inner), grace
        self.last: dict = {}             # (action, goal id) -> status
        self.parent_ended = 0.0

    def feed(self, action: str, statuses, now: Optional[float] = None) -> Optional[str]:
        now = time.monotonic() if now is None else now
        out = None
        for gid, status in statuses:
            was = self.last.get((action, gid))
            self.last[(action, gid)] = status
            if was not in self.ACTIVE or status in self.ACTIVE:
                continue
            if action in self.parents:
                self.parent_ended = now
            if status not in (self.SUCCEEDED, self.ABORTED):
                continue
            if action in self.inner and (now - self.parent_ended < self.grace or self._parent_running()):
                continue
            out = "tick" if status == self.SUCCEEDED else "cross"
        if len(self.last) > 400:
            self.last = {k: v for k, v in self.last.items() if v in self.ACTIVE}
        return out

    def _parent_running(self) -> bool:
        return any(a in self.parents and s in self.ACTIVE for (a, _), s in self.last.items())


class PanelShow:
    def __init__(self, url: str, settings: Optional[Path] = None, signals: Optional[Callable[[], dict]] = None,
                 udp_port: int = UDP_PORT, ddp_port: int = DDP_PORT, fps: float = 15.0, log=None):
        u = urlparse(url if "://" in url else "http://" + url) if url else None
        self.host, self.http_port, self.udp_port = (u.hostname if u else ""), (u.port or 80) if u else 80, int(udp_port)
        self.ddp_port, self._seq = int(ddp_port), 0
        self.settings, self.signals, self.fps, self.log = (Path(settings) if settings else None), signals, fps, log
        self.enabled = {n: n not in DEFAULT_OFF for n in panel_art.NAMES}
        self.music = MUSIC[0]
        self._load()
        self._lock = threading.Lock()
        self._shot = None                # (name, arguments, started, until): the one being shown on a trigger or an event
        self._yield: dict = {}           # who else is drawing -> until when (monotonic; inf = until told otherwise)
        self._layout = None              # (width, height, boxes, names)
        self._layout_tried = 0.0
        self.showing: Optional[str] = None
        self._stop = threading.Event()
        self._thread = None

    # ---- the switches
    def _load(self) -> None:
        try:
            d = json.loads(self.settings.read_text()) if self.settings else {}
        except (OSError, ValueError):
            d = {}
        for n in panel_art.NAMES:
            if isinstance(d.get(n), bool):
                self.enabled[n] = d[n]
        # a file from before the three were one choice has only the ball's own switch
        self.music = d["music"] if d.get("music") in MUSIC else "disco" if self.enabled.get("disco") else MUSIC[0]
        self.enabled["disco"] = self.music == "disco"

    def _save(self) -> None:
        if self.settings:
            self.settings.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.settings.with_name(self.settings.name + ".tmp")
            tmp.write_text(json.dumps({**self.enabled, "music": self.music}, indent=1) + "\n")
            os.replace(tmp, self.settings)

    def enable(self, name: str, on: bool) -> None:
        if name not in panel_art.NAMES:
            raise KeyError(name)
        if name == "disco":                           # one of the three for music: off means back to the panels' own
            return self.pick_music("disco" if on else MUSIC[0] if self.music == "disco" else self.music)
        self.enabled[name] = bool(on)
        self._save()

    def pick_music(self, name: str) -> None:
        """Which of MUSIC the panels do while music plays."""
        if name not in MUSIC:
            raise KeyError(name)
        self.music = name
        self.enabled["disco"] = name == "disco"
        self._save()

    # ---- asking for one
    def trigger(self, name: str, seconds: Optional[float] = None, **args) -> bool:
        """Show it now for its usual time. False: no panels, or no such expression."""
        if not self.host or (name not in panel_art.NAMES and name != "heart"):
            return False
        now = time.monotonic()
        seconds = float(seconds or panel_art.EXPRESSIONS.get(name, {}).get("seconds", 3.0))
        with self._lock:
            self._shot = (name, args, now, now + seconds)
        self.start()
        return True

    def event(self, name: str, seconds: Optional[float] = None, **args) -> bool:
        """One of the expression's own moments: shown when its switch is on."""
        return bool(self.enabled.get(name)) and self.trigger(name, seconds, **args)

    def yield_to(self, who: str, how) -> None:
        """Somebody else draws on the panels (their frames and these would flicker): for `how` seconds, or True until
        yield_to(who, False)."""
        with self._lock:
            if how is False or how is None:
                self._yield.pop(who, None)
            else:
                self._yield[who] = float("inf") if how is True else time.monotonic() + float(how)

    # ---- the player
    def start(self) -> None:
        if self.host and (self._thread is None or not self._thread.is_alive()):
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, daemon=True, name="panel-show")
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def layout(self):
        """The panels as the WLED has them: (width, height, boxes, names). Asked once; again every 10 s while it does
        not answer."""
        if self._layout is None and time.monotonic() - self._layout_tried > 10.0:
            self._layout_tried = time.monotonic()
            try:
                with urllib.request.urlopen(f"http://{self.host}:{self.http_port}/json", timeout=2.0) as r:
                    d = json.loads(r.read())
                m = d["info"]["leds"]["matrix"]
                w, h = int(m["w"]), int(m["h"])
                segs = [s for s in d["state"]["seg"] if s.get("stop", 0) > s.get("start", 0)]
                boxes = [(s["start"], s.get("startY", 0), s["stop"], s.get("stopY", h)) for s in segs] or [(0, 0, w, h)]
                self._layout = (w, h, boxes, [str(s.get("n") or "") for s in segs] or [""])
            except Exception as e:  # noqa: BLE001 - the panels are off: decoration, never the console's problem
                if self.log:
                    self.log(f"panel expressions: the WLED at {self.host} does not answer ({str(e)[:80]})")
        return self._layout

    def _wanted(self, now: float):
        with self._lock:
            self._yield = {k: v for k, v in self._yield.items() if v > now}
            yielding = bool(self._yield)
            if self._shot is not None and now >= self._shot[3]:
                self._shot = None
            shot = self._shot
        if yielding:
            return None
        if shot is not None:
            return shot[:3]
        if self.signals is None:
            return None
        try:
            got = choose(self.signals() or {}, self.enabled, time.time())
        except Exception:  # noqa: BLE001
            got = None
        return (got[0], got[1], None) if got else None

    def _run(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        started, last, last_sent = 0.0, None, 0.0
        arrows = ArrowMotion()
        try:
            while not self._stop.is_set():
                now = time.monotonic()
                want = self._wanted(now)
                lay = self.layout() if want else None
                if not want or lay is None:
                    if self.showing is not None:
                        self._release(sock)
                        self.showing, last = None, None
                    self._stop.wait(0.1)
                    continue
                name, args, shot_start = want
                if name != self.showing:
                    started = shot_start if shot_start is not None else now
                    self.showing = name
                    arrows = ArrowMotion()
                w, h, boxes, names = lay
                kw = {}
                if name == "arrows":
                    wheels, kw["shift"] = arrows.step(args.get("wheels", (0.2, 0.2)), now)
                    kw["ways"] = arrow_ways(names, wheels)
                if name == "battery":
                    kw["level"] = args.get("level")
                at = now - started
                if name == "number":                           # one after the other without a gap: each arrives by itself
                    kw["n"] = args.get("n")
                    at = now - (shot_start if shot_start is not None else started)
                try:
                    rgb = panel_art.frame(name, w, h, boxes, at, **kw)
                    if rgb != last or now - last_sent > 0.5:           # a still picture is only kept alive
                        self._send(sock, rgb)
                        last, last_sent = rgb, now
                except Exception as e:  # noqa: BLE001
                    if self.log:
                        self.log(f"panel expressions: {name}: {str(e)[:120]}")
                    self._stop.wait(1.0)
                self._stop.wait(max(0.0, 1.0 / self.fps - (time.monotonic() - now)))
        finally:
            if self.showing is not None:
                self._release(sock)
                self.showing = None
            sock.close()

    def _send(self, sock, rgb: bytes) -> None:
        """One whole frame by DDP: the WLED takes the pixels in as the packets come and shows them at the last one,
        which carries the push flag. 1440 bytes a packet: this WLED reads no more than 1460 of a datagram."""
        self._seq = self._seq % 15 + 1
        n = len(rgb)
        for off in range(0, n, 1440):
            chunk = rgb[off:off + 1440]
            sock.sendto(bytes([0x41 if off + len(chunk) >= n else 0x40, self._seq, 0x01, 1]) + off.to_bytes(4, "big") + len(chunk).to_bytes(2, "big") + chunk,
                        (self.host, self.ddp_port))

    def _release(self, sock) -> None:
        """A zero timeout ends realtime mode now: the WLED resumes its own effect."""
        try:
            for _ in range(2):
                sock.sendto(bytes([4, 0, 0, 0, 0, 0, 0]), (self.host, self.udp_port))
        except OSError:
            pass

    def state(self) -> dict:
        return {"showing": self.showing, "enabled": dict(self.enabled), "music": self.music}
