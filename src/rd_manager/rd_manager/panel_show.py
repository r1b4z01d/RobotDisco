"""Plays the panel expressions (rd_face/panel_art.py) on the WLED matrix panels: on a trigger from the console, and by
themselves at their moments, each with its own switch.

    PanelShow(url, settings, signals)      the player: one thread, frames by WLED realtime UDP (DNRGB)
      .trigger(name)                       show it now, whatever its switch says (the Backdoor page's button)
      .event(name)                         one of its moments has come: shown if its switch is on
      .enable(name, on)                    the switch, kept in a small file on the data disk
      .yield_to(who, seconds | True | False)   somebody else is drawing on the panels (the face's heart, the tree)
    choose(signals, enabled, now)          which lasting expression the robot's state asks for, if any
    ActionWatch                            a drive or an arm task ending well or badly, from the actions' status topics

A realtime frame only covers the panels' own effect while frames keep arriving, and a zero-timeout packet hands them
back at once, so nothing is saved or restored and a stopped manager cannot leave a picture up.

No ROS in here: the manager's bridge fills `signals` and feeds ActionWatch.
"""
from __future__ import annotations

import json
import os
import socket
import threading
import time
import urllib.request
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import urlparse

from rd_face import panel_art
from rd_face.wled_panels import DNRGB_MAX_LEDS, UDP_PORT

# switched on unless said otherwise. The disco ball starts off: while music plays the panels already run their own
# sound-reactive effect (rd_voice/wled.py), which the ball would cover.
DEFAULT_OFF = ("disco",)
ZZZ_AFTER = 600.0            # s with nothing going on
BATTERY_LOW = 0.15           # of full
MOVING = 0.02                # m/s at a wheel


def choose(sig: dict, enabled: dict, now: float) -> Optional[tuple]:
    """(name, arguments) of the lasting expression the robot's state asks for, the most pressing first, or None.
    sig: blocked, voice, wheels (left, right m/s), battery (0..1), music, idle_for (s); any may be missing."""
    def on(name):
        return bool(enabled.get(name))
    if on("stop") and sig.get("blocked"):
        return ("stop", {})
    if on("listening") and sig.get("voice") == "listening":
        return ("listening", {})
    if on("thinking") and sig.get("voice") == "thinking":
        return ("thinking", {})
    left, right = sig.get("wheels") or (0.0, 0.0)
    if on("arrows") and (abs(left) > MOVING or abs(right) > MOVING):
        return ("arrows", {"wheels": (left, right)})
    level = sig.get("battery")
    if on("battery") and level is not None and level <= BATTERY_LOW and now % 60.0 < 5.0:
        return ("battery", {"level": level})
    if on("disco") and sig.get("music"):
        return ("disco", {})
    if on("zzz") and (sig.get("idle_for") or 0.0) >= ZZZ_AFTER:
        return ("zzz", {})
    return None


def arrow_ways(names, wheels, top_speed: float = 0.3) -> list:
    """For the arrows, which way each panel's chevrons run across its picture: the way that side of the robot is
    moving. Seen from outside, the robot's front is to the right on the right-hand panel and to the left on the
    left-hand one. names: the panels' names in the order of their boxes; wheels: (left, right) in m/s."""
    left, right = wheels
    out = []
    for n in names:
        is_left = "left" in str(n).lower()
        v = left if is_left else right
        way = 0.0 if abs(v) <= MOVING else max(0.25, min(1.0, abs(v) / top_speed)) * (1.0 if v > 0 else -1.0)
        out.append(-way if is_left else way)
    return out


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
                 udp_port: int = UDP_PORT, fps: float = 15.0, log=None):
        u = urlparse(url if "://" in url else "http://" + url) if url else None
        self.host, self.http_port, self.udp_port = (u.hostname if u else ""), (u.port or 80) if u else 80, int(udp_port)
        self.settings, self.signals, self.fps, self.log = (Path(settings) if settings else None), signals, fps, log
        self.enabled = {n: n not in DEFAULT_OFF for n in panel_art.NAMES}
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

    def enable(self, name: str, on: bool) -> None:
        if name not in panel_art.NAMES:
            raise KeyError(name)
        self.enabled[name] = bool(on)
        if self.settings:
            self.settings.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.settings.with_name(self.settings.name + ".tmp")
            tmp.write_text(json.dumps(self.enabled, indent=1) + "\n")
            os.replace(tmp, self.settings)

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
                w, h, boxes, names = lay
                kw = {}
                if name == "arrows":
                    kw["ways"] = arrow_ways(names, args["wheels"]) if "wheels" in args else None
                if name == "battery":
                    kw["level"] = args.get("level")
                try:
                    rgb = panel_art.frame(name, w, h, boxes, now - started, **kw)
                    if rgb != last or now - last_sent > 0.5:           # a still picture is only kept alive
                        for a in range(0, w * h, DNRGB_MAX_LEDS):
                            sock.sendto(bytes([4, 2, a >> 8, a & 0xFF]) + rgb[a * 3:(a + DNRGB_MAX_LEDS) * 3], (self.host, self.udp_port))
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

    def _release(self, sock) -> None:
        """A zero timeout ends realtime mode now: the WLED resumes its own effect."""
        try:
            for _ in range(2):
                sock.sendto(bytes([4, 0, 0, 0, 0, 0, 0]), (self.host, self.udp_port))
        except OSError:
            pass

    def state(self) -> dict:
        return {"showing": self.showing, "enabled": dict(self.enabled)}
