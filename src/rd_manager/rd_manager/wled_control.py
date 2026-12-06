"""The WLED controller's own settings, for the Backdoor page's WLED section: power, the global brightness, effect,
palette, speed, intensity, colour and presets. ROS-free: plain HTTP to the WLED's JSON API (robot.yaml panels.ip).

The brightness is the WLED's master brightness. Everything the panels show goes through it: the WLED's own effects
and the pictures the robot draws on them (realtime data). The WLED forgets it when it restarts (it comes up in its
boot preset), so the last value set here is kept in a file and put back once after each restart of the WLED. Effect,
palette, speed, intensity and colour are set on every segment (one per panel) and last until the WLED restarts.
"""
from __future__ import annotations

import json
import threading
import time
import urllib.request
from pathlib import Path
from typing import Callable, Optional

REBOOT_SLACK_S = 60.0          # two readings of "when the WLED started" further apart than this: it restarted


def _http(url: str, body: Optional[dict] = None, timeout: float = 3.0):
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"}, method="POST" if body is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read() or b"{}")


def _int(value, lo: int, hi: int, what: str) -> int:
    try:
        n = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{what} must be a number")
    if not lo <= n <= hi:
        raise ValueError(f"{what} must be {lo} to {hi}")
    return n


def _rgb(value) -> list:
    """'#rrggbb' or [r, g, b] -> [r, g, b]."""
    if isinstance(value, str):
        s = value.lstrip("#")
        if len(s) != 6:
            raise ValueError("colour must be #rrggbb")
        try:
            return [int(s[i:i + 2], 16) for i in (0, 2, 4)]
        except ValueError:
            raise ValueError("colour must be #rrggbb")
    if isinstance(value, (list, tuple)) and len(value) == 3:
        return [_int(c, 0, 255, "colour") for c in value]
    raise ValueError("colour must be #rrggbb")


class WledControl:
    def __init__(self, url: str, settings: Optional[Path] = None, http: Callable = _http, now: Callable[[], float] = time.time,
                 log: Callable[[str], None] = lambda s: None):
        self.url = (url or "").rstrip("/")
        self.settings, self.http, self.now, self.log = settings, http, now, log
        self.kept: Optional[int] = None            # the brightness last set here
        self.boot: Optional[float] = None          # when the WLED that has it started
        self._names: dict = {}                     # effects and palettes: they never change on one WLED
        self._presets: tuple = (0.0, [])
        self._lock = threading.Lock()
        self._thread = None
        if settings:
            try:
                d = json.loads(Path(settings).read_text())
                self.kept, self.boot = d.get("brightness"), d.get("boot")
            except (OSError, ValueError):
                pass

    # ---- what the file keeps
    def _save(self) -> None:
        if not self.settings:
            return
        try:
            Path(self.settings).parent.mkdir(parents=True, exist_ok=True)
            Path(self.settings).write_text(json.dumps({"brightness": self.kept, "boot": self.boot}))
        except OSError as e:
            self.log(f"WLED: could not keep the brightness: {e}")

    def _booted(self, info: dict) -> float:
        return self.now() - float(info.get("uptime") or 0)

    # ---- reading
    def _list(self, what: str) -> list:
        if what not in self._names:
            names = list(self.http(f"{self.url}/json/{what}"))
            # the reserved slots of the effect list are not effects
            self._names[what] = sorted(([i, n] for i, n in enumerate(names) if n and n not in ("RSVD", "-")), key=lambda p: p[1].lstrip("* ").lower())
        return self._names[what]

    def presets(self) -> list:
        t, got = self._presets
        if self.now() - t > 20.0:
            try:
                raw = self.http(f"{self.url}/presets.json")
                got = [{"id": int(k), "name": (v.get("n") or f"preset {k}")} for k, v in sorted(raw.items(), key=lambda kv: int(kv[0]))
                       if isinstance(v, dict) and v and int(k) > 0]
            except Exception:  # noqa: BLE001  no presets file yet, or the WLED is busy: none to offer
                got = []
            self._presets = (self.now(), got)
        return got

    def status(self) -> dict:
        if not self.url:
            return {"configured": False, "reachable": False}
        out = {"configured": True, "reachable": False, "url": self.url + "/", "kept_brightness": self.kept}
        try:
            d = self.http(f"{self.url}/json/si")
            st, info = d["state"], d["info"]
            segs = [s for s in st.get("seg", []) if s.get("stop", 0) > s.get("start", 0)]
            leds = info.get("leds") or {}
            m = leds.get("matrix") or {}

            def same(key):                         # one value when every panel has it, else None ("mixed")
                vals = {json.dumps(s.get(key)) for s in segs}
                return json.loads(vals.pop()) if len(vals) == 1 else None
            col = {json.dumps((s.get("col") or [[0, 0, 0]])[0][:3]) for s in segs}
            out.update(
                reachable=True, name=info.get("name"), version=info.get("ver"), on=bool(st.get("on")), brightness=st.get("bri"),
                live=bool(info.get("live")), live_from=" ".join(str(x) for x in (info.get("lm"), info.get("lip")) if x),
                fps=leds.get("fps"), leds=leds.get("count"), matrix=[m.get("w"), m.get("h")] if m else None, milliamps=leds.get("pwr"),
                uptime_s=info.get("uptime"), preset=st.get("ps"),
                segments=[{"id": s.get("id"), "name": s.get("n") or f"segment {s.get('id')}", "on": bool(s.get("on", True))} for s in segs],
                effect=same("fx"), palette=same("pal"), speed=same("sx"), intensity=same("ix"),
                color="#%02x%02x%02x" % tuple(json.loads(col.pop())) if len(col) == 1 else None,
                effects=self._list("eff"), palettes=self._list("pal"), presets=self.presets())
        except Exception as e:  # noqa: BLE001  off, or not on this network
            out["error"] = str(e)[:160]
        return out

    # ---- writing
    def set(self, body: dict) -> dict:
        """{on, brightness, effect, palette, speed, intensity, color, preset}: any of them; what was sent to the WLED."""
        if not self.url:
            raise RuntimeError("no LED panels configured")
        state: dict = {}
        seg: dict = {}
        if body.get("on") is not None:
            state["on"] = bool(body["on"])
        if body.get("brightness") is not None:
            state["bri"] = _int(body["brightness"], 1, 255, "brightness")
        if body.get("preset") is not None:
            state["ps"] = _int(body["preset"], 1, 250, "preset")
        if body.get("effect") is not None:
            seg["fx"] = _int(body["effect"], 0, 255, "effect")
        if body.get("palette") is not None:
            seg["pal"] = _int(body["palette"], 0, 255, "palette")
        if body.get("speed") is not None:
            seg["sx"] = _int(body["speed"], 0, 255, "speed")
        if body.get("intensity") is not None:
            seg["ix"] = _int(body["intensity"], 0, 255, "intensity")
        if body.get("color") is not None:
            seg["col"] = [_rgb(body["color"])]
        if not state and not seg:
            raise ValueError("nothing to set: on, brightness, effect, palette, speed, intensity, color or preset")
        with self._lock:
            if seg:
                now = self.http(f"{self.url}/json/state")
                state["seg"] = [{"id": s["id"], **seg} for s in now.get("seg", []) if s.get("stop", 0) > s.get("start", 0)]
            self.http(f"{self.url}/json/state", state)
            if "bri" in state:
                self.kept = state["bri"]
                try:
                    self.boot = self._booted(self.http(f"{self.url}/json/info"))
                except Exception:  # noqa: BLE001  the value is kept all the same; the next look finds the start time
                    pass
                self._save()
        return state

    # ---- the brightness, put back after the WLED restarted
    def keep_brightness(self) -> Optional[int]:
        """One look at the WLED: the kept brightness is sent when this is another run of the WLED than the one that
        has it. Returns the value sent, None when there was nothing to do (or no answer)."""
        if not self.url or self.kept is None:
            return None
        try:
            d = self.http(f"{self.url}/json/si")
        except Exception:  # noqa: BLE001
            return None
        boot = self._booted(d["info"])
        if self.boot is not None and abs(boot - self.boot) <= REBOOT_SLACK_S:
            return None
        with self._lock:
            sent = None
            if d["state"].get("bri") != self.kept:
                try:
                    self.http(f"{self.url}/json/state", {"bri": self.kept})
                except Exception:  # noqa: BLE001  the next look tries again
                    return None
                sent = self.kept
                self.log(f"WLED: it restarted, brightness back to {self.kept}")
            self.boot = boot
            self._save()
        return sent

    def start(self, period: float = 20.0) -> None:
        if not self.url or self._thread:
            return

        def run():
            while True:
                try:
                    self.keep_brightness()
                except Exception:  # noqa: BLE001  decoration: never the console's problem
                    pass
                time.sleep(period)
        self._thread = threading.Thread(target=run, daemon=True, name="wled-brightness")
        self._thread.start()
