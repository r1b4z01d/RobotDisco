"""The robot's path outdoors, for Live's Outside view: where the GPS says it went, in metres from where the path began.

Pure. `add` takes the GPS's state as rd_gps says it (/gps/state) and `state` gives the path as east / north metres
from the first usable fix. Nothing `state` returns holds a latitude or a longitude, so the page, a screenshot of it or
a log of the answer cannot say where the robot lives. The first fix itself goes to one place only: the tile map in this
process (geo_tiles.py, through `origin`), which turns it into map tiles for the ground of the same view.

A fix rougher than GOOD_M is left out (indoors the receiver is tens of metres off). A new point is kept once the robot
is a step away from the last one, and the step grows with the receiver's own error, so standing still does not draw a
scribble or count as distance. One antenna: there is no heading here.
"""
from __future__ import annotations

import math
import time
from typing import Callable, Optional

EARTH_M = 6371008.8
GOOD_M = 5.0             # the receiver's own estimate of its horizontal error: rougher than this is not drawn
MIN_STEP_M = 0.3         # a point is kept this far from the last one, or twice the error estimate when that is more
MAX_POINTS = 4000        # then every other point goes


class GpsTrack:
    def __init__(self, now: Callable[[], float] = time.time):
        self.now = now
        self.reset()

    def reset(self) -> None:
        self._origin: Optional[tuple] = None        # (lat, lon) of the first usable fix; never in an answer to a page
        self.points: list = []                      # [east, north] metres from the origin
        self.here: Optional[list] = None            # the last usable fix, kept or not
        self.travelled = 0.0
        self.started: Optional[float] = None

    def add(self, gps: Optional[dict]) -> bool:
        """One state from rd_gps. True when it was a usable fix."""
        g = gps or {}
        lat, lon, err = g.get("lat"), g.get("lon"), g.get("h_err")
        if not g.get("receiver") or g.get("fix") in (None, "none") or lat is None or lon is None or err is None or err > GOOD_M:
            return False
        if self._origin is None:
            self._origin, self.started = (float(lat), float(lon)), self.now()
        lat0, lon0 = self._origin
        e = math.radians(float(lon) - lon0) * EARTH_M * math.cos(math.radians(lat0))
        n = math.radians(float(lat) - lat0) * EARTH_M
        self.here = [e, n]
        if not self.points:
            self.points.append([e, n])
            return True
        le, ln = self.points[-1]
        d = math.hypot(e - le, n - ln)
        if d >= max(MIN_STEP_M, 2.0 * float(err)):
            self.points.append([e, n])
            self.travelled += d
            if len(self.points) > MAX_POINTS:
                self.points = self.points[::2] + ([self.points[-1]] if len(self.points) % 2 == 0 else [])
        return True

    def origin(self) -> Optional[tuple]:
        """(lat, lon) of where the path began, for the tile map only (geo_tiles.py). Never for a page or a log."""
        return self._origin

    def state(self) -> dict:
        here = self.here
        return {"started": self._origin is not None,
                "points": [[round(e, 2), round(n, 2)] for e, n in self.points],
                "here": [round(here[0], 2), round(here[1], 2)] if here else None,
                "travelled_m": round(self.travelled, 1),
                "from_start_m": round(math.hypot(*here), 1) if here else None,
                "for_s": round(self.now() - self.started) if self.started else None}
