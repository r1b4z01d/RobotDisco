"""The ground outdoors, for Live's Outside view: a street map or an aerial picture under the robot, as map tiles.

The page never learns where the robot is. It asks for tiles by how many tiles east and south of an anchor they lie
(/api/gps/map/tile/<layer>/<rev>/<dx>/<dy>); this object knows the anchor's latitude and longitude, turns the offset
into the map server's own tile numbers, fetches the tile and keeps it on disk. What `meta` gives the page is where
the anchor sits inside its own tile (a fraction) and how many metres a tile is wide, worked out from the latitude
rounded to LAT_STEP degrees: enough to draw to scale, not enough to say where on Earth the tiles are. Nothing here
writes a coordinate or a map server's address to a log. The tiles' file names on disk are their tile numbers, which
is the location: the cache lives in the robot's data directory, never in the repository.

The anchor is the outdoor path's first good fix (gps_track.py) when there is one. Before that (indoors the receiver is
tens of metres off) it is the roughest-is-fine fix heard so far, replaced only by one twice as good, and `meta` says
how rough it is. Every change of anchor is a new `rev`, so a page never mixes two anchors' tiles; the count starts from
the clock, so a page left open over a restart of the console does not take the new anchor for its old one.

The path is in metres on a sphere (gps_track.py) and the tiles are Web Mercator: the two agree to about 0.2 %, which is
half a metre at the map's edge. Good for looking at; not what navigation will be built on.

The map servers are other people's: each has its own rules, and the defaults keep to them.
  street     OpenStreetMap's tile server. Its policy asks for a User-Agent that names the application, tiles kept
             for at least seven days, only the tiles a person is looking at (no fetching ahead), a couple of
             connections at a time, and the credit shown on the map.
  satellite  The USGS National Map's aerial imagery: open, no key, the United States only, and no finer than zoom 16
             (about 2 m a pixel). Another source can be named in robot.yaml (gps.map.satellite: url, zoom, span,
             credit, link), and the robot's does: Esri World Imagery, on trial.
"""
from __future__ import annotations

import collections
import concurrent.futures
import hashlib
import math
import os
import threading
import time
import urllib.request
from pathlib import Path
from typing import Callable, Optional

EARTH_CIRCUMFERENCE_M = 40075016.686
LAT_STEP = 0.05              # degrees: the latitude is rounded to this before anything worked out from it reaches a page
ROUGH_M = 150.0              # a fix rougher than this is no anchor at all
KEEP_S = 30 * 86400.0        # a tile on disk is used this long before it is asked for again (the servers ask for 7 days or more)
FETCHES_A_MINUTE = 90        # never more than this from the map servers, whatever a page asks
WAIT_S = 5.0                 # a page waits this long for a tile that has to be fetched, then gets none
PAUSE_S = 45.0               # a map server that did not answer is not asked again for this long
USER_AGENT = "robot-console-map/1.0"

LAYERS = {
    "street": {"url": "https://tile.openstreetmap.org/{z}/{x}/{y}.png", "zoom": 18, "span": 2,
               "credit": "© OpenStreetMap contributors", "link": "https://www.openstreetmap.org/copyright"},
    "satellite": {"url": "https://basemap.nationalmap.gov/arcgis/rest/services/USGSImageryOnly/MapServer/tile/{z}/{y}/{x}", "zoom": 16, "span": 1,
                  "credit": "USDA, USGS The National Map: Orthoimagery", "link": "https://www.usgs.gov/programs/national-geospatial-program/national-map"},
}


class _NotAPicture(Exception):
    pass


def _fetch(url: str, user_agent: str, timeout: float = 4.0) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": user_agent}), timeout=timeout) as r:
        return r.read()


def _kind(data: bytes) -> Optional[str]:
    return "image/png" if data[:8] == b"\x89PNG\r\n\x1a\n" else "image/jpeg" if data[:2] == b"\xff\xd8" else None


def tile_of(lat: float, lon: float, zoom: int) -> tuple:
    """Web Mercator: (x, y, fx, fy), the tile holding the point and where in it the point is (0..1 from its west / north edge)."""
    n = 2 ** zoom
    xf = (lon + 180.0) / 360.0 * n
    yf = (1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n
    x, y = int(math.floor(xf)), int(math.floor(yf))
    return x, y, xf - x, yf - y


class GeoTiles:
    def __init__(self, cache: Path, layers: Optional[dict] = None, user_agent: str = "", fetch: Callable = _fetch,
                 now: Callable[[], float] = time.time, log: Callable[[str], None] = lambda s: None, first_rev: Optional[int] = None):
        self.cache, self.fetch, self.now, self.log = Path(cache), fetch, now, log
        self.user_agent = user_agent or USER_AGENT
        self.layers = {}
        for name, base in LAYERS.items():
            over = (layers or {}).get(name) or {}
            L = {**base, **{k: v for k, v in over.items() if v not in (None, "")}}
            L["zoom"], L["span"] = max(1, min(22, int(L["zoom"]))), max(1, min(4, int(L["span"])))
            # one source's tiles are never served as another's: the kept tiles are filed under the source's address
            L["dir"] = f"{name}-{hashlib.sha1(str(L['url']).encode()).hexdigest()[:8]}"
            self.layers[name] = L
        self.rev = int(now()) % 10 ** 7 * 1000 if first_rev is None else int(first_rev)
        self._anchor: Optional[tuple] = None        # (lat, lon, "path" | "rough", metres): never leaves this object
        self._lock = threading.Lock()
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="map-tile")    # two connections to a map server at a time
        self._paused: dict = {}                     # layer -> the time until which its server is left alone
        self._fetched: collections.deque = collections.deque(maxlen=FETCHES_A_MINUTE)
        self._said: dict = {}

    # ---- the anchor
    def note(self, gps: Optional[dict], origin: Optional[tuple]) -> None:
        """One GPS state from rd_gps, and the outdoor path's first good fix when it has one."""
        a = self._anchor
        if origin is not None:
            if a is None or a[2] != "path" or (a[0], a[1]) != (float(origin[0]), float(origin[1])):
                self._set(float(origin[0]), float(origin[1]), "path", 0.0)
            return
        g = gps or {}
        lat, lon, err = g.get("lat"), g.get("lon"), g.get("h_err")
        if not g.get("receiver") or g.get("fix") in (None, "none") or lat is None or lon is None or err is None or float(err) > ROUGH_M:
            return
        if a is None or a[2] == "path" or float(err) < 0.5 * a[3]:      # (a path that was reset: back to the rough place)
            self._set(float(lat), float(lon), "rough", float(err))

    def _set(self, lat: float, lon: float, kind: str, err: float) -> None:
        with self._lock:
            self._anchor, self.rev = (lat, lon, kind, err), self.rev + 1

    # ---- what the page is told
    def meta(self) -> dict:
        a, rev = self._anchor, self.rev
        out = {"available": a is not None, "rev": rev, "anchor": a[2] if a else None, "accuracy_m": round(a[3]) if a and a[2] == "rough" else None,
               "layers": {}}
        for name, L in self.layers.items():
            entry = {"zoom": L["zoom"], "span": L["span"], "credit": L["credit"], "link": L["link"]}
            if a:
                _x, _y, fx, fy = tile_of(a[0], a[1], L["zoom"])
                shown_lat = round(a[0] / LAT_STEP) * LAT_STEP
                entry.update(fx=round(fx, 4), fy=round(fy, 4), tile_m=round(EARTH_CIRCUMFERENCE_M * math.cos(math.radians(shown_lat)) / 2 ** L["zoom"], 3))
            out["layers"][name] = entry
        return out

    # ---- a tile
    def _complain(self, layer: str, what: str) -> None:
        if self.now() - self._said.get(layer, -1e9) > 60.0:             # once a minute, and never the address asked
            self._said[layer] = self.now()
            self.log(f"map tiles: the {layer} map's server {what}")

    def tile(self, layer: str, rev: int, dx: int, dy: int) -> tuple:
        """(bytes, content type) of the tile dx east and dy south of the anchor's own. KeyError: no such layer;
        LookupError: no anchor, or the anchor has changed since `rev`; ValueError: further away than the layer's
        span; RuntimeError: the map server did not give it (in WAIT_S at most) and none is kept."""
        L = self.layers.get(layer)
        if L is None:
            raise KeyError(layer)
        with self._lock:
            a, now_rev = self._anchor, self.rev
        if a is None or int(rev) != now_rev:
            raise LookupError("the map's anchor has changed")
        if abs(int(dx)) > L["span"] or abs(int(dy)) > L["span"]:
            raise ValueError("too far from the robot")
        z, n = L["zoom"], 2 ** L["zoom"]
        x0, y0, _fx, _fy = tile_of(a[0], a[1], z)
        x, y = (x0 + int(dx)) % n, y0 + int(dy)
        if not 0 <= y < n:
            raise ValueError("off the map")
        f = self.cache / L["dir"] / str(z) / str(x) / str(y)
        kept = self._read(f, fresh=False)
        if kept and self._fresh(f):
            return kept, _kind(kept)

        def give_up(why: str) -> tuple:
            if kept:                                                    # the kept tile, however old
                return kept, _kind(kept)
            raise RuntimeError(why)
        t = self.now()
        if t < self._paused.get(layer, 0.0):
            return give_up("the map server is not answering")
        with self._lock:
            if len(self._fetched) == FETCHES_A_MINUTE and t - self._fetched[0] < 60.0:
                return give_up("too many map tiles asked for at once")
            self._fetched.append(t)
        # the fetch runs on one of two threads and is waited for WAIT_S at most: a console request is never held
        # longer than that by somebody else's server (a name lookup with no network is not bounded by a socket timeout)
        job = self._pool.submit(self._get, L["url"].format(z=z, x=x, y=y), f)
        try:
            data = job.result(timeout=WAIT_S)
        except concurrent.futures.TimeoutError:
            self._pause(layer, "did not answer in time")
            return give_up("the map server did not answer")
        except Exception as e:  # noqa: BLE001  no network outdoors, or the server said no
            code = getattr(e, "code", None)                             # an HTTP error's status; none for no network
            if code is None or code in (403, 418, 429) or code >= 500:
                self._pause(layer, f"did not answer ({type(e).__name__})")
            elif not isinstance(e, _NotAPicture):
                self._complain(layer, f"has no such tile ({code})")
            else:
                self._complain(layer, "sent something that is not a picture")
            return give_up("the map server did not give the tile")
        return data, _kind(data)

    def _fresh(self, f: Path) -> bool:
        try:
            return self.now() - f.stat().st_mtime < KEEP_S
        except OSError:
            return False

    def _read(self, f: Path, fresh: bool = True) -> Optional[bytes]:
        try:
            if f.is_file() and (not fresh or self._fresh(f)):
                data = f.read_bytes()
                return data if _kind(data) else None
        except OSError:
            pass
        return None

    def _pause(self, layer: str, what: str) -> None:
        """A server that did not answer is left alone for PAUSE_S: tiles asked for meanwhile are answered at once
        (the kept one, or none), so a page with no network does not queue 25 slow failures."""
        self._paused[layer] = self.now() + PAUSE_S
        self._complain(layer, what)

    def _get(self, url: str, f: Path) -> bytes:
        """On a fetch thread: the tile from its server, kept on disk. A late answer is still kept."""
        data = self._read(f)                                            # another request fetched it meanwhile
        if data:
            return data
        data = self.fetch(url, self.user_agent)
        if not _kind(data):
            raise _NotAPicture()
        try:
            f.parent.mkdir(parents=True, exist_ok=True)
            tmp = f.with_name(f.name + f".{os.getpid()}.{threading.get_ident()}.part")
            tmp.write_bytes(data)
            os.replace(tmp, f)
        except OSError:
            pass                                                        # a full or read-only disk: the tile is still shown
        return data
