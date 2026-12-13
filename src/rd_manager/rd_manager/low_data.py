"""Low-data mode: what the console sends while the robot is watched over a metered link (a phone's hotspot outdoors).

One switch for the whole console (Backdoor, Low Data), kept in <data>/low_data.json so that a restart out there
does not put it back. It changes what is SENT and nothing the robot itself uses: the camera pictures kept for
landmark captures, the exposure meter and /cam/<name>.jpg stay as they are.

  camera streams (/cam/<name>.mjpg)  at most CAM_FPS frames a second, CAM_WIDTH pixels wide, JPEG quality CAM_QUALITY
  lidar clouds (/api/cloud.bin)      at most CLOUD_POINTS points a request
  LED panel pixels (/ws/panels)      at most one frame every PANELS_GAP_S
  /ws                                 one message every TELEMETRY_S, every SCAN_EVERYth lidar point
  the Live page                       told by /api/tf ("low_data": true), it asks less often: PAGE_MS, read by
                                      static/pages/map3d.html from /api/low_data

The numbers were sized on recorded camera frames (a 540 pixel wide frame: 31 kB at full size, 11 kB at 400 wide and
quality 50, which is 0.12 GB an hour at 3 frames a second). The whole of it has not been measured on the robot.
"""
import json
import threading
from pathlib import Path

CAM_FPS = 3.0
CAM_WIDTH = 400
CAM_QUALITY = 50
CLOUD_POINTS = 1500
PANELS_GAP_S = 0.5
TELEMETRY_S = 0.5             # /ws: 0.2 s otherwise
SCAN_EVERY = 3
# how long the Live page waits between its polls, in milliseconds: {poll: (usual, in low-data mode)}
PAGE_MS = {"tf": (66, 500), "clouds": (1000, 2000), "nav": (500, 2000), "costmaps": (1000, 5000), "tags": (1000, 5000)}


def shrink_jpeg(data: bytes, width: int = CAM_WIDTH, quality: int = CAM_QUALITY) -> bytes:
    """The same picture, at most `width` pixels wide and at `quality`. One that cannot be read is returned as it is."""
    import cv2
    import numpy as np
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return data
    h, w = img.shape[:2]
    if w > width:
        img = cv2.resize(img, (width, max(1, round(h * width / w))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes() if ok else data


def thin_scans(scans: dict, every: int = SCAN_EVERY) -> dict:
    """The lidar scans of a /ws message with every `every`th point."""
    return {k: {**v, "points": v["points"][::every]} for k, v in scans.items()}


class LowData:
    def __init__(self, file: Path):
        self.file = Path(file)
        self._on = None
        self._small: dict = {}            # camera -> (the frame's time, its small picture): made once for all who watch
        self._lock = threading.Lock()

    @property
    def on(self) -> bool:
        if self._on is None:
            try:
                self._on = bool(json.loads(self.file.read_text()).get("on"))
            except (OSError, ValueError, AttributeError):
                self._on = False
        return self._on

    def set(self, on: bool) -> bool:
        self._on = bool(on)
        self.file.parent.mkdir(parents=True, exist_ok=True)
        self.file.write_text(json.dumps({"on": self._on}))
        return self._on

    def period(self, fps: float) -> float:
        """Seconds between the frames of a camera stream that asked for `fps`."""
        fps = max(1.0, float(fps))
        return 1.0 / (min(fps, CAM_FPS) if self.on else fps)

    def frame(self, name: str, entry: dict) -> bytes:
        """What a camera stream sends for the bridge's picture `entry` ({data, t}): that, or its small copy."""
        if not self.on:
            return entry["data"]
        with self._lock:
            had = self._small.get(name)
            if had and had[0] == entry["t"]:
                return had[1]
        small = shrink_jpeg(entry["data"])
        with self._lock:
            self._small[name] = (entry["t"], small)
        return small

    def cloud_points(self, asked: int) -> int:
        return min(int(asked), CLOUD_POINTS) if self.on else int(asked)

    def panels_gap(self) -> float:
        return PANELS_GAP_S if self.on else 0.0

    def describe(self) -> dict:
        return {"on": self.on,
                "camera": {"fps": CAM_FPS, "width": CAM_WIDTH, "quality": CAM_QUALITY},
                "cloud_points": CLOUD_POINTS, "panels_fps": round(1.0 / PANELS_GAP_S, 1),
                "page_ms": {k: {"usual": a, "low": b} for k, (a, b) in PAGE_MS.items()}}
