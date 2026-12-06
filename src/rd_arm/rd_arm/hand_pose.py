"""A person's hand as the camera's hand tracker gives it (21 landmarks) to the four curls of the robot's hand, and
how far its fingers are spread.

The tracker (rd_arm/hand_tracker_worker.py: MediaPipe's hand landmarker) names 21 points on a hand: the wrist (0), the
thumb (1 to 4) and four fingers of four points each, knuckle to tip (index 5-8, middle 9-12, ring 13-16, little
17-20), in image coordinates with a depth of the same scale. A finger's bend is the angle its bones turn through from
the back of the hand to the tip: 10 to 50 degrees held straight, 160 and more in a fist. The thumb turns less, so the
distance from its tip to the little finger's knuckle is counted with it.

The robot's hand has an index, a middle and one more finger, and a thumb: its third finger takes the mean of the
person's ring and little fingers. Curls are [index, middle, third, thumb], 0 open to 1 closed, as /hand/curls wants.

Nothing here needs ROS or the tracker.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

FINGERS = {"index": (5, 6, 7, 8), "middle": (9, 10, 11, 12), "ring": (13, 14, 15, 16), "little": (17, 18, 19, 20)}
STRAIGHT, BENT = 60.0, 170.0              # degrees a finger's bones turn through: open at and under, closed at and over
THUMB_STRAIGHT, THUMB_BENT = 40.0, 90.0   # the thumb's two joints
THUMB_FAR, THUMB_NEAR = 1.7, 1.1          # its tip from the little finger's knuckle, in palm widths: out, tucked in
# sideways: degrees a finger stands off the middle finger in the palm's plane, fingers together and spread wide
INDEX_TOGETHER, INDEX_WIDE = 6.0, 20.0
THIRD_TOGETHER, THIRD_WIDE = 9.0, 26.0    # the ring and little fingers' mean
THUMB_ALONGSIDE, THUMB_OUT = 32.0, 58.0   # the thumb off the index finger's side of the palm
MIN_SCORE = 0.5
MIN_PALM = 0.035                          # of the picture's width: a smaller hand is too far off to read the fingers of


def _angle(a, b) -> float:
    n = float(np.linalg.norm(a) * np.linalg.norm(b))
    return math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(a, b)) / n)))) if n > 1e-12 else 0.0


def _ramp(v: float, lo: float, hi: float) -> float:
    return max(0.0, min(1.0, (v - lo) / (hi - lo)))


def finger_curls(points) -> list:
    """21 landmarks ([x, y, z] in pixels, or any one scale) to the robot hand's curls [index, middle, third, thumb]."""
    p = np.asarray(points, dtype=float)
    if p.shape != (21, 3) or not np.isfinite(p).all():
        raise ValueError("a hand is 21 points of x, y, z")
    bend = {}
    for name, (a, b, c, d) in FINGERS.items():
        turned = _angle(p[a] - p[0], p[b] - p[a]) + _angle(p[b] - p[a], p[c] - p[b]) + _angle(p[c] - p[b], p[d] - p[c])
        bend[name] = _ramp(turned, STRAIGHT, BENT)
    palm = float(np.linalg.norm(p[5] - p[17])) or 1e-9
    thumb_turned = _angle(p[2] - p[1], p[3] - p[2]) + _angle(p[3] - p[2], p[4] - p[3])
    thumb = 0.5 * _ramp(thumb_turned, THUMB_STRAIGHT, THUMB_BENT) + 0.5 * (1.0 - _ramp(float(np.linalg.norm(p[4] - p[17])) / palm, THUMB_NEAR, THUMB_FAR))
    return [round(bend["index"], 3), round(bend["middle"], 3), round(0.5 * (bend["ring"] + bend["little"]), 3), round(thumb, 3)]


def finger_spread(points, curls=None) -> list:
    """21 landmarks to how far the robot hand's fingers should be spread, 0 (together) to 1 (wide): [index, middle,
    third, thumb]. The middle finger is what the others are measured from, so its own is 0. A finger's direction is
    its first bone's, laid in the palm's plane (up the hand, and across it from the little finger's knuckle to the
    index finger's), so it reads the same for either hand and however the hand is turned. A curled finger points out
    of that plane and its sideways angle means nothing: with `curls` (finger_curls of the same hand) a finger's
    spread fades out as it curls."""
    p = np.asarray(points, dtype=float)
    if p.shape != (21, 3) or not np.isfinite(p).all():
        raise ValueError("a hand is 21 points of x, y, z")
    up = p[9] - p[0]
    up = up / (float(np.linalg.norm(up)) or 1e-9)
    across = p[5] - p[17]
    across = across - float(np.dot(across, up)) * up
    across = across / (float(np.linalg.norm(across)) or 1e-9)

    def side(name: str) -> float:                # degrees towards the index finger's side
        a, b = FINGERS[name][:2]
        d = p[b] - p[a]
        return math.degrees(math.atan2(float(np.dot(d, across)), max(1e-9, float(np.dot(d, up)))))
    middle = side("middle")
    index = _ramp(side("index") - middle, INDEX_TOGETHER, INDEX_WIDE)
    third = _ramp(middle - 0.5 * (side("ring") + side("little")), THIRD_TOGETHER, THIRD_WIDE)
    thumb = _ramp(_angle(p[3] - p[2], p[5] - p[0]), THUMB_ALONGSIDE, THUMB_OUT)
    out = [index, 0.0, third, thumb]
    if curls is not None:
        out = [v * (1.0 - _ramp(float(c), 0.2, 0.6)) for v, c in zip(out, curls)]
    return [round(v, 3) for v in out]


def palm_width(points) -> float:
    p = np.asarray(points, dtype=float)
    return float(np.linalg.norm(p[5, :2] - p[17, :2]))


def pick_hand(hands: list, width: float) -> Optional[dict]:
    """The hand to copy among those the tracker found ({"score", "points"} each): the one nearest the camera (the
    widest palm), if it is sure enough of it and near enough to read. None when there is none."""
    best = None
    for h in hands or []:
        try:
            w = palm_width(h["points"])
        except (KeyError, ValueError, IndexError, TypeError):
            continue
        if float(h.get("score", 0.0)) >= MIN_SCORE and w >= MIN_PALM * width and (best is None or w > best[0]):
            best = (w, h)
    return best[1] if best else None


class Steady:
    """The curls to send from the curls read: smoothed, a finger snapped fully open or closed near its ends (a servo
    asked for 0.93 strains at nothing), and passed on only when a finger has moved enough to be worth a packet."""

    def __init__(self, alpha: float = 0.5, change: float = 0.04, snap: float = 0.12):
        self.alpha, self.change, self.snap = alpha, change, snap
        self.value: Optional[list] = None
        self.sent: Optional[list] = None

    def reset(self):
        self.value = self.sent = None

    def update(self, curls) -> Optional[list]:
        """Take a reading; the curls to send now, or None when they are as good as those last sent."""
        c = [max(0.0, min(1.0, float(v))) for v in curls]
        self.value = c if self.value is None else [self.alpha * n + (1.0 - self.alpha) * o for n, o in zip(c, self.value)]
        out = [0.0 if v < self.snap else 1.0 if v > 1.0 - self.snap else round(v, 2) for v in self.value]
        if self.sent is not None and max(abs(a - b) for a, b in zip(out, self.sent)) < self.change:
            return None
        self.sent = out
        return out
