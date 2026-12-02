"""Home the way it came.

A policy takes the arm from its home pose to wherever the job ends. A planner asked to bring it home again picks any
free path, and the one it picks swings the arm out wide (2026-12-01: "always swings out right" after placing). The
path the arm has just taken is known to be free, so the way home is that path backwards:

    Trail       the joint path since the arm last stood at home, recorded as it moves
    way_home    that path reversed, its dithering cut out, its corners rounded, timed

The cutting-out never leaves what the arm really did by more than `tube` (a few hundredths of a radian per joint): a
loop or a hesitation is skipped, a detour around something is not. When there is no usable trail (the arm did not start
from home, the recording has a gap, the way back would be far longer than a direct move) there is none, and the caller
plans as before.

Pure (numpy only). Joint vectors are lists of radians in the controller's joint order; distances between two of them
are the largest single-joint difference, so a speed limit on the path is a speed limit on every joint.
"""
from __future__ import annotations

import math

import numpy as np


def dist(a, b) -> float:
    return float(np.max(np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float))))


class Trail:
    """The joint path since the arm last stood at `home`."""

    def __init__(self, home, home_tol: float = 0.03, step: float = 0.015, gap: float = 0.35, max_points: int = 6000):
        self.home = [float(v) for v in home]
        self.home_tol, self.step, self.gap, self.max_points = home_tol, step, gap, max_points
        self.points: list = []
        self.broken = True               # nothing known until the arm has been seen at home

    def add(self, q) -> None:
        q = [float(v) for v in q]
        if dist(q, self.home) <= self.home_tol:
            self.points, self.broken = [q], False        # at home: the trail starts (again) here
            return
        if self.broken or not self.points:
            return
        d = dist(q, self.points[-1])
        if d > self.gap:                 # joint states stopped for a while and the arm is somewhere else: not a path
            self.points, self.broken = [], True
        elif d >= self.step:
            if len(self.points) >= self.max_points:      # an afternoon of teleoperation is not a way home
                self.points, self.broken = [], True
            else:
                self.points.append(q)

    def usable_from(self, q, end_tol: float = 0.08) -> bool:
        """Whether the trail leads from home to where the arm is now."""
        return (not self.broken) and len(self.points) >= 2 and dist(q, self.points[-1]) <= end_tol


def _near(path: np.ndarray, tube: float):
    """A function telling whether a joint vector is within `tube` of some point of `path`."""
    def near(p) -> bool:
        return bool(np.any(np.max(np.abs(path - p), axis=1) <= tube))
    return near


def shortcut(path, tube: float = 0.03, sample: float = 0.01) -> list:
    """`path` with its loops and hesitations cut out: from each kept point, straight to the furthest later point that
    can be reached without leaving the tube around the path as it was driven."""
    pts = np.asarray(path, dtype=float)
    if len(pts) <= 2:
        return [list(p) for p in pts]
    near = _near(pts, tube)

    def inside(a, b) -> bool:
        n = max(2, int(math.ceil(dist(a, b) / sample)) + 1)
        return all(near(a + (b - a) * t) for t in np.linspace(0.0, 1.0, n)[1:-1])
    out, i = [pts[0]], 0
    while i < len(pts) - 1:
        j = len(pts) - 1
        while j > i + 1 and not inside(pts[i], pts[j]):
            j -= 1
        out.append(pts[j])
        i = j
    return [list(p) for p in out]


def smooth(path, step: float = 0.02, window: int = 7) -> list:
    """`path` sampled every `step` along its length and its corners rounded (a running mean; both ends stay put)."""
    pts = np.asarray(path, dtype=float)
    if len(pts) < 2:
        return [list(p) for p in pts]
    seg = np.max(np.abs(np.diff(pts, axis=0)), axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    if s[-1] < 1e-9:
        return [list(pts[0]), list(pts[-1])]
    at = np.linspace(0.0, s[-1], max(2, int(math.ceil(s[-1] / step)) + 1))
    dense = np.column_stack([np.interp(at, s, pts[:, k]) for k in range(pts.shape[1])])
    w = max(1, min(window, (len(dense) - 1) // 2 * 2 - 1)) if len(dense) > 4 else 1
    if w > 1:
        half = w // 2
        pad = np.vstack([np.repeat(dense[:1], half, 0), dense, np.repeat(dense[-1:], half, 0)])
        dense = np.column_stack([np.convolve(pad[:, k], np.ones(w) / w, "valid") for k in range(pad.shape[1])])
        dense[0], dense[-1] = pts[0], pts[-1]
    return [list(p) for p in dense]


def timed(path, v_max: float = 0.5, a_max: float = 1.0) -> list:
    """[(seconds, q, qd)] along `path`: no joint faster than v_max (rad/s), from rest to rest (a trapezoid in speed)."""
    pts = np.asarray(path, dtype=float)
    seg = np.max(np.abs(np.diff(pts, axis=0)), axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    total = float(s[-1])
    if total < 1e-9:
        return [(0.0, list(pts[0]), [0.0] * pts.shape[1])]
    ramp = v_max * v_max / (2.0 * a_max)
    peak = v_max if 2.0 * ramp <= total else math.sqrt(a_max * total)
    ramp = peak * peak / (2.0 * a_max)

    def when(x: float) -> float:
        if x <= ramp:
            return math.sqrt(2.0 * x / a_max)
        if x <= total - ramp:
            return peak / a_max + (x - ramp) / peak
        return peak / a_max + (total - 2.0 * ramp) / peak + (peak / a_max - math.sqrt(max(0.0, 2.0 * (total - x) / a_max)))
    t = np.array([when(float(x)) for x in s])
    for i in range(1, len(t)):                      # two samples on top of each other in time would be an infinite speed
        t[i] = max(t[i], t[i - 1] + 1e-3)
    vel = np.zeros_like(pts)
    vel[1:-1] = (pts[2:] - pts[:-2]) / (t[2:] - t[:-2])[:, None]
    return [(float(t[i]), list(pts[i]), list(vel[i])) for i in range(len(pts))]


def way_home(trail: Trail, q_now, home=None, tube: float = 0.03, v_max: float = 0.5, a_max: float = 1.0,
             longest: float = 2.5, end_tol: float = 0.08):
    """([(seconds, q, qd)], note) for the way home along the trail backwards, or (None, why not)."""
    home = trail.home if home is None else [float(v) for v in home]
    if trail.broken or len(trail.points) < 2:
        return None, "no recording of how the arm got here"
    if not trail.usable_from(q_now, end_tol):
        return None, "the arm is not where its recorded path ends"
    back = [[float(v) for v in q_now]] + trail.points[::-1] + [home]
    cut = shortcut(back, tube)
    direct = max(dist(q_now, home), 1e-6)
    length = float(np.sum(np.max(np.abs(np.diff(np.asarray(cut), axis=0)), axis=1)))
    if length > longest * direct + 0.5:
        return None, f"the way it came is {length / direct:.1f} times a direct move"
    return timed(smooth(cut), v_max, a_max), f"back the way it came ({len(trail.points)} recorded points, {length:.2f} rad of path)"


def path_length(points) -> float:
    """The joint travel of a planned trajectory's positions: what tells a direct plan from one that swings out."""
    pts = np.asarray(points, dtype=float)
    return float(np.sum(np.max(np.abs(np.diff(pts, axis=0)), axis=1))) if len(pts) > 1 else 0.0
