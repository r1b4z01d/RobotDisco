"""Home the way it came.

A policy takes the arm from its home pose to wherever the job ends. A planner asked to bring it home again picks any
free path, and the one it picks swings the arm out wide (2026-12-01: "always swings out right" after placing). The
path the arm has just taken is known to be free, so the way home is that path backwards:

    Trail       the joint path since the arm last stood at home, recorded as it moves
    way_home    that path reversed, without its last second, its dithering cut out, boiled down to a few points, timed

The last second of the recording is what the arm did at the very end of the job (setting the thing down, hunting about
over it): the way home does not go through that again, it leaves for where the arm was a second before. The cutting-out
of dithering never leaves what the arm really did by more than `tube` (a few hundredths of a radian per joint): a loop
or a hesitation is skipped, a detour around something is not. Then only what brings the hand nearer home is kept: a
policy often reaches out past the place it ends at, and the way back must not go out there again (Bryan, 2026-12-01:
"no waypoints further away than its current position"), so every waypoint has the hand nearer its home position than
the one before, starting from where the arm is. What is left is reduced to a few waypoints ("just a few points for
the return"), and the controller's spline through them is the smoothing. When there
is no usable trail (the arm did not start from home, the recording has a gap, the way back would be far longer than a
direct move) there is none, and the caller plans as before.

Pure (numpy only). Joint vectors are lists of radians in the controller's joint order; distances between two of them
are the largest single-joint difference, so a speed limit on the path is a speed limit on every joint.
"""
from __future__ import annotations

import math
import time

import numpy as np


def dist(a, b) -> float:
    return float(np.max(np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float))))


# Where the hand is, for telling "nearer home" from "further out": the UR5e's nominal geometry (a, d, alpha per joint; a
# calibrated arm differs by millimetres, which does not matter for that) and the hand's length beyond the tool flange.
_UR5E = ((0.0, 0.1625, math.pi / 2), (-0.425, 0.0, 0.0), (-0.3922, 0.0, 0.0), (0.0, 0.1333, math.pi / 2), (0.0, 0.0997, -math.pi / 2), (0.0, 0.0996, 0.0))


def hand_at(q, hand: float = 0.2) -> np.ndarray:
    """The hand's tip in the arm's own base frame (metres) for joint angles q."""
    t = np.eye(4)
    for angle, (a, d, alpha) in zip(q, _UR5E):
        ca, sa, ct, st = math.cos(alpha), math.sin(alpha), math.cos(angle), math.sin(angle)
        t = t @ np.array([[ct, -st * ca, st * sa, a * ct], [st, ct * ca, -ct * sa, a * st], [0.0, sa, ca, d], [0.0, 0.0, 0.0, 1.0]])
    return (t @ np.array([0.0, 0.0, hand, 1.0]))[:3]


def inward(path, home, hand: float = 0.2, slack: float = 0.005) -> list:
    """`path` (from where the arm is to home) without every point that has the hand further from its home position than
    the point kept before it: what is left only ever comes nearer. The two ends stay."""
    if len(path) <= 2:
        return [list(p) for p in path]
    at_home = hand_at(home, hand)
    away = lambda q: float(np.linalg.norm(hand_at(q, hand) - at_home))      # noqa: E731
    out, limit = [list(path[0])], away(path[0])
    for q in path[1:-1]:
        d = away(q)
        if d < limit - slack:
            out.append(list(q))
            limit = d
    return out + [list(path[-1])]


class Trail:
    """The joint path since the arm last stood at `home`."""

    def __init__(self, home, home_tol: float = 0.03, step: float = 0.015, gap: float = 0.35, max_points: int = 6000):
        self.home = [float(v) for v in home]
        self.home_tol, self.step, self.gap, self.max_points = home_tol, step, gap, max_points
        self.points: list = []
        self.times: list = []            # when each point was recorded (seconds, any steady clock)
        self.broken = True               # nothing known until the arm has been seen at home

    def add(self, q, now: float | None = None) -> None:
        q = [float(v) for v in q]
        now = time.monotonic() if now is None else float(now)
        if dist(q, self.home) <= self.home_tol:
            self.points, self.times, self.broken = [q], [now], False     # at home: the trail starts (again) here
            return
        if self.broken or not self.points:
            return
        d = dist(q, self.points[-1])
        if d > self.gap:                 # joint states stopped for a while and the arm is somewhere else: not a path
            self.points, self.times, self.broken = [], [], True
        elif d >= self.step:
            if len(self.points) >= self.max_points:      # an afternoon of teleoperation is not a way home
                self.points, self.times, self.broken = [], [], True
            else:
                self.points.append(q)
                self.times.append(now)

    def before_the_end(self, seconds: float) -> list:
        """The trail without what was recorded in its last `seconds` (never less than its first two points)."""
        if seconds <= 0.0 or len(self.points) <= 2:
            return list(self.points)
        cut = self.times[-1] - seconds
        keep = max(2, sum(1 for t in self.times if t <= cut))
        return self.points[:keep]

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


def few(path, most: int = 4, tol: float = 0.02) -> tuple:
    """(`path` boiled down to its two ends and at most `most` points between them, how far that strays from it).

    The points kept are the ones the path bends at (Ramer-Douglas-Peucker, its tolerance widened until few enough are
    left): a straight reach comes out as two points, a reach round something as three or four."""
    pts = np.asarray(path, dtype=float)
    if len(pts) <= 2:
        return [list(p) for p in pts], 0.0

    def keep(lo: int, hi: int, eps: float, out: set) -> None:
        if hi <= lo + 1:
            return
        a, b = pts[lo], pts[hi]
        ab = b - a
        t = np.clip(((pts[lo + 1:hi] - a) @ ab) / max(float(ab @ ab), 1e-12), 0.0, 1.0)
        off = np.max(np.abs(pts[lo + 1:hi] - (a + t[:, None] * ab)), axis=1)
        k = int(np.argmax(off))
        if off[k] > eps:
            out.add(lo + 1 + k)
            keep(lo, lo + 1 + k, eps, out)
            keep(lo + 1 + k, hi, eps, out)
    while True:
        idx = {0, len(pts) - 1}
        keep(0, len(pts) - 1, tol, idx)
        if len(idx) <= most + 2:
            return [list(pts[i]) for i in sorted(idx)], tol
        tol *= 1.4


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
             longest: float = 2.5, end_tol: float = 0.08, skip_seconds: float = 1.0, most: int = 4, nearer_only: bool = True):
    """([(seconds, q, qd)], note) for the way home along the trail backwards, or (None, why not).

    `skip_seconds` of the end of the recording are left out; with `nearer_only` no waypoint has the hand further from
    home than the one before it (or than where the arm is now); at most `most` waypoints lie between where the arm is
    and home."""
    home = trail.home if home is None else [float(v) for v in home]
    if trail.broken or len(trail.points) < 2:
        return None, "no recording of how the arm got here"
    if not trail.usable_from(q_now, end_tol):
        return None, "the arm is not where its recorded path ends"
    recorded = trail.before_the_end(skip_seconds)
    back = [[float(v) for v in q_now]] + recorded[::-1] + [home]
    cut = shortcut(back, tube)
    direct = max(dist(q_now, home), 1e-6)
    length = path_length(cut)
    if length > longest * direct + 0.5:
        return None, f"the way it came is {length / direct:.1f} times a direct move"
    points, strayed = few(inward(cut, home) if nearer_only else cut, most)
    return timed(points, v_max, a_max), (f"back the way it came ({len(trail.points)} recorded points, the last {len(trail.points) - len(recorded)} "
                                         f"left out; {len(points) - 2} waypoints, {path_length(points):.2f} rad of path)")


def path_length(points) -> float:
    """The joint travel of a planned trajectory's positions: what tells a direct plan from one that swings out."""
    pts = np.asarray(points, dtype=float)
    return float(np.sum(np.max(np.abs(np.diff(pts, axis=0)), axis=1))) if len(pts) > 1 else 0.0
