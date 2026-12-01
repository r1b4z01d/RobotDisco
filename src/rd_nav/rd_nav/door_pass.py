"""Through a door straight on.

A doorway leaves this robot a few centimetres each side (81 cm of door, 64 cm of robot, a metre of it to get through),
so it has to be square to the door and centred in it for its whole length: about 3 degrees and 3 cm. The route
planner's line is close to that, the controller that follows it is not built for it (2026-11-30: it gave up at the
door fifteen times in five minutes), and the position on the map is not good to 3 cm either. So a narrow opening on
the route is taken in three plain steps, on what the lidars see of the door itself:

    find      the narrow openings on a planned route, from the map                      find_doors()
    see       the two jambs in the live scans: where the opening really is, how wide,
              and which way the wall it is in runs                                      measure_door()
    pass      line up on the door's axis a metre before it, then drive straight
              through, holding the middle                                               DoorPass.step()

Everything here is pure (no ROS): rd_nav/door_navigator.py does the talking. Frames: find_doors() works in the map;
measure_door() and DoorPass work in whatever frame the points and poses are given in (the odometry frame, on the
robot, so that a door once seen stays where it is while the robot moves).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .final_approach import Params as PlaceParams
from .final_approach import State as PlaceState
from .final_approach import step as place_step
from .final_approach import wrap


@dataclass
class Door:
    mid: np.ndarray                # the middle of the opening
    axis: np.ndarray               # unit vector through the door, the way the robot is going
    width: float                   # between the jambs, m
    along: float = 0.0             # find_doors: how far down the route the door is, m
    blocked: bool = False          # measure_door: something stands in the opening
    seen: tuple = (0, 0)           # measure_door: returns on the left jamb, on the right
    squared: bool = False          # measure_door: the axis was taken from the wall the door is in (else from the two
                                   # jambs' corners, or kept as guessed)

    @property
    def left(self) -> np.ndarray:  # unit vector along the door line, to the left of travel
        return np.array([-self.axis[1], self.axis[0]])

    def coords(self, p) -> tuple:
        """(s, w) of a point: s along the axis (0 on the door line, negative before it), w to the left of it."""
        d = np.asarray(p, dtype=float) - self.mid
        return float(d @ self.axis), float(d @ self.left)


# ---- find: narrow openings on a route
def find_doors(path, walls: np.ndarray, max_opening: float = 0.85, window: float = 0.30, reach: float = 1.2,
               step: float = 0.05, cell: float = 0.05) -> list:
    """The narrow openings a route goes through, in route order.

    path: (N, 2) points of the route; walls: (M, 2) centres of the map's wall cells. At every 5 cm of the route the
    nearest wall to its left and to its right (within `window` ahead or behind, `reach` to the side) give the width of
    what the route is passing through there; a stretch narrower than `max_opening` is an opening, and its narrowest
    place in the first metre is the door. A wall on one side only is not an opening, however near it is."""
    from scipy.spatial import cKDTree
    path = np.asarray(path, dtype=float)
    if len(path) < 2 or len(walls) < 2:
        return []
    path = path[np.r_[True, np.linalg.norm(np.diff(path, axis=0), axis=1) > 1e-6]]      # a planner repeats points
    if len(path) < 2:
        return []
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    dist = np.r_[0.0, np.cumsum(seg)]
    at = np.arange(0.0, dist[-1], step)
    pts = np.c_[np.interp(at, dist, path[:, 0]), np.interp(at, dist, path[:, 1])]
    if len(pts) < 8:
        return []
    k = max(2, int(round(0.3 / step)))
    tan = pts[np.minimum(np.arange(len(pts)) + k, len(pts) - 1)] - pts[np.maximum(np.arange(len(pts)) - k, 0)]
    tan /= np.maximum(np.linalg.norm(tan, axis=1, keepdims=True), 1e-9)
    tree = cKDTree(walls)
    width = np.full(len(pts), np.inf)
    jambs = [None] * len(pts)
    for i, (p, t) in enumerate(zip(pts, tan)):
        near = walls[tree.query_ball_point(p, reach + window)]
        if len(near) < 2:
            continue
        d = near - p
        s, w = d @ t, d @ np.array([-t[1], t[0]])
        ok = np.abs(s) <= window
        lft, rgt = ok & (w > 0.0) & (w <= reach), ok & (w < 0.0) & (w >= -reach)
        if lft.any() and rgt.any():
            jl = near[lft][np.argmin(np.hypot(*d[lft].T))]
            jr = near[rgt][np.argmin(np.hypot(*d[rgt].T))]
            width[i] = max(0.0, float(np.linalg.norm(jl - jr)) - cell)          # between cell faces, not centres
            jambs[i] = (jl, jr)
    doors, i, n = [], 0, len(pts)
    while i < n:
        if width[i] >= max_opening:
            i += 1
            continue
        j = i
        while j + 1 < n and (width[j + 1] < max_opening or (j + 2 < n and width[j + 2] < max_opening)):
            j += 1
        first = min(j, i + int(round(1.0 / step)))                              # a long narrow stretch: its entrance
        m = i + int(np.argmin(width[i:first + 1]))
        jl, jr = jambs[m]
        across = jl - jr
        axis = np.array([across[1], -across[0]]) / max(np.linalg.norm(across), 1e-9)
        if axis @ tan[m] < 0:
            axis = -axis
        if axis @ tan[m] < math.cos(math.radians(30.0)):                        # jagged cells: the route knows better
            axis = tan[m]
        doors.append(Door(mid=(jl + jr) / 2.0, axis=axis, width=float(width[m]), along=float(at[m])))
        i = j + 1
    return doors


# ---- see: the jambs in a scan
def measure_door(points: np.ndarray, guess: Door, depth: float = 0.25, reach: float = 1.2, clear: float = 0.15,
                 min_returns: int = 3) -> Door | None:
    """Where the door really is, from lidar returns (N, 2) in the frame `guess` is in. None when a jamb is not seen.

    Returns within `depth` of the door line, before or behind it, are the wall the door is in. The innermost on each
    side are the jambs: the opening is between them and its middle is the door's. Where enough of the wall shows on
    both sides, its direction replaces the guessed one (a route crosses a door a few degrees off square; the wall does
    not). Returns in the middle of the opening mean something stands in it."""
    if points is None or len(points) < 2 * min_returns:
        return None
    d = np.asarray(points, dtype=float) - guess.mid
    s, w = d @ guess.axis, d @ guess.left
    slab = np.abs(s) <= depth
    lft, rgt = slab & (w > clear) & (w <= reach), slab & (w < -clear) & (w >= -reach)
    if lft.sum() < min_returns or rgt.sum() < min_returns:
        return None
    wl = float(np.sort(w[lft])[1])                         # the second innermost: one stray return is not a jamb
    wr = float(np.sort(w[rgt])[-2])
    blocked = int((slab & (np.abs(w) <= clear)).sum()) >= min_returns
    axis, squared = guess.axis, False
    fl = lft & (w <= wl + 0.6) & (w >= wl + 0.04)          # the wall's face either side, the jambs' own corners left out
    fr = rgt & (w >= wr - 0.6) & (w <= wr - 0.04)
    if fl.sum() >= 5 and fr.sum() >= 5:
        a = np.r_[d[fl] - d[fl].mean(0), d[fr] - d[fr].mean(0)]
        _u, sv, vt = np.linalg.svd(a, full_matrices=False)
        line = vt[0]
        spread = sv[1] / math.sqrt(len(a))                 # how far the returns stray from one straight wall, m
        long_enough = min(np.ptp(d[fl] @ guess.left), np.ptp(d[fr] @ guess.left)) >= 0.15
        if spread < 0.03 and long_enough and abs(line @ guess.left) > math.cos(math.radians(25.0)):
            if line @ guess.left < 0:
                line = -line
            axis, squared = np.array([line[1], -line[0]]), True
            if axis @ guess.axis < 0:
                axis = -axis
    if not squared:
        # too little of the wall shows to take its direction: the line between the two jambs' corners is the door line
        # (a jamb's corner: of the returns on its inner edge, the ones nearest the robot; the edge itself runs back
        # through the wall's thickness, and a return from anywhere along it would tilt the line)
        el, er = np.nonzero(lft & (w <= wl + 0.03))[0], np.nonzero(rgt & (w >= wr - 0.03))[0]
        cl = d[el[np.argsort(s[el])[:2]]].mean(0)
        cr = d[er[np.argsort(s[er])[:2]]].mean(0)
        across = (cl - cr) / max(np.linalg.norm(cl - cr), 1e-9)
        corner_axis = np.array([across[1], -across[0]])
        if corner_axis @ guess.axis < 0:
            corner_axis = -corner_axis
        if corner_axis @ guess.axis > math.cos(math.radians(12.0)):      # a door leaf standing proud of its jamb skews this
            axis = corner_axis
    mid = guess.mid + guess.left * ((wl + wr) / 2.0)
    return Door(mid=mid, axis=axis / np.linalg.norm(axis), width=wl - wr, along=guess.along, blocked=blocked,
                seen=(int(lft.sum()), int(rgt.sum())), squared=squared)


def blend(old: Door, new: Door, weight: float = 0.3) -> Door:
    """A door seen again: most of what it was, some of what it is now (scan noise does not steer the robot)."""
    axis = old.axis * (1 - weight) + new.axis * weight
    return Door(mid=old.mid * (1 - weight) + new.mid * weight, axis=axis / np.linalg.norm(axis),
                width=old.width * (1 - weight) + new.width * weight, along=old.along, blocked=new.blocked, seen=new.seen,
                squared=old.squared or new.squared)


# ---- pass: line up, then straight through
@dataclass
class PassParams:
    half_width: float = 0.32       # the robot, from its footprint
    front: float = 0.45
    tail: float = 0.60
    run_up: float = 1.0            # m before the door line where the robot lines up (its centre)
    beyond: float = 0.3            # m of clear floor behind the tail before the pass is over
    margin: float = 0.02           # m each side the opening must leave beyond the robot's width
    v: float = 0.12                # m/s through the door
    w_max: float = 0.30            # rad/s of steering while passing
    lookahead: float = 0.5         # m: the point on the axis the robot steers for
    k_w: float = 1.8
    line_tol: float = 0.03         # m off the axis, lined up
    yaw_tol: float = 0.035         # rad (2 deg) off the axis, lined up
    max_tries: int = 3             # line-ups before giving the door back to the navigation
    drift_stop: float = 0.08       # m off the axis with the body in the door: stop, something is wrong


@dataclass
class DoorPass:
    """One door, from the run-up to clear of it. step() is the controller: one call a tick."""
    p: PassParams = field(default_factory=PassParams)
    phase: str = "place"           # place | pass | done | failed
    tries: int = 0
    note: str = ""
    _place: PlaceState = field(default_factory=PlaceState)

    def fits(self, door: Door) -> bool:
        return door.width >= 2.0 * (self.p.half_width + self.p.margin)

    def end(self) -> float:
        return self.p.tail + self.p.beyond

    def step(self, pose: tuple, door: Door) -> tuple:
        """(v, w) for the robot at pose (x, y, yaw), the door as it is known now (same frame). Advances the phase."""
        p = self.p
        s, e = door.coords(pose[:2])
        yaw_axis = math.atan2(door.axis[1], door.axis[0])
        th = wrap(pose[2] - yaw_axis)
        if self.phase == "place":
            if door.blocked:
                return self._fail("something stands in the opening")
            if not self.fits(door):
                return self._fail(f"the opening is {door.width * 100:.0f} cm, the robot needs {200 * (p.half_width + p.margin):.0f}")
            target = door.mid - door.axis * p.run_up
            v, w = place_step(self._place, pose, (float(target[0]), float(target[1]), yaw_axis),
                              PlaceParams(pos_tol=p.line_tol * 0.8, yaw_tol=p.yaw_tol * 0.6, max_start=10.0, v_max=0.10))
            if self._place.phase != "done":
                return v, w
            if abs(e) <= p.line_tol and abs(th) <= p.yaw_tol:
                self.phase = "pass"
            else:
                self.tries += 1
                if self.tries >= p.max_tries:
                    return self._fail(f"could not line up ({e * 100:+.0f} cm, {math.degrees(th):+.1f} deg off the door's axis)")
                self._place = PlaceState()
                return 0.0, 0.0
        if self.phase == "pass":
            if s >= self.end():
                self.phase, self.note = "done", f"through, {abs(e) * 100:.0f} cm off the middle at the end"
                return 0.0, 0.0
            in_door = -p.front - 0.05 <= s <= p.tail
            if in_door and abs(e) > p.drift_stop:
                return self._fail(f"{e * 100:+.0f} cm off the door's axis inside it")
            if not in_door and s < 0 and (door.blocked or not self.fits(door)):
                return self._fail("the opening closed on the way to it")
            want = math.atan2(-e, p.lookahead)                # the heading that brings it back onto the axis
            w = max(-p.w_max, min(p.w_max, p.k_w * wrap(want - th)))
            return p.v * max(0.4, 1.0 - abs(wrap(want - th)) / 0.35), w
        return 0.0, 0.0

    def _fail(self, why: str) -> tuple:
        self.phase, self.note = "failed", why
        return 0.0, 0.0


def run_up_that_fits(door: Door, walls: np.ndarray, p: PassParams, longest: float | None = None, shortest: float = 0.6,
                     margin: float = 0.05) -> float:
    """How far before the door the robot can line up: `longest` if it can stand there square to the door, else less
    (a door off a narrow corridor has the opposite wall behind the run-up), never under `shortest`. Walls beside the
    run-up do not shorten it: the robot arrives there along the route, it does not spin there."""
    longest = p.run_up if longest is None else longest
    if not len(walls):
        return longest
    d = np.asarray(walls, dtype=float) - door.mid
    s, w = d @ door.axis, d @ door.left
    beside = np.abs(w) <= p.half_width + margin
    r = longest
    while r > shortest:
        # the robot's outline with its centre r before the door line: from its tail to its nose
        if not (beside & (s >= -r - p.tail - margin) & (s <= -r + p.front + margin)).any():
            break
        r -= 0.05
    return max(shortest, round(r, 2))
