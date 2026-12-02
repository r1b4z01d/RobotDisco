"""Through a door straight on.

A doorway leaves this robot a few centimetres each side (81 cm of door, 64 cm of robot, a metre of it to get through),
so it has to be square to the door and centred in it for its whole length: about 3 degrees and 3 cm. The route
planner's line is close to that, the controller that follows it is not built for it (2026-11-30: it gave up at the
door fifteen times in five minutes), and the position on the map is not good to 3 cm either. So a narrow opening on
the route is taken in three plain steps, on what the lidars see of the door itself:

    find      the narrow openings on a planned route, from the map                      find_doors()
    see       the two jambs in the live scans: where the opening really is, how wide,
              and which way the wall it is in runs                                      measure_door()
    pass      roll onto the door's axis over the last metre before it, then drive
              straight through, holding the middle                                      DoorPass.step()

Everything here is pure (no ROS): rd_nav/door_navigator.py does the talking. Frames: find_doors() works in the map;
measure_door() and DoorPass work in whatever frame the points and poses are given in (the odometry frame, on the
robot, so that a door once seen stays where it is while the robot moves).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .final_approach import wrap


@dataclass
class Door:
    mid: np.ndarray                # the middle of the opening
    axis: np.ndarray               # unit vector through the door, the way the robot is going
    width: float                   # between the jambs, m
    along: float = 0.0             # find_doors: how far down the route the door is, m
    enter: float = 0.0             # find_doors: how long the route is already narrow before the door (a neck leading to it)
    leave: float = 0.0             # find_doors: how long it stays narrow after it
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
        # the door is the narrowest place of the stretch; of a long stretch (a corridor), of its first metre
        last = j if at[j] - at[i] <= 2.5 else min(j, i + int(round(1.0 / step)))
        m = i + int(np.argmin(width[i:last + 1]))
        jl, jr = jambs[m]
        across = jl - jr
        axis = np.array([across[1], -across[0]]) / max(np.linalg.norm(across), 1e-9)
        if axis @ tan[m] < 0:
            axis = -axis
        if axis @ tan[m] < math.cos(math.radians(30.0)):                        # jagged cells: the route knows better
            axis = tan[m]
        doors.append(Door(mid=(jl + jr) / 2.0, axis=axis, width=float(width[m]), along=float(at[m]),
                          enter=float(at[m] - at[i]), leave=float(min(at[j] - at[m], 1.5))))
        i = j + 1
    return doors


# ---- see: the jambs in a scan
def _edges(s, w, depth, reach, clear, min_returns):
    """The jambs' inner edges in one frame: (left mask, right mask, wl, wr) or None when a jamb is not seen."""
    slab = np.abs(s) <= depth
    lft, rgt = slab & (w > clear) & (w <= reach), slab & (w < -clear) & (w >= -reach)
    if lft.sum() < min_returns or rgt.sum() < min_returns:
        return None
    return lft, rgt, float(np.sort(w[lft])[1]), float(np.sort(w[rgt])[-2])   # the second innermost: one stray return is not a jamb


def measure_door(points: np.ndarray, guess: Door, depth: float = 0.25, reach: float = 1.2, clear: float = 0.15,
                 min_returns: int = 3) -> Door | None:
    """Where the door really is, from lidar returns (N, 2) in the frame `guess` is in. None when a jamb is not seen.

    Returns within `depth` of the door line, before or behind it, are the wall the door is in. The innermost on each
    side are the jambs: the opening is between them and its middle is the door's. The door's direction is taken, in
    this order, from the wall it is in where enough of that shows on both sides (a route crosses a door a few degrees
    off square; the wall does not), from a wall that runs on along the passage (a hall), or from the line between the
    two jambs' corners. With the direction settled, everything is measured again square to it: the middle, the width,
    and where the door line is along the way (the wall's near face). Returns in the middle of the opening mean
    something stands in it."""
    if points is None or len(points) < 2 * min_returns:
        return None
    d = np.asarray(points, dtype=float) - guess.mid
    s, w = d @ guess.axis, d @ guess.left
    first = _edges(s, w, depth, reach, clear, min_returns)
    if first is None:
        return None
    lft, rgt, wl, wr = first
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
        # a door at the end of a hall, or beside a wall that runs on past it: that wall runs the way the robot goes
        runs = []
        longer = np.abs(s) <= 0.8
        for side, lo, hi in ((w > 0, wl - 0.03, wl + 0.10), (w < 0, wr - 0.10, wr + 0.03)):
            k = longer & side & (w >= lo) & (w <= hi)
            if k.sum() >= 8 and np.ptp(s[k]) >= 0.5:
                c = d[k] - d[k].mean(0)
                _u, sv, vt = np.linalg.svd(c, full_matrices=False)
                run = vt[0] if vt[0] @ guess.axis > 0 else -vt[0]
                if sv[1] / math.sqrt(len(c)) < 0.02 and run @ guess.axis > math.cos(math.radians(15.0)):
                    runs.append(run)
        if runs:
            axis, squared = np.mean(runs, axis=0), True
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
    # again, square to the door as it is now known
    axis = axis / np.linalg.norm(axis)
    left = np.array([-axis[1], axis[0]])
    s, w = d @ axis, d @ left
    again = _edges(s, w, depth, reach, clear, min_returns)
    if again is None:
        return None
    lft, rgt, wl, wr = again
    blocked = int(((np.abs(s) <= depth) & (np.abs(w - (wl + wr) / 2.0) <= clear) & (w > wr + 0.05) & (w < wl - 0.05)).sum()) >= min_returns
    # the door line itself: the near face of the wall the door is in, where a side shows one (a map has it a few
    # centimetres off, and the robot's nose has to be lined up BEFORE it gets there)
    face = np.r_[s[lft & (w >= wl + 0.04) & (w <= wl + 0.6)], s[rgt & (w <= wr - 0.04) & (w >= wr - 0.6)]]
    shift = float(np.median(face)) if len(face) >= 4 and np.ptp(face) < 0.12 else 0.0
    mid = guess.mid + left * ((wl + wr) / 2.0) + axis * shift
    return Door(mid=mid, axis=axis, width=wl - wr, along=guess.along, enter=guess.enter, leave=guess.leave,
                blocked=blocked, seen=(int(lft.sum()), int(rgt.sum())), squared=squared)


def jambs_in_view(door: Door, pose: tuple, blind_ahead: float = 0.63) -> bool:
    """Whether both jambs are where the lidars can see all of them from `pose` (x, y, yaw).

    The scans have a box around the robot taken out of them (rd_perception's filters: the front lidar's reaches 55 cm
    ahead of the robot's centre and 47 cm to each side). A jamb inside that box is cut off at the box's edge, and what is
    left of it looks like a wider door whose middle moves with the robot. So the door is only measured while both jambs
    are further ahead than the box; from there to the door it stays where it was last seen."""
    c, s = math.cos(pose[2]), math.sin(pose[2])
    for side in (1.0, -1.0):
        j = door.mid + door.left * side * door.width / 2.0 - np.asarray(pose[:2], dtype=float)
        if j[0] * c + j[1] * s < blind_ahead:
            return False
    return True


def blend(old: Door, new: Door, weight: float = 0.3) -> Door:
    """A door seen again: most of what it was, some of what it is now (scan noise does not steer the robot)."""
    axis = old.axis * (1 - weight) + new.axis * weight
    return Door(mid=old.mid * (1 - weight) + new.mid * weight, axis=axis / np.linalg.norm(axis),
                width=old.width * (1 - weight) + new.width * weight, along=old.along, enter=old.enter, leave=old.leave,
                blocked=new.blocked, seen=new.seen, squared=old.squared or new.squared)


def side_room(points_robot: np.ndarray, half_width: float = 0.32, front: float = 0.45, tail: float = 0.60, reach: float = 1.0) -> tuple:
    """(left, right): how far the nearest thing beside the robot is from its side, m, from lidar returns (N, 2) in the
    ROBOT's frame. `reach` where there is nothing."""
    if points_robot is None or not len(points_robot):
        return reach, reach
    x, y = points_robot[:, 0], points_robot[:, 1]
    beside = (x >= -tail - 0.05) & (x <= front + 0.05)
    lft, rgt = y[beside & (y > 0.0) & (y < half_width + reach)], y[beside & (y < 0.0) & (y > -half_width - reach)]
    return (float(lft.min() - half_width) if len(lft) else reach, float(-rgt.max() - half_width) if len(rgt) else reach)


# ---- pass: line up, then straight through
@dataclass
class PassParams:
    half_width: float = 0.32       # the robot, from its footprint
    front: float = 0.45
    tail: float = 0.60
    run_up: float = 1.9            # m before the door line where the robot starts lining up (its centre): Nav2 may
                                   # leave it 25 cm to one side, and at 15 degrees that takes a metre and more to roll off
    gate: float = 0.12             # m before the narrow part where the nose must be lined up, or it backs out
    beyond: float = 0.3            # m of clear floor behind the tail before the pass is over
    margin: float = 0.02           # m each side the opening must leave beyond the robot's width
    v: float = 0.12                # m/s through the door
    v_line: float = 0.10           # m/s while lining up (never under 0.07: the collision monitor may take 40 % off, and
                                   # the base does not move at all much below 0.04)
    w_max: float = 0.30            # rad/s
    w_min: float = 0.10            # rad/s: below this the base does not turn at all
    lookahead: float = 0.35        # m: the point on the axis the robot steers for
    k_w: float = 1.8
    max_steer: float = 0.26        # rad (15 deg): the most the robot turns off the door's axis to get onto it. Its tail
                                   # is 60 cm long: turned further, the tail swings wider than the robot is.
    facing: float = 0.75           # rad (43 deg): arrived further round than this, it is not facing the door: Nav2's
                                   # (Nav2 itself may leave it 0.5 rad off: its goal checker's heading tolerance)
    line_tol: float = 0.03         # m off the axis, lined up
    yaw_tol: float = 0.035         # rad (2 deg) off the axis, lined up
    max_tries: int = 3             # line-ups before giving the door back to the navigation
    drift_stop: float = 0.08       # m off the axis with the body in the door: stop, something is wrong


@dataclass
class DoorPass:
    """One door, from the run-up to clear of it. step() is the controller: one call a tick.

    line   roll towards the door steering onto its axis (never more than 15 degrees off it, and never a turn on the
           spot beyond that: a wall beside the run-up is within reach of the tail)
    back   not on the axis with the nose at the door: straight back out, further than last time, and again
    pass   on the axis and square: through, holding the middle, until the tail is clear
    """
    p: PassParams = field(default_factory=PassParams)
    phase: str = "line"            # line | back | pass | done | failed
    tries: int = 0
    note: str = ""
    _started: bool = False

    def fits(self, door: Door) -> bool:
        return door.width >= 2.0 * (self.p.half_width + self.p.margin)

    def end(self, door: Door | None = None) -> float:
        """How far beyond the door line the robot's centre goes: its tail clear of the door, and of the narrow stretch
        behind the door when there is one."""
        return self.p.tail + self.p.beyond + (door.leave if door is not None else 0.0)

    def _steer(self, err: float) -> float:
        w = max(-self.p.w_max, min(self.p.w_max, self.p.k_w * err))
        return math.copysign(max(self.p.w_min, abs(w)), w) if abs(err) > 0.01 else 0.0

    def step(self, pose: tuple, door: Door, room: tuple = (1.0, 1.0)) -> tuple:
        """(v, w) for the robot at pose (x, y, yaw), the door as it is known now (same frame). Advances the phase.
        `room` is side_room(): turned by an angle, the robot's corners swing out by about half a metre times that angle,
        so the angle it may steer by is what the nearer side leaves."""
        p = self.p
        steer = max(0.0, min(p.max_steer, math.asin(max(0.0, min(1.0, (min(room) - 0.02) / 0.5)))))
        s, e = door.coords(pose[:2])
        th = wrap(pose[2] - math.atan2(door.axis[1], door.axis[0]))
        gate = -(p.front + door.enter + p.gate)                # the robot's centre when its nose is `gate` short of the narrow part
        if self.phase == "line":
            if not self._started and abs(th) > p.facing:
                return self._fail(f"not facing the door ({math.degrees(th):+.0f} deg off its axis)")
            if door.blocked:
                return self._fail("something stands in the opening")
            if not self.fits(door):
                return self._fail(f"the opening is {door.width * 100:.0f} cm, the robot needs {200 * (p.half_width + p.margin):.0f}")
            if min(room) < 0.03:                               # no room to steer at all: any turn puts a corner into it
                return self._fail(f"{max(0.0, min(room)) * 100:.0f} cm from something beside it: too close to line up")
            self._started = True
            if s >= gate:
                if abs(e) <= p.line_tol and abs(th) <= p.yaw_tol:
                    self.phase = "pass"
                else:
                    self.tries += 1
                    if self.tries >= p.max_tries:
                        return self._fail(f"could not line up ({e * 100:+.0f} cm, {math.degrees(th):+.1f} deg off the door's axis)")
                    self.phase = "back"
                    return 0.0, 0.0
            else:
                want = max(-steer, min(steer, math.atan2(-e, p.lookahead)))
                err = wrap(want - th)
                if abs(err) > 0.2 and abs(want) < abs(th):     # square up first (only ever towards the axis), then roll
                    return 0.0, self._steer(err)
                return p.v_line * max(0.7, 1.0 - abs(err) / 0.3), self._steer(err)
        if self.phase == "back":
            if s <= -(p.run_up + door.enter + 0.45 * self.tries) or abs(e) > 0.5:
                self.phase = "line"
                return 0.0, 0.0
            return -p.v_line, self._steer(-th)                 # straight back along the axis, the tail leading
        if self.phase == "pass":
            if s >= self.end(door):
                self.phase, self.note = "done", f"through, {abs(e) * 100:.0f} cm off the middle at the end"
                return 0.0, 0.0
            in_door = -p.front - 0.05 - door.enter <= s <= p.tail + door.leave
            if in_door and abs(e) > p.drift_stop:
                return self._fail(f"{e * 100:+.0f} cm off the door's axis inside it")
            if not in_door and s < 0 and (door.blocked or not self.fits(door)):
                return self._fail("the opening closed on the way to it")
            lim = min(0.08, steer)                                         # in the door: a few degrees at most
            want = max(-lim, min(lim, math.atan2(-e, p.lookahead)))
            err = wrap(want - th)
            return p.v * max(0.6, 1.0 - abs(err) / 0.35), self._steer(err)
        return 0.0, 0.0

    def _fail(self, why: str) -> tuple:
        self.phase, self.note = "failed", why
        return 0.0, 0.0


def run_up_for(door: Door, walls: np.ndarray, p: PassParams, shortest: float = 0.6, longest: float = 2.5) -> float:
    """How far before the door line the robot lines up (its centre).

    Its nose a little before the place where the route turns narrow: a door at the end of a neck is lined up for
    before the neck, not in it. Less when something stands where the robot would be (a door off a corridor has the
    opposite wall behind the run-up), never under `shortest`. Walls beside the run-up do not shorten it: whether the
    robot fits between them is for the lidars to say at the door, a map's walls are too fat to judge by."""
    r = min(longest, max(p.run_up, door.enter + p.front + 0.25))
    if not len(walls):
        return r
    d = np.asarray(walls, dtype=float) - door.mid
    s, w = d @ door.axis, d @ door.left
    in_the_way = np.abs(w) <= max(0.1, p.half_width - 0.07)          # the middle of the robot's track
    while r > shortest:
        # the robot's outline with its centre r before the door line: from its tail to a little behind its nose (the
        # door's own walls are ahead of the nose, and are not in the way)
        if not (in_the_way & (s >= -r - p.tail - 0.05) & (s <= -r + min(p.front, r - 0.3))).any():
            break
        r -= 0.05
    return max(shortest, round(r, 2))
