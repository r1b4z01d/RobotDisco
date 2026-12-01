"""A wall with a door in it, for the door pass's tests: the map cells a SLAM run would leave, what a lidar on the
robot sees of it, and whether the robot's outline touches it."""
import math

import numpy as np

FOOTPRINT = np.array([[0.32, 0.32], [0.45, 0.25], [0.45, -0.25], [0.32, -0.32], [-0.45, -0.32], [-0.45, -0.1], [-0.6, -0.1],
                      [-0.6, 0.1], [-0.45, 0.1], [-0.45, 0.32]])


def wall_with_door(opening=0.81, angle_deg=25.0, thick=0.12, length=3.0, obstacle=None):
    """Segments (S, 2, 2) of a wall through the origin whose normal (the way through the door) points `angle_deg`
    from +x: two slabs with `opening` between them, and optionally a small box standing at `obstacle` (door frame)."""
    a = math.radians(angle_deg)
    axis, left = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    segs = []
    for side in (1.0, -1.0):
        c0, c1 = left * side * opening / 2, left * side * (opening / 2 + length)
        f, b = -axis * thick / 2, axis * thick / 2
        corners = [c0 + f, c1 + f, c1 + b, c0 + b]
        segs += [(corners[i], corners[(i + 1) % 4]) for i in range(4)]
    if obstacle is not None:
        o = axis * obstacle[0] + left * obstacle[1]
        box = [o + np.array(d) * 0.06 for d in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        segs += [(box[i], box[(i + 1) % 4]) for i in range(4)]
    return np.array(segs, dtype=float), axis, left


def map_cells(segs, cell=0.05, fat=0.05):
    """Centres of the cells a map would mark for these walls: every cell within `fat` of a wall face (a SLAM map's
    walls are two or three cells thick)."""
    lo, hi = segs.reshape(-1, 2).min(0) - 0.5, segs.reshape(-1, 2).max(0) + 0.5
    xs, ys = np.arange(lo[0], hi[0], cell) + cell / 2, np.arange(lo[1], hi[1], cell) + cell / 2
    gx, gy = np.meshgrid(xs, ys)
    pts = np.c_[gx.ravel(), gy.ravel()]
    near = np.zeros(len(pts), bool)
    for p1, p2 in segs:
        e = p2 - p1
        t = np.clip(((pts - p1) @ e) / (e @ e), 0.0, 1.0)
        near |= np.linalg.norm(pts - (p1 + t[:, None] * e), axis=1) <= fat
    return pts[near]


def raycast(origin, directions, segs):
    o = np.asarray(origin, dtype=float)
    d = np.asarray(directions, dtype=float)[:, None, :]
    p1, e = segs[None, :, 0, :], (segs[:, 1, :] - segs[:, 0, :])[None]
    cross = lambda a, b: a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]    # noqa: E731
    den = cross(d, e)
    with np.errstate(divide='ignore', invalid='ignore'):
        t = cross(p1 - o, e) / den
        u = cross(p1 - o, d) / den
    t = np.where((np.abs(den) > 1e-12) & (t > 1e-6) & (u >= 0.0) & (u <= 1.0), t, np.inf)
    return t.min(axis=1)


LIDARS = (  # (x, y, yaw) on the robot, field of view, beams, blind cone ahead: the front Hokuyo and the back S2E
    ((0.21, 0.02, 0.026), math.radians(240), 683, 0.0),
    ((-0.52, 0.0, 0.0), 2 * math.pi, 1440, math.radians(40)),
)


def scan(pose, segs, rng, noise=0.005, max_range=6.0):
    """What both lidars return, as points in the world frame."""
    x, y, yaw = pose
    out = []
    for (lx, ly, lyaw), fov, beams, blind in LIDARS:
        a = -fov / 2 + np.arange(beams) * fov / beams
        if blind:
            a = a[np.abs(a) > blind]
        ox, oy = x + lx * math.cos(yaw) - ly * math.sin(yaw), y + lx * math.sin(yaw) + ly * math.cos(yaw)
        d = np.c_[np.cos(a + yaw + lyaw), np.sin(a + yaw + lyaw)]
        r = raycast((ox, oy), d, segs) + rng.normal(0.0, noise, len(a))
        ok = np.isfinite(r) & (r < max_range) & (r > 0.05)
        out.append(np.c_[ox + r[ok] * d[ok, 0], oy + r[ok] * d[ok, 1]])
    return np.vstack(out)


def clearance(pose, segs):
    """The least distance between the robot's outline and any wall face; negative when they cross."""
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    poly = FOOTPRINT @ np.array([[c, -s], [s, c]]).T + (x, y)
    edges = [(poly[i], poly[(i + 1) % len(poly)]) for i in range(len(poly))]

    def seg_dist(a1, a2, b1, b2):
        def pt(p, q1, q2):
            e = q2 - q1
            t = np.clip(((p - q1) @ e) / (e @ e), 0.0, 1.0)
            return float(np.linalg.norm(p - (q1 + t * e)))
        d1, d2 = a2 - a1, b2 - b1
        den = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(den) > 1e-12:
            t = ((b1[0] - a1[0]) * d2[1] - (b1[1] - a1[1]) * d2[0]) / den
            u = ((b1[0] - a1[0]) * d1[1] - (b1[1] - a1[1]) * d1[0]) / den
            if 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0:
                return -1.0
        return min(pt(a1, b1, b2), pt(a2, b1, b2), pt(b1, a1, a2), pt(b2, a1, a2))
    return min(seg_dist(a1, a2, b1, b2) for a1, a2 in edges for b1, b2 in segs)
