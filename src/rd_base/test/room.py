"""A room for the odometry check's tests: walls as segments, and what a lidar standing in it would measure."""
import math

import numpy as np

# no two walls the same length and nothing symmetric: a scan of it fits itself in one way only
_OUTLINE = [(-3.0, -2.6), (4.2, -2.6), (4.2, 1.1), (2.7, 1.1), (2.7, 3.2), (-1.2, 3.2), (-1.2, 2.3), (-3.0, 2.3)]
_PILLAR = [(1.9, -2.0), (2.4, -2.0), (2.4, -1.6), (1.9, -1.6)]
ROOM = np.array([(a, b) for shape in (_OUTLINE, _PILLAR) for a, b in zip(shape, shape[1:] + shape[:1])], dtype=float)   # (S, 2, 2)


def raycast(origin, directions, room=ROOM) -> np.ndarray:
    """The range along each unit direction (N, 2) from `origin` to the nearest wall (inf where there is none)."""
    o = np.asarray(origin, dtype=float)
    d = np.asarray(directions, dtype=float)[:, None, :]                  # (N, 1, 2)
    p1, e = room[None, :, 0, :], (room[:, 1, :] - room[:, 0, :])[None]    # (1, S, 2)
    cross = lambda a, b: a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]    # noqa: E731
    den = cross(d, e)
    with np.errstate(divide='ignore', invalid='ignore'):
        t = cross(p1 - o, e) / den
        u = cross(p1 - o, d) / den
    t = np.where((np.abs(den) > 1e-12) & (t > 1e-6) & (u >= 0.0) & (u <= 1.0), t, np.inf)
    return t.min(axis=1)


def lidar_ranges(pose, mount, beams=720, fov=2 * math.pi, noise=0.0, rng=None):
    """(ranges, angle_min, angle_increment) of a lidar on a robot at world `pose` (x, y, yaw); `mount` is the lidar's
    4x4 in the base frame (a lidar mounted upside down sweeps the other way round, as the real one does)."""
    x, y, yaw = pose
    angle_min, inc = -fov / 2, fov / beams
    a = angle_min + np.arange(beams) * inc
    in_base = np.c_[np.cos(a), np.sin(a)] @ mount[:2, :2].T
    c, s = math.cos(yaw), math.sin(yaw)
    world = np.array([[c, -s], [s, c]])
    r = raycast(world @ mount[:2, 3] + (x, y), in_base @ world.T)
    if noise:
        r = r + (rng or np.random.default_rng(0)).normal(0.0, noise, len(r))
    return r, angle_min, inc
