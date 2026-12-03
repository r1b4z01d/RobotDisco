"""A landmark's taught view: what the back lidar saw with the robot standing exactly where it should.

The map pose a Go ends on is AMCL's estimate, good to several centimetres on a good day, and a landmark saved from it
carries that day's error with it. A policy trained from one spot wants the robot at that spot (the bookshelf picks of
2026-12-02: 8 cm nearer the wall behind than where they work, and "too close"). So a landmark can carry a view: the
back lidar's points, in the robot's own frame, recorded with the robot standing right ("it is at a good distance now").
On arrival the lidar's scan is laid over the view, and how it has to be moved to fit is where the robot stands
relative to the taught spot: so far ahead of it or behind, so far to one side, turned by so much. That does not pass
through the map at all; the walls and furniture around the landmark are the reference.

    reference(scans)        the steady part of a few scans, thinned: the view that is saved
    match(view, scan, ...)  the robot's pose in the view's frame (x ahead, y left, yaw), and how well the scan fits
    clear_behind(scan)      free distance behind the robot's rear edge: what a move backwards is checked against
    save / load             <landmarks dir>/views/<landmark id>.npz (the home's geometry: it stays on the robot)

The fit is a trimmed point-to-line ICP: each scan point is pulled towards the line through the two view points nearest
to it, pairs further apart than a shrinking reach are left out (a person standing there, a chair that moved), and the
rigid move that best serves the rest is applied, until it stops changing. Started from where AMCL has the robot, which
is right to a hand's width.

Pure (numpy, scipy's k-d tree). All points are (N, 2) arrays in metres in a base_footprint frame.
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

# the footprint's rear (nav2.yaml): the body ends at -0.45 m, the tail with the back lidar on it at -0.6 m
REAR, TAIL, TAIL_HALF, HALF_WIDTH = -0.45, -0.6, 0.1, 0.32


def thin(points, cell: float = 0.03) -> np.ndarray:
    """One point (their mean) per `cell`-sized square that has any: a wall counts by its length, not by how many beams
    happened to land on it."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(pts) == 0:
        return pts
    keys = np.floor(pts / cell).astype(np.int64)
    _, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    out = np.zeros((len(counts), 2))
    np.add.at(out, inv, pts)
    return out / counts[:, None]


def reference(scans, cell: float = 0.03, share: float = 0.5, max_range: float = 8.0) -> np.ndarray:
    """The view to save from a few scans taken standing still: the squares hit in at least `share` of the scans (what
    stays put: a wall, furniture; not somebody walking past), one point each."""
    scans = [np.asarray(s, dtype=np.float64).reshape(-1, 2) for s in scans if len(s)]
    if not scans:
        return np.zeros((0, 2))
    hits: dict = {}
    for s in scans:
        s = s[np.hypot(s[:, 0], s[:, 1]) <= max_range]
        keys = np.floor(s / cell).astype(np.int64)
        for k in {(int(a), int(b)) for a, b in keys}:
            hits[k] = hits.get(k, 0) + 1
    keep = {k for k, n in hits.items() if n >= max(1, math.ceil(share * len(scans)))}
    allp = np.concatenate(scans)
    allp = allp[np.hypot(allp[:, 0], allp[:, 1]) <= max_range]
    keys = np.floor(allp / cell).astype(np.int64)
    mask = np.fromiter(((int(a), int(b)) in keep for a, b in keys), dtype=bool, count=len(keys))
    return thin(allp[mask], cell)


@dataclass
class Match:
    x: float            # m: the robot ahead (+) of the taught spot or behind it (-), along the taught heading
    y: float            # m: to its left (+) or right (-)
    yaw: float          # rad: turned left (+) of the taught heading
    fit: float          # 0..1: the share of the scan lying on the view once moved (within `near`)
    rms: float          # m: how far those lie from it
    n: int              # scan points used

    @property
    def good(self) -> bool:
        """Enough of the scan lies on the view to believe the pose: half of it, a hundred points at least."""
        return self.fit >= 0.5 and self.n * self.fit >= 100 and self.rms <= 0.03


def _move(points: np.ndarray, x: float, y: float, yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return points @ np.array([[c, s], [-s, c]]) + np.array([x, y])


def _rigid(src: np.ndarray, dst: np.ndarray) -> tuple:
    """(yaw, tx, ty) of the rigid move taking src onto dst in the least-squares sense."""
    ms, md = src.mean(axis=0), dst.mean(axis=0)
    a, b = src - ms, dst - md
    yaw = math.atan2(float(np.sum(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])), float(np.sum(a[:, 0] * b[:, 0] + a[:, 1] * b[:, 1])))
    c, s = math.cos(yaw), math.sin(yaw)
    return yaw, float(md[0] - (c * ms[0] - s * ms[1])), float(md[1] - (s * ms[0] + c * ms[1]))


def match(view, scan, guess: tuple = (0.0, 0.0, 0.0), reach: float = 0.3, near: float = 0.05, iters: int = 60,
          cell: float = 0.03, max_range: float = 8.0) -> Match:
    """Where the robot that took `scan` stands in the frame `view` was taught in. `guess` is where it is thought to
    stand (x, y, yaw in that frame); points further than `reach` from the view at the start cannot be paired."""
    from scipy.spatial import cKDTree
    ref = np.asarray(view, dtype=np.float64).reshape(-1, 2)
    cur = np.asarray(scan, dtype=np.float64).reshape(-1, 2)
    cur = thin(cur[np.hypot(cur[:, 0], cur[:, 1]) <= max_range], cell)
    x, y, yaw = (float(v) for v in guess)
    if len(ref) < 20 or len(cur) < 20:
        return Match(x, y, yaw, 0.0, float("inf"), len(cur))
    tree = cKDTree(ref)
    for i in range(iters):
        moved = _move(cur, x, y, yaw)
        d, idx = tree.query(moved, k=2)
        limit = max(2.0 * near, reach * (0.75 ** i))              # the reach closes in as the fit does
        ok = d[:, 0] <= limit
        if int(ok.sum()) < 20:
            break
        p, q1, q2 = moved[ok], ref[idx[ok, 0]], ref[idx[ok, 1]]
        seg = q2 - q1
        length = np.hypot(seg[:, 0], seg[:, 1])
        along = np.where(length <= 3.0 * cell, np.sum((p - q1) * seg, axis=1) / np.maximum(length ** 2, 1e-12), 0.0)
        target = q1 + np.clip(along, -0.5, 1.5)[:, None] * seg     # the foot on the line through the two nearest
        dyaw, tx, ty = _rigid(p, target)
        c, s = math.cos(dyaw), math.sin(dyaw)
        x, y, yaw = c * x - s * y + tx, s * x + c * y + ty, yaw + dyaw
        if abs(dyaw) < 1e-5 and math.hypot(tx, ty) < 1e-5:
            break
    d, _ = tree.query(_move(cur, x, y, yaw), k=1)
    on = d <= near
    rms = float(np.sqrt(np.mean(d[on] ** 2))) if on.any() else float("inf")
    return Match(x, y, math.atan2(math.sin(yaw), math.cos(yaw)), float(on.mean()), rms, len(cur))


def clear_behind(scan, margin_side: float = 0.05, reach: float = 3.0) -> float:
    """Free distance (m) behind the robot's rear edge, over its own width and a little more: how far it could back up
    before touching the nearest thing the back lidar sees. `reach` when it sees nothing there."""
    pts = np.asarray(scan, dtype=np.float64).reshape(-1, 2)
    if len(pts) == 0:
        return reach
    x, y = pts[:, 0], np.abs(pts[:, 1])
    edge = np.where(y <= TAIL_HALF + margin_side, TAIL, REAR)       # the tail sticks out in the middle
    behind = (y <= HALF_WIDTH + margin_side) & (x < edge + 0.02)
    return float(min(reach, np.min(edge[behind] - x[behind]))) if behind.any() else reach


def compose(a: tuple, b: tuple) -> tuple:
    """The pose b (given in the frame of pose a) in a's own parent frame."""
    c, s = math.cos(a[2]), math.sin(a[2])
    return (a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], math.atan2(math.sin(a[2] + b[2]), math.cos(a[2] + b[2])))


def between(a: tuple, b: tuple) -> tuple:
    """The pose b as seen from pose a (both in one frame): the inverse of compose."""
    c, s = math.cos(a[2]), math.sin(a[2])
    dx, dy = b[0] - a[0], b[1] - a[1]
    return (c * dx + s * dy, -s * dx + c * dy, math.atan2(math.sin(b[2] - a[2]), math.cos(b[2] - a[2])))


# ---- files
def view_file(landmarks_dir: Path | str, landmark_id: str) -> Path:
    return Path(landmarks_dir) / "views" / f"{landmark_id}.npz"


def save(landmarks_dir: Path | str, landmark_id: str, points, pose: tuple, source: str = "") -> Path:
    """The view for a landmark: its points and the map pose the robot was thought to have when it was taught."""
    f = view_file(landmarks_dir, landmark_id)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f.stem + ".tmp.npz")
    np.savez_compressed(tmp, points=np.asarray(points, dtype=np.float32).reshape(-1, 2), pose=np.asarray(pose, dtype=np.float64),
                        stamp=np.float64(time.time()), source=np.str_(source))
    os.replace(tmp, f)
    return f


def load(landmarks_dir: Path | str, landmark_id: str) -> Optional[dict]:
    """{points, pose, stamp} or None when the landmark has no view (or the file cannot be read)."""
    f = view_file(landmarks_dir, landmark_id)
    try:
        with np.load(f) as d:
            return {"points": d["points"].astype(np.float64), "pose": tuple(float(v) for v in d["pose"]), "stamp": float(d["stamp"])}
    except (OSError, KeyError, ValueError):
        return None


def forget(landmarks_dir: Path | str, landmark_id: str) -> bool:
    try:
        view_file(landmarks_dir, landmark_id).unlink()
        return True
    except OSError:
        return False
