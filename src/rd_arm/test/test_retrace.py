"""Home the way it came (rd_arm/retrace.py): the trail the arm leaves, and the way back along it."""
import math

import numpy as np
import pytest

from rd_arm.retrace import Trail, dist, few, hand_at, inward, path_length, shortcut, way_home

HOME = [4.010228, -1.322734, -0.822906, -1.143980, 2.198752, -0.787094]


def _drive(trail, *legs, step=0.004, speed=0.25, clock=None):
    """Feed the trail joint states along straight legs at `speed` rad/s, as the arm's joint states would come."""
    clock = clock if clock is not None else [0.0]
    q = np.array(legs[0], dtype=float)
    trail.add(q, clock[0])
    for target in legs[1:]:
        target = np.array(target, dtype=float)
        n = max(2, int(np.max(np.abs(target - q)) / step))
        for t in np.linspace(0.0, 1.0, n)[1:]:
            clock[0] += np.max(np.abs(target - q)) / (n - 1) / speed
            trail.add(q + (target - q) * t, clock[0])
        q = target
    return list(q)


def _a_job():
    """From home out to a place pose, with what a policy does on the way: it reaches, backs off 0.25 rad, reaches again,
    and hunts about at the end."""
    reach = np.array(HOME) + [0.9, 0.5, 0.7, -0.3, 0.1, 0.0]
    back = reach - [0.25, 0.1, 0.2, 0.0, 0.0, 0.0]
    end = reach + [0.15, 0.1, -0.1, 0.2, 0.0, 0.3]
    return [HOME, reach, back, reach, end, end + [0.03, 0, 0, 0, 0, 0], end - [0.02, 0.02, 0, 0, 0, 0], end]


def test_the_trail_starts_at_home_and_follows_the_arm():
    trail = Trail(HOME)
    away = [v + 0.5 for v in HOME]
    trail.add(away)
    assert trail.broken and not trail.points            # it has not been seen at home: nothing is known
    end = _drive(trail, *_a_job())
    assert not trail.broken and dist(trail.points[0], HOME) <= trail.home_tol and trail.usable_from(end)
    assert 80 < len(trail.points) < 400                 # every 0.015 rad of travel, not every joint state
    assert not trail.usable_from([v + 0.2 for v in end])   # the arm is not where the trail ends
    trail.add([v + 1.0 for v in end])                   # the joint states stopped and the arm is somewhere else
    assert trail.broken
    _drive(trail, away, HOME)                           # home again: a fresh trail
    assert not trail.broken and len(trail.points) == 1


def test_the_way_home_is_the_way_it_came_in_a_few_points():
    trail = Trail(HOME)
    end = _drive(trail, *_a_job())
    way, note = way_home(trail, end, v_max=0.5, a_max=1.0)
    assert way is not None and "back the way it came" in note
    t = [w[0] for w in way]
    q = np.array([w[1] for w in way])
    qd = np.array([w[2] for w in way])
    assert 2 <= len(way) <= 6                                               # where it is, at most four waypoints, home
    assert dist(q[0], end) < 1e-9 and dist(q[-1], HOME) < 1e-9 and t[0] == 0.0
    assert all(b > a for a, b in zip(t, t[1:]))
    assert np.allclose(qd[0], 0.0) and np.allclose(qd[-1], 0.0)            # from rest to rest
    speed = np.max(np.abs(np.diff(q, axis=0)), axis=1) / np.diff(t)
    assert speed.max() <= 0.5 * 1.08                                        # no joint faster than asked
    recorded = np.array(trail.points)
    for p in q[1:-1]:                                                       # every waypoint is a place the arm really was
        assert float(np.min(np.max(np.abs(recorded - p), axis=1))) < 0.035
    # the reach, back off, reach again is gone: the way home is shorter than the way out, not much longer than direct
    assert path_length(q) < 0.8 * path_length(recorded) and path_length(q) < 1.25 * dist(end, HOME)
    assert 2.0 < t[-1] < 8.0                                                # about a radian at half a radian a second, from rest to rest


def test_the_last_second_of_the_job_is_not_gone_through_again():
    """The arm reaches out, then in its last second lowers its elbow 0.2 rad and slides 0.2 rad to the side (setting the
    thing down). Gone through again backwards that is: slide back, lift. The way home leaves instead for where the arm
    was a second before the end, in one straight move."""
    out = np.array(HOME) + [0.8, 0.4, 0.0, 0.0, 0.0, 0.0]
    low = out + [0.0, 0.0, 0.2, 0.0, 0.0, 0.0]
    trail, clock = Trail(HOME), [0.0]
    _drive(trail, HOME, out, clock=clock)
    reached = clock[0]
    end = _drive(trail, out, low, low + [0.2, 0.0, 0.0, 0.0, 0.0, 0.0], speed=0.5, clock=clock)
    assert 0.5 < clock[0] - reached < 1.0                                   # that took less than a second
    with_it, _ = way_home(trail, end, skip_seconds=0.0, most=40)
    without, note = way_home(trail, end, skip_seconds=1.0)
    nearest = lambda way, p: min(dist(w[1], p) for w in way[1:])            # noqa: E731
    assert nearest(with_it, low) < 0.04                                     # kept, it goes back through the low corner
    assert nearest(without, low) > 0.08 and "left out" in note              # left out, it does not
    assert dist(without[1][1], out) < 0.1                                   # its first move is to where it was a second before
    assert trail.before_the_end(0.0) == trail.points and len(trail.before_the_end(1.0)) < len(trail.points)
    assert len(Trail(HOME).before_the_end(1.0)) == 0


def test_the_way_home_never_takes_the_hand_further_out_than_it_is():
    """A policy reaches out past the place it ends at: far out first, then back in and across to where the thing goes.
    The way it came, backwards, would go far out again. The way home does not: every waypoint has the hand nearer its
    home position than the one before, starting from where the arm stands."""
    far = np.array(HOME) + [0.6, 1.0, 0.7, 0.0, 0.0, 0.0]                   # the arm stretched well out: the hand 1.2 m from home
    end = np.array(HOME) + [0.3, 0.35, 0.2, 0.0, 0.0, 0.0]                  # where the job ends: 0.44 m from home
    home_tip = hand_at(HOME)
    away = lambda q: float(np.linalg.norm(hand_at(q) - home_tip))           # noqa: E731
    assert away(far) > away(end) + 0.15 > 0.3                               # (the test's own premise)
    trail = Trail(HOME)
    _drive(trail, HOME, far, end)
    q_now = list(end)
    out_again, _ = way_home(trail, q_now, skip_seconds=0.0, nearer_only=False, most=40)
    assert max(away(w[1]) for w in out_again) > away(q_now) + 0.1           # the plain way back goes out there again
    way, note = way_home(trail, q_now, skip_seconds=0.0)
    assert way is not None
    d = [away(w[1]) for w in way]
    assert all(b < a for a, b in zip(d, d[1:])), d                          # only ever nearer
    assert d[0] == pytest.approx(away(q_now)) and d[-1] == pytest.approx(0.0, abs=1e-9)
    # the helper by itself: the ends stay, what is further out goes
    kept = inward([list(end), list(far), list(np.array(HOME) + [0.1, 0.05, 0, 0, 0, 0]), HOME], HOME)
    assert len(kept) == 3 and dist(kept[0], end) < 1e-9 and dist(kept[-1], HOME) < 1e-9
    assert np.linalg.norm(hand_at([0.0, -math.pi / 2, 0.0, -math.pi / 2, 0.0, 0.0], hand=0.0) - [0.0, -0.2329, 1.0794]) < 0.002   # the arm straight up


def test_a_path_is_boiled_down_to_where_it_bends():
    a, corner, b = np.zeros(6), np.array([1.0, 0, 0, 0, 0, 0]), np.array([1.0, 0.8, 0, 0, 0, 0])
    bent = [list(p) for p in np.vstack([np.linspace(a, corner, 50), np.linspace(corner, b, 40)[1:]])]
    pts, strayed = few(bent, most=4)
    assert len(pts) == 3 and dist(pts[1], corner) < 0.03 and strayed <= 0.03      # its two ends and the corner
    straight, _ = few([list(p) for p in np.linspace(a, b, 80)], most=4)
    assert len(straight) == 2
    wiggly = [[x, 0.05 * np.sin(12 * x), 0, 0, 0, 0] for x in np.linspace(0, 2, 200)]
    pts, strayed = few(wiggly, most=4)
    assert len(pts) <= 6 and strayed > 0.02                                 # too many bends for four points: it gives some up


def test_a_detour_is_kept_and_a_loop_is_cut():
    a, b = np.zeros(6), np.array([1.0, 0, 0, 0, 0, 0])
    around = np.array([0.5, 0.4, 0, 0, 0, 0])                               # the arm went round something
    cut = shortcut([list(p) for p in np.vstack([np.linspace(a, around, 40), np.linspace(around, b, 40)])], tube=0.03)
    assert max(p[1] for p in cut) > 0.35                                    # still round it
    there_and_back = np.vstack([np.linspace(a, b, 60), np.linspace(b, b * 0.6, 30), np.linspace(b * 0.6, b * 1.2, 40)])
    cut = shortcut([list(p) for p in there_and_back], tube=0.03)
    assert path_length(cut) < 1.25 and path_length(there_and_back) > 1.9   # straight through


def test_no_way_home_without_a_trail_worth_following():
    trail = Trail(HOME)
    assert way_home(trail, HOME)[0] is None                                 # never seen at home
    end = _drive(trail, *_a_job())
    assert way_home(trail, [v + 0.3 for v in end])[0] is None               # the arm is somewhere else
    wander = Trail(HOME)                                                    # teleoperated all over the place, ending near home
    end = _drive(wander, HOME, [v + 1.2 for v in HOME], [v - 0.9 for v in HOME], [HOME[0] + 1.0] + HOME[1:], [v + 0.15 for v in HOME])
    way, why = way_home(wander, end)
    assert way is None and "times a direct move" in why
