"""Home the way it came (rd_arm/retrace.py): the trail the arm leaves, and the way back along it."""
import numpy as np

from rd_arm.retrace import Trail, dist, path_length, shortcut, way_home

HOME = [4.010228, -1.322734, -0.822906, -1.143980, 2.198752, -0.787094]


def _drive(trail, *legs, step=0.004):
    """Feed the trail joint states along straight legs, as the arm's joint states would come."""
    q = np.array(legs[0], dtype=float)
    trail.add(q)
    for target in legs[1:]:
        target = np.array(target, dtype=float)
        n = max(2, int(np.max(np.abs(target - q)) / step))
        for t in np.linspace(0.0, 1.0, n)[1:]:
            trail.add(q + (target - q) * t)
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


def test_the_way_home_is_the_way_it_came_without_the_dithering():
    trail = Trail(HOME)
    end = _drive(trail, *_a_job())
    way, note = way_home(trail, end, v_max=0.5, a_max=1.0)
    assert way is not None and "back the way it came" in note
    t = [w[0] for w in way]
    q = np.array([w[1] for w in way])
    qd = np.array([w[2] for w in way])
    assert dist(q[0], end) < 1e-9 and dist(q[-1], HOME) < 1e-9 and t[0] == 0.0
    assert all(b > a for a, b in zip(t, t[1:]))
    assert np.allclose(qd[0], 0.0) and np.allclose(qd[-1], 0.0)            # from rest to rest
    speed = np.max(np.abs(np.diff(q, axis=0)), axis=1) / np.diff(t)
    assert speed.max() <= 0.5 * 1.08                                        # no joint faster than asked
    recorded = np.array(trail.points)
    off = [float(np.min(np.max(np.abs(recorded - p), axis=1))) for p in q]
    assert max(off) < 0.045                                                 # it never leaves what the arm really did
    # the reach, back off, reach again is gone: the way home is shorter than the way out, not much longer than direct
    assert path_length(q) < 0.8 * path_length(recorded) and path_length(q) < 1.25 * dist(end, HOME)
    assert 2.0 < t[-1] < 8.0                                                # about a radian at half a radian a second, from rest to rest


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
