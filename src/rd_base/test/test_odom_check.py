"""The odometry check's arithmetic and its scan matching (rd_base/odom_check.py), without ROS."""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from room import lidar_ranges  # noqa: E402

from rd_base.odom_check import (MULTIPLIERS, chain_to, load_multipliers, match_scans, save_multipliers, scan_points,  # noqa: E402
                                spin_proposal, straight_proposal, to_base, transform_matrix)

LEFT, RIGHT, SEP = MULTIPLIERS
ONES = {k: 1.0 for k in MULTIPLIERS}


def _view(pose, mount=np.eye(4), seed=0, **kw):
    r, a0, inc = lidar_ranges(pose, mount, noise=0.005, rng=np.random.default_rng(seed), **kw)
    return to_base(scan_points(r, a0, inc), mount)


def test_scan_points_leaves_out_what_is_not_a_wall():
    pts = scan_points([1.0, float('inf'), float('nan'), 0.1, 20.0, 2.0], 0.0, math.pi / 2)
    assert pts.shape == (2, 2)
    assert pts[0] == pytest.approx([1.0, 0.0]) and pts[1] == pytest.approx([0.0, 2.0], abs=1e-9)   # the last beam is at 450 degrees


def test_a_lidar_is_laid_in_the_base_frame():
    back = transform_matrix((-0.3, 0.0, 0.2), (0.0, 0.0, 1.0, 0.0))            # behind the centre, looking back
    assert to_base(np.array([[1.0, 0.0], [0.0, 1.0]]), back) == pytest.approx(np.array([[-1.3, 0.0], [-0.3, -1.0]]))
    upside_down = transform_matrix((0.2, 0.0, 0.1), (1.0, 0.0, 0.0, 0.0))      # rolled half a turn: left and right swap
    assert to_base(np.array([[1.0, 0.5]]), upside_down) == pytest.approx(np.array([[1.2, -0.5]]))
    frames = {'lidar': ('bracket', back), 'bracket': ('base_link', transform_matrix((0.1, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)))}
    assert chain_to(frames, 'lidar')[:2, 3] == pytest.approx([-0.2, 0.0])
    assert chain_to(frames, 'nowhere') is None and chain_to({'a': ('b', back), 'b': ('a', back)}, 'a') is None


@pytest.mark.parametrize('pose', [(1.02, 0.017, math.radians(1.96)), (-1.5, -0.03, math.radians(-3.0)), (2.4, 0.05, math.radians(4.0))])
def test_a_straight_run_is_recovered_from_two_scans(pose):
    """Both lidars (one in front, one behind looking back) see the room before and after: the match gives the move back."""
    odom = (round(pose[0] / 1.02, 2), 0.0, 0.0)                               # what the wheels would say: 2 % short, no drift
    for mount in (transform_matrix((0.21, 0.02, 0.14), (0.0, 0.0, 0.026, 0.9997)), transform_matrix((-0.3, 0.0, 0.2), (0.0, 0.0, 1.0, 0.0))):
        m = match_scans(_view((0.0, 0.0, 0.0), mount, 1), _view(pose, mount, 2), guess=odom,
                        span=(max(0.12, 0.12 * abs(odom[0])), 0.15, math.radians(8.0)))
        assert m['x'] == pytest.approx(pose[0], abs=0.01) and m['y'] == pytest.approx(pose[1], abs=0.01)
        assert math.degrees(m['yaw']) == pytest.approx(math.degrees(pose[2]), abs=0.2)
        assert m['quality'] > 0.6


@pytest.mark.parametrize('left_over', [-11.0, 0.4, 7.0, 40.0])
def test_a_spin_is_recovered_from_two_scans(left_over):
    """After whole turns the two scans differ by what the odometry got wrong; a 240 degree lidar is enough."""
    mount = transform_matrix((0.21, 0.02, 0.14), (0.0, 0.0, 0.026, 0.9997))
    before = _view((0.0, 0.0, 0.0), mount, 1, beams=683, fov=math.radians(240))
    after = _view((0.01, -0.01, math.radians(left_over)), mount, 2, beams=683, fov=math.radians(240))
    m = match_scans(before, after, guess=(0.0, 0.0, 0.0), span=(0.0, 0.0, math.radians(45.0)), tol=0.08)
    assert math.degrees(m['yaw']) == pytest.approx(left_over, abs=0.2)
    assert math.hypot(m['x'] - 0.01, m['y'] + 0.01) < 0.01 and m['quality'] > 0.5


def test_a_scan_of_another_room_is_a_weak_match():
    other = scan_points(np.full(720, 2.0), -math.pi, 2 * math.pi / 720)      # a round room
    assert match_scans(_view((0.0, 0.0, 0.0)), other, span=(0.0, 0.0, math.radians(20.0)))['quality'] < 0.3
    assert match_scans(np.zeros((5, 2)), other)['quality'] == 0.0


def test_straight_run_scales_both_wheels_and_a_drift_splits_them():
    p = straight_proposal(2.0, 1.96, None, 0.0, 0.563, ONES)
    assert p[LEFT] == pytest.approx(0.98) and p[RIGHT] == pytest.approx(0.98)
    # wheels really 1 % and 3 % larger than believed, 0.6 m apart: 2 m by odometry is 2.04 m and a turn to the left
    drift = (1.03 - 1.01) * 2.0 / 0.6
    p = straight_proposal(2.0, 2.04, drift, 0.0, 0.6, ONES)
    assert p[LEFT] == pytest.approx(1.01, abs=1e-4) and p[RIGHT] == pytest.approx(1.03, abs=1e-4)
    # the same wheels driven backwards turn the robot the other way, and give the same answer
    p = straight_proposal(-2.0, -2.04, -drift, 0.0, 0.6, ONES)
    assert p[LEFT] == pytest.approx(1.01, abs=1e-4) and p[RIGHT] == pytest.approx(1.03, abs=1e-4)
    # a drift the odometry saw itself is not a wheel size error; and a correction stacks on what is already set
    assert straight_proposal(2.0, 2.0, 0.05, 0.05, 0.6, ONES)[LEFT] == pytest.approx(1.0)
    assert straight_proposal(2.0, 2.02, None, 0.0, 0.6, {**ONES, LEFT: 1.01, RIGHT: 1.03})[RIGHT] == pytest.approx(1.03 * 1.01, abs=1e-4)


def test_spin_gives_the_wheel_separation():
    # the odometry counted two turns, the robot made 700 degrees: the wheels are further apart than believed
    assert spin_proposal(math.radians(720), math.radians(700), ONES)[SEP] == pytest.approx(720 / 700, abs=1e-4)
    assert spin_proposal(math.radians(-720), math.radians(-740), {**ONES, SEP: 1.02})[SEP] == pytest.approx(1.02 * 720 / 740, abs=1e-4)


def test_the_calibration_file(tmp_path):
    path = str(tmp_path / 'data' / 'odom_calibration.yaml')
    assert load_multipliers(path) == ONES                                     # no file yet: nothing is corrected
    save_multipliers(path, {LEFT: 1.0123, RIGHT: 0.9987, SEP: 1.0345}, 'a note')
    assert load_multipliers(path) == {LEFT: 1.0123, RIGHT: 0.9987, SEP: 1.0345}
    open(path, 'w').write('not: [valid')
    assert load_multipliers(path) == ONES
