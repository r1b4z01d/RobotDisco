"""The tag corrector's maths and consensus window, without ROS."""
import math

import numpy as np

from rd_nav.tag_corrector import (Consensus, Sightings, mat_to_quat, mat_to_xy_yaw, quat_to_mat, steady, teachable,
                                  xy_yaw_to_mat)


def test_quat_roundtrip():
    for yaw in (0.0, 0.7, -2.5, 3.1):
        M = xy_yaw_to_mat(1.0, -2.0, yaw)
        q = mat_to_quat(M[:3, :3])
        assert np.allclose(quat_to_mat(*q), M[:3, :3], atol=1e-9)
        x, y, y2 = mat_to_xy_yaw(M)
        assert (x, y) == (1.0, -2.0) and abs(y2 - yaw) < 1e-9


def test_teach_then_use_recovers_the_base_pose():
    T_map_base = xy_yaw_to_mat(3.0, 1.0, 0.5)
    T_base_tag = xy_yaw_to_mat(1.2, 0.3, -1.3)
    T_map_tag = T_map_base @ T_base_tag                       # teach
    back = T_map_tag @ np.linalg.inv(T_base_tag)              # use
    assert np.allclose(back, T_map_base, atol=1e-12)


def test_consensus_needs_agreement():
    c = Consensus(min_detections=3, window_sec=1.0, spread_xy=0.15, spread_yaw=0.1)
    c.add(0.0, 1, 1.0, 1.0, 0.0)
    c.add(0.1, 1, 1.05, 1.0, 0.02)
    assert c.estimate(0.1) is None                           # too few
    c.add(0.2, 2, 1.0, 1.05, -0.02)
    x, y, yaw = c.estimate(0.2)
    assert abs(x - 1.0167) < 1e-3 and abs(y - 1.0167) < 1e-3 and abs(yaw) < 0.01
    assert c.tags() == [1, 2]
    c.add(0.3, 1, 2.0, 1.0, 0.0)                              # an outlier breaks agreement
    assert c.estimate(0.3) is None
    c.add(2.0, 1, 5.0, 5.0, 1.0)                              # the window expires the old ones
    assert len(c.window) == 1 and c.estimate(2.0) is None


def test_consensus_forgets_a_tag_that_is_no_longer_seen():
    """Three agreeing sightings, then the tag leaves the camera and nothing is added any more: the estimate must go
    with the window. It stayed for good once (2026-11-30) and the robot's pose was reset to it every five seconds."""
    c = Consensus(min_detections=3, window_sec=1.0, spread_xy=0.15, spread_yaw=0.1)
    for t in (10.0, 10.1, 10.2):
        c.add(t, 5, -4.77, 4.11, 2.2)
    assert c.estimate(10.3) is not None
    assert c.estimate(11.0) is not None                      # still inside the window
    assert c.estimate(11.3) is None and c.tags() == []       # a second after the last sighting: gone
    assert c.estimate(300.0) is None


def test_consensus_wraps_yaw():
    c = Consensus(min_detections=2, window_sec=5.0, spread_xy=1.0, spread_yaw=0.2)
    c.add(0.0, 1, 0, 0, math.pi - 0.05)
    c.add(0.1, 1, 0, 0, -math.pi + 0.05)
    _, _, yaw = c.estimate(0.1)
    assert abs(abs(yaw) - math.pi) < 1e-6


def _tag(x, y, z, yaw=0.0):
    """A tag's pose in the robot's frame."""
    M = xy_yaw_to_mat(x, y, yaw)
    M[2, 3] = z
    return M


def test_sightings_keep_the_window_only():
    s = Sightings(window_sec=2.0)
    for i in range(40):                                       # 4 s of frames at 10 a second, tag 4 in every one
        s.frame(i * 0.1)
        s.add(i * 0.1, 4, _tag(1.5, 0.0, 0.4), 1.5)
    s.add(3.9, 9, _tag(3.5, 0.0, 0.4), 3.6, in_range=False)
    by = s.by_tag(3.9)
    assert len(s.frames) == 21 and len(by[4]) == 21 and len(by[9]) == 1 and by[9][0][2] is False
    assert s.by_tag(10.0) == {} and not s.frames              # nothing since: nothing left


def test_steady_is_the_middle_of_the_readings_that_agree():
    rng = np.random.default_rng(1)
    good = [_tag(1.5 + rng.normal(0, 0.005), 0.2 + rng.normal(0, 0.005), 0.4, 0.3 + rng.normal(0, 0.01)) for _ in range(8)]
    flipped = [_tag(1.5, 0.2, 0.4, 0.3 + 0.8), _tag(1.52, 0.2, 0.4, 0.3 - 0.9)]      # the tag's angle read wrong
    M, n, off_m, off_rad = steady(good[:4] + flipped + good[4:])
    assert n == 8
    x, y, yaw = mat_to_xy_yaw(M)
    assert abs(x - 1.5) < 0.01 and abs(y - 0.2) < 0.01 and abs(yaw - 0.3) < 0.02 and abs(M[2, 3] - 0.4) < 1e-9
    assert off_m < 0.05 and 0.8 < off_rad < 1.0               # how far the wild ones were is reported
    assert steady([]) == (None, 0, 0.0, 0.0)


def test_teach_takes_a_steady_tag_and_says_why_not_the_others():
    frames = 30
    by_tag = {
        4: [(_tag(1.5, 0.0, 0.4, 0.01 * (i % 3)), 1.5, True) for i in range(28)],                 # in nearly every frame
        0: [(_tag(1.2, 0.5, 0.3), 1.3, True)],                                                       # one stray frame (a curled tag)
        9: [(_tag(3.5, 0.0, 0.4), 3.6, False) for _ in range(25)],                                   # seen well, too far
        2: [(_tag(2.0, -0.4, 0.4, 0.9 * (i % 2)), 2.1, True) for i in range(20)],                   # its angle flips
    }
    good, why = teachable(by_tag, frames, max_range=3.0)
    assert list(good) == [4]
    T, n, r = good[4]
    assert n == 28 and r == 1.5 and abs(T[0, 3] - 1.5) < 1e-6
    assert len(why) == 3
    assert "tag 0 was found in only 1 of the last 30 camera frames" in why[0]
    assert "tag 2: its sightings do not agree" in why[1] and "52 deg" in why[1]
    assert "tag 9 is 3.6 m from the camera" in why[2]
    # a tag in a fifth of the frames is not enough either, steady as it is
    good, why = teachable({5: [(_tag(1.0, 0.0, 0.4), 1.0, True)] * 6}, frames)
    assert not good and "found in only 6 of the last 30" in why[0]
    assert teachable({}, frames) == ({}, [])
