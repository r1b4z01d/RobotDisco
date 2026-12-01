"""The door pass (rd_nav/door_pass.py) without ROS: finding a door on a route, seeing its jambs in a scan, and a
simulated robot taken through it from wherever the navigation left it."""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from door_world import clearance, map_cells, scan, wall_with_door  # noqa: E402

from rd_nav.door_pass import Door, DoorPass, PassParams, blend, find_doors, measure_door, run_up_that_fits  # noqa: E402


def _route(axis, left, skew_deg=8.0, before=2.5, after=2.5):
    """A planner's line through the door: a few degrees off square, as they come."""
    k = math.radians(skew_deg)
    d = axis * math.cos(k) + left * math.sin(k)
    return np.array([-d * before + left * 0.6, -d * 1.2, d * 0.0, d * 1.0, d * after - left * 0.8])


@pytest.mark.parametrize('angle', [0.0, 25.0, 79.0, -140.0])
def test_a_door_on_the_route_is_found(angle):
    segs, axis, left = wall_with_door(opening=0.81, angle_deg=angle)
    doors = find_doors(_route(axis, left), map_cells(segs))
    assert len(doors) == 1
    d = doors[0]
    assert abs(d.mid @ left) < 0.06 and abs(d.mid @ axis) < 0.15          # the middle of the opening (the wall is 12 cm thick)
    assert math.degrees(math.acos(min(1.0, d.axis @ axis))) < 12.0        # through it, the way the route goes
    assert 0.55 < d.width < 0.80                                          # narrower than the real 81 cm: fat map walls
    assert 2.0 < d.along < 3.2


def test_open_floor_and_a_wall_alongside_are_not_doors():
    segs, axis, left = wall_with_door(opening=0.81, angle_deg=0.0)
    cells = map_cells(segs)
    beside = np.array([[-0.45, -3.0], [-0.45, 3.0]])                      # 40 cm from the wall, along it: one side only
    assert find_doors(beside, cells) == []
    wide, axis, left = wall_with_door(opening=1.6, angle_deg=0.0)
    assert find_doors(_route(axis, left), map_cells(wide)) == []
    assert find_doors(np.array([[0.0, 0.0]]), cells) == [] and find_doors(_route(axis, left), np.zeros((0, 2))) == []


@pytest.mark.parametrize('angle,off,skew', [(25.0, 0.10, 6.0), (-60.0, -0.08, -8.0), (170.0, 0.0, 10.0)])
def test_the_jambs_are_seen_in_a_scan(angle, off, skew):
    """From the run-up, with the door guessed 10 cm to one side and several degrees off, the scan gives it back."""
    segs, axis, left = wall_with_door(opening=0.81, angle_deg=angle)
    rng = np.random.default_rng(3)
    pose = tuple(-axis * 1.0 + left * 0.15) + (math.radians(angle + 9.0),)
    k = math.radians(skew)
    guess = Door(mid=left * off, axis=axis * math.cos(k) + left * math.sin(k), width=0.6)
    seen = measure_door(scan(pose, segs, rng), guess)
    assert seen is not None and not seen.blocked and seen.squared
    assert np.linalg.norm(seen.mid - (seen.mid @ axis) * axis) < 0.02       # its middle, across the opening
    assert seen.width == pytest.approx(0.81, abs=0.03)
    assert math.degrees(math.acos(min(1.0, seen.axis @ axis))) < 1.5       # square to the wall
    # something standing in the opening is seen as that, and a wall with no door in it is no door
    blocked, _, _ = wall_with_door(opening=0.81, angle_deg=angle, obstacle=(0.0, 0.05))
    assert measure_door(scan(pose, blocked, rng), guess).blocked
    solid = measure_door(scan(pose, segs, rng), Door(mid=left * 2.0, axis=axis, width=0.6))     # 2 m along the wall
    assert solid is None or (solid.blocked and not DoorPass().fits(solid))


def _drive(segs, axis, left, start, guess, steps=4000, seed=0, params=None, opening=0.81):
    """A robot taken through by DoorPass on what its lidars see; the odometry frame is the world here.
    Returns (pass, least clearance to the walls, worst sideways error and heading error while in the door)."""
    rng = np.random.default_rng(seed)
    dp = DoorPass(params or PassParams())
    truth = Door(mid=np.zeros(2), axis=axis, width=opening)
    x, y, yaw = start
    door, v, w = guess, 0.0, 0.0
    least, worst_e, worst_th = 9.0, 0.0, 0.0
    for i in range(steps):
        s, e = truth.coords((x, y))
        if i % 2 == 0 and s < -0.15:                                    # 10 Hz, while the jambs are ahead
            seen = measure_door(scan((x, y, yaw), segs, rng), door)
            if seen is not None:
                door = seen if i == 0 else blend(door, seen)
        cv, cw = dp.step((x, y, yaw), door)
        if dp.phase in ('done', 'failed'):
            break
        v += max(-0.025, min(0.025, cv - v))                           # the base does not jump to a speed
        w += max(-0.08, min(0.08, cw - w))
        x, y, yaw = x + v * math.cos(yaw) * 0.05, y + v * math.sin(yaw) * 0.05, yaw + w * 0.05 + rng.normal(0.0, 0.0005)
        least = min(least, clearance((x, y, yaw), segs))
        s, e = truth.coords((x, y))
        if -0.5 <= s <= 0.65:
            worst_e = max(worst_e, abs(e))
            worst_th = max(worst_th, abs(math.atan2(math.sin(yaw - math.atan2(axis[1], axis[0])), math.cos(yaw - math.atan2(axis[1], axis[0])))))
    return dp, least, worst_e, worst_th


@pytest.mark.parametrize('angle,side,turn,guess_off,guess_skew', [
    (25.0, 0.22, 14.0, 0.10, 6.0),        # where Nav2 may leave it: 22 cm to one side, 14 degrees round, the door misjudged
    (25.0, -0.25, -12.0, -0.08, -8.0),
    (-110.0, 0.0, 0.0, 0.0, 0.0),
    (79.0, 0.15, -170.0, 0.05, 4.0),      # arrived facing the wrong way
])
def test_the_robot_goes_through_square_and_centred(angle, side, turn, guess_off, guess_skew):
    segs, axis, left = wall_with_door(opening=0.81, angle_deg=angle)
    start = tuple(-axis * 1.05 + left * side) + (math.radians(angle + turn),)
    k = math.radians(guess_skew)
    guess = Door(mid=left * guess_off, axis=axis * math.cos(k) + left * math.sin(k), width=0.62)
    dp, least, worst_e, worst_th = _drive(segs, axis, left, start, guess)
    assert dp.phase == 'done', dp.note
    assert least > 0.03, f'came within {least * 100:.1f} cm of the door'       # 8.5 cm a side is all there is
    assert worst_e < 0.03 and math.degrees(worst_th) < 2.5


def test_a_door_too_narrow_or_blocked_is_left_alone():
    segs, axis, left = wall_with_door(opening=0.66, angle_deg=10.0)
    start = tuple(-axis * 1.0) + (math.radians(10.0),)
    dp, least, _, _ = _drive(segs, axis, left, start, Door(mid=np.zeros(2), axis=axis, width=0.6), opening=0.66)
    assert dp.phase == 'failed' and '66 cm' in dp.note and least > 0.2          # it never went near
    segs, axis, left = wall_with_door(opening=0.81, angle_deg=10.0, obstacle=(0.0, -0.02))
    dp, least, _, _ = _drive(segs, axis, left, start, Door(mid=np.zeros(2), axis=axis, width=0.6))
    assert dp.phase == 'failed' and 'stands in the opening' in dp.note and least > 0.2


def test_the_run_up_shortens_before_a_wall_behind_it():
    segs, axis, left = wall_with_door(opening=0.81, angle_deg=0.0)
    cells = map_cells(segs)
    door, p = Door(mid=np.zeros(2), axis=axis, width=0.7), PassParams()
    assert run_up_that_fits(door, cells, p) == pytest.approx(1.0)
    behind = np.c_[np.full(60, -1.45), np.linspace(-1.5, 1.5, 60)]            # a corridor wall 1.45 m in front of the door
    r = run_up_that_fits(door, np.vstack([cells, behind]), p)
    assert 0.6 <= r < 0.85                                                    # its tail (0.6 m) has to stay off that wall
    # walls close beside the run-up (the robot comes down a corridor to the door) do not shorten it
    sides = np.vstack([np.c_[np.linspace(-2.5, -0.2, 50), np.full(50, s_)] for s_ in (0.55, -0.55)])
    assert run_up_that_fits(door, np.vstack([cells, sides]), p) == pytest.approx(1.0)


def test_the_door_line_comes_from_the_jamb_corners_when_the_wall_does_not_show():
    """A door whose wall is only a stub on each side (a jamb and little else): nothing to square on, but the two
    corners still say where the door line is."""
    segs, axis, left = wall_with_door(opening=0.81, angle_deg=40.0, length=0.14)
    rng = np.random.default_rng(5)
    pose = tuple(-axis * 1.0) + (math.radians(40.0),)
    k = math.radians(8.0)
    seen = measure_door(scan(pose, segs, rng), Door(mid=left * 0.06, axis=axis * math.cos(k) + left * math.sin(k), width=0.6))
    assert seen is not None and not seen.squared
    assert seen.width == pytest.approx(0.81, abs=0.03) and abs(seen.mid @ left) < 0.02
    assert math.degrees(math.acos(min(1.0, seen.axis @ axis))) < 3.0          # from 8 degrees off to within 3
