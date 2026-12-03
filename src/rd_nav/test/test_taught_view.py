"""A landmark's taught view against a made-up room: the lidar's scan from a few centimetres off the taught spot, laid
over the view, has to say how far off the robot stands, with somebody standing in the room and a chair moved."""
import math

import numpy as np

from rd_nav import taught_view as tv


def _line(a, b, step=0.01):
    n = max(2, int(math.hypot(b[0] - a[0], b[1] - a[1]) / step))
    return np.linspace(a, b, n)


def room(chair=(1.6, -0.9)):
    """A 5 x 4 m room with a bookshelf standing out from one wall, a doorway, and a chair's four legs."""
    walls = [_line((-2.0, -1.5), (3.0, -1.5)), _line((3.0, -1.5), (3.0, 2.5)), _line((3.0, 2.5), (0.4, 2.5)),
             _line((-0.5, 2.5), (-2.0, 2.5)), _line((-2.0, 2.5), (-2.0, -1.5)),
             _line((0.8, 2.5), (0.8, 2.15)), _line((0.8, 2.15), (2.4, 2.15)), _line((2.4, 2.15), (2.4, 2.5))]   # the bookshelf
    legs = [np.array(chair) + np.array([dx, dy]) + 0.015 * np.array([[math.cos(a), math.sin(a)] for a in np.linspace(0, 6.28, 12)])
            for dx in (0.0, 0.4) for dy in (0.0, 0.4)]
    return np.concatenate(walls + legs)


def person(at=(-0.6, 0.9)):
    return np.concatenate([np.array(at) + np.array([dx, 0.0]) + 0.06 * np.array([[math.cos(a), math.sin(a)] for a in np.linspace(0, 6.28, 40)])
                           for dx in (-0.12, 0.12)])


def scan(world, pose, rng, sigma=0.004, beam=math.radians(0.15)):
    """What a lidar on the robot's tail sees of `world` from `pose`: the nearest thing along each beam, with noise."""
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    lx, ly = x - 0.52 * c, y - 0.52 * s                                   # the back lidar sits 52 cm behind the centre
    d = world - np.array([lx, ly])
    r, a = np.hypot(d[:, 0], d[:, 1]), np.arctan2(d[:, 1], d[:, 0])
    order = np.lexsort((r, np.round(a / beam)))
    first = np.r_[True, np.diff(np.round(a[order] / beam)) != 0]          # one return per beam: the nearest
    r, a = r[order][first] + rng.normal(0, sigma, int(first.sum())), a[order][first]
    pts = np.c_[lx + r * np.cos(a), ly + r * np.sin(a)] - np.array([x, y])
    return pts @ np.array([[c, -s], [s, c]])                              # in the robot's own frame


TAUGHT = (0.3, 0.2, 1.2)


def taught(rng, world=None):
    return tv.reference([scan(room() if world is None else world, TAUGHT, rng) for _ in range(10)])


def test_the_scan_laid_over_the_view_says_where_the_robot_stands():
    rng = np.random.default_rng(1)
    view = taught(rng)
    assert len(view) > 300
    for off in [(0.0, 0.0, 0.0), (0.25, 0.0, 0.0), (-0.21, 0.08, 0.45), (0.17, -0.12, -0.5), (-0.08, 0.06, 0.007), (0.05, 0.2, -0.3)]:
        here = tv.compose(TAUGHT, off)
        guess = (off[0] + rng.normal(0, 0.04), off[1] + rng.normal(0, 0.04), off[2] + rng.normal(0, 0.04))     # AMCL's idea
        m = tv.match(view, np.concatenate([scan(room(), here, rng) for _ in range(3)]), guess)
        assert m.good, (off, m)
        assert abs(m.x - off[0]) <= 0.012 and abs(m.y - off[1]) <= 0.012 and abs(m.yaw - off[2]) <= 0.008, (off, m)


def test_somebody_in_the_room_and_a_chair_that_moved_do_not_move_the_answer():
    rng = np.random.default_rng(2)
    view = taught(rng)
    world = np.concatenate([room(chair=(1.25, -0.7)), person()])          # the chair 40 cm from where it stood, a person in the room
    for off in [(0.2, 0.05, 0.3), (-0.15, -0.1, -0.2)]:
        m = tv.match(view, scan(world, tv.compose(TAUGHT, off), rng), (off[0] + 0.05, off[1] - 0.04, off[2] + 0.03))
        assert m.good and m.fit < 0.99, m                                    # not all of it fits, and it is believed
        assert abs(m.x - off[0]) <= 0.015 and abs(m.y - off[1]) <= 0.015 and abs(m.yaw - off[2]) <= 0.01, (off, m)


def test_a_scan_of_another_place_is_not_believed():
    rng = np.random.default_rng(3)
    view = taught(rng)
    elsewhere = np.concatenate([_line((-1.0, -4.0), (-1.0, 4.0)), _line((1.3, -4.0), (1.3, 4.0))])     # a corridor
    m = tv.match(view, scan(elsewhere, (0.0, 0.0, 0.4), rng))
    assert not m.good, m
    assert not tv.match(view, np.zeros((0, 2))).good


def test_what_walks_past_is_not_part_of_the_view():
    rng = np.random.default_rng(4)
    scans = [scan(np.concatenate([room(), person()]) if k < 2 else room(), TAUGHT, rng) for k in range(10)]
    view = tv.reference(scans)
    legs = tv.between(TAUGHT, (-0.6, 0.9, 0.0))[:2]                         # where the person stood, in the robot's frame
    assert np.min(np.hypot(view[:, 0] - legs[0], view[:, 1] - legs[1])) > 0.25
    assert np.min(np.hypot(scans[0][:, 0] - legs[0], scans[0][:, 1] - legs[1])) < 0.2     # and was seen in the scans it was in


def test_the_room_behind_the_robot():
    wall = np.c_[np.full(200, -1.08), np.linspace(-1.0, 1.0, 200)]         # a wall 1.08 m behind the centre
    assert abs(tv.clear_behind(wall) - 0.48) < 0.01                        # 48 cm behind the tail (the tail ends at -0.6)
    beside_tail = np.array([[-0.5, 0.25]])                                 # beside the tail, 5 cm behind the body
    assert abs(tv.clear_behind(np.concatenate([wall, beside_tail])) - 0.05) < 0.01
    assert tv.clear_behind(np.array([[-0.9, 0.6], [1.0, 0.0], [0.2, -0.5]])) == 3.0      # beside, ahead: nothing behind
    assert tv.clear_behind(np.zeros((0, 2))) == 3.0


def test_a_view_is_kept_with_the_landmarks(tmp_path):
    rng = np.random.default_rng(5)
    view = taught(rng)
    assert tv.load(tmp_path, "left-bookshelf") is None
    f = tv.save(tmp_path, "left-bookshelf", view, TAUGHT, source="/rp_s2e_lidar/points_filtered")
    assert f == tmp_path / "views" / "left-bookshelf.npz" and f.is_file()
    back = tv.load(tmp_path, "left-bookshelf")
    assert back["pose"] == TAUGHT and np.allclose(back["points"], view, atol=1e-6) and back["stamp"] > 0
    assert tv.forget(tmp_path, "left-bookshelf") and tv.load(tmp_path, "left-bookshelf") is None and not tv.forget(tmp_path, "left-bookshelf")


def test_poses_compose_and_come_apart():
    a, b = (1.0, 2.0, 0.7), (0.3, -0.1, -0.2)
    c = tv.compose(a, b)
    assert np.allclose(tv.between(a, c), b, atol=1e-12)
    assert np.allclose(tv.compose((0.0, 0.0, math.pi / 2), (1.0, 0.0, 0.0)), (0.0, 1.0, math.pi / 2), atol=1e-12)
