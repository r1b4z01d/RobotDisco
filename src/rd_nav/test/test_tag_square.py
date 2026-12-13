"""How square a taught tag sits (rd_nav.tag_corrector.face_square, shown on the Landmarks page)."""
import math

import numpy as np
import pytest

from rd_nav.tag_corrector import face_square


def pose(normal_yaw=0.0, lean=0.0, turn=0.0):
    """A tag's pose in the map: its face looking along `normal_yaw` (degrees, level), leaned `lean` degrees up from
    level, the paper turned `turn` degrees in its own plane. Axes: x out of the face, y to its right, z up the paper."""
    def rot(axis, deg):
        c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
        return np.array({"x": [[1, 0, 0], [0, c, -s], [0, s, c]], "y": [[c, 0, s], [0, 1, 0], [-s, 0, c]], "z": [[c, -s, 0], [s, c, 0], [0, 0, 1]]}[axis])
    M = np.eye(4)
    M[:3, :3] = rot("z", normal_yaw) @ rot("y", -lean) @ rot("x", turn)
    return M


@pytest.mark.parametrize("turn", [0, 90, 180, 270, -90])
def test_a_wall_tag_is_square_whichever_edge_is_up(turn):
    """Five of the home's seven tags read as stuck on a quarter or a half turn round: the old sum called them 73 to 90
    degrees off square, and four of them 'on a floor or a table top'."""
    for yaw in (0, 37, 180, -120):
        on, off = face_square(pose(yaw, 0, turn))
        assert on == "wall" and off == pytest.approx(0, abs=1e-6)


def test_a_crooked_or_leaning_wall_tag_is_as_far_off_as_it_is():
    assert face_square(pose(20, 0, 8)) == ("wall", pytest.approx(8))             # the paper 8 degrees from plumb
    assert face_square(pose(20, 0, 90 - 12)) == ("wall", pytest.approx(12))      # ... the same on a quarter turn
    assert face_square(pose(20, 17, 0)) == ("wall", pytest.approx(17))           # the face leaning back 17 degrees
    assert face_square(pose(20, -17, 180)) == ("wall", pytest.approx(17))
    on, off = face_square(pose(0, 6, 95))
    assert on == "wall" and 5 < off < 8.5                                         # the larger of the two, about


def test_a_tag_on_the_ceiling_or_the_floor():
    """Flat overhead the face looks straight down, and its turn in its own plane is free."""
    for turn in (0, 33, 90, 200):
        assert face_square(pose(50, -90, turn)) == ("ceiling", pytest.approx(0, abs=1e-4))
        assert face_square(pose(50, 90, turn)) == ("floor or a table top", pytest.approx(0, abs=1e-4))
    assert face_square(pose(50, -72, 10)) == ("ceiling", pytest.approx(18))
    assert face_square(pose(50, 60, 0)) == ("floor or a table top", pytest.approx(30))
