"""The LED panels' pictures (rd_face/panel_art.py). No ROS."""
import numpy as np
import pytest

from rd_face import panel_art

W, H = 64, 48
BOXES = [(0, 0, 32, 48), (32, 0, 64, 48)]          # the robot's two panels: "Right", then "Left"


def lit(rgb, box=None):
    a = np.frombuffer(rgb, np.uint8).reshape(H, W, 3)
    if box:
        a = a[box[1]:box[3], box[0]:box[2]]
    return int((a.max(axis=2) > 40).sum())


@pytest.mark.parametrize("name", panel_art.NAMES)
def test_every_expression_draws_the_same_picture_on_both_panels(name):
    t = panel_art.THUMB_AT[name]
    rgb = panel_art.frame(name, W, H, BOXES, t)
    assert len(rgb) == W * H * 3
    a = np.frombuffer(rgb, np.uint8).reshape(H, W, 3)
    assert 25 < lit(rgb, BOXES[0]) < 32 * 48 * 0.7, "a picture, neither dark nor a flood"
    assert np.array_equal(a[:, :32], a[:, 32:])
    assert rgb == panel_art.frame(name, W, H, BOXES, t), "the same moment gives the same frame"
    assert panel_art.thumbnail(name) == a[:, :32].tobytes()
    info = panel_art.EXPRESSIONS[name]
    assert info["label"] and info["auto"] and info["seconds"] > 0


def test_tick_and_cross_draw_themselves_on():
    assert lit(panel_art.frame("tick", W, H, BOXES, 0.05)) < lit(panel_art.frame("tick", W, H, BOXES, 0.2)) < lit(panel_art.frame("tick", W, H, BOXES, 1.0))
    assert lit(panel_art.frame("cross", W, H, BOXES, 0.1)) < lit(panel_art.frame("cross", W, H, BOXES, 1.0))


def test_battery_fills_with_the_charge_and_blinks_when_nearly_empty():
    def fill(level, t=0.0):                       # pixels of the fill's colour: not the white outline
        a = np.frombuffer(panel_art.frame("battery", W, H, BOXES, t, level=level), np.uint8).reshape(H, W, 3)[:, :32].astype(int)
        return int((np.abs(a[..., 0] - a[..., 2]) + np.abs(a[..., 1] - a[..., 2]) > 60).sum()), a
    full, a_full = fill(1.0)
    half, _ = fill(0.5)
    low, a_low = fill(0.2)
    assert full > half > low > 0
    assert a_full[30, 16, 1] > 200 and a_full[30, 16, 0] < 50, "full is green"
    assert a_low[35, 16, 0] > 200 and a_low[35, 16, 1] < 60, "low is red"
    assert lit(panel_art.frame("battery", W, H, BOXES, 0.1, level=0.05)) > 0 and lit(panel_art.frame("battery", W, H, BOXES, 0.3, level=0.05)) == 0


def test_arrows_run_each_panels_own_way():
    def centre_of_brightness(way, t):
        a = np.frombuffer(panel_art.frame("arrows", W, H, BOXES, t, ways=[way, 0.0]), np.uint8).reshape(H, W, 3)
        assert not a[:, 32:].any(), "a side that is not moving stays dark"
        return a[:, :32]
    # the chevron's point leads: on the middle row the lit run is further along than on the rows above and below
    right, left = centre_of_brightness(1.0, 0.0), centre_of_brightness(-1.0, 0.0)
    assert right.any() and left.any()
    assert np.array_equal(right[:, ::-1], left), "the other way is the mirror picture"
    mid = np.flatnonzero(right[24].max(axis=1) > 100)
    off = np.flatnonzero(right[16].max(axis=1) > 100)
    assert mid.size and off.size and mid[0] != off[0]
    assert not np.array_equal(right, centre_of_brightness(1.0, 0.2)), "they move"
    assert all(right[row].max() > 100 for row in range(H)), "the chevrons fill the panel from its top row to its bottom row"
    assert lit(panel_art.frame("arrows", W, H, BOXES, 0.0, ways=[0.0, 0.0])) == 0
    # how far they have run is the caller's to say: the same shift is the same picture whatever the time
    a, b = panel_art.frame("arrows", W, H, BOXES, 0.0, ways=[1.0, -1.0], shift=7.0), panel_art.frame("arrows", W, H, BOXES, 3.3, ways=[1.0, -1.0], shift=7.0)
    assert a == b and a == panel_art.frame("arrows", W, H, BOXES, 7.0 / panel_art.ARROW_SPEED, ways=[1.0, -1.0])
    dim = np.frombuffer(panel_art.frame("arrows", W, H, BOXES, 0.0, ways=[0.3, 0.0]), np.uint8)
    assert 0 < dim.max() < 100, "a slow side is dim"


def test_the_numbers_of_the_count():
    """Count's 1, 2 and 3: three different pictures, each filling most of the panel's height, and one that arrives."""
    def at(n, t=1.0):
        return np.frombuffer(panel_art.frame("number", W, H, BOXES, t, n=n), np.uint8).reshape(H, W, 3)[:, :32]
    one, two, three = at(1), at(2), at(3)
    for a, b in ((one, two), (two, three), (one, three)):
        assert (np.abs(a.astype(int) - b.astype(int)).max(axis=2) > 40).sum() > 80, "two numbers that look alike"
    for n, a in ((1, one), (2, two), (3, three)):
        rows = np.flatnonzero((a.max(axis=2) > 40).any(axis=1))
        cols = np.flatnonzero((a.max(axis=2) > 40).any(axis=0))
        assert rows[0] <= 8 and rows[-1] >= 40 and rows[0] >= 3 and rows[-1] <= 44, (n, rows[0], rows[-1])      # 30 of the 48 rows and more, with a margin
        assert cols[0] >= 3 and cols[-1] <= 28, (n, cols[0], cols[-1])
    # what tells them apart, by where the strokes are: the 1 has nothing left of its stem in the middle rows,
    # the 2 ends in a foot the panel's width, the 3 has nothing on the left in its middle
    lit_at = lambda a, y, x: a[y, x].max() > 40      # noqa: E731
    assert not any(lit_at(one, 24, x) for x in range(4, 13)) and lit_at(one, 24, 17)
    assert all(lit_at(two, 39, x) for x in range(9, 24)) and not lit_at(two, 30, 22)
    assert not any(lit_at(three, y, x) for y in (22, 24, 26) for x in range(4, 11)) and lit_at(three, 16, 23) and lit_at(three, 31, 23)
    assert at(3, 0.0).tobytes() != three.tobytes() and at(3, 0.5).tobytes() == three.tobytes()     # it comes up large, then stands still
    assert panel_art.frame("number", W, H, BOXES, 1.0) == panel_art.frame("number", W, H, BOXES, 1.0, n=3)      # the Backdoor's trigger: a 3
    assert panel_art.frame("number", W, H, BOXES, 1.0, n=9) == panel_art.frame("number", W, H, BOXES, 1.0, n=3)


def test_png():
    png = panel_art.png(panel_art.thumbnail("tick"), 32, 48, 3)
    assert png[:8] == b"\x89PNG\r\n\x1a\n" and png[12:16] == b"IHDR" and png[16:24] == (96).to_bytes(4, "big") + (144).to_bytes(4, "big")
    import zlib
    i = png.index(b"IDAT")
    n = int.from_bytes(png[i - 4:i], "big")
    assert len(zlib.decompress(png[i + 4:i + 4 + n])) == 144 * (1 + 96 * 3)
