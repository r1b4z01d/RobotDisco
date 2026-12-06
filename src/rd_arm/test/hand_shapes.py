"""Hands as the tracker would report them, for the tests: 21 landmarks of a hand held up flat to the camera, each
finger straight or folded. Also what the stand-in tracker (fake_hand_tracker.py) answers with."""
import math

KNUCKLES = {"index": (-30.0, -90.0), "middle": (-10.0, -95.0), "ring": (10.0, -90.0), "little": (28.0, -80.0)}
SHAPES = {                       # folded: (index, middle, ring, little, thumb)
    "open": (False, False, False, False, False),
    "fist": (True, True, True, True, True),
    "thumbs_up": (True, True, True, True, False),
    "point": (False, True, True, True, True),
    "victory": (False, False, True, True, True),
}


def _turn(x: float, y: float, about: tuple, deg: float) -> tuple:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    dx, dy = x - about[0], y - about[1]
    return about[0] + c * dx - s * dy, about[1] + s * dx + c * dy


FAN = {"index": -1.0, "middle": 0.0, "ring": 0.7, "little": 1.4}       # how the fingers fan out, per degree of spread


def hand(folded, scale: float = 1.0, centre=(320.0, 300.0), spread: float = 0.0, thumb_out: float = 0.0, flip: bool = False) -> list:
    """[[x, y, z] * 21] in pixels: the wrist at `centre`, the palm about 59 * scale pixels wide. `spread`: degrees
    the index finger is swung out from the middle one (the ring and little fingers fan the other way); `thumb_out`:
    degrees the thumb is swung out from the palm; `flip`: the other hand (the picture mirrored)."""
    index, middle, ring, little, thumb = folded
    p = [(0.0, 0.0, 0.0)]
    p += [(-25.0, -25.0, 0.0), (-40.0, -50.0, 0.0), (-20.0, -62.0, -8.0), (0.0, -70.0, -10.0)] if thumb else \
         [(-25.0, -25.0, 0.0), (-45.0, -50.0, 0.0), (-60.0, -75.0, 0.0), (-72.0, -98.0, 0.0)]
    for name, fold in (("index", index), ("middle", middle), ("ring", ring), ("little", little)):
        x, y = KNUCKLES[name]
        p += [(x, y, 0.0), (x, y - 30.0, 0.0), (x, y - 20.0, -25.0), (x, y + 5.0, -20.0)] if fold else \
             [(x, y, 0.0), (x, y - 35.0, 0.0), (x, y - 60.0, 0.0), (x, y - 80.0, 0.0)]
    for name, first in (("index", 5), ("middle", 9), ("ring", 13), ("little", 17)):
        for i in range(first + 1, first + 4):
            x, y = _turn(p[i][0], p[i][1], p[first][:2], FAN[name] * spread)
            p[i] = (x, y, p[i][2])
    for i in (2, 3, 4):
        x, y = _turn(p[i][0], p[i][1], p[1][:2], -thumb_out)
        p[i] = (x, y, p[i][2])
    side = -1.0 if flip else 1.0
    return [[centre[0] + scale * side * x, centre[1] + scale * y, scale * z] for x, y, z in p]
