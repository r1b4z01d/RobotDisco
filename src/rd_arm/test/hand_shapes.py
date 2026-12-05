"""Hands as the tracker would report them, for the tests: 21 landmarks of a hand held up flat to the camera, each
finger straight or folded. Also what the stand-in tracker (fake_hand_tracker.py) answers with."""

KNUCKLES = {"index": (-30.0, -90.0), "middle": (-10.0, -95.0), "ring": (10.0, -90.0), "little": (28.0, -80.0)}
SHAPES = {                       # folded: (index, middle, ring, little, thumb)
    "open": (False, False, False, False, False),
    "fist": (True, True, True, True, True),
    "thumbs_up": (True, True, True, True, False),
    "point": (False, True, True, True, True),
    "victory": (False, False, True, True, True),
}


def hand(folded, scale: float = 1.0, centre=(320.0, 300.0)) -> list:
    """[[x, y, z] * 21] in pixels: the wrist at `centre`, the palm about 59 * scale pixels wide."""
    index, middle, ring, little, thumb = folded
    p = [(0.0, 0.0, 0.0)]
    p += [(-25.0, -25.0, 0.0), (-40.0, -50.0, 0.0), (-20.0, -62.0, -8.0), (0.0, -70.0, -10.0)] if thumb else \
         [(-25.0, -25.0, 0.0), (-45.0, -50.0, 0.0), (-60.0, -75.0, 0.0), (-72.0, -98.0, 0.0)]
    for name, fold in (("index", index), ("middle", middle), ("ring", ring), ("little", little)):
        x, y = KNUCKLES[name]
        p += [(x, y, 0.0), (x, y - 30.0, 0.0), (x, y - 20.0, -25.0), (x, y + 5.0, -20.0)] if fold else \
             [(x, y, 0.0), (x, y - 35.0, 0.0), (x, y - 60.0, 0.0), (x, y - 80.0, 0.0)]
    return [[centre[0] + scale * x, centre[1] + scale * y, scale * z] for x, y, z in p]
