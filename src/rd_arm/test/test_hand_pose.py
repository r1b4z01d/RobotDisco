"""Mirror's finger maths (rd_arm/hand_pose.py), without ROS or the tracker."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hand_shapes  # noqa: E402
from rd_arm import hand_pose as H  # noqa: E402


def test_fingers_from_landmarks():
    want = {"open": [0, 0, 0, 0], "fist": [1, 1, 1, 1], "thumbs_up": [1, 1, 1, 0], "point": [0, 1, 1, 1], "victory": [0, 0, 1, 1]}
    for name, folded in hand_shapes.SHAPES.items():
        for scale, centre in ((1.0, (320, 300)), (0.5, (100, 80)), (2.5, (700, 500))):          # near or far, anywhere in the picture
            assert H.finger_curls(hand_shapes.hand(folded, scale, centre)) == want[name], (name, scale)
    # the robot's third finger is the person's ring and little fingers together
    assert H.finger_curls(hand_shapes.hand((False, False, True, False, False))) == [0, 0, 0.5, 0]
    for bad in ([[0, 0, 0]] * 20, [[0, 0]] * 21, [[float("nan"), 0, 0]] * 21):
        with pytest.raises(ValueError):
            H.finger_curls(bad)


def test_the_nearest_hand_is_the_one_copied():
    near = {"score": 0.9, "points": hand_shapes.hand(hand_shapes.SHAPES["fist"], 1.0)}
    far = {"score": 0.99, "points": hand_shapes.hand(hand_shapes.SHAPES["open"], 0.5)}
    assert H.pick_hand([far, near], 640) is near
    assert H.pick_hand([{**near, "score": 0.3}, far], 640) is far                    # not sure of the near one
    tiny = {"score": 0.99, "points": hand_shapes.hand(hand_shapes.SHAPES["open"], 0.3)}       # a 18 pixel palm in 640: too far to read
    assert H.pick_hand([tiny], 640) is None and H.pick_hand([], 640) is None and H.pick_hand(None, 640) is None
    assert H.pick_hand([{"score": 0.9}, {"score": 0.9, "points": [[0, 0, 0]]}, near], 640) is near      # nonsense from the tracker is passed over


def test_what_is_sent_is_steady():
    s = H.Steady()
    assert s.update([1, 1, 1, 1]) == [1.0, 1.0, 1.0, 1.0]                # the first reading goes as it is
    assert s.update([1, 1, 1, 1]) is None                                # nothing moved: no packet
    assert s.update([0.97, 1, 1, 0.95]) is None                          # a wobble near the end stays snapped shut
    sent = [v for v in (s.update([0, 1, 1, 1]) for _ in range(6)) if v]
    assert abs(sent[0][0] - 0.5) < 0.02 and sent[-1] == [0.0, 1.0, 1.0, 1.0] and 2 <= len(sent) <= 4       # smoothed there, then quiet
    assert s.update([0.1, 1, 1, 1]) is None and s.update([2, -1, 0.5, 0.5]) is not None and all(0 <= v <= 1 for v in s.sent)
    s.reset()
    assert s.update([0.3, 0.3, 0.3, 0.3]) == [0.3, 0.3, 0.3, 0.3]


def test_how_far_the_fingers_are_spread():
    """Fingers together: no spread, whatever the shape. Fanned out: index and third spread, the middle never; the
    same for either hand, near or far; and a curled finger's sideways angle is not taken for a spread."""
    for name, folded in hand_shapes.SHAPES.items():
        points = hand_shapes.hand(folded)
        assert H.finger_spread(points, H.finger_curls(points)) == [0, 0, 0, 0], name
    is_open = hand_shapes.SHAPES["open"]
    for flip in (False, True):
        for scale, centre in ((1.0, (320, 300)), (0.5, (100, 80)), (2.5, (700, 500))):
            wide = H.finger_spread(hand_shapes.hand(is_open, scale, centre, spread=26.0, thumb_out=50.0, flip=flip))
            assert wide == [1.0, 0.0, 1.0, 1.0], (flip, scale, wide)
            half = H.finger_spread(hand_shapes.hand(is_open, scale, centre, spread=13.0, flip=flip))
            assert 0.4 <= half[0] <= 0.6 and half[1] == 0.0 and 0.1 <= half[2] <= 0.6 and half[3] == 0.0, half
    fist = hand_shapes.hand(hand_shapes.SHAPES["fist"], spread=22.0)
    assert H.finger_spread(fist, H.finger_curls(fist)) == [0, 0, 0, 0]
    with pytest.raises(ValueError):
        H.finger_spread([[0, 0, 0]] * 20)


def test_a_spread_is_away_from_the_middle_finger_on_the_robots_hand():
    """The hand's own firmware spreads with the index one way and the third finger and the thumb the other."""
    from rd_arm.hand_protocol import ABDUCT_MAX_DEG, flex_abduct_to_offsets, spread_to_abduct
    assert spread_to_abduct([1, 0, 1, 1]) == [1.0, 0.0, -1.0, -1.0] and spread_to_abduct([0.5, 0, 0, 0])[0] == 0.5
    o = flex_abduct_to_offsets([0, 0, 0, 0], spread_to_abduct([1, 0, 1, 1]))
    sideways = [(o[i] + o[i + 1]) / 2 for i in (0, 2, 4, 6)]
    assert sideways == [ABDUCT_MAX_DEG, 0.0, -ABDUCT_MAX_DEG, -ABDUCT_MAX_DEG]
    # the mirror's spread goes as far as the firmware's own spread gesture, and no further
    from rd_arm.hand_protocol import SPREAD_POSE, curls_spread_to_offsets, curls_to_offsets
    assert curls_spread_to_offsets([0, 0, 0, 0], [1, 0, 1, 1]) == list(SPREAD_POSE) == curls_spread_to_offsets([0.3, 0, 0.3, 0.3], [5, 0, 1, 1])
    assert curls_spread_to_offsets([0.2, 1, 0.5, 0], [0, 0, 0, 0]) == curls_to_offsets([0.2, 1, 0.5, 0])
    half = curls_spread_to_offsets([0, 0, 0, 0], [0.5, 0, 0, 0.5])
    assert [(half[i] + half[i + 1]) / 2 for i in (0, 2, 4, 6)] == [23.5, 0.0, 0.0, -23.5] and all(-90.0 <= v <= 90.0 for v in half)
    from rd_arm import gestures
    assert gestures.THUMB_SIDE == spread_to_abduct([0, 0, 0, 1])[3]              # the thumbs up's thumb goes the same way out
