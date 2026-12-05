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
