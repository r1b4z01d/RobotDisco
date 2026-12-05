"""The tail's gestures (rd_arm/gestures.py), without ROS: where every sample of every gesture puts the arm and hand."""
import math

import numpy as np
import pytest

from rd_arm import gestures as G
from rd_arm import motions

BEARINGS = range(-180, 181, 15)


def _all(compiled):
    return [q for seg in compiled["segments"] for q in seg["q"]]


def test_every_gesture_stays_over_the_deck():
    """Out of the chassis keep-out box, clear of the body, above it, and (pointing apart) inside the footprint."""
    for name in G.names():
        c = G.compile(name)
        assert c["start"] == c["segments"][0]["q"][0] and c["pre_hand"] is not None, name
        for q in _all(c)[::3]:
            r = G.check(q)
            assert r["in_keepout"] == 0 and r["near_body"] == 0, (name, r)
            assert r["hand_low"] > 0.95 and r["hand_top"] < 1.40, (name, r)
            assert r["outside_footprint"] <= (0.11 if name in ("point", "fist_bump") else 0.005), (name, r)


def test_pointing_any_bearing():
    for b in BEARINGS:
        q = G.compile(f"point:{b}")["start"]
        fingers = G.tool_pose(q)[1][:, 2]
        assert abs(fingers[2]) < 0.01                                             # level
        assert abs((math.degrees(math.atan2(fingers[1], fingers[0])) - b + 180) % 360 - 180) < 0.5, b
        r = G.check(q)
        assert r["in_keepout"] == 0 and r["near_body"] == 0 and r["outside_footprint"] < 0.19, (b, r)
    assert G.compile("point")["start"] == G.compile("point:0")["start"] == G.POSES["fist_out"]
    assert G.point_pose(400) == G.point_pose(180)                                 # clamped, never a turn and a bit
    for bad in ("point:left", "count:0", "count:5", "count:x", "thumbs_up:3", "nod", "", "mirror:2", "mirror:500", "mirror:nan", "mirror:long"):
        with pytest.raises(ValueError):
            G.compile(bad)


def test_they_move_gently_and_without_a_jump():
    for name in G.names():
        c = G.compile(name)
        assert G.fastest(c) <= G.PUMP + 0.01, (name, G.fastest(c))
        for seg in c["segments"]:
            a = np.asarray(seg["q"])
            if len(a) > 2:
                step = np.abs(np.diff(a, axis=0)).max()
                assert step <= 0.04, (name, step)                                # under the wave server's cap (max_dq 0.05)
                assert motions.cap_steps(seg["q"], 0.05)[1] == 0
                assert np.abs(a[1] - a[0]).max() < 0.004 and np.abs(a[-1] - a[-2]).max() < 0.004, name     # from rest, to rest
            assert all(0.0 <= t <= (len(seg["q"]) - 1) / G.RATE for t, _ in seg["hand"]), name
        # each segment starts where the one before ended
        for s0, s1 in zip(c["segments"], c["segments"][1:]):
            assert s0["q"][-1] == s1["q"][0], name
        assert 2.5 <= G.seconds(c) <= (30.0 if name == "mirror" else 13.0), (name, G.seconds(c))


def test_the_fingers():
    c = G.compile("count:3")
    hands = [h for seg in c["segments"] for _, h in seg["hand"]]
    assert c["pre_hand"] == G.FIST and hands == [G.COUNTS[1], G.COUNTS[2], G.COUNTS[3], G.OPEN]
    times = [t for seg in c["segments"] for t, _ in seg["hand"]]
    assert times == sorted(times) and times[1] - times[0] == pytest.approx(0.9)
    assert [h for seg in G.compile("count")["segments"] for _, h in seg["hand"]][-2] == G.OPEN == G.COUNTS[4]
    assert G.compile("thumbs_up")["pre_hand"] == G.THUMB_OUT and G.compile("point")["pre_hand"] == G.INDEX_OUT
    assert G.compile("palm_up")["pre_hand"] == G.OPEN
    # the thumb of the thumbs-up points straight up
    thumb = np.array([0.62, 0.23, 0.75]) / np.linalg.norm([0.62, 0.23, 0.75])
    assert (G.tool_pose(G.POSES["thumb_up"])[1] @ thumb)[2] > 0.99
    # palm up: the palm's normal is up and the hand lies level
    r = G.tool_pose(G.POSES["palm_up"])[1]
    assert r[2, 0] > 0.99 and abs(r[2, 2]) < 0.02
    # the high five's hand is upright with its palm to the front
    r = G.tool_pose(G.POSES["hand_up"])[1]
    assert r[2, 2] > 0.99 and r[0, 0] > 0.99


def test_waiting_for_a_touch():
    for name in ("fist_bump", "high_five"):
        first, after = G.compile(name)["segments"]
        assert first["touch"] == 10.0 and not first["needs_touch"] and after["needs_touch"] and after["touch"] == 0.0
        back = np.asarray(after["q"])
        tips = np.array([G.tool_pose(q)[0] + G.tool_pose(q)[1] @ np.array([0, 0, 0.2]) for q in back])
        assert tips[:, 0].min() < tips[0, 0] - 0.05 and tips[:, 0].max() < tips[0, 0] + 0.005, name      # it gives way backwards, never forwards
    assert all(not s["touch"] and not s["needs_touch"] for n in ("palm_up", "groove", "count") for s in G.compile(n)["segments"])


def test_mirror_only_holds_the_hand_up():
    """The arm's part of the mirror: up to the high five's pose and still for as long as asked; the fingers are the camera's."""
    c = G.compile("mirror")
    assert c["mirror"] and c["pre_hand"] == G.OPEN and c["start"] == G.POSES["hand_up"] and G.seconds(c) == 30.0
    assert all(q == G.POSES["hand_up"] for s in c["segments"] for q in s["q"]) and not any(s["hand"] or s["touch"] for s in c["segments"])
    assert G.seconds(G.compile("mirror:8")) == 8.0 and G.seconds(G.compile("mirror:120")) == 120.0
    assert not any(G.compile(n)["mirror"] for n in G.names() if n != "mirror")


def test_the_page_gets_every_gesture():
    d = G.describe()
    assert [g["name"] for g in d] == G.names() == ["palm_up", "raise_roof", "thumbs_up", "point", "fist_bump", "high_five", "groove", "count", "mirror"]
    assert all(g["label"] and g["glyph"] and g["what"] for g in d)
    assert G.known("point:30") and G.known("count") and not G.known("wave") and G.split("point:-45") == ("point", "-45")


def test_every_thumbnail_is_an_emoji():
    """The page shows a gesture's glyph as its picture. Characters that are text first (U+1F590, the raised hand with
    fingers splayed, was one) come out as an outline in a browser: every glyph is one that is an emoji by default."""
    import unicodedata
    text_first = {0x1F590, 0x261D, 0x270C, 0x270D}          # hands that need a variation selector to be emoji
    for g in G.describe():
        assert len(g["glyph"]) == 1 and ord(g["glyph"]) not in text_first, g["name"]
        assert unicodedata.category(g["glyph"]) == "So", g["name"]
