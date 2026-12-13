"""The tail's gestures (rd_arm/gestures.py), without ROS: where every sample of every gesture puts the arm and hand."""
import math
import os
import re

import numpy as np
import pytest

from rd_arm import gestures as G
from rd_arm import motions

BEARINGS = range(-180, 181, 15)


def _all(compiled):
    return [q for seg in compiled["segments"] for q in seg["q"]]


def test_every_gesture_stays_over_the_robot():
    """Out of the keep-out boxes (the body and its lidar), the hand clear of the body itself and above it, and
    (pointing apart) all of it inside the footprint."""
    for name in G.names():
        c = G.compile(name)
        assert c["start"] == c["segments"][0]["q"][0] and (c["pre_hand"] is not None) != c["hold_hand"], name
        for q in _all(c)[::3]:
            r = G.check(q)
            assert r["in_keepout"] == 0 and r["near_body"] == 0, (name, r)
            assert r["hand_low"] > 0.88 and r["hand_top"] < 1.30, (name, r)          # the chassis top is at 0.8, the lidar's at 0.92
            assert r["outside_footprint"] <= (0.11 if name == "point" else 0.005), (name, r)


def test_the_hand_is_held_out_over_the_body():
    """Bryan's first idea was "hold the hand out over the bot with the palm up": the keep-out is the robot's actual
    size since 2026-12-05, and palm up, the fist and the raised hand are over the body's top, not behind it."""
    (x0, x1), (y0, y1), _ = G.BODY[0]
    for pose in ("palm_up", "fist_out", "hand_up", "five_low", "thumb_up", "roof_low", "roof_high"):
        hand = G.hand_points(G.POSES[pose])
        assert x0 < hand[:, 0].mean() < x1 and y0 < hand[:, 1].min() and hand[:, 1].max() < y1, pose
    middle = G.hand_points(G.POSES["palm_up"]).mean(axis=0)
    assert abs(middle[0]) < 0.03 and abs(middle[1]) < 0.03                               # the palm over the middle of the top
    assert abs(G.tool_pose(G.POSES["palm_up"])[1][:, 2] @ np.array([1.0, 0, 0])) > 0.99    # fingers to the front


def test_the_keepout_file_is_the_boxes_checked_here():
    """config/keepout.yaml is what MoveIt plans round; KEEPOUT is what the gestures are checked against here."""
    import yaml
    from pathlib import Path
    objects = yaml.safe_load((Path(__file__).parents[1] / "config" / "keepout.yaml").read_text())["objects"]
    boxes = [tuple((round(c - s / 2, 3), round(c + s / 2, 3)) for c, s in zip(o["center"], o["box"])) for o in objects]
    assert boxes == [tuple((round(a, 3), round(b, 3)) for a, b in box) for box in G.KEEPOUT]
    assert all(o["frame"] == "base_link" for o in objects)
    # each keep-out box holds the thing itself, with room to spare, and the hand's own clearance is more than that room
    for keep, body in zip(G.KEEPOUT, G.BODY):
        assert all(k0 < b0 and k1 > b1 for (k0, k1), (b0, b1) in zip(keep[:2], body[:2])), (keep, body)      # on every side
        assert keep[2][1] > body[2][1]                                                                          # and on top (the boxes stand on each other)
    assert G.BODY_CLEARANCE > 0.03


def test_the_planner_is_told_about_the_hand():
    """Until 2026-12-05 the hand was a picture only and MoveIt planned as if the arm ended at the flange. Its collision
    box in the URDF is the box checked here."""
    import re
    from pathlib import Path
    xacro = (Path(__file__).parents[2] / "rd_description" / "urdf" / "amazing_hand.xacro").read_text()
    m = re.search(r'<collision>\s*<origin xyz="([-\d. ]+)"[^>]*/>\s*<geometry><box size="([-\d. ]+)"/>', xacro)
    assert m, "the hand has no collision box"
    centre, size = ([float(v) for v in g.split()] for g in m.groups())
    for (lo, hi), c, s in zip(G.HAND_BOX, centre, size):
        assert abs((c + s / 2) - hi) < 0.006 and -0.001 <= (c - s / 2) - lo <= 0.011          # the same box, a centimetre off the flange


def test_pointing_any_bearing():
    for b in BEARINGS:
        q = G.compile(f"point:{b}")["start"]
        fingers = G.tool_pose(q)[1][:, 2]
        assert abs(fingers[2]) < 0.01                                             # level
        assert abs((math.degrees(math.atan2(fingers[1], fingers[0])) - b + 180) % 360 - 180) < 0.5, b
        r = G.check(q)
        assert r["in_keepout"] == 0 and r["near_body"] == 0 and r["outside_footprint"] < 0.19, (b, r)
    assert G.compile("point")["start"] == G.compile("point:0")["start"] == G.POSES["point_out"]
    assert G.point_pose(400) == G.point_pose(180)                                 # clamped, never a turn and a bit
    for bad in ("point:left", "count:0", "count:4", "count:x", "thumbs_up:3", "nod", "", "mirror:2", "mirror:500", "mirror:nan", "mirror:long"):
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
    assert c["pre_hand"] == G.FIST and hands == [G.COUNTS[3], G.COUNTS[2], G.COUNTS[1], G.OPEN]      # a count down (Bryan, 2026-12-13)
    times = [t for seg in c["segments"] for t, _ in seg["hand"]]
    assert times == sorted(times) and times[1] - times[0] == pytest.approx(0.9)
    # it counts down from three: the thumb stays in until the hand opens at the end
    assert [h for seg in G.compile("count")["segments"] for _, h in seg["hand"]] == hands and len(G.COUNTS) == 4
    assert G.compile("thumbs_up")["pre_hand"] == G.THUMB_OUT and G.compile("point")["pre_hand"] == G.INDEX_OUT
    assert G.compile("receive")["pre_hand"] == G.OPEN
    # the thumb of the thumbs-up points straight up
    thumb = np.array([0.62, 0.23, 0.75]) / np.linalg.norm([0.62, 0.23, 0.75])
    assert (G.tool_pose(G.POSES["thumb_up"])[1] @ thumb)[2] > 0.99
    # palm up: the palm's normal is up and the hand lies level
    r = G.tool_pose(G.POSES["palm_up"])[1]
    assert r[2, 0] > 0.99 and abs(r[2, 2]) < 0.02
    # the high five's hand is upright with its palm to the front, where it waits and at the top of its lift
    for pose in ("hand_up", "five_low"):
        r = G.tool_pose(G.POSES[pose])[1]
        assert r[2, 2] > 0.99 and r[0, 0] > 0.99
    # the fist bump's fist is level, knuckles to the front, palm down
    r = G.tool_pose(G.POSES["fist_out"])[1]
    assert r[2, 0] < -0.99 and r[0, 2] > 0.99


def test_waiting_for_a_touch():
    for name in ("fist_bump", "high_five"):
        first, after = G.compile(name)["segments"]
        assert first["touch"] == 10.0 and not first["needs_touch"] and after["needs_touch"] and after["touch"] == 0.0
        back = np.asarray(after["q"])
        tips = np.array([G.tool_pose(q)[0] + G.tool_pose(q)[1] @ np.array([0, 0, 0.2]) for q in back])
        if name == "fist_bump":
            assert tips[:, 0].min() < tips[0, 0] - 0.05 and tips[:, 0].max() < tips[0, 0] + 0.005      # it gives way backwards, never forwards
        else:                                    # the high five goes straight up and comes back, the hand upright all the way
            moved = tips - tips[0]
            assert 0.055 < moved[:, 2].max() < 0.065 and moved[:, 2].min() > -0.001 and np.abs(moved[:, :2]).max() < 0.005
            assert np.allclose(back[-1], back[0]) and all(G.tool_pose(q)[1][2, 2] > 0.999 for q in back[::4])
            assert min(q[2] for q in back) > 0.3 and np.abs(np.diff(back, axis=0)).max() * G.RATE < 1.5      # short of straight; no joint over 1.5 rad/s
        assert all(G.check(q)["near_body"] == 0 and G.check(q)["in_keepout"] == 0 for q in back[::4]), name
    # receive: the hand closes on what is put in it, felt at less force than a slap, and stays closed
    first, after = G.compile("receive")["segments"]
    assert first["touch"] == 10.0 and first["touch_force"] == G.RECEIVE_FORCE < 4.0 and after["needs_touch"] and after["hand"] == [(0.0, G.GRIP)]
    assert G.compile("receive")["keep_hand"] and not G.compile("fist_bump")["keep_hand"] and G.compile("fist_bump")["segments"][0]["touch_force"] is None
    # deliver (Bryan, 2026-12-07): palm down, the fingers left as they are on the way out; a tap opens the hand, and
    # without one nothing is asked of the fingers at all
    d = G.compile("deliver")
    first, after = d["segments"]
    assert d["pre_hand"] is None and d["hold_hand"] and not d["keep_hand"] and not G.compile("receive")["hold_hand"]
    assert first["hand"] == [] and first["touch"] == 10.0 and first["touch_force"] == G.DELIVER_FORCE < 4.0
    assert after["needs_touch"] and after["hand"] == [(0.0, G.OPEN)]
    r = G.tool_pose(d["start"])[1]
    assert r[2, 0] < -0.99 and abs(r[2, 2]) < 0.02                      # the palm's normal straight down, the hand level
    assert all(not s["touch"] and not s["needs_touch"] for n in ("groove", "count") for s in G.compile(n)["segments"])


def test_mirror_only_holds_the_hand_up():
    """The arm's part of the mirror: up to the high five's pose and still for as long as asked; the fingers are the camera's."""
    c = G.compile("mirror")
    assert c["mirror"] and c["pre_hand"] == G.OPEN and c["start"] == G.POSES["hand_up"] and G.seconds(c) == 30.0
    assert all(q == G.POSES["hand_up"] for s in c["segments"] for q in s["q"]) and not any(s["hand"] or s["touch"] for s in c["segments"])
    assert G.seconds(G.compile("mirror:8")) == 8.0 and G.seconds(G.compile("mirror:120")) == 120.0
    assert not any(G.compile(n)["mirror"] for n in G.names() if n != "mirror")


def test_the_page_gets_every_gesture():
    d = G.describe()
    assert [g["name"] for g in d] == G.names() == ["receive", "deliver", "raise_roof", "thumbs_up", "point", "fist_bump", "high_five", "groove", "count", "mirror"]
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


def test_the_hand_sits_turned_on_the_flange():
    """Found at the gestures' first run on the arm (2026-12-05): palm up came out palm down. The hand is turned
    225 degrees about the tool's axis; with that the travel pose holds the palm square to the rear, the home pose
    square to the right, and the planner's model carries the same angle."""
    travel = [math.pi, -math.pi / 2, 0.0, 0.0, math.pi / 2, -0.787094]
    r = G.tool_pose(travel)[1]
    assert r[0, 0] < -0.999 and r[2, 2] > 0.999                              # the palm to the rear, the fingers up
    home = [4.010228, -1.322734, -0.822906, -1.143980, 2.198752, -0.787094]
    assert G.tool_pose(home)[1][1, 0] < -0.99                                 # the palm to the right
    xacro = open(os.path.join(os.path.dirname(__file__), "..", "..", "rd_description", "urdf", "robot.urdf.xacro")).read()
    m = re.search(r'<xacro:amazing_hand parent="ur_tool0">\s*<origin xyz="0 0 0" rpy="0 0 ([\d.]+)"/>', xacro)
    assert m and float(m.group(1)) == pytest.approx(G.HAND_YAW, abs=1e-5)


def test_the_thumb_is_swung_out_for_thumbs_up_and_high_five():
    """Bryan, 2026-12-05: "the thumb needs to move to the side for thumbs up and high five". Those two shapes carry
    the fingers' sideways swings (eight numbers); the others stay four curls, and every gesture ends on the plain
    open hand."""
    assert G.THUMB_OUT == (1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, G.THUMB_SIDE) and abs(G.THUMB_SIDE) == 1.0
    assert G.compile("thumbs_up")["pre_hand"] == G.THUMB_OUT
    assert G.compile("high_five")["pre_hand"] == G.OPEN + (0.0, 0.0, 0.0, G.THUMB_SIDE)
    for name in G.names():
        c = G.compile(name)
        shapes = [h for h in [c["pre_hand"]] if h is not None] + [h for seg in c["segments"] for _, h in seg["hand"]]      # deliver sets none on its way out
        assert all(len(h) in (4, 8, 12) for h in shapes), name
        assert all(len(h) == 4 for h in shapes) or name in ("thumbs_up", "high_five", "raise_roof"), name
    # raise the roof: the thumb all the way out, flat with the hand, as far as the firmware's own spread takes it
    from rd_arm.hand_protocol import SPREAD_POSE, curls_to_offsets, flex_abduct_to_offsets, shape_to_offsets
    flat = shape_to_offsets(G.compile("raise_roof")["pre_hand"])
    assert G.compile("raise_roof")["pre_hand"] == G.OPEN_THUMB_FLAT and flat[:6] == curls_to_offsets(G.OPEN)[:6] and tuple(flat[6:]) == SPREAD_POSE[6:] == (-90.0, -4.0)
    assert shape_to_offsets(G.THUMB_OUT) == flex_abduct_to_offsets(G.THUMB_OUT[:4], G.THUMB_OUT[4:])


def test_groove_and_raise_the_roof_keep_time_with_the_music():
    """Bryan, 2026-12-05: Groove and Raise the roof "should follow the bpm". A sway takes a whole number of beats
    (counting a tempo's half and double as the same music), never asks more of the arm than a sway without music
    does, and stays where the gesture is allowed to be."""
    for name in ("groove", "raise_roof"):
        plain = G.compile(name)
        assert plain["beat"] is None and G.compile(name, 0.0)["segments"] == plain["segments"]
        assert G.compile(name, 500.0)["beat"] is None                       # not a tempo: the gesture as it is
        for bpm in (60, 75, 90, 100, 110, 120, 128, 137, 150, 160, 174):
            c = G.compile(name, bpm)
            beats = c["beat"] / (60.0 / bpm)
            assert abs(math.log2(beats) - round(math.log2(beats))) < 1e-9, (name, bpm, c["beat"])      # 1/2, 1, 2, 4 beats
            if name == "groove":
                assert 0.66 <= c["beat"] <= 1.34, (name, bpm, c["beat"])
                if 90 < bpm < 180:
                    assert c["beat"] == pytest.approx(2 * 60.0 / bpm)      # the hand at one end of its swing on every beat
            else:                                                          # a push up on every beat, up to about 145 BPM
                assert 0.43 <= c["beat"] <= 0.81, (name, bpm, c["beat"])
                assert c["beat"] == pytest.approx((1 if 80 < bpm < 145 else 2 if bpm > 145 else c["beat"] * bpm / 60.0) * 60.0 / bpm)
            # the sway is a segment of its own, which the wave server starts on the beat: a quarter of a sway in,
            # the hand is at the end of its first swing
            assert [s.get("on_beat") for s in c["segments"]][-1] == pytest.approx(c["beat"] / 4)
            assert sum(1 for s in c["segments"] if s.get("on_beat")) == 1
            q = np.array([p for seg in c["segments"] for p in seg["q"]])
            speed = np.abs(np.diff(q, axis=0)) * G.RATE
            assert speed.max() <= G.PUMP + 1e-6
            hardest = G.SWAY_ACCEL if name == "groove" else G.ROOF_ACCEL
            assert (np.abs(np.diff(speed, axis=0)) * G.RATE).max() <= hardest * 1.6, (name, bpm)          # the eased start and end add a little
            assert abs(G.seconds(c) - G.seconds(plain)) < 1.2                                            # about as long as without music
            for p in q[::5]:
                r = G.check(p)
                assert r["in_keepout"] == 0 and r["near_body"] == 0, (name, bpm, r)
        assert G.compile(name, 75)["segments"] == G.compile(name, 150)["segments"]                        # the half and the double
    # for as long as asked (the console's run length), with music and without
    for name in ("groove", "raise_roof"):
        for bpm in (None, 125):
            for sec in (5, 20, 60):
                sway = G.compile(f"{name}:{sec}", bpm)["segments"][-1]["q"]
                assert abs((len(sway) - 1) / G.RATE - sec) < 1.4, (name, bpm, sec)
        for bad in ("2", "500", "long", "nan"):
            with pytest.raises(ValueError):
                G.compile(f"{name}:{bad}")
    # the other gestures do not sway and take no notice
    assert G.compile("receive", 120)["segments"] == G.compile("receive")["segments"] and G.compile("receive", 120)["beat"] is None
    amp, period, cycles = G.beat_sway((0.0, 0.0, 0.0, 0.0, 0.22, 0.0), 1.2, 8, 120)
    assert period == 1.0 and cycles == 10 and G.SWAY_LEAST <= amp[4] / 0.22 <= 1.0


def test_the_gps_antenna_has_its_box():
    """The antenna's frame in the model (rd_description/urdf/gps.xacro) is inside the box the arm keeps out of, and
    Raise the roof, which goes lowest over the back of the top, keeps the hand's clearance from it."""
    import re
    from pathlib import Path
    xacro = (Path(__file__).parents[2] / "rd_description" / "urdf" / "gps.xacro").read_text()
    x, y, z = (float(v) for v in re.search(r'<origin xyz="([-\d. ]+)"', xacro).group(1).split())
    body, keep = G.BODY[2], G.KEEPOUT[2]
    assert all(lo < v < hi for v, (lo, hi) in zip((x, y, z), body)), (x, y, z, body)
    assert x < 0 and y < 0                                       # the back right corner
    assert body[0][0] == G.BODY[0][0][0] and body[1][0] == G.BODY[0][1][0] and body[2][0] == G.BODY[0][2][1]    # in the corner, on the top
    assert keep[2][0] == G.KEEPOUT[0][2][1]                      # its keep-out box stands on the chassis's

    def gap(p):
        return float(np.linalg.norm([max(lo - v, 0.0, v - hi) for v, (lo, hi) in zip(p, body)]))
    for q in _all(G.compile("raise_roof")):
        assert min(gap(p) for p in G.hand_points(q)) > 0.09


def test_the_high_five_and_the_fist_bump_wait_lower():
    """Bryan, 2026-12-13: both "should start 2CM lower", the high five's palm turned 5 degrees. The fist is 2 cm lower
    than Deliver's, which stays; the high five 1 cm (lower the wrist is in the keep-out over the chassis, which only
    MoveIt sees: test_arm_launch asks it), turned to the robot's left, which is the right of somebody facing it."""
    was = [4.343, -1.630, 0.822, -0.763, 1.571, 1.154]
    p0, r0 = G.tool_pose(was)
    p1, r1 = G.tool_pose(G.POSES["five_low"])
    assert np.allclose(p1 - p0, [0.0, 0.0, -0.01], atol=0.002)
    palm = r1[:, 0]
    assert abs(math.degrees(math.atan2(palm[1], palm[0])) - 5.0) < 0.3 and abs(palm[2]) < 0.01 and r1[2, 2] > 0.999      # 5 degrees round, still upright
    top = G.tool_pose([a + b for a, b in zip(G.POSES["five_low"], G.FIVE_UP)])[0]
    assert np.allclose(top - p1, [0.0, 0.0, 0.06], atol=0.003)                       # the slap still sends it 6 cm straight up
    f0, g0 = G.tool_pose(G.POSES["fist_out"])
    f1, g1 = G.tool_pose(G.POSES["fist_low"])
    assert np.allclose(f1 - f0, [0.0, 0.0, -0.02], atol=0.002) and np.allclose(g0, g1, atol=0.01)
    waits = lambda name: G.compile(name)["segments"][0]["q"][-1]      # noqa: E731
    assert np.allclose(waits("fist_bump"), G.POSES["fist_low"]) and np.allclose(waits("deliver"), G.POSES["fist_out"])
    assert np.allclose(waits("high_five"), G.POSES["five_low"])


def test_count_is_said_and_shown_with_the_fingers():
    """Bryan, 2026-12-13: Count is counted aloud and on the LED panels. The counting is a segment of its own that
    carries the words, each set at the moment the fingers show it, and a cue for the panels at the same moment; the
    last number stays up through the hold at the end. Nothing else says anything. It is a count down ("Switch the
    order to coundt down. 3,2,1"): three, two, one, the fingers with it; count:2 starts at two."""
    for motion, n in (("count", 3), ("count:3", 3), ("count:2", 2), ("count:1", 1)):
        c = G.compile(motion)
        reach, counting = c["segments"]
        assert "say" not in reach and not reach.get("cues")
        at = [i * G.COUNT_EVERY for i in range(n)]
        down = list(range(n, 0, -1))
        assert counting["say"] == " ".join(f"[[at {t:g}]] {G.COUNT_WORDS[i - 1]}" for t, i in zip(at, down))
        assert counting["say"].split()[-1] == "one" and (n < 3 or counting["say"] == "[[at 0]] three [[at 0.9]] two [[at 1.8]] one")
        fingers = counting["hand"]
        assert [round(t, 3) for t, _ in fingers[:n]] == [round(t, 3) for t in at] and [s for _, s in fingers[:n]] == [G.COUNTS[i] for i in down]
        cues = counting["cues"]
        assert [round(t, 3) for t, _ in cues] == [round(t, 3) for t in at]
        assert [d["n"] for _, d in cues] == down and all(d["of"] == n for _, d in cues)
        assert [d["seconds"] for _, d in cues] == [G.COUNT_EVERY] * (n - 1) + [G.COUNT_EVERY + G.COUNT_END]
        assert fingers[-1][1] == G.OPEN and abs(fingers[-1][0] - (cues[-1][0] + cues[-1][1]["seconds"])) < 0.03       # shown until the hand opens
        assert len({tuple(q) for q in counting["q"]}) == 1                              # the arm stands still while it counts
    for name in G.names():
        if name != "count":
            assert all("say" not in s and not s.get("cues") for s in G.compile(name)["segments"]), name
