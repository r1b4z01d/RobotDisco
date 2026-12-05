"""The tail's gestures: what the arm and hand do to say something. ROS-free; the wave server plays them.

    palm_up       the hand held out flat, palm up
    raise_roof    palm up, pushed up and down
    thumbs_up     a fist with the thumb up
    point         the index finger out, pointing a bearing ("point:-45" = 45 degrees to its right; forward without)
    fist_bump     a fist held out until somebody bumps it, then the fingers burst open
    high_five     the open hand held up until somebody slaps it
    groove        the raised hand sways from side to side
    count         a fist, and a finger more at a time ("count:2" stops at two; the hand has four fingers)

A gesture is a list of steps (GESTURES) between a few arm poses (POSES). compile() turns it into what the wave server
runs: the pose to plan to first, and then segments, each a joint trajectory sampled at RATE with the fingers' changes
timed into it, and after it maybe a wait for a touch on the hand.

Where the poses are. All of them stand over the robot's rear deck, near the travel pose (config/poses.yaml), with the
hand 1.0 to 1.3 m above base_link, where it shows over the body from the front. Every part of arm and hand stays
inside the footprint's outline and out of the chassis keep-out box (config/keepout.yaml), which reaches 1.43 m and so
leaves no room above the body itself. So a gesture swings nothing out past the robot. The one exception is pointing:
the level hand turns round the arm's column and at some bearings reaches up to 18 cm outside the outline.
The poses were found by inverse kinematics in the rig (the mock arm with MoveIt, 2026-12-04), collision-checked there,
and chosen as the reachable ones nearest the travel pose. The planner does not see the hand (the URDF has it as a
picture only), so the hand is checked here, as a box (hand_points); the tests go through every sample of every gesture.

The hand: four curls [index, middle, pinky, thumb], 0 open to 1 closed (rd_arm/hand_protocol.py). The palm faces the
tool's +x, the fingers run along +z, and the open thumb points up and out of the palm (from the hand's MuJoCo model).
"""
from __future__ import annotations

import math

import numpy as np

RATE = 50.0
OPEN, FIST = (0.0, 0.0, 0.0, 0.0), (1.0, 1.0, 1.0, 1.0)
THUMB_OUT, INDEX_OUT = (1.0, 1.0, 1.0, 0.0), (0.0, 1.0, 1.0, 1.0)
COUNTS = (FIST, (0.0, 1.0, 1.0, 1.0), (0.0, 0.0, 1.0, 1.0), (0.0, 0.0, 0.0, 1.0), OPEN)      # zero to four fingers up

POSES = {
    "palm_up":      [2.995, -0.967, -1.025, -1.150, 1.718, -1.571],     # hand flat across the deck, palm up, 1.0 m
    "palm_up_high": [2.995, -1.361, -0.229, -1.551, 1.718, -1.571],     # the same 10 cm higher
    "hand_up":      [3.439, -1.380, -0.280, 0.089, 1.571, -0.297],      # hand upright, palm to the front
    "hand_up_back": [3.439, -1.380, -0.280, 0.089, 1.721, -0.297],      # the same tipped 4 cm back at the fingertips: room to sway
    "thumb_up":     [3.447, -1.196, -0.544, -0.365, 2.084, -1.234],     # the open thumb pointing straight up
    "fist_out":     [1.232, -1.362, -0.241, -1.538, 1.910, 0.0],        # hand level, fingers (knuckles) to the front
}
POINT_PAN = POSES["fist_out"][0]         # the shoulder's angle that points the level hand straight ahead: the hand turns with it

# A step:
#   ("hand", curls)                     the fingers, now
#   ("go", pose, speed)                 to a pose (name or joints), the fastest joint at most `speed` rad/s
#   ("hold", seconds)
#   ("sway", amplitude[6], period, cycles)   swing about where it is, a sine eased in and out
#   ("nudge", offset[6], seconds)       out to where it is + offset and back, once (a sway goes both ways: the raised
#                                       hand tipped forward is over the body, in the keep-out)
#   ("touch", seconds)                  wait until somebody touches the hand, at most this long; what follows is only
#                                       done if somebody did
MOVE, PUMP = 0.6, 1.5                    # rad/s: the fastest joint in a move (the recorded wave: 0.45) and in a sway
GESTURES = {
    "palm_up": dict(label="Palm up", glyph="\U0001FAF4", what="holds the hand out flat, palm up, for five seconds",
                    steps=[("hand", OPEN), ("go", "palm_up", MOVE), ("hold", 5.0)]),
    "raise_roof": dict(label="Raise the roof", glyph="\U0001F64C", what="palm up, pushed up and down four times",
                       steps=[("hand", OPEN), ("go", "palm_up", MOVE), ("go", "roof_mid", MOVE), ("sway", "roof", 1.3, 4), ("hold", 0.3)]),      # 7 cm up and down
    # no lift in it: up there the arm is nearly straight, and 3 cm of height is half a radian of elbow
    "thumbs_up": dict(label="Thumbs up", glyph="\U0001F44D", what="a fist with the thumb up, held for three seconds",
                      steps=[("hand", THUMB_OUT), ("go", "thumb_up", MOVE), ("hold", 3.0), ("hand", OPEN)]),
    "point": dict(label="Point", glyph="\U0001F449", what="the index finger out, pointing ahead for three seconds (it can point any bearing)",
                  steps=[("hand", INDEX_OUT), ("go", "point", MOVE), ("hold", 3.0), ("hand", OPEN)]),
    "fist_bump": dict(label="Fist bump", glyph="\U0001F91C", what="holds a fist out for ten seconds; bump it and the fingers burst open",
                      steps=[("hand", FIST), ("go", "fist_out", MOVE), ("touch", 10.0), ("hand", OPEN), ("nudge", (0.0, 0.08, 0.0, 0.0, 0.0, 0.0), 0.8), ("hold", 0.6)]),       # 7 cm back
    # U+270B, not U+1F590: that one is a text character first, and browsers drew it as an outline, not an emoji
    "high_five": dict(label="High five", glyph="\u270B", what="holds the open hand up for ten seconds; slap it and it bounces back",
                      steps=[("hand", OPEN), ("go", "hand_up", MOVE), ("touch", 10.0), ("nudge", (0.0, 0.0, 0.0, 0.0, 0.25, 0.0), 0.8), ("hold", 0.3)]),      # the fingertips 7 cm back
    "groove": dict(label="Groove", glyph="\U0001F57A", what="the raised hand sways from side to side, eight times",
                   steps=[("hand", OPEN), ("go", "hand_up_back", MOVE), ("sway", (0.0, 0.0, 0.0, 0.28, 0.0, 0.0), 1.2, 8), ("hold", 0.2)]),      # the fingertips 8 cm each way
    "count": dict(label="Count", glyph="\U0001F522", what="a fist, then a finger more at a time, up to four",
                  steps=[("hand", FIST), ("go", "hand_up", MOVE), ("hold", 0.6)]),          # the fingers are added by compile()
    # the arm only holds the hand up: the fingers are the camera's (rd_arm/mirror.py), switched on by the wave server
    "mirror": dict(label="Mirror", glyph="\U0001FA9E", what="holds the hand up for half a minute and copies the fingers of a hand held up to the camera",
                   steps=[("hand", OPEN), ("go", "hand_up", MOVE)]),                         # the hold is added by compile()
}
ARGUMENT = {"point": "bearing in degrees, left positive (0 = straight ahead)", "count": "how many fingers, 1 to 4",
            "mirror": "for how many seconds, 5 to 120"}
MIRROR_SEC = 30.0

# ---- where things are: the UR5e's nominal geometry (a, d, alpha per joint), its base on the robot, the hand as a box
_UR5E = ((0.0, 0.1625, math.pi / 2), (-0.425, 0.0, 0.0), (-0.3922, 0.0, 0.0), (0.0, 0.1333, math.pi / 2), (0.0, 0.0997, -math.pi / 2), (0.0, 0.0996, 0.0))
ARM_BASE = (-0.52, 0.0, 0.03)            # the arm's base in base_link (rd_description/urdf/ur_mount.xacro), turned +90 degrees
ARM_YAW = math.pi / 2 + math.pi          # ... and the DH frame is the URDF base turned half round (ur base_link_inertia)
KEEPOUT = ((-0.25, 0.45), (-0.35, 0.35), (0.275, 1.425))        # config/keepout.yaml's box: x, y, z ranges in base_link
FOOTPRINT = ((-0.6, 0.45), (-0.32, 0.32))
HAND_BOX = ((-0.03, 0.08), (-0.06, 0.05), (0.0, 0.2))           # the hand in the tool's frame: palm side +x, fingers +z
# the body itself with what stands on it (chassis 0.41 x 0.40 x 0.8 m, the lidar on top, the camera in front): what the
# hand must never come near, where the keep-out box is only where it is meant not to be
BODY = ((-0.205, 0.26), (-0.201, 0.201), (-0.16, 0.92))
BODY_CLEARANCE = 0.08


def _frames(q) -> list:
    """Every joint's frame in base_link, the tool's last."""
    c, s = math.cos(ARM_YAW), math.sin(ARM_YAW)
    t = np.array([[c, -s, 0.0, ARM_BASE[0]], [s, c, 0.0, ARM_BASE[1]], [0.0, 0.0, 1.0, ARM_BASE[2]], [0.0, 0.0, 0.0, 1.0]])
    out = []
    for angle, (a, d, alpha) in zip(q, _UR5E):
        ca, sa, ct, st = math.cos(alpha), math.sin(alpha), math.cos(angle), math.sin(angle)
        t = t @ np.array([[ct, -st * ca, st * sa, a * ct], [st, ct * ca, -ct * sa, a * st], [0.0, sa, ca, d], [0.0, 0.0, 0.0, 1.0]])
        out.append(t)
    return out


def tool_pose(q) -> tuple:
    """The tool flange in base_link: (position, rotation whose columns are the palm's normal, the hand's side, the fingers)."""
    t = _frames(q)[-1]
    return t[:3, 3].copy(), t[:3, :3].copy()


def hand_points(q) -> np.ndarray:
    """The corners of the hand's box (and its middle ring) in base_link."""
    p, r = tool_pose(q)
    (x0, x1), (y0, y1), (z0, z1) = HAND_BOX
    return np.array([p + r @ np.array([x, y, z]) for x in (x0, x1) for y in (y0, y1) for z in (z0, (z0 + z1) / 2, z1)])


def arm_points(q) -> np.ndarray:
    """Points along the arm in base_link: the joints' frames, and the forearm's and wrists' between them."""
    f = [t[:3, 3] for t in _frames(q)]
    pts = list(f[1:])
    pts += [(f[1] + f[2]) / 2, (f[2] + f[3]) / 2]
    return np.array(pts)


def check(q, margin: float = 0.0) -> dict:
    """Where a pose stands: how many of the hand's and arm's points are inside the keep-out box, how many of the
    hand's are within BODY_CLEARANCE of the body itself, how far the furthest is outside the footprint's outline (m,
    0 = all inside), and the hand's lowest and highest points."""
    hand, arm = hand_points(q), arm_points(q)
    pts = np.vstack([hand, arm[2:]])                     # from the elbow on: the shoulder and upper arm stand in the column
    inside = int(sum(all(lo - margin < v < hi + margin for v, (lo, hi) in zip(p, KEEPOUT)) for p in pts))
    out = max(0.0, FOOTPRINT[0][0] - pts[:, 0].min(), pts[:, 0].max() - FOOTPRINT[0][1], float(np.abs(pts[:, 1]).max()) - FOOTPRINT[1][1])
    near = int(sum(all(lo - BODY_CLEARANCE < v < hi + BODY_CLEARANCE for v, (lo, hi) in zip(p, BODY)) for p in hand))
    return {"in_keepout": inside, "near_body": near, "outside_footprint": float(out), "hand_low": float(hand[:, 2].min()), "hand_top": float(hand[:, 2].max())}


# ---- from steps to trajectories
def names() -> list:
    return list(GESTURES)


def split(motion: str) -> tuple:
    """'point:-45' -> ('point', '-45'); 'wave' -> ('wave', '')."""
    name, _, arg = str(motion or "").partition(":")
    return name.strip(), arg.strip()


def known(motion: str) -> bool:
    return split(motion)[0] in GESTURES


def point_pose(bearing_deg: float) -> list:
    """The pointing pose for a bearing: the level hand turns about the arm's column with the shoulder."""
    b = max(-180.0, min(180.0, float(bearing_deg)))
    q = list(POSES["fist_out"])
    q[0] = POINT_PAN + math.radians(b)
    return q


def _pose(ref, arg_pose=None) -> list:
    if isinstance(ref, str):
        if ref == "point":
            return list(arg_pose)
        if ref == "roof_mid":
            return [(a + b) / 2 for a, b in zip(POSES["palm_up"], POSES["palm_up_high"])]
        return list(POSES[ref])
    return [float(v) for v in ref]


def _move(q0, q1, speed: float, accel: float = 1.5) -> list:
    """Samples from q0 to q1 at RATE, eased in and out (minimum jerk), q0 itself left out."""
    d = max(abs(b - a) for a, b in zip(q0, q1))
    if d < 1e-6:
        return []
    seconds = max(1.875 * d / max(speed, 0.05), math.sqrt(5.7735 * d / accel), 0.3)       # the peak speed and acceleration of that curve
    n = max(2, int(math.ceil(seconds * RATE)))
    out = []
    for i in range(1, n + 1):
        s = i / n
        e = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
        out.append([a + (b - a) * e for a, b in zip(q0, q1)])
    return out


def _sway(q0, amplitude, period: float, cycles: float) -> list:
    """A sine about q0, the first and last quarter periods eased so it starts and ends at rest in q0."""
    n = int(round(period * cycles * RATE))
    out = []
    for i in range(1, n + 1):
        t = i / RATE
        ease = min(1.0, t / (period / 2), (n / RATE - t) / (period / 2))
        ease = max(0.0, ease) ** 2 * (3 - 2 * max(0.0, ease))
        w = ease * math.sin(2 * math.pi * t / period)
        out.append([a + amp * w for a, amp in zip(q0, amplitude)])
    if out:
        out[-1] = list(q0)
    return out


def _nudge(q0, offset, seconds: float) -> list:
    """Out to q0 + offset and back, once: a raised-cosine bump, at rest at both ends."""
    n = max(2, int(round(seconds * RATE)))
    out = [[a + o * math.sin(math.pi * i / n) ** 2 for a, o in zip(q0, offset)] for i in range(1, n + 1)]
    out[-1] = list(q0)
    return out


def compile(motion: str) -> dict:      # noqa: A001 - the name says what it does
    """A gesture ready to run: {name, label, pre_hand, start, segments: [{q: [[6]..] at RATE, hand: [(t, curls)],
    touch: seconds or 0, needs_touch: bool}], mirror: the fingers are the camera's while it plays}. ValueError for an
    unknown gesture or a bad argument."""
    name, arg = split(motion)
    if name not in GESTURES:
        raise ValueError(f"no gesture {name!r} (there are: {', '.join(GESTURES)})")
    steps = list(GESTURES[name]["steps"])
    arg_pose = None
    if name == "point":
        try:
            arg_pose = point_pose(float(arg) if arg else 0.0)
        except ValueError:
            raise ValueError(f"point: {arg!r} is not a bearing in degrees") from None
    elif name == "count":
        try:
            n = int(arg) if arg else 4
        except ValueError:
            raise ValueError(f"count: {arg!r} is not a number") from None
        if not 1 <= n <= 4:
            raise ValueError("count: the hand has four fingers, so 1 to 4")
        for i in range(1, n + 1):
            steps += [("hand", COUNTS[i]), ("hold", 0.9)]
        steps += [("hold", 1.2), ("hand", OPEN)]
    elif name == "mirror":
        try:
            sec = float(arg) if arg else MIRROR_SEC
        except ValueError:
            raise ValueError(f"mirror: {arg!r} is not a number of seconds") from None
        if not 5.0 <= sec <= 120.0:                # also false for nan
            raise ValueError("mirror: 5 to 120 seconds")
        steps += [("hold", sec)]
    elif arg:
        raise ValueError(f"{name} takes no argument")
    pre_hand, start, segments = None, None, []
    seg = None
    q = None
    after_touch = False
    for step in steps:
        kind = step[0]
        if kind == "hand" and start is None:
            pre_hand = tuple(step[1])
            continue
        if kind == "go" and start is None:
            start = q = _pose(step[1], arg_pose)
            seg = {"q": [list(q)], "hand": [], "touch": 0.0, "needs_touch": False}
            continue
        if seg is None:
            raise ValueError(f"{name}: the first move must be a 'go'")
        t = (len(seg["q"]) - 1) / RATE
        if kind == "hand":
            seg["hand"].append((t, tuple(float(v) for v in step[1])))
        elif kind == "go":
            target = _pose(step[1], arg_pose)
            seg["q"] += _move(q, target, float(step[2]) if len(step) > 2 else MOVE)
            q = target
        elif kind == "hold":
            seg["q"] += [list(q)] * int(round(float(step[1]) * RATE))
        elif kind == "sway":
            amp = [0.7 * (b - a) / 2 for a, b in zip(POSES["palm_up"], POSES["palm_up_high"])] if step[1] == "roof" else step[1]
            seg["q"] += _sway(q, amp, float(step[2]), float(step[3]))
        elif kind == "nudge":
            seg["q"] += _nudge(q, step[1], float(step[2]))
        elif kind == "touch":
            seg["touch"] = float(step[1])
            segments.append(seg)
            after_touch = True
            seg = {"q": [list(q)], "hand": [], "touch": 0.0, "needs_touch": True}
        else:
            raise ValueError(f"{name}: no such step {kind!r}")
    if seg is not None and (len(seg["q"]) > 1 or seg["hand"] or not after_touch):
        segments.append(seg)
    g = GESTURES[name]
    return {"name": name, "label": g["label"], "pre_hand": pre_hand, "start": start, "segments": segments, "mirror": name == "mirror"}


def seconds(compiled: dict) -> float:
    """How long the gesture itself takes (not the way there and back), touch waits at their longest."""
    return sum((len(s["q"]) - 1) / RATE + s["touch"] for s in compiled["segments"])


def fastest(compiled: dict) -> float:
    """The fastest joint anywhere in it, rad/s."""
    v = 0.0
    for s in compiled["segments"]:
        a = np.asarray(s["q"])
        if len(a) > 1:
            v = max(v, float(np.abs(np.diff(a, axis=0)).max()) * RATE)
    return v


def describe() -> list:
    """The gestures for a page: [{name, label, glyph, what, argument}]."""
    return [{"name": n, "label": g["label"], "glyph": g["glyph"], "what": g["what"], "argument": ARGUMENT.get(n, "")} for n, g in GESTURES.items()]
