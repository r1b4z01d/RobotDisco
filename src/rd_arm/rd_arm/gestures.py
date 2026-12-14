"""The tail's gestures: what the arm and hand do to say something. ROS-free; the wave server plays them.

    receive       the hand held out flat, palm up; it closes on what is put in it
    deliver       what the hand holds, held out palm down; tap the hand and it opens
    raise_roof    palm up, pushed up and down
    thumbs_up     a fist with the thumb up
    point         the index finger out, pointing a bearing ("point:-45" = 45 degrees to its right; forward without)
    fist_bump     a fist held out until somebody bumps it, then the fingers burst open
    high_five     the open hand held up until somebody slaps it
    groove        the raised hand sways from side to side
Groove and Raise the roof sway in time with the music when a tempo is known (beat_sway).
    count         a count down: a fist, then three fingers, two, one ("count:2" starts at two; the thumb is not counted)

A gesture is a list of steps (GESTURES) between a few arm poses (POSES). compile() turns it into what the wave server
runs: the pose to plan to first, and then segments, each a joint trajectory sampled at RATE with the fingers' changes
timed into it, and after it maybe a wait for a touch on the hand.

Where the poses are. The hand is held out over the robot's own body, 0.9 to 1.25 m above base_link (the chassis
top is at 0.8, the lidar on it reaches 0.92): palm up, the fist and the raised hand are over the middle of the top,
where somebody in front of the robot sees and reaches them. The arm stands on the rear deck and is nearly at full
stretch up there: the flange gets no further forward than 10 cm behind the body's middle. Every part of arm and hand
stays inside the footprint's outline, out of the keep-out boxes (config/keepout.yaml: the body and its lidar as they
are, 3 cm added), and the hand BODY_CLEARANCE from the body itself. So a gesture swings nothing out past the robot.
The one exception is pointing: the level hand turns round the arm's column, over the rear deck, and at some bearings
reaches up to 18 cm outside the outline.
Until 2026-12-05 the keep-out was one box to 1.43 m ("nothing passes above the chassis") and every pose stood over the
rear deck; Bryan had it made the robot's actual size. The poses were found by inverse kinematics in the rig (the mock
arm with MoveIt), collision-checked there, and chosen as the ones furthest forward and then nearest the travel pose.
The planner sees the hand as a box (rd_description/urdf/amazing_hand.xacro); the same box is checked here
(hand_points), and the tests go through every sample of every gesture.

The hand: four curls [index, middle, pinky, thumb], 0 open to 1 closed (rd_arm/hand_protocol.py). In its own frame the
palm faces +x, the fingers run along +z, and the open thumb points up and out of the palm (from the hand's MuJoCo
model). On the flange the hand sits turned HAND_YAW about the tool's axis. That was not known until the gestures'
first run on the arm (Bryan, 2026-12-05): palm up came out palm down, the high five's palm not to the front, the thumb
not up. The half turn is from that; the 45 degrees more are from the travel and home poses, which both hold the wrist
at -45 degrees and both come out square only with it (travel: the palm straight to the rear, the fingers up; home:
the palm straight to the right), and the recorded wave agrees (its palm is 12 degrees from where this puts it).
tool_pose() gives the hand's frame, so everything here speaks of the hand as it really is.
"""
from __future__ import annotations

import math

import numpy as np

RATE = 50.0
OPEN, FIST = (0.0, 0.0, 0.0, 0.0), (1.0, 1.0, 1.0, 1.0)
# A hand shape is four curls, or eight numbers: the four curls and then each finger's sideways swing, -1 to 1 (the
# mechanism's 20 degrees each way). For the thumbs up and the high five the thumb is swung out to the side (Bryan,
# 2026-12-05: straight, it stands in front of the palm).
# the thumb's swing away from the fingers, as far as it goes: negative on this (right) hand, as in its firmware's own
# spread gesture (hand_protocol.SPREAD_SIGN). It was +1 at first, a guess.
THUMB_SIDE = -1.0
OPEN_THUMB_OUT = OPEN + (0.0, 0.0, 0.0, THUMB_SIDE)
# Twelve numbers: after those eight, how far each finger goes on towards the widest the hand's firmware spreads it
# (0 to 1; hand_protocol.SPREAD_POSE, 47 degrees). Raise the roof: the thumb all the way out, the hand flat (Bryan,
# 2026-12-05).
OPEN_THUMB_FLAT = OPEN + (0.0, 0.0, 0.0, 0.0) + (0.0, 0.0, 0.0, 1.0)
THUMB_OUT, INDEX_OUT = (1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, THUMB_SIDE), (0.0, 1.0, 1.0, 1.0)
COUNTS = (FIST, (0.0, 1.0, 1.0, 1.0), (0.0, 0.0, 1.0, 1.0), (0.0, 0.0, 0.0, 1.0))      # zero to three fingers up: the thumb stays in (Bryan, 2026-12-05: "only do 1-3")

POSES = {
    "palm_up":      [2.000, -1.760, -0.380, -1.002, 1.142, 0.785],     # hand flat over the middle of the body, palm up, fingers forward
    # the same 12 cm further back (behind the lidar) and lower, 9 cm over the top; and 4 cm to the left of the middle
    # since 2026-12-05, when the GPS antenna went into the top's back right corner: in the middle the hand passed
    # 8 cm from the corner the antenna is in, now 11 cm
    "roof_low":     [2.479, -1.185, -1.317, -0.640, 0.663, 0.785],
    "roof_high":    [2.479, -1.372, -0.853, -0.916, 0.663, 0.785],     # ... and 10 cm higher
    # hand upright over the body, palm to the front. 4 cm further back since 2026-12-05 (it was [4.389, -1.444, 0.548,
    # -0.675, 1.571, 1.108]): with the GPS antenna in the top's back right corner MoveIt had the forearm in its box
    "hand_up":      [4.354, -1.554, 0.671, -0.689, 1.571, 1.143],
    "thumb_up":     [4.494, -1.431, 0.299, 0.008, 2.160, 2.712],        # the open thumb pointing straight up
    # where the high five waits: 1 cm further back than hand_up and 2 cm lower (5 cm further back than hand_up was
    # until the antenna moved it). The first hand_up had no room: 4 cm higher was the end of the arm's reach, and 2 cm
    # lower MoveIt had the forearm in the chassis's keep-out (the first five_low, 6 cm straight under it, was refused
    # on the robot: this file's points do not stand for the links' width).
    # Further back there is room above: from here 6 cm straight up.
    # Bryan, 2026-12-13: "high 5 and fistbump should start 2CM lower", and the high five's palm 5 degrees "more
    # towards the front", which he placed as a turn to the right of somebody facing the robot: the hand's own turn
    # about its upright axis, the last joint's. It was [4.343, -1.630, 0.822, -0.763, 1.571, 1.154]: the palm square
    # to the front by this file's sums, which the real hand was not.
    # It is 1 cm lower, not 2: under the upright hand is the wrist, and MoveIt has it in the keep-out over the
    # chassis's top (the top and 3 cm) from 1.4 cm down (asked in the rig every millimetre). 2 cm is clear only with
    # the hand 12 cm further back, behind the body, or with less than 3 cm kept over the top. Bryan, after running
    # it and the fist bump on the arm the same day: "good".
    "five_low":     [4.343, -1.652, 0.878, -0.797, 1.571, 1.241],
    # the fist with its palm down (Bryan, 2026-12-05; it was turned 45 degrees off palm up before). Palm down the hand
    # hangs 1 cm lower, so it is 6 cm further back than it was, clear of the lidar
    # Deliver holds the hand out here too: what it lets go of falls from 19 cm over the robot's top, behind the lidar
    "fist_out":     [2.143, -1.551, -0.480, -1.110, 0.999, -2.357],        # hand level over the middle of the body, fingers (knuckles) to the front, palm down
    # where the fist waits to be bumped: fist_out 2 cm lower (Bryan, 2026-12-13). Deliver stays at fist_out
    "fist_low":     [2.143, -1.474, -0.652, -1.015, 0.999, -2.357],
    "point_out":    [1.232, -1.362, -0.241, -1.538, 1.910, 0.0],        # the same over the rear deck: what turns round the column to point
}
POINT_PAN = POSES["point_out"][0]        # the shoulder's angle that points the level hand straight ahead: the hand turns with it

# A step:
#   ("hand", shape)                     the fingers, now (four curls, or eight with the sideways swings)
#   ("go", pose, speed)                 to a pose (name or joints), the fastest joint at most `speed` rad/s
#   ("hold", seconds)
#   ("sway", amplitude[6], period, cycles)   swing about where it is, a sine eased in and out
#   ("nudge", offset[6], seconds)       out to where it is + offset and back, once (a sway goes both ways: the raised
#                                       hand tipped forward comes down towards the lidar)
#   ("touch", seconds[, newtons])       (newtons: felt at this force and not the wave server's touch_force)
#   ("say", words)                      what follows is a segment said aloud (the Say server's timed words)
#   ("cue", {...})                      a moment to tell others of, on /arm/gesture_cue
#   ("touch", seconds)                  wait until somebody touches the hand, at most this long; what follows is only
#                                       done if somebody did
MOVE, PUMP = 0.6, 1.5                    # rad/s: the fastest joint in a move (the recorded wave: 0.45) and in a sway
# In time with the music (Bryan, 2026-12-05: Groove and Raise the roof "should follow the bpm"). compile() is given
# the tempo (rd_audio's /audio/beat) and a sway takes a whole number of beats, as short as the arm can do it: no
# joint faster than PUMP or harder than SWAY_ACCEL, the swing made smaller for that down to SWAY_LEAST of its size,
# and past that twice as many beats to a swing. From 90 to 180 BPM that is two beats to a sway: the hand at one end
# of its swing on every beat. A tempo that is the music's half or double gives the same sway. A timed sway is a
# segment of its own with `on_beat`, the seconds from its start to the first end of a swing: the wave server
# starts it so that this falls on a beat. With no tempo a sway keeps its own period.
# SWAY_ACCEL: the sways without music ask 6 rad/s2; at 6 a sway at 130 BPM and faster had to take four beats,
# which did not look like keeping time ("not really tracking", Bryan's first try). 10 is a quarter of what the
# UR's own joint moves allow.
FIVE_UP = (0.0, 0.18, -0.428, 0.249, 0.0, 0.0)       # from five_low 6 cm straight up, the hand as it was (the elbow ends 0.45 off straight)
GRIP = (0.85, 0.85, 0.85, 0.7)           # closed on something put in the hand: not a full fist, which strains at what is in the way
RECEIVE_FORCE = 1.5                      # N: about 150 g laid in the hand, or a lighter thing pressed into it (at rest the sensor wanders 0.4)
DELIVER_FORCE = 2.5                      # N: a tap on the hand that holds something (a bump on the fist was felt at 4.7 to 6 N on the arm)
SWAY_ACCEL, SWAY_LEAST = 10.0, 0.5       # rad/s2, and the least share of a sway's size
# Raise the roof is a push up on every beat: at two beats to a push it "looks like 1/2 the speed" (Bryan, on the
# arm at 125 BPM). A push a beat is a small one (4 cm of its 10 at 125 BPM, 6 at 100), so it may be harder and
# smaller than the Groove's sway; past about 145 BPM it is two beats to a push again.
ROOF_ACCEL, ROOF_LEAST = 16.0, 0.3
BPM_RANGE = (40.0, 240.0)
GESTURES = {
    # Bryan, 2026-12-05: "palm up should rename to receive and hand should close when it detects something is placed
    # in it". What is put in it is felt as weight on the force sensor; the hand then stays closed on it
    "receive": dict(label="Receive", glyph="\U0001FAF4", what="holds the hand out flat over the robot, palm up, for ten seconds; put something in it and it closes on it",
                    keep_hand=True,
                    steps=[("hand", OPEN), ("go", "palm_up", MOVE), ("touch", 10.0, RECEIVE_FORCE), ("hand", GRIP), ("hold", 1.5)]),
    # Bryan, 2026-12-07: "There should be a deliver, palm down. open hand when tapped". The fingers are left as they
    # are on the way out (it holds what Receive or a pick closed them on); not tapped, it goes back still holding it
    "deliver": dict(label="Deliver", glyph="\U0001FAF3", what="holds what is in the hand out over the robot, palm down, for ten seconds; tap the hand and it opens",
                    hold_hand=True,
                    steps=[("go", "fist_out", MOVE), ("touch", 10.0, DELIVER_FORCE), ("hand", OPEN), ("hold", 1.5)]),
    "raise_roof": dict(label="Raise the roof", glyph="\U0001F64C", what="palm up over the robot, pushed up and down, in time with the music when it has a steady beat",
                       steps=[("hand", OPEN_THUMB_FLAT), ("go", "roof_low", MOVE), ("go", "roof_mid", MOVE), ("sway", "roof", 1.3, 4, ROOF_ACCEL, ROOF_LEAST), ("hold", 0.3)]),      # 10 cm up and down
    # no lift in it: up there the arm is nearly straight, and 3 cm of height is half a radian of elbow
    "thumbs_up": dict(label="Thumbs up", glyph="\U0001F44D", what="a fist with the thumb up, held for three seconds",
                      steps=[("hand", THUMB_OUT), ("go", "thumb_up", MOVE), ("hold", 3.0), ("hand", OPEN)]),
    "point": dict(label="Point", glyph="\U0001F449", what="the index finger out, pointing ahead for three seconds (it can point any bearing)",
                  steps=[("hand", INDEX_OUT), ("go", "point", MOVE), ("hold", 3.0), ("hand", OPEN)]),
    "fist_bump": dict(label="Fist bump", glyph="\U0001F91C", what="holds a fist out over the robot for ten seconds; bump it and the fingers burst open",
                      steps=[("hand", FIST), ("go", "fist_low", MOVE), ("touch", 10.0), ("hand", OPEN), ("nudge", (0.0, 0.08, 0.0, 0.0, 0.0, 0.0), 0.8), ("hold", 0.6)]),       # 7 cm back
    # U+270B, not U+1F590: that one is a text character first, and browsers drew it as an outline, not an emoji
    "high_five": dict(label="High five", glyph="\u270B", what="holds the open hand up for ten seconds; slap it and it goes up",
                      # touched, the hand goes straight up and comes back (Bryan, 2026-12-05: "instead of pushing back move
                      # up")
                      steps=[("hand", OPEN_THUMB_OUT), ("go", "five_low", MOVE), ("touch", 10.0), ("nudge", FIVE_UP, 1.2), ("hold", 0.3)]),     # 6 cm up
    "groove": dict(label="Groove", glyph="\U0001F57A", what="the raised hand sways from side to side, in time with the music when it has a steady beat",
                   steps=[("hand", OPEN), ("go", "hand_up", MOVE), ("sway", (0.0, 0.0, 0.0, 0.0, 0.22, 0.0), 1.2, 8), ("hold", 0.2)]),           # the fingertips 6 cm each way
    # Bryan, 2026-12-13: "Robot Disco should count 1, 2, 3 verbally when the count expression is ran. The LED matrix
    # should display the same count down." The counting is a segment of its own that carries the words (`say`) and a
    # cue at each finger: the wave server has them spoken and starts the fingers at the moment the first sounds.
    # It went up, one to three, for an hour; then Bryan: "Switch the order to coundt down. 3,2,1". The fingers go
    # down with the number (three up, two, one): that they do was not his word but follows from it. Run on the arm
    # the same day, with the voice and the panels: "good".
    "count": dict(label="Count", glyph="\U0001F522", what="a count down: a fist, then three fingers, two, one, counted aloud and on the LED panels",
                  steps=[("hand", FIST), ("go", "hand_up", MOVE), ("hold", 0.6)]),          # the fingers are added by compile()
    # the arm only holds the hand up: the fingers are the camera's (rd_arm/mirror.py), switched on by the wave server
    "mirror": dict(label="Mirror", glyph="\U0001FA9E", what="holds the hand up for half a minute and copies the fingers of a hand held up to the camera",
                   steps=[("hand", OPEN), ("go", "hand_up", MOVE)]),                         # the hold is added by compile()
}
ARGUMENT = {"point": "bearing in degrees, left positive (0 = straight ahead)", "count": "the number it counts down from, 1 to 3",
            "mirror": "for how many seconds, 5 to 120", "groove": "for how many seconds, 3 to 120", "raise_roof": "for how many seconds, 3 to 120"}
COUNT_WORDS = ("one", "two", "three")     # said as the fingers come up, in the Say server's timed form ("[[at 0.9]] two")
COUNT_EVERY, COUNT_END = 0.9, 1.2          # s from one finger to the next, and how long the last count is held
SWAYING = ("groove", "raise_roof")         # the two that go on as long as asked (the console's run length)
MIRROR_SEC = 30.0

# ---- where things are: the UR5e's nominal geometry (a, d, alpha per joint), its base on the robot, the hand as a box
_UR5E = ((0.0, 0.1625, math.pi / 2), (-0.425, 0.0, 0.0), (-0.3922, 0.0, 0.0), (0.0, 0.1333, math.pi / 2), (0.0, 0.0997, -math.pi / 2), (0.0, 0.0996, 0.0))
ARM_BASE = (-0.52, 0.0, 0.03)            # the arm's base in base_link (rd_description/urdf/ur_mount.xacro), turned +90 degrees
ARM_YAW = math.pi / 2 + math.pi          # ... and the DH frame is the URDF base turned half round (ur base_link_inertia)
# config/keepout.yaml's boxes (x, y, z ranges in base_link): the body and the lidar on top of it as they are, 3 cm added
KEEPOUT = (((-0.235, 0.29), (-0.231, 0.231), (0.0, 0.83)),          # the chassis, with the camera on its front
           ((0.058, 0.222), (-0.082, 0.082), (0.83, 0.95)),         # the top lidar
           ((-0.235, -0.075), (-0.231, -0.071), (0.83, 0.86)))      # the GPS antenna, in the top's back right corner
FOOTPRINT = ((-0.6, 0.45), (-0.32, 0.32))
HAND_YAW = math.radians(225.0)                                   # the hand on the flange: turned this much about the tool's axis (rd_description: the same mount)
HAND_BOX = ((-0.03, 0.08), (-0.06, 0.05), (0.0, 0.2))           # the hand in its own frame: palm side +x, fingers +z
# the body itself and what stands on it, with nothing added (chassis 0.41 x 0.40 x 0.8 m, the camera in front, the
# lidar on top): what the hand keeps BODY_CLEARANCE from
BODY = (((-0.205, 0.26), (-0.201, 0.201), (-0.16, 0.80)), ((0.088, 0.192), (-0.052, 0.052), (0.80, 0.92)),
        ((-0.205, -0.105), (-0.201, -0.101), (0.80, 0.83)))            # the antenna: 69 mm across, 22 mm tall, somewhere in this corner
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
    """The hand on the tool flange, in base_link: (position, rotation whose columns are the palm's normal, the hand's
    side, the fingers)."""
    t = _frames(q)[-1]
    c, s = math.cos(HAND_YAW), math.sin(HAND_YAW)
    return t[:3, 3].copy(), t[:3, :3] @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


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
    inside = int(sum(any(all(lo - margin < v < hi + margin for v, (lo, hi) in zip(p, box)) for box in KEEPOUT) for p in pts))
    out = max(0.0, FOOTPRINT[0][0] - pts[:, 0].min(), pts[:, 0].max() - FOOTPRINT[0][1], float(np.abs(pts[:, 1]).max()) - FOOTPRINT[1][1])
    near = int(sum(any(all(lo - BODY_CLEARANCE < v < hi + BODY_CLEARANCE for v, (lo, hi) in zip(p, box)) for box in BODY) for p in hand))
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
    q = list(POSES["point_out"])
    q[0] = POINT_PAN + math.radians(b)
    return q


def _pose(ref, arg_pose=None) -> list:
    if isinstance(ref, str):
        if ref == "point":
            return list(arg_pose)
        if ref == "roof_mid":
            return [(a + b) / 2 for a, b in zip(POSES["roof_low"], POSES["roof_high"])]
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


def beat_sway(amplitude, period: float, cycles: float, bpm, accel: float = SWAY_ACCEL, least: float = SWAY_LEAST) -> tuple:
    """A sway in time with the music: (amplitude, period, cycles) for a tempo in beats per minute; as given for no
    tempo (None, 0) or one outside BPM_RANGE. `accel` is the hardest a joint may be asked (rad/s2) and `least` the
    least share of the sway's size it is worth doing at."""
    peak = max(abs(float(a)) for a in amplitude)
    if not bpm or not BPM_RANGE[0] <= float(bpm) <= BPM_RANGE[1] or peak <= 0.0:
        return list(amplitude), float(period), float(cycles)

    def share(t: float) -> float:            # how much of the swing fits in a period of t seconds
        return min(1.0, PUMP * t / (2 * math.pi * peak), accel * t * t / (4 * math.pi ** 2 * peak))
    t = 60.0 / float(bpm)
    while share(t / 2) >= least:
        t /= 2
    while share(t) < least:
        t *= 2
    k = share(t)
    return [float(a) * k for a in amplitude], t, float(max(2, round(period * cycles / t)))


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


def compile(motion: str, bpm=None) -> dict:      # noqa: A001 - the name says what it does
    """A gesture ready to run: {name, label, pre_hand, start, segments: [{q: [[6]..] at RATE, hand: [(t, curls)],
    say: words to be spoken with it in the Say server's timed form (only in Count's counting), cues: [(t, {n, of,
    seconds})] moments to tell others of,
    touch: seconds or 0, needs_touch: bool, on_beat: seconds from its start to the moment that should fall on a
    beat (only in a sway timed to the music)}], keep_hand: touched, the fingers stay as the gesture left them, hold_hand: NOT
    touched, the fingers stay as they were (pre_hand is then None: the gesture does not set them on its way out), mirror: the fingers are the camera's while it plays, beat: the
    seconds one sway takes when it was timed to the music (`bpm`, see beat_sway), else None}. ValueError for an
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
            n = int(arg) if arg else len(COUNTS) - 1
        except ValueError:
            raise ValueError(f"count: {arg!r} is not a number") from None
        if not 1 <= n < len(COUNTS):
            raise ValueError("count: 1 to 3 (the thumb is not counted)")
        down = range(n, 0, -1)                                  # three, two, one
        steps += [("say", " ".join(f"[[at {k * COUNT_EVERY:g}]] {COUNT_WORDS[i - 1]}" for k, i in enumerate(down)))]
        for i in down:
            steps += [("cue", {"n": i, "of": n, "seconds": COUNT_EVERY + (COUNT_END if i == 1 else 0.0)}), ("hand", COUNTS[i]), ("hold", COUNT_EVERY)]
        steps += [("hold", COUNT_END), ("hand", OPEN)]
    elif name == "mirror":
        try:
            sec = float(arg) if arg else MIRROR_SEC
        except ValueError:
            raise ValueError(f"mirror: {arg!r} is not a number of seconds") from None
        if not 5.0 <= sec <= 120.0:                # also false for nan
            raise ValueError("mirror: 5 to 120 seconds")
        steps += [("hold", sec)]
    elif name in SWAYING and arg:
        try:
            sec = float(arg)
        except ValueError:
            raise ValueError(f"{name}: {arg!r} is not a number of seconds") from None
        if not 3.0 <= sec <= 120.0:                # also false for nan
            raise ValueError(f"{name}: 3 to 120 seconds")
        steps = [(s[0], s[1], s[2], sec / float(s[2])) + tuple(s[4:]) if s[0] == "sway" else s for s in steps]
    elif arg:
        raise ValueError(f"{name} takes no argument")
    pre_hand, start, segments = None, None, []
    seg = None
    q = None
    after_touch = False
    beat = None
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
            amp = [(b - a) / 2 for a, b in zip(POSES["roof_low"], POSES["roof_high"])] if step[1] == "roof" else step[1]
            amp, period, cycles = beat_sway(amp, float(step[2]), float(step[3]), bpm, *[float(v) for v in step[4:6]])
            if bpm and BPM_RANGE[0] <= float(bpm) <= BPM_RANGE[1]:
                beat = period
                if len(seg["q"]) > 1 or seg["hand"]:           # what came before is its own segment: this one waits for the beat
                    segments.append(seg)
                    seg = {"q": [list(q)], "hand": [], "touch": 0.0, "needs_touch": False}
                seg["on_beat"] = period / 4
            seg["q"] += _sway(q, amp, period, cycles)
        elif kind == "nudge":
            seg["q"] += _nudge(q, step[1], float(step[2]))
        elif kind == "say":                            # what follows is said aloud: a segment of its own, started with the voice
            if len(seg["q"]) > 1 or seg["hand"]:
                segments.append(seg)
            seg = {"q": [list(q)], "hand": [], "touch": 0.0, "needs_touch": False, "say": str(step[1]), "cues": []}
        elif kind == "cue":                            # a moment others are told about (the LED panels show the count)
            seg.setdefault("cues", []).append((t, dict(step[1])))
        elif kind == "touch":
            seg["touch"] = float(step[1])
            seg["touch_force"] = float(step[2]) if len(step) > 2 else None
            segments.append(seg)
            after_touch = True
            seg = {"q": [list(q)], "hand": [], "touch": 0.0, "needs_touch": True}
        else:
            raise ValueError(f"{name}: no such step {kind!r}")
    if seg is not None and (len(seg["q"]) > 1 or seg["hand"] or not after_touch):
        segments.append(seg)
    g = GESTURES[name]
    return {"name": name, "label": g["label"], "pre_hand": pre_hand, "start": start, "segments": segments, "mirror": name == "mirror", "beat": beat,
            "keep_hand": bool(g.get("keep_hand")), "hold_hand": bool(g.get("hold_hand"))}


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
