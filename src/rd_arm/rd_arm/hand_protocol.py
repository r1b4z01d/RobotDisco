"""The AmazingHand's ASCII line protocol (firmware/AmazingHand ESP32), ROS-free.

    J:<a0>,<a1>,<a2>,<a3>,<a4>,<a5>,<a6>,<a7>,<speed>\\n   per-servo angle offsets in degrees (4 fingers x 2)
    Q\\n  ->  K:<uptime_ms>\\n                               liveness probe
    S:<f0>,<f1>,<f2>,<f3>,<a0>,<a1>,<a2>,<a3>\\n            (firmware with state streaming) flex + abduct

UDP :8766, one line per datagram (the hand is an ESP32 on 2.4 GHz Wi-Fi with 12-25 % loss; TCP :8765 is
the legacy transport and stalls seconds late on that link). Per-finger "curl" in [0, 1] maps to the two
servos of that finger through the open / close tables (verbatim from v1).
"""
from __future__ import annotations

from collections.abc import Mapping

# The fingers as they are wired on the robot's hand, servos numbered 1..8 on the bus (checked on the hand with the
# console's sliders, Bryan, 2026-11-20):
#   1 2 index    3 4 middle    5 6 pinky    7 8 thumb
# This is also the order of the four curl channels everywhere (/hand/curls, the datasets' action and state columns,
# the policies): channel 0 is the index, 1 the middle, 2 the pinky, 3 the thumb. The channel ORDER is what every
# recorded dataset and trained model is in and must not change. (The datasets' column names call the pinky "ring":
# rd_vla/schema.py.)
FINGER_ORDER = ("index", "middle", "pinky", "thumb")
FINGER_TO_SERVO = {"index": (0, 1), "middle": (2, 3), "pinky": (4, 5), "thumb": (6, 7)}
JOINT_OPEN_OFFSETS = (-35.0, 35.0, -35.0, 35.0, -35.0, 35.0, -35.0, 35.0)
JOINT_CLOSE_OFFSETS = (90.0, -90.0, 90.0, -90.0, 90.0, -90.0, 70.0, -70.0)
DEFAULT_SPEED = 600          # firmware units 50..2000. What the hand node sends /hand/curls at (teleop and policy runs)
                             # and what the Backdoor page's speed box starts at (Bryan, 2026-12-04; 200 before)
SPEED_MIN, SPEED_MAX = 50, 2000


def clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else 1.0 if x > 1.0 else x


def curls_to_offsets(curls) -> list[float]:
    """Per-finger curl in [0,1] (mapping, or [index, middle, pinky, thumb]) -> 8 per-servo offsets (deg)."""
    if isinstance(curls, Mapping):
        vals = [float(curls.get(f, 0.0)) for f in FINGER_ORDER]
    else:
        vals = [float(v) for v in curls]
        if len(vals) != 4:
            raise ValueError(f"need 4 curls, got {len(vals)}")
    out = [0.0] * 8
    for f, c in zip(FINGER_ORDER, vals):
        c = clamp01(c)
        for s in FINGER_TO_SERVO[f]:
            out[s] = JOINT_OPEN_OFFSETS[s] + (JOINT_CLOSE_OFFSETS[s] - JOINT_OPEN_OFFSETS[s]) * c
    return out


ABDUCT_MAX_DEG = 20.0      # the sideways spread per finger, +-20 deg (the mechanism's limit)


# Which way a finger's sideways swing spreads the hand, [index, middle, pinky, thumb]. From the hand's own firmware
# (Amazing_Hand_Demo.ino, Side = 1: a right hand), whose SpreadHand swings the index one way (+) and the ring and the
# thumb the other (-), the middle staying where it is. Its middle entry is the way towards the index.
SPREAD_SIGN = (1.0, 1.0, -1.0, -1.0)


def spread_to_abduct(spread) -> list[float]:
    """How far each finger is spread away from the others, 0 to 1 ([index, middle, third, thumb]; the middle's is
    towards the index) -> the hand's abductions, -1 to 1."""
    if len(spread) != 4:
        raise ValueError(f"need 4 spreads, got {len(spread)}")
    return [max(-1.0, min(1.0, float(v))) * sign for v, sign in zip(spread, SPREAD_SIGN)]


# The hand spread as wide as its firmware's own spread gesture takes it (HAND_CTRL.h SpreadHand, Side 1): the index
# at (4, 90), the third finger and the thumb at (-90, -4), which is 47 degrees sideways and a little past open. The
# middle finger is left open. More than ABDUCT_MAX_DEG, which is what a finger gets at any curl.
SPREAD_POSE = (4.0, 90.0, -35.0, 35.0, -90.0, -4.0, -90.0, -4.0)


def curls_spread_to_offsets(curls, spread) -> list[float]:
    """Four curls [0,1] and how far each finger is spread, 0 to 1 -> 8 per-servo offsets (deg): each finger part of
    the way from where its curl puts it to where the firmware's spread gesture does. Spread 0 is curls_to_offsets."""
    if len(curls) != 4 or len(spread) != 4:
        raise ValueError(f"need 4 curls + 4 spreads, got {len(curls)} + {len(spread)}")
    out = curls_to_offsets([float(v) for v in curls])
    for i, f in enumerate(FINGER_ORDER):
        s = clamp01(float(spread[i]))
        for servo in FINGER_TO_SERVO[f]:
            out[servo] += s * (SPREAD_POSE[servo] - out[servo])
    return out


def shape_to_offsets(shape) -> list[float]:
    """A gesture's hand shape (rd_arm/gestures.py) with a sideways part -> 8 per-servo offsets (deg): eight numbers
    are the four curls and each finger's sideways swing (-1 to 1); twelve add how far each finger goes on from there
    towards the firmware's widest spread (0 to 1, SPREAD_POSE)."""
    shape = [float(v) for v in shape]
    if len(shape) not in (8, 12):
        raise ValueError(f"a hand shape with a sideways part is 8 or 12 numbers, got {len(shape)}")
    out = flex_abduct_to_offsets(shape[:4], shape[4:8])
    for i, f in enumerate(FINGER_ORDER):
        s = clamp01(shape[8 + i]) if len(shape) == 12 else 0.0
        for servo in FINGER_TO_SERVO[f]:
            out[servo] += s * (SPREAD_POSE[servo] - out[servo])
    return out


def flex_abduct_to_offsets(flex, abduct) -> list[float]:
    """Per-finger flex [0,1] and abduction [-1,1] -> 8 per-servo offsets (deg). v1's amazing_hand_client.

    A finger's two servos are A (even) and B (odd): flex = (A - B) / 2 and abduct = (A + B) / 2, so
    A = flex_angle + abd and B = -flex_angle + abd, where flex_angle runs servo A's open..close range and
    abd = abduct * ABDUCT_MAX_DEG. With abduct 0 this is curls_to_offsets.
    """
    flex, abduct = [float(v) for v in flex], [float(v) for v in abduct]
    if len(flex) != 4 or len(abduct) != 4:
        raise ValueError(f"need 4 flex + 4 abduct, got {len(flex)} + {len(abduct)}")
    out = [0.0] * 8
    for i, f in enumerate(FINGER_ORDER):
        a, b = FINGER_TO_SERVO[f]
        flex_angle = JOINT_OPEN_OFFSETS[a] + (JOINT_CLOSE_OFFSETS[a] - JOINT_OPEN_OFFSETS[a]) * clamp01(flex[i])
        abd = max(-1.0, min(1.0, abduct[i])) * ABDUCT_MAX_DEG
        out[a], out[b] = flex_angle + abd, -flex_angle + abd
    return out


def offsets_to_curls(offsets) -> list[float]:
    """Inverse of curls_to_offsets (mean over a finger's two servos)."""
    out = []
    for f in FINGER_ORDER:
        acc = 0.0
        for s in FINGER_TO_SERVO[f]:
            span = JOINT_CLOSE_OFFSETS[s] - JOINT_OPEN_OFFSETS[s]
            acc += (float(offsets[s]) - JOINT_OPEN_OFFSETS[s]) / span
        out.append(clamp01(acc / 2.0))
    return out


def format_joint_command(offsets, speed: int = DEFAULT_SPEED) -> str:
    vals = [float(v) for v in offsets]
    if len(vals) != 8:
        raise ValueError(f"need 8 offsets, got {len(vals)}")
    speed = int(max(SPEED_MIN, min(SPEED_MAX, int(speed))))
    return "J:" + ",".join(f"{v:.1f}" for v in vals) + f",{speed}\n"


def parse_joint_command(line: str):
    """'J:...' -> (offsets[8], speed) or None (what the fake hand and the recorder parse)."""
    line = line.strip()
    if not line.startswith("J:"):
        return None
    parts = line[2:].split(",")
    if len(parts) != 9:
        return None
    try:
        return [float(v) for v in parts[:8]], int(float(parts[8]))
    except ValueError:
        return None


def parse_state_line(line: str):
    """'S:f0,f1,f2,f3,a0,a1,a2,a3' -> (flex[4], abduct[4]) or None."""
    line = line.strip()
    if not line.startswith("S:"):
        return None
    parts = line[2:].split(",")
    if len(parts) != 8:
        return None
    try:
        vals = [float(v) for v in parts]
    except ValueError:
        return None
    return vals[:4], vals[4:]
