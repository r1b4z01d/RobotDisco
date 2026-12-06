#!/usr/bin/env python3
"""A stand-in for rd_arm/hand_tracker_worker.py: the same pipes, no MediaPipe. The frame's first byte says which hand
it "sees": 0 none, then hand_shapes.SHAPES in order (1 open, 2 fist, 3 thumbs_up, 4 point, 5 victory)."""
import json
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hand_shapes  # noqa: E402


def read_exact(stream, n):
    out = bytearray()
    while len(out) < n:
        chunk = stream.read(n - len(out))
        if not chunk:
            return b""
        out += chunk
    return bytes(out)


print(json.dumps({"ready": True, "mediapipe": "stand-in"}), flush=True)
names = list(hand_shapes.SHAPES)
while True:
    head = read_exact(sys.stdin.buffer, 12)
    if not head:
        break
    w, h, ms = struct.unpack("<III", head)
    data = read_exact(sys.stdin.buffer, w * h * 3)
    if not data:
        break
    hands = []
    if 1 <= data[0] <= len(names):
        hands = [{"score": 0.97, "side": "Right", "points": hand_shapes.hand(hand_shapes.SHAPES[names[data[0] - 1]], centre=(w / 2, h * 0.7))},
                 {"score": 0.95, "side": "Left", "points": hand_shapes.hand(hand_shapes.SHAPES["open"], scale=0.4, centre=(w / 5, h / 2))}]     # someone further off
    elif data[0] == 100:                         # an open hand with its fingers spread wide
        hands = [{"score": 0.97, "side": "Right", "points": hand_shapes.hand(hand_shapes.SHAPES["open"], centre=(w / 2, h * 0.7), spread=26.0, thumb_out=50.0)}]
    print(json.dumps({"hands": hands, "ms": 1.0}), flush=True)
