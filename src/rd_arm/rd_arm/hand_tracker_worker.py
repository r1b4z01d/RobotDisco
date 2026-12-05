#!/usr/bin/env python3
"""The hand tracker, run by rd_arm/mirror.py in its own Python (provision/setup_handtrack.sh's venv): MediaPipe wants
a newer numpy and OpenCV than ROS's, so it never shares a process with the nodes.

    stdin   a frame: 12 bytes (width, height, milliseconds; little-endian uint32) and width * height * 3 bytes of RGB
    stdout  a line of JSON a frame: {"hands": [{"score", "side", "points": [[x, y, z] * 21]}], "ms": time taken}
            x, y and z in pixels of the frame. The first line is {"ready": true} or {"error": "..."}.

It stops when stdin closes. No frame is kept or written anywhere.
"""
import argparse
import json
import struct
import sys
import time


def read_exact(stream, n: int) -> bytes:
    out = bytearray()
    while len(out) < n:
        chunk = stream.read(n - len(out))
        if not chunk:
            return b""
        out += chunk
    return bytes(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--hands", type=int, default=2)
    args = ap.parse_args()
    out = sys.stdout
    try:
        import numpy as np
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        tracker = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=args.model), num_hands=args.hands, running_mode=vision.RunningMode.VIDEO))
    except Exception as e:  # noqa: BLE001 - whatever it is, the node has to hear it
        out.write(json.dumps({"error": f"{type(e).__name__}: {e}"[:300]}) + "\n")
        out.flush()
        return 1
    out.write(json.dumps({"ready": True, "mediapipe": mp.__version__}) + "\n")
    out.flush()
    stdin = sys.stdin.buffer
    last_ms = -1
    while True:
        head = read_exact(stdin, 12)
        if not head:
            return 0
        w, h, ms = struct.unpack("<III", head)
        data = read_exact(stdin, w * h * 3)
        if not data:
            return 0
        t0 = time.monotonic()
        ms = max(int(ms), last_ms + 1)                   # the tracker wants its clock to go forwards
        last_ms = ms
        hands = []
        try:
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.frombuffer(data, np.uint8).reshape(h, w, 3))
            r = tracker.detect_for_video(image, ms)
            for marks, side in zip(r.hand_landmarks, r.handedness):
                hands.append({"score": round(float(side[0].score), 3), "side": side[0].category_name,
                              "points": [[round(p.x * w, 1), round(p.y * h, 1), round(p.z * w, 1)] for p in marks]})
        except Exception as e:  # noqa: BLE001 - one bad frame is not the end of it
            out.write(json.dumps({"hands": [], "error": f"{type(e).__name__}: {e}"[:200]}) + "\n")
            out.flush()
            continue
        out.write(json.dumps({"hands": hands, "ms": round((time.monotonic() - t0) * 1000.0, 1)}) + "\n")
        out.flush()


if __name__ == "__main__":
    sys.exit(main())
