#!/usr/bin/env bash
# The hand tracker for the arm's "mirror" gesture (rd_arm/mirror.py): MediaPipe's hand landmarker in its own venv.
#
# MediaPipe brings numpy 2 and its own OpenCV, which ROS's Python cannot live with, so the tracker runs as a worker
# process (rd_arm/hand_tracker_worker.py) in this venv and never in a node. It runs on the CPU, only while the mirror
# is on. On the Orin, 2026-12-04 (MediaPipe 1.3.0): 60 ms a 1280x720 picture, a little over half a core at the
# camera's 15 pictures a second; the venv is 475 MB.
#
# Usage (on the robot, online):   ./setup_handtrack.sh
set -euo pipefail

VENV="$HOME/.robot_face/handtrack-venv"
MODEL="$HOME/.robot_face/hand_landmarker.task"
MODEL_URL="${HANDTRACK_MODEL_URL:-https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task}"
WORKER="$HOME/RobotDisco/src/rd_arm/rd_arm/hand_tracker_worker.py"

mkdir -p "$HOME/.robot_face"
[ -x "$VENV/bin/python" ] || python3 -m venv "$VENV"
"$VENV/bin/pip" install --upgrade pip >/dev/null
"$VENV/bin/pip" install "mediapipe>=1.3,<2"
if [ ! -s "$MODEL" ]; then
  "$VENV/bin/python" - "$MODEL_URL" "$MODEL" <<'PY'
import os, sys, urllib.request
url, path = sys.argv[1:3]
data = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "python-urllib"}), timeout=120).read()
if len(data) < 1_000_000:
    raise SystemExit(f"the model came back as {len(data)} bytes: not it")
with open(path + ".part", "wb") as f:
    f.write(data)
os.replace(path + ".part", path)
print("model:", path, len(data), "bytes")
PY
fi

# prove the worker starts and answers a frame
if [ -f "$WORKER" ]; then
  "$VENV/bin/python" - "$VENV/bin/python" "$WORKER" "$MODEL" <<'PY'
import json, struct, subprocess, sys, time
py, worker, model = sys.argv[1:4]
t0 = time.time()
p = subprocess.Popen([py, worker, "--model", model], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
hello = json.loads(p.stdout.readline() or b"{}")
if not hello.get("ready"):
    raise SystemExit(f"the hand tracker did not start: {hello}")
took = []
for i in range(12):
    p.stdin.write(struct.pack("<III", 640, 480, 66 * (i + 1)) + bytes(640 * 480 * 3))
    p.stdin.flush()
    took.append(json.loads(p.stdout.readline())["ms"])
p.stdin.close()
p.wait(timeout=5)
print(f"hand tracker: MediaPipe {hello.get('mediapipe')}, ready in {time.time() - t0:.1f} s, {sorted(took)[len(took) // 2]:.0f} ms a 640x480 frame with no hand in it")
PY
fi
