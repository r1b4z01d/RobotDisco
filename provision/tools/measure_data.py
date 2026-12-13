#!/usr/bin/env python3
"""How much data an open Live page and one camera stream use, in GB an hour, with the console as it is switched
(Backdoor, Low Data: rd_manager/low_data.py). It asks what the page asks, as often as the page does, and counts the
bytes of the replies; nothing is sent to the robot but GETs, and nothing of the GPS is asked.

    provision/tools/measure_data.py http://<console> [--camera scene] [--layers s2e,velodyne] [--seconds 20]

Run it once with the switch off and once with it on. The page's own files (the robot's model, the scripts) are not
counted: a browser fetches them once and keeps them.
"""
import argparse
import json
import threading
import time
import urllib.request

REPLY_HEAD = 160          # a reply's status line and headers, roughly, which a byte count of the body leaves out


def get(url, timeout=6.0):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read()


def poll(url, wait_s, seconds, out, name):
    """Ask `url`, wait `wait_s` after each reply (as the page's loop does), for `seconds`."""
    end, n, size = time.time() + seconds, 0, 0
    while time.time() < end:
        try:
            size += len(get(url)) + REPLY_HEAD
            n += 1
        except OSError:
            pass
        time.sleep(wait_s)
    out[name] = (n, size)


def stream(url, seconds, out, name):
    end, size, frames = time.time() + seconds, 0, 0
    try:
        with urllib.request.urlopen(url, timeout=6.0) as r:
            while time.time() < end:
                chunk = r.read1(65536)
                if not chunk:
                    break
                size += len(chunk)
                frames += chunk.count(b"--frame")
    except OSError:
        pass
    out[name] = (frames, size)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("console", help="the console's address, such as http://robot or http://127.0.0.1:8081")
    ap.add_argument("--camera", default="scene", help="the camera stream to watch ('' = none)")
    ap.add_argument("--layers", default="s2e", help="lidar layers switched on in Live, comma separated ('' = none)")
    ap.add_argument("--seconds", type=float, default=20.0)
    a = ap.parse_args()
    base = a.console.rstrip("/")
    low = json.loads(get(base + "/api/low_data"))
    mode = "low" if low["on"] else "usual"
    wait = {k: v[mode] / 1000.0 for k, v in low["page_ms"].items()}
    out, jobs = {}, []

    def start(fn, *args):
        t = threading.Thread(target=fn, args=args, daemon=True)
        t.start()
        jobs.append(t)

    start(poll, base + "/api/tf", wait["tf"], a.seconds, out, "robot in Live (/api/tf)")
    start(poll, base + "/api/nav", wait["nav"], a.seconds, out, "plans and zones (/api/nav)")
    start(poll, base + "/api/apriltags", wait["tags"], a.seconds, out, "tags (/api/apriltags)")
    for layer in [x for x in a.layers.split(",") if x]:
        start(poll, f"{base}/api/cloud.bin?name={layer}&max=5000", wait["clouds"], a.seconds, out, f"lidar points, {layer}")
    if a.camera:
        start(stream, f"{base}/cam/{a.camera}.mjpg?fps=10", a.seconds, out, f"camera stream, {a.camera}")
    for t in jobs:
        t.join()
    print(f"Low Data is {'ON' if low['on'] else 'off'}; {a.seconds:.0f} s each")
    total = 0.0
    for name, (n, size) in sorted(out.items()):
        gb_h = size / a.seconds * 3600 / 1e9
        total += gb_h
        print(f"  {name:32s} {n:5d} replies  {size / max(1, n) / 1000:7.1f} kB each  {gb_h:6.3f} GB/h")
    print(f"  {'together':32s} {'':5s} {'':17s} {total:6.3f} GB/h   (costmaps and the LED panels are not in this)")


if __name__ == "__main__":
    main()
