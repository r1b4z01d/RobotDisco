"""Where the console's own time goes: a few seconds of looking at what every thread is doing (GET /api/debug/stacks).

The Orin is short of cores while driving and the console alone took half of one with nobody watching a page (ledger,
Orin load). This answers "which thread, doing what" with nothing to install: each thread's share of a core over the
window (from /proc) and the lines it was found on most often. A thread that waits shows a line too, so read the share
first; and a busy thread is mostly caught where it lets go of the interpreter (a wait, a read), not in the Python it
runs between, so the lines say which loop it is in more than which statement is slow. Looking costs a little itself (every thread's stack, a hundred times a second)."""
from __future__ import annotations

import os
import sys
import threading
import time
from collections import Counter
from pathlib import Path


def _cpu_seconds() -> dict:
    """native thread id -> seconds of processor it has used (user and system), for this process's threads."""
    out, hz = {}, os.sysconf("SC_CLK_TCK")
    try:
        tids = os.listdir("/proc/self/task")
    except OSError:
        return out
    for tid in tids:
        try:
            stat = Path(f"/proc/self/task/{tid}/stat").read_text()
            rest = stat[stat.rindex(")") + 2:].split()
            out[int(tid)] = (int(rest[11]) + int(rest[12])) / hz
        except (OSError, ValueError, IndexError):
            pass
    return out


def sample(seconds: float = 5.0, every: float = 0.01, depth: int = 6, lines: int = 4) -> dict:
    """Watch for `seconds`: {"seconds", "samples", "threads": [{"name", "cpu_pct", "where": [{"share", "stack"}]}]},
    the busiest thread first. A stack reads innermost first, "file:function:line < its caller < ...", `depth` deep."""
    seconds, me = max(0.2, min(30.0, float(seconds))), threading.get_ident()
    seen: dict = {}
    before, t0, n = _cpu_seconds(), time.monotonic(), 0
    while time.monotonic() - t0 < seconds:
        for ident, frame in sys._current_frames().items():
            if ident == me:
                continue
            stack = []
            while frame is not None and len(stack) < depth:
                stack.append(f"{Path(frame.f_code.co_filename).name}:{frame.f_code.co_name}:{frame.f_lineno}")
                frame = frame.f_back
            seen.setdefault(ident, Counter())[" < ".join(stack)] += 1
        n += 1
        time.sleep(every)
    took, after = time.monotonic() - t0, _cpu_seconds()
    by_ident = {t.ident: t for t in threading.enumerate()}
    threads = []
    for ident, where in seen.items():
        t = by_ident.get(ident)
        native = getattr(t, "native_id", None)
        cpu = (after.get(native, 0.0) - before.get(native, 0.0)) / took * 100 if native in before else None
        threads.append({"name": t.name if t else f"gone-{ident}", "cpu_pct": None if cpu is None else round(cpu, 1),
                        "where": [{"share": round(c / max(1, n), 2), "stack": s} for s, c in where.most_common(lines)]})
    threads.sort(key=lambda d: -(d["cpu_pct"] or 0.0))
    named = {getattr(t, "native_id", None) for t in by_ident.values()}
    other = sum(after[k] - before.get(k, 0.0) for k in after if k not in named) / took * 100      # threads Python does not run (DDS, the encoders)
    return {"seconds": round(took, 2), "samples": n, "threads": threads, "other_threads_cpu_pct": round(other, 1)}
