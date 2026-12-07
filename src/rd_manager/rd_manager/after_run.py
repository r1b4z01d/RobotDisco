"""Ask after a run: when a policy run or a recorded take ends, the robot asks by voice how it went, a rating of 1 to 5
and any notes, and the answer is kept where the pages already show ratings and notes (Bryan, 2026-12-06).

  a policy run   -> its record, <evals>/<run>/eval.json (rating, notes): the Evals page
  a recorded take -> its episode's entry in the dataset's meta/annotations.json (rating, notes): the Datasets page.
                     It goes through the teleop node, which knows the take's episode number, or holds the answer
                     until the take is on disk.

This object decides WHEN to ask and keeps the answers; the voice node asks and listens (rd_voice/debrief.py, the
topics /voice/debrief and /voice/debrief_result). It is off until its switch on the VLA Teleop page is turned on, and
the switch is kept in <data>/ask_after_run.json.

A run is seen ending by its record appearing: the policy runner makes the run's folder as it starts and writes
eval.json with `ended` in it when it is over (rd_vla/policy_runner.py). A take is seen ending by the teleop node's count
of SAVEs going up (`takes` in /teleop/state). Nothing is asked about what ended before the console started or while the
switch was off, about a run that never took a step, or with the microphone muted. The next take or the next run
starting ends a question still open.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Callable, Optional

FRESH_S = 90.0               # a run's record older than this is not asked about (a renamed run is not a new one)
PENDING_S = 2 * 3600.0       # a run folder with no ending for this long is forgotten
ANSWER_S = 150.0             # an answer later than this after the question is not waited for


class AfterRun:
    def __init__(self, file: Path, evals, send: Callable[[dict], None], to_take: Callable[[str, dict], None],
                 note: Callable[[str], None] = lambda s: None, now: Callable[[], float] = time.time):
        """`evals`: the EvalRegistry. `send`: a message to the voice node. `to_take(name, args)`: a command to the
        teleop node ("rating" {stars} / "notes" {text}) for its newest take. `note`: a line for the teleop page's log."""
        self.file, self.evals, self.send, self.to_take, self.note, self.now = Path(file), evals, send, to_take, note, now
        self._enabled: Optional[bool] = None
        self.asking: Optional[dict] = None       # {id, about, name | takes, label, t}
        self.last: dict = {}                     # how the last question ended: {about, label, rating, notes: bool, ended, t}
        self._n = 0
        self._known: Optional[set] = None        # the run folders already seen
        self._dir_stamp = None
        self._pending: dict = {}                 # run folder -> when it was first seen
        self._asked: set = set()                 # the `created` of the runs asked about: a run renamed is not a new run
        self._takes: Optional[int] = None
        self._was = {"recording": False, "policy_running": False}

    # ---- the switch
    @property
    def enabled(self) -> bool:
        if self._enabled is None:
            try:
                self._enabled = bool(json.loads(self.file.read_text()).get("enabled", False))
            except (OSError, ValueError, AttributeError):
                self._enabled = False
        return self._enabled

    def set_enabled(self, on: bool) -> None:
        tmp = self.file.with_suffix(".tmp")
        tmp.write_text(json.dumps({"enabled": bool(on)}) + "\n")
        tmp.replace(self.file)
        self._enabled = bool(on)
        if not on:
            self._drop("switched off")

    def state(self) -> dict:
        a = self.asking
        return {"enabled": self.enabled, "asking": {"about": a["about"], "label": a["label"]} if a else None, "last": self.last or None}

    # ---- when to ask
    def tick(self, teleop: Optional[dict] = None, mic_muted: bool = False) -> None:
        """Once a second: the teleop node's state as the bridge has it ({"running": False} when it is not heard)."""
        t = teleop or {}
        now = self.now()
        if self.asking and now - self.asking["t"] > ANSWER_S:
            self._drop("no answer came back")
        recording, running = bool(t.get("recording")), bool(t.get("policy_running"))
        if self.asking and ((recording and not self._was["recording"]) or (running and not self._was["policy_running"])):
            self._drop("the next one started")
        self._was = {"recording": recording, "policy_running": running}

        takes = t.get("takes") if t.get("running") else None
        if isinstance(takes, int):
            if self._takes is not None and takes > self._takes and self.enabled:
                self._ask("episode", "that take", mic_muted, takes=takes)
            self._takes = takes
        else:
            self._takes = None                   # the teleop node is away: its count starts again with it

        for name in self._ended_runs(now):
            if self.enabled:
                self._ask("run", f"run {name}", mic_muted, name=name)

    def _ended_runs(self, now: float) -> list:
        """The runs whose record has just been written (a step taken, fresh)."""
        d = Path(self.evals.dir)
        try:
            stamp = os.stat(d).st_mtime_ns
        except OSError:
            self._known = self._known if self._known is not None else set()
            return []
        if stamp != self._dir_stamp:
            try:
                names = {e.name for e in os.scandir(d) if e.is_dir() and not e.name.startswith(".")}
            except OSError:
                return []
            if self._known is not None:
                for n in names - self._known:
                    self._pending[n] = now
            self._known, self._dir_stamp = names, stamp
        out = []
        for name, seen in list(self._pending.items()):
            try:
                rec = json.loads((d / name / "eval.json").read_text())
            except (OSError, ValueError):
                rec = {}
            if "ended" in rec:
                del self._pending[name]
                created = rec.get("created")
                if (int(rec.get("steps") or 0) > 0 and isinstance(created, (int, float)) and now - created < FRESH_S
                        and created not in self._asked):
                    self._asked.add(created)
                    out.append(name)
            elif now - seen > PENDING_S:
                del self._pending[name]
        return out

    def _ask(self, about: str, label: str, mic_muted: bool, **key) -> None:
        if mic_muted:
            self.note(f"not asked how {label} went: the microphone is muted")
            return
        if self.asking:
            self._drop("another one ended")
        self._n += 1
        self.asking = {"id": f"{about}-{int(self.now())}-{self._n}", "about": about, "label": label, "t": self.now(), **key}
        self.send({"id": self.asking["id"], "about": about})
        self.note(f"asking how {label} went")

    def _drop(self, why: str) -> None:
        a, self.asking = self.asking, None
        if a:
            self.send({"id": a["id"], "cancel": True})
            self.note(f"the question about {a['label']} was dropped: {why}")

    # ---- the answer
    def result(self, d: dict, teleop: Optional[dict] = None) -> None:
        """A message from the voice node: {id, rating} / {id, notes} as each is answered, {id, done, ended} at the end."""
        a = self.asking
        if not a or not isinstance(d, dict) or d.get("id") != a["id"]:
            return
        try:
            if not d.get("done"):
                if isinstance(d.get("rating"), int) and 1 <= d["rating"] <= 5:
                    self._keep(a, "rating", d["rating"], teleop)
                if isinstance(d.get("notes"), str) and d["notes"].strip():
                    self._keep(a, "notes", d["notes"].strip(), teleop)
                return
            self.asking = None
            ended = str(d.get("ended") or "")
            self.last = {"about": a["about"], "label": a["label"], "rating": a.get("rating"), "notes": bool(a.get("notes")),
                         "ended": ended, "t": self.now()}
            if a.get("rating") is None:
                self.note(f"{a['label']}: no rating by voice ({ended or 'no answer'})")
        except Exception as e:  # noqa: BLE001  the answer must never take the console's thread down
            self.note(f"{a['label']}: the answer was not kept: {type(e).__name__}: {e}")

    def _keep(self, a: dict, field: str, value, teleop: Optional[dict]) -> None:
        a[field] = value
        shown = "★" * value if field == "rating" else "notes"
        if a["about"] == "run":
            if field == "notes":                 # beside what a person may have typed meanwhile, not over it
                try:
                    had = str(json.loads((Path(self.evals.dir) / a["name"] / "eval.json").read_text()).get("notes") or "").strip()
                except (OSError, ValueError):
                    had = ""
                value = f"{had}; {value}" if had and value not in had else value
            self.evals.annotate(a["name"], {field: value})
            self.note(f"{a['label']}: {shown} by voice")
            return
        takes = (teleop or {}).get("takes")
        if takes != a["takes"]:                  # a newer take is the teleop node's "newest" now: not on that one
            self.note(f"that take's {field} was not kept: another take was saved meanwhile")
            return
        self.to_take("rating", {"stars": value}) if field == "rating" else self.to_take("notes", {"text": value})
        self.note(f"the take: {shown} by voice")
