"""When the hand node cycles the hand's supply by itself (Bryan, 2026-12-07: "yes" to having the node recover a hand
that is off the network after an arm start).

The hand boots when the tool connector's 12 V comes on, and now and then it does not join the Wi-Fi: it then stays off
until its supply is cycled (the Robot page's Recover Hand, /hand/power_cycle in freedrive.py). This object decides when
the node does that by itself. ROS-free: the node feeds it once a second and acts on what it says.

  - Only after a START: the node's own, or the arm seen coming up (the supply with it). A hand that has answered since
    is never cycled, however quiet it goes later: a cycle makes it let go of what it holds.
  - Only with the supply SEEN on. No reading, an old one or 0 V: nothing is done and no try is used up (the arm is often
    switched off on purpose). The wait starts when the supply is first seen on.
  - It waits `wait_s` for the first cycle and `between_s` after each one, so a hand that is still booting is left to.
  - `tries` cycles at most, then it says so once and leaves the hand alone until the next start: with the Wi-Fi itself
    down no cycle helps.
  - A cycle that was refused or could not be asked for is not a try, and is asked again only after `between_s`.
"""
from __future__ import annotations

import time
from typing import Callable, Optional

CYCLE, GAVE_UP = "cycle", "gave up"


class Recovery:
    def __init__(self, wait_s: float = 60.0, tries: int = 3, between_s: float = 60.0, now: Callable[[], float] = time.monotonic):
        self.wait_s, self.tries, self.between_s, self.now = float(wait_s), int(tries), float(between_s), now
        self.armed = True                    # a start not yet answered
        self.done = 0                        # cycles since that start
        self.since: Optional[float] = None   # the supply on and no answer, since when (or the last cycle)
        self.gave_up = False

    def start(self) -> None:
        """A start: the arm came up."""
        self.armed, self.done, self.since, self.gave_up = True, 0, None, False

    @property
    def watching(self) -> bool:
        """Is the supply's reading still needed?"""
        return self.armed and not self.gave_up

    def step(self, answering: bool, supply_on: Optional[bool], enabled: bool = True) -> Optional[str]:
        """Once a second. `supply_on`: True at 12 V, False at 0 V, None when not known. Returns CYCLE when the supply is
        to be cycled now, GAVE_UP once when the tries are used up, else None."""
        if answering:
            self.armed, self.done, self.since, self.gave_up = False, 0, None, False
            return None
        if not self.armed or not enabled:
            self.since = None
            return None
        if supply_on is not True:
            self.since = None
            if supply_on is False:           # switched off: when it comes back that is a start of its own
                self.done, self.gave_up = 0, False
            return None
        now = self.now()
        if self.since is None:
            self.since = now
        if self.gave_up or now - self.since < (self.wait_s if self.done == 0 else self.between_s):
            return None
        if self.done >= self.tries:
            self.gave_up = True
            return GAVE_UP
        self.done += 1
        self.since = now
        return CYCLE

    def cycled(self, ok: bool) -> None:
        """How the cycle asked for went. One that did not happen is not a try."""
        if not ok and self.done > 0:
            self.done -= 1
            self.since = self.now()          # asked again after between_s (or wait_s when none has happened), not at once
