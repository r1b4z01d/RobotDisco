"""How long the ears may stay shut for the robot's own speech.

The voice node shuts the ears when it sends a sentence to the Say server and opens them when the Say server reports
that it has stopped talking (/speaking false). A sentence that is never spoken (the goal refused because another one is
playing, the synthesis failing, the report lost) has no such report, and the ears stayed shut until something else
happened to be said: the robot was deaf and nothing in the log said so. This is the bookkeeping that ends that:

    shut(now)            the ears were told to mute
    opened()             they were told to unmute
    overdue(now, speaking)   they have been shut longer than a sentence takes to start (while nothing is being said), or
                             longer than any sentence lasts (while something supposedly is)

Pure: the node owns the clock and the ears.
"""
from __future__ import annotations

from typing import Optional


class EarsMute:
    def __init__(self, start_within: float = 25.0, longest: float = 180.0):
        self.start_within = float(start_within)    # seconds from "say this" to the speaker starting, at the very most
        self.longest = float(longest)              # seconds no single thing the robot says goes on for
        self.since: Optional[float] = None

    def shut(self, now: float) -> None:
        if self.since is None:
            self.since = float(now)

    def opened(self) -> None:
        self.since = None

    def overdue(self, now: float, speaking: bool) -> Optional[float]:
        """Seconds the ears have been shut if that is too long, else None."""
        if self.since is None:
            return None
        held = float(now) - self.since
        return held if held > (self.longest if speaking else self.start_within) else None
