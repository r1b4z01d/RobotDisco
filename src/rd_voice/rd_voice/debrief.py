"""How did that go? The words of the question RD asks when a policy run or a recorded take ends, and what is made of
the answer (Bryan, 2026-12-06: "RD asks by voice how it went: a rating, and any notes").

Pure: no ROS, no microphone. `Debrief` is the exchange, one sentence at a time: `open()` gives the first question,
`heard(text)` takes what was said next (None = nothing was) and gives the next thing to say, or None when there is
nothing more. The voice node speaks and listens for it (voice_node.py); the manager decides when to ask and keeps
the answers (rd_manager/after_run.py).

The rating is 1 to 5, the stars the Evals and Datasets pages and the Stream Deck already give. The notes are whatever
was said next, as Whisper wrote it down.
"""
from __future__ import annotations

import re
from typing import Optional

RATING_WAIT_S = 12.0         # how long an answer is waited for once the question has been spoken
NOTES_WAIT_S = 12.0
NOTES_MAX = 300

QUESTION = {"run": "How did that run go, one to five?", "episode": "How was that take, one to five?"}
AGAIN = "A number from one to five?"
NOTES = "Any notes?"

SKIP = "skip"                # what parse_rating gives for "no rating, thanks"

_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
# what Whisper writes for a number said alone. Taken only when it is nearly the whole answer: "for" and "to" are in
# every other sentence
_SOUNDS_LIKE = {"won": 1, "to": 2, "too": 2, "tree": 3, "free": 3, "for": 4, "fore": 4, "fife": 5, "hive": 5}
_SKIPS = ("skip", "never mind", "nevermind", "not now", "no rating", "cancel", "forget it", "no thanks", "no thank you")
_NOTHING = {"no", "nope", "nah", "none", "nothing", "no notes", "no note", "none thanks", "no thanks", "no thank you",
            "that's all", "thats all", "that's it", "thats it", "skip", "never mind", "nevermind",
            # what Whisper makes of a silent room
            "thank you", "thanks", "thanks for watching", "you", "bye"}


def _plain(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9./' ]+", " ", str(text or "").lower())).strip(" .")


def parse_rating(text: str):
    """1..5, SKIP, or None for an answer that is neither. The first number said counts ("four out of five" is 4); a
    number outside 1 to 5 is no answer."""
    t = _plain(text)
    if not t:
        return None
    found = []                                                   # (where, value)
    for m in re.finditer(r"\d+(?:\.\d+)?", t):
        found.append((m.start(), float(m.group(0))))
    for m in re.finditer(r"[a-z']+", t):
        if m.group(0) in _WORDS:
            found.append((m.start(), float(_WORDS[m.group(0)])))
    if found:
        value = min(found)[1]
        stars = int(value + 0.5)
        return stars if 1 <= value <= 5 else None
    if any(s in t for s in _SKIPS):
        return SKIP
    words = t.split()
    if len(words) <= 2:
        for w in words:
            if w in _SOUNDS_LIKE:
                return _SOUNDS_LIKE[w]
    return None


def parse_notes(text: str) -> str:
    """The notes as they were said, or "" for "no"."""
    said = re.sub(r"\s+", " ", str(text or "")).strip()
    if _plain(said) in _NOTHING or not _plain(said):
        return ""
    return said[:NOTES_MAX]


class Debrief:
    """One exchange. `stage` is what is being waited for ("rating", "notes" or None once it is over); `rating` and
    `notes` are what has been answered so far; `ended` says how it finished."""

    def __init__(self, about: str = "run"):
        self.about = about if about in QUESTION else "run"
        self.stage: Optional[str] = "rating"
        self.rating: Optional[int] = None
        self.notes = ""
        self.ended = ""
        self._asked_again = False

    @property
    def wait_s(self) -> float:
        return NOTES_WAIT_S if self.stage == "notes" else RATING_WAIT_S

    def open(self) -> str:
        return QUESTION[self.about]

    def is_answer(self, text: str) -> bool:
        """Is this, said WITH the wake word, an answer to the question that is open and not an order of its own?"""
        if self.stage == "rating":
            return parse_rating(text) is not None
        if self.stage == "notes":
            return parse_notes(text) == ""
        return False

    def _end(self, how: str, say: Optional[str] = None) -> Optional[str]:
        self.stage, self.ended = None, how
        return say

    def heard(self, text: Optional[str]) -> Optional[str]:
        """What was said after the question (None: nothing in time). Returns the next sentence to say, or None."""
        if self.stage == "rating":
            if text is None:
                return self._end("no answer")
            r = parse_rating(text)
            if r == SKIP:
                return self._end("skipped", "Okay.")
            if r is None:
                if self._asked_again:
                    return self._end("not understood", "Okay, no rating.")
                self._asked_again = True
                return AGAIN
            self.rating, self.stage = int(r), "notes"
            return NOTES
        if self.stage == "notes":
            if text is None:
                return self._end("rated", f"Okay, {self.rating}.")
            self.notes = parse_notes(text)
            return self._end("rated", "Noted." if self.notes else f"Okay, {self.rating}.")
        return None
