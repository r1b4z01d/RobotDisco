"""Small audio helpers for driving the mouth waveform — no ROS dependency."""

from __future__ import annotations

import re
import wave
from typing import Iterator, Tuple

import numpy as np


def load_wav_mono(path: str) -> Tuple[np.ndarray, int]:
    """Read a PCM WAV file as mono float32 samples in [-1, 1].

    Returns ``(samples, sample_rate)``. Multi-channel files are averaged down
    to mono. 8-, 16- and 32-bit integer PCM are supported.
    """
    with wave.open(path, "rb") as wf:
        rate = wf.getframerate()
        channels = wf.getnchannels()
        width = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())

    if width == 2:
        audio = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 4:
        audio = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    elif width == 1:
        audio = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"unsupported WAV sample width: {width} bytes")

    if channels > 1:
        usable = (audio.size // channels) * channels
        audio = audio[:usable].reshape(-1, channels).mean(axis=1)

    return np.ascontiguousarray(audio, dtype=np.float32), int(rate)


def write_wav_mono16(path: str, audio: np.ndarray, rate: int) -> None:
    """Write float samples in [-1, 1] as a 16-bit mono PCM WAV."""
    pcm = (np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(rate))
        wf.writeframes(pcm.tobytes())


def prepend_silence(audio: np.ndarray, rate: int, seconds: float,
                    level: float = 0.0, tone_hz: float = 50.0) -> np.ndarray:
    """Return ``audio`` with a ``seconds``-long lead-in in front.

    With ``level`` = 0 the lead-in is digital silence. Many Bluetooth speakers
    only wake up when they detect a real signal, so a small ``level`` (e.g.
    0.01 ≈ -40 dBFS) plays a faint low tone instead, faded in and out so it
    doesn't click. Either way the mouth stays still for this stretch because
    the samples are (near) silent.
    """
    n = int(max(seconds, 0.0) * rate)
    if n <= 0:
        return audio
    if level <= 0.0:
        lead = np.zeros(n, dtype=np.float32)
    else:
        t = np.arange(n, dtype=np.float32) / float(rate)
        ramp = np.minimum(1.0, np.minimum(t, (n - 1) / rate - t) / 0.1).clip(0.0, 1.0)   # 100 ms fades
        lead = (np.sin(2.0 * np.pi * tone_hz * t) * float(level) * ramp).astype(np.float32)
    return np.concatenate([lead, np.asarray(audio, dtype=np.float32)])


def iter_chunks(audio: np.ndarray, rate: int, chunk_seconds: float) -> Iterator[Tuple[np.ndarray, float]]:
    """Yield ``(chunk, end_time_seconds)`` slices of ``audio`` in playback order.

    ``end_time_seconds`` is when playback of that chunk finishes, measured from
    the start of the clip — useful for pacing a real-time feed.
    """
    chunk = max(1, int(rate * chunk_seconds))
    for start in range(0, audio.size, chunk):
        stop = min(start + chunk, audio.size)
        yield audio[start:stop], stop / float(rate)


def chunk_level(samples: np.ndarray, gain: float = 1.0) -> Tuple[np.ndarray, float]:
    """Scale/clip a chunk and compute a 0..1 loudness level from its RMS.

    A full-scale sine has RMS ≈ 0.71, so RMS is scaled by 2.5 to let normal
    speech reach ~1.0.
    """
    data = np.clip(np.asarray(samples, dtype=np.float32) * float(gain), -1.0, 1.0)
    if data.size == 0:
        return data, 0.0
    rms = float(np.sqrt(np.mean(data * data)))
    return data, min(rms * 2.5, 1.0)


__all__ = ["load_wav_mono", "write_wav_mono16", "prepend_silence", "iter_chunks", "chunk_level"]


# ---- words at set moments ("[[at 0.9]] two"): the Say server's timed sentences
_AT = re.compile(r"\[\[\s*at\s+([0-9]*\.?[0-9]+)\s*\]\]")


def timed_parts(text: str):
    """A sentence with its words set at moments: "[[at 0]] one [[at 0.9]] two [[at 1.8]] three" -> [(0.0, "one"),
    (0.9, "two"), (1.8, "three")], seconds from the first sound. None for a plain sentence. Anything before the
    first mark is a part of its own at 0, and what was marked moves along after it."""
    text = text or ""
    marks = list(_AT.finditer(text))
    if not marks:
        return None
    parts = []
    head = text[:marks[0].start()].strip()
    if head:
        parts.append((0.0, head))
    for m, nxt in zip(marks, marks[1:] + [None]):
        words = text[m.end():nxt.start() if nxt else len(text)].strip()
        if words:
            parts.append((float(m.group(1)), words))
    return parts or None


def trim_quiet(audio: np.ndarray, rate: int, level: float = 0.02, keep: float = 0.01) -> np.ndarray:
    """The clip without the quiet a voice leaves before its first sound and after its last (all but `keep` seconds of
    it), so a word set at a moment is heard at that moment. `level` is of the clip's own peak."""
    audio = np.asarray(audio, dtype=np.float32)
    peak = float(np.abs(audio).max()) if audio.size else 0.0
    if peak <= 0.0:
        return audio
    loud = np.flatnonzero(np.abs(audio) > level * peak)
    pad = int(keep * rate)
    return audio[max(0, loud[0] - pad):min(audio.size, loud[-1] + 1 + pad)]


def place_parts(clips, rate: int, gap: float = 0.05):
    """One clip out of [(moment in seconds, samples)]: each part starts at its moment, or `gap` after the one before
    when that one is still sounding. -> (samples, [the moment each part really starts])."""
    starts, end = [], 0.0
    for at, clip in clips:
        start = max(float(at), end + gap if starts else 0.0)
        starts.append(start)
        end = start + len(clip) / float(rate)
    out = np.zeros(int(round(end * rate)) + 1, dtype=np.float32)
    for start, (_, clip) in zip(starts, clips):
        i = int(round(start * rate))
        out[i:i + len(clip)] += np.asarray(clip, dtype=np.float32)[:len(out) - i]
    return out, starts
