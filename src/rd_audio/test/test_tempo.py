"""The tempo listener's ROS-free part (rd_audio/tempo.py) on made-up sound: drums at a known tempo, and the things
that must not be taken for music."""
import math

import numpy as np
import pytest

from rd_audio.tempo import CONFIDENT, RATE, Steady, TempoTracker


def drums(bpm, rng, sec=14, hats=True, snare_every=2, noise=0.02):
    n = int(sec * RATE)
    x = rng.normal(0, noise, n)
    beat = 60.0 / bpm
    t = np.arange(int(0.12 * RATE)) / RATE
    kick = np.sin(2 * np.pi * 60 * t) * np.exp(-t * 30)
    hat = rng.normal(0, 1, int(0.03 * RATE)) * np.exp(-np.arange(int(0.03 * RATE)) / RATE * 150) * 0.3
    snare = rng.normal(0, 1, int(0.08 * RATE)) * np.exp(-np.arange(int(0.08 * RATE)) / RATE * 40) * 0.5
    k, at = 0, 0.3
    while at < sec - 0.2:
        i = int(at * RATE)
        x[i:i + len(kick)] += kick
        if snare_every and k % snare_every == 1:
            x[i:i + len(snare)] += snare
        j = int((at + beat / 2) * RATE)
        if hats and j + len(hat) < n:
            x[j:j + len(hat)] += hat
        at += beat
        k += 1
    x += 0.1 * np.sin(2 * np.pi * 110 * np.arange(n) / RATE)          # a held bass note under it
    return (np.clip(x * 0.3, -1, 1) * 32767).astype(np.int16)


def talk(rng, sec=14):
    x = rng.normal(0, 0.005, sec * RATE)
    at = 0.2
    while at < sec - 0.5:
        d = rng.uniform(0.08, 0.35)
        i, m = int(at * RATE), int(d * RATE)
        x[i:i + m] += rng.normal(0, 0.2, m) * np.hanning(m)
        at += d + rng.uniform(0.05, 0.6)
    return (np.clip(x, -1, 1) * 32767).astype(np.int16)


def heard(sound):
    tr = TempoTracker()
    for i in range(0, len(sound), 3200):               # a tenth of a second at a time, as the listener feeds it
        tr.feed(sound[i:i + 3200])
    return tr.estimate()


@pytest.mark.parametrize("bpm", [75, 90, 100, 110, 120, 128, 140, 160, 174])
def test_the_tempo_of_a_drum_pattern(bpm):
    rng = np.random.default_rng(bpm)
    for sound in (drums(bpm, rng), drums(bpm, rng, hats=False, snare_every=0, noise=0.05)):
        found, confidence = heard(sound)
        octaves = math.log2(found / bpm)
        assert abs(octaves - round(octaves)) < 0.03, (bpm, found)       # the tempo, or its half or double
        assert confidence > CONFIDENT + 0.1


def test_what_is_not_music_has_no_tempo():
    rng = np.random.default_rng(7)
    assert heard(np.zeros(14 * RATE, dtype=np.int16)) == (0.0, 0.0)                        # silence
    assert heard((rng.normal(0, 0.1, 14 * RATE) * 32767).astype(np.int16))[1] < CONFIDENT / 2      # a fan
    assert max(heard(talk(rng))[1] for _ in range(10)) < CONFIDENT * 0.7                   # somebody talking
    assert heard(drums(120, rng, sec=4)) == (0.0, 0.0)                                      # too short to say


def test_a_tempo_is_given_only_when_the_estimates_agree():
    s = Steady()
    assert s.add(120.0, 0.8) == 0.0 and s.add(121.0, 0.8) == 0.0          # two are not enough
    assert s.add(119.5, 0.8) == pytest.approx(120.17, abs=0.01)
    assert s.add(87.0, 0.9) > 0 and s.add(160.0, 0.9) > 0                  # an odd one out is left out
    s = Steady()
    for bpm in (100.0, 120.0, 140.0, 90.0, 160.0):
        assert s.add(bpm, 0.9) == 0.0                                      # all over the place: none
    s = Steady()
    for _ in range(5):
        assert s.add(120.0, CONFIDENT - 0.05) == 0.0                       # not steady enough: none
    for _ in range(3):
        last = s.add(128.0, 0.6)
    assert last == pytest.approx(128.0)
