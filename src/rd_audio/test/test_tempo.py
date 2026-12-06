"""The tempo listener's ROS-free part (rd_audio/tempo.py) on made-up sound: drums at a known tempo, and the things
that must not be taken for music."""
import math

import numpy as np
import pytest

from rd_audio.tempo import CONFIDENT, HOLD, HOP, RATE, WIN, BeatKeeper, TempoTracker, delay_between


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


def test_where_the_beats_fall():
    """The kick's own time, on drums whose first kick is at 0.3 s: within 10 ms, and the tempo made finer."""
    for bpm in (100, 120, 128):
        tr = TempoTracker()
        sound = drums(bpm, np.random.default_rng(bpm))
        for i in range(0, len(sound), 1600):
            tr.feed(sound[i:i + 1600])
        found, confidence = tr.estimate()
        fine, ago = tr.beat(found)
        assert abs(fine - bpm) < 0.2
        beat = 60.0 / bpm
        off = (tr.samples / RATE - ago - 0.3 + beat / 2) % beat - beat / 2
        assert abs(off) < 0.010, (bpm, off)


def test_the_beat_is_the_kick_not_the_hi_hat():
    """Loud hi-hats between soft kicks: over all pitches the hats are the stronger beat; the bass says where the kick is."""
    rng = np.random.default_rng(3)
    n, beat = 14 * RATE, 0.5
    x = rng.normal(0, 0.01, n)
    t = np.arange(int(0.12 * RATE)) / RATE
    kick = 0.5 * np.sin(2 * np.pi * 60 * t) * np.exp(-t * 30)
    hat = rng.normal(0, 1, int(0.05 * RATE)) * np.exp(-np.arange(int(0.05 * RATE)) / RATE * 80)
    at = 0.3
    while at < 13.5:
        i, j = int(at * RATE), int((at + beat / 2) * RATE)
        x[i:i + len(kick)] += kick
        x[j:j + len(hat)] += hat
        at += beat
    tr = TempoTracker()
    sound = (np.clip(x * 0.3, -1, 1) * 32767).astype(np.int16)
    for i in range(0, len(sound), 1600):
        tr.feed(sound[i:i + 1600])
    found, _ = tr.estimate()
    period = 60.0 / found
    _, ago = tr.beat(found)
    off = (tr.samples / RATE - ago - 0.3 + beat / 2) % beat - beat / 2
    assert abs(off) < 0.02 and abs(period / beat - round(period / beat)) < 0.02, (found, off)


def test_a_beat_is_kept_only_when_the_estimates_agree_and_through_a_breakdown():
    k = BeatKeeper()
    assert k.add(1.0, 120.0, 0.8, 1.00, 0.1)[0] == 0.0 and k.add(2.0, 121.0, 0.8, 2.00, 0.1)[0] == 0.0     # two are not enough
    bpm, beat = k.add(3.0, 119.5, 0.8, 3.00, 0.1)
    assert bpm == pytest.approx(120.17, abs=0.01) and beat == 3.00
    # the row of beats only moves a little towards a new estimate, and not at all for one put elsewhere
    bpm, beat = k.add(4.0, 120.0, 0.8, 4.02, 0.1)
    assert 0.0 < (beat - 3.0) % (60 / bpm) < 0.02
    was = k.add(5.0, 120.0, 0.8, 5.25, 0.1)[1]
    assert abs((was - beat + 0.25) % (60 / 120.1) - 0.25) < 0.01
    # a breakdown: no beat in the estimates, sound still there: tempo and row are kept for HOLD seconds, then dropped
    for i in range(20):
        bpm, kept = k.add(6.0 + i, 97.0 + 9 * i, 0.1, 0.0, 0.1)
    assert bpm == pytest.approx(120.0, abs=0.3) and kept == was
    assert k.add(6.0 + HOLD, 0.0, 0.0, 0.0, 0.1)[0] == 0.0
    # silence ends it at once
    k = BeatKeeper()
    for i in range(3):
        k.add(float(i), 128.0, 0.6, i * 60 / 128.0, 0.1)
    assert k.add(3.0, 128.0, 0.6, 0.0, 0.0)[0] == pytest.approx(128.0)       # the estimate still stands on the sound before
    assert k.add(4.0, 0.0, 0.0, 0.0, 0.0)[0] == 0.0
    # four estimates in a row that put the beats elsewhere, all in the same place: the row jumps there
    k = BeatKeeper()
    for i in range(3):
        k.add(float(i), 120.0, 0.6, 10.0, 0.1)
    for i in range(4):
        bpm, beat = k.add(3.0 + i, 120.0, 0.6, 10.25, 0.1)
    assert beat == 10.25
    # estimates all over the place, or none steady enough: no beat
    k = BeatKeeper()
    assert all(k.add(float(i), b, 0.9, 0.0, 0.1)[0] == 0.0 for i, b in enumerate((100.0, 120.0, 140.0, 90.0, 160.0)))
    k = BeatKeeper()
    assert all(k.add(float(i), 120.0, CONFIDENT - 0.05, 0.0, 0.1)[0] == 0.0 for i in range(5))


def test_how_far_the_room_is_behind_the_speaker():
    """The same drums heard twice, the second 70 ms later, softer and in noise: delay_between finds the 70 ms."""
    rng = np.random.default_rng(5)
    sound = drums(124, rng, sec=12).astype(np.float64)
    late = np.concatenate([np.zeros(int(0.07 * RATE)), sound])[:len(sound)] * 0.4 + rng.normal(0, 300, len(sound))
    a, b = TempoTracker(), TempoTracker()
    for i in range(0, len(sound), 1600):
        a.feed(sound[i:i + 1600].astype(np.int16))
        b.feed(late[i:i + 1600].astype(np.int16))
    times = (np.arange(1, a.steps + 1) * HOP + WIN / 2) / RATE
    d, alike = delay_between(times, list(a.strength), times, list(b.strength))
    assert d == pytest.approx(0.07, abs=0.008) and alike > 0.5
    d, alike = delay_between(times, list(a.strength), times, rng.normal(0, 1, len(times)))       # not the same sound
    assert alike < 0.3
