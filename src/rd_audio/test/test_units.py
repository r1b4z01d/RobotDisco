import wave

import numpy as np

from rd_audio.audio_utils import chunk_level, iter_chunks, load_wav_mono, prepend_silence
from rd_audio.tts_engines import FakeTTS


def test_fake_tts_writes_speech_length_audio(tmp_path):
    p = tmp_path / "a.wav"
    assert FakeTTS().synthesize("hello there robot disco", str(p))
    audio, rate = load_wav_mono(str(p))
    assert rate == 16000 and abs(audio.size / rate - 23 * 0.06) < 0.05
    assert np.abs(audio).max() > 0.3
    with wave.open(str(p)) as w:
        assert w.getnchannels() == 1 and w.getsampwidth() == 2


def test_chunks_and_levels():
    rate = 16000
    audio = np.sin(2 * np.pi * 220 * np.arange(rate) / rate).astype(np.float32)
    chunks = list(iter_chunks(audio, rate, 0.04))
    assert len(chunks) == 25 and abs(chunks[-1][1] - 1.0) < 1e-6
    data, level = chunk_level(chunks[0][0], 1.0)
    assert 0.5 < level <= 1.0 and data.size > 0
    padded = prepend_silence(audio, rate, 0.5, level=0.0)
    assert padded.size == audio.size + rate // 2 and np.abs(padded[:rate // 2]).max() == 0.0


def test_words_set_at_moments():
    """A timed sentence (the Say server, for the arm's Count): the parts and their moments, the clip they make."""
    import numpy as np
    from rd_audio.audio_utils import place_parts, timed_parts, trim_quiet
    assert timed_parts("hello there") is None and timed_parts("") is None
    assert timed_parts("[[at 0]] one [[at 0.9]] two [[ at 1.8 ]] three") == [(0.0, "one"), (0.9, "two"), (1.8, "three")]
    assert timed_parts("ready [[at 1.5]] go") == [(0.0, "ready"), (1.5, "go")]
    assert timed_parts("[[at 0.5]]  [[at 1]] two") == [(1.0, "two")]                 # a mark with no words is nothing
    rate = 1000
    word = np.concatenate([np.zeros(200), np.ones(300), np.zeros(150)]).astype(np.float32)   # 0.2 s of quiet before, 0.15 after
    cut = trim_quiet(word, rate)
    assert 300 <= len(cut) <= 320 and abs(cut[len(cut) // 2]) == 1.0
    assert len(trim_quiet(np.zeros(50, np.float32), rate)) == 50                      # nothing to go by: left alone
    clip, starts = place_parts([(0.0, cut), (0.9, cut), (1.8, cut)], rate)
    assert starts == [0.0, 0.9, 1.8] and abs(len(clip) / rate - (1.8 + len(cut) / rate)) < 0.01
    for at in starts:                                                                 # each word sounds from its moment
        assert clip[int(at * rate) + 15] == 1.0 and clip[int(at * rate) - 20 if at else 0] in (0.0, 1.0)
    assert clip[int(0.5 * rate)] == 0.0 and clip[int(1.4 * rate)] == 0.0             # and there is quiet between
    long = np.ones(1200, np.float32)                                                  # a part still sounding at the next one's moment
    _, starts = place_parts([(0.0, long), (0.9, cut)], rate)
    assert starts == [0.0, 1.25]                                                      # ... which waits for it, and a breath
