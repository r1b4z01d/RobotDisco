"""The beat of the music, for whatever wants to move in time with it (the tail's Groove and Raise the roof).

  pub  /audio/bpm    std_msgs/Float32            beats per minute of the music being heard, once a second; 0 = no steady beat
  pub  /audio/beat   std_msgs/Float64MultiArray  [bpm, the time of a beat (unix seconds, as heard in the room), what is
                                                 listened to: 1 the speaker, 0 the microphone, -1 nothing (silence), -2
                                                 switched off], once a second; bpm 0 = no steady beat. The other beats
                                                 are whole intervals (60 / bpm) from the one given.
  sub  /audio/beat_enabled  std_msgs/Bool (latched)  off: the streams are closed (the microphone's too) and bpm is 0

What is heard: first what the robot itself is playing (the speaker sink's monitor: clean, and nothing in the room
gets into it), and while that is silent, the microphone (music from somewhere else in the room). Each is one
`parecord` stream, mono at 16 kHz; nothing is kept or written anywhere, only the last twelve seconds' beat strength.

How: TempoTracker is the ROS-free part. The sound is cut into 10 ms steps; each step's "onset strength" is how much
louder the spectrum got since the step before (a drum hit is a jump, a held note is not). A steady beat makes that
strength repeat at the beat's interval, so its autocorrelation has a peak there: the interval scored best over 70
to 180 BPM is the tempo, and how tall the peak stands is the confidence. Speech and noise repeat at no interval and
give none. Where the beats fall comes from the bass alone (the kick drum; over all pitches an off-beat hi-hat can
outweigh it): the row of beats, one interval apart, that gathers the most of the bass's rises. BeatKeeper turns the
second-by-second estimates into a beat worth acting on: a tempo only when estimates agree, its row of beats moved
only a little at a time, and both kept through a breakdown.

What comes from the speaker's stream is heard in the room a little later (the sound card, the amplifier): while
both are heard, the microphone tells by how much, and the beat's time is given as heard.

Checked on twelve tracks of house music (2026-12-05): the tempo came out on the whole number the track is in for
ten of them (two carry it in their file names), and on drums at known times the beat is placed within 3 ms.
"""
from __future__ import annotations

import collections
import subprocess
import threading
import time

import numpy as np

RATE = 16000                 # Hz, mono
HOP = 160                    # samples per step: 10 ms, 100 steps a second
WIN = 512                    # samples in a spectrum
FPS = RATE / HOP
SECONDS = 12.0               # how much beat strength is kept
LOW_BINS = int(125 / (RATE / WIN)) + 1    # the spectrum's bins up to 125 Hz
KICK_CONTRAST = 2.0          # how far the bass's best row of beats must stand above its average row to be believed
BEAT_SECONDS = 8.0           # how much of it places the beats
MIN_SECONDS = 6.0            # ... and how much is needed before a tempo is given
BPM_MIN, BPM_MAX = 70.0, 180.0
SILENCE = 0.003              # the mean level (full scale = 1) below which there is nothing to listen to
HOLD = 30.0                  # seconds a tempo is kept through a passage without a beat (a breakdown) while the music plays on
CONFIDENT = 0.30             # how tall the autocorrelation must stand at the beat's interval and its multiples (0..1) to count as a steady beat


class TempoTracker:
    """Feed it sound (int16 mono at RATE); ask it for the tempo. Not thread-safe: one feeder, and estimate() under
    the same lock as feed()."""

    def __init__(self):
        self.tail = np.zeros(0, dtype=np.float32)                 # samples not yet made into steps
        self.prev = None                                          # the last step's spectrum (log magnitude)
        self.prev_low = None                                      # ... and its lowest bins as they are
        self.strength = collections.deque(maxlen=int(SECONDS * FPS))
        self.level = collections.deque(maxlen=int(SECONDS * FPS))
        self.low = collections.deque(maxlen=int(SECONDS * FPS))  # the same strength in the lowest LOW_BINS bins only: the kick drum
        self.samples = 0                                          # fed so far
        self.steps = 0                                            # made of them so far
        self.window = np.hanning(WIN).astype(np.float32)

    def feed(self, samples) -> None:
        self.samples += len(samples)
        x = np.concatenate([self.tail, np.asarray(samples, dtype=np.float32) / 32768.0])
        n = (len(x) - WIN) // HOP + 1 if len(x) >= WIN else 0
        for i in range(n):
            frame = x[i * HOP:i * HOP + WIN]
            loud = np.abs(np.fft.rfft(frame * self.window)) / (WIN / 4)
            mag = np.log1p(100.0 * loud)
            if self.prev is not None:
                self.strength.append(float(np.maximum(mag - self.prev, 0.0).sum()))
                # the bass as it is, not its logarithm: the kick is the largest rise there, and the logarithm
                # makes a bass note that starts from silence look larger than it
                self.low.append(float(np.maximum(loud[:LOW_BINS] - self.prev_low, 0.0).sum()))
                self.level.append(float(np.abs(frame).mean()))
                self.steps += 1
            self.prev, self.prev_low = mag, loud[:LOW_BINS]
        self.tail = x[n * HOP:]

    def heard(self) -> float:
        """The mean level of the last two seconds, full scale = 1."""
        recent = list(self.level)[-int(2 * FPS):]
        return float(np.mean(recent)) if recent else 0.0

    def estimate(self) -> tuple:
        """(bpm, confidence): the tempo and how steadily the beat repeats (0..1); (0.0, 0.0) with too little sound.
        The tempo may be the music's half or double: a mover should take whichever multiple suits it."""
        if len(self.strength) < MIN_SECONDS * FPS or self.heard() < SILENCE:
            return 0.0, 0.0
        x = np.asarray(self.strength, dtype=np.float64)
        x = x - x.mean()
        n = len(x)
        spec = np.fft.rfft(x, 2 * n)
        ac = np.fft.irfft(spec * np.conj(spec))[:n]
        if ac[0] <= 0.0:
            return 0.0, 0.0
        ac = ac / ac[0] * n / (n - np.arange(n))                  # as many pairs at every interval
        at = lambda lag: np.interp(lag, np.arange(n), ac)         # noqa: E731
        bpms = np.arange(BPM_MIN, BPM_MAX + 0.01, 0.25)
        lags = 60.0 * FPS / bpms
        # the beat's interval and its next three multiples all line up when it is the beat (a chance peak in speech
        # or noise does not come back at its multiples); a mild liking for the middle of the range settles a tempo
        # against its half and its double, which the music itself often leaves open
        comb = sum(at(lags * k) for k in (1, 2, 3, 4)) / 4.0
        i = int(np.argmax(comb * np.exp(-0.5 * (np.log2(bpms / 120.0) / 0.9) ** 2)))
        return float(bpms[i]), float(max(0.0, min(1.0, comb[i])))


    def beat(self, bpm: float) -> tuple:
        """Where the beats fall, for a tempo from estimate(): (bpm made finer, how many seconds before the newest
        sample fed the last beat was). The beat strength of the last BEAT_SECONDS is laid against a row of beats one
        interval apart, slid over one interval, for a few tempos just around the one given: the row and the tempo
        that gather the most strength are it. A drum hit's strength peaks as the hit passes the middle of a
        spectrum's window, which is where a step's time is taken."""
        if len(self.strength) < 3 * FPS or bpm <= 0.0:
            return bpm, 0.0
        found = [self._rows(np.asarray(d, dtype=np.float64)[-int(BEAT_SECONDS * FPS):], bpm) for d in (self.low, self.strength)]
        # the bass says where the beat is (the kick; over all pitches an off-beat hi-hat can outweigh it), unless
        # the bass has no beat to speak of
        contrast, b, steps_ago = found[0] if found[0][0] >= KICK_CONTRAST else found[1]
        behind = (self.samples - (self.steps * HOP + WIN / 2)) / RATE      # the newest step's middle, behind the newest sample fed
        return b, behind + steps_ago * HOP / RATE

    @staticmethod
    def _rows(x, bpm: float) -> tuple:
        """(how far the best row of beats stands out from the average row, its tempo, steps from the newest back to its last beat)."""
        x = np.convolve(x, (0.25, 0.5, 0.25), mode="same")
        n = len(x)
        idx = np.arange(n)
        best = (-1.0, bpm, 0.0, 1.0)
        for b in bpm * (1.0 + np.linspace(-0.012, 0.012, 13)):
            period = 60.0 * FPS / b
            rows = int((n - 1 - period) // period)
            offsets = np.arange(0.0, period, 0.5)
            at = (n - 1) - offsets[:, None] - period * np.arange(rows)[None, :]
            score = np.interp(at.ravel(), idx, x).reshape(at.shape).mean(axis=1)
            i = int(np.argmax(score))
            a, c, d = score[i - 1], score[i], score[(i + 1) % len(score)]
            fine = offsets[i] + (0.25 * (a - d) / (a - 2 * c + d) if a - 2 * c + d < 0 else 0.0)
            if c > best[0]:
                best = (float(c), float(b), float(fine), float(score.mean()))
        peak, b, steps_ago, mean = best
        return (peak / mean if mean > 0 else 0.0), b, steps_ago


class BeatKeeper:
    """The beat worth acting on, from the estimates of one a second. A tempo is taken up when most of the last few
    estimates agree within 4 %; its row of beats then moves only a little at a time towards where the newest
    estimate puts it (and jumps only when four in a row put it elsewhere, all in the same place); and both are kept
    through a passage without a beat for HOLD seconds, as long as there is still sound."""

    def __init__(self, keep: int = 5, agree: int = 3):
        self.last = collections.deque(maxlen=keep)
        self.agree = agree
        self.bpm, self.anchor, self.fresh, self.off = 0.0, 0.0, 0.0, []

    def add(self, now: float, bpm: float, confidence: float, beat_time: float, heard: float) -> tuple:
        """(bpm, the time of a beat) after this second's estimate; bpm 0.0 = no beat to go by."""
        self.last.append(bpm if confidence >= CONFIDENT else 0.0)
        good = sorted(b for b in self.last if b > 0.0)
        tempo = 0.0
        if len(good) >= self.agree:
            mid = good[len(good) // 2]
            near = [b for b in good if abs(b - mid) <= 0.04 * mid]
            if len(near) >= self.agree:
                tempo = float(np.mean(near))
        if tempo and abs(self.last[-1] - tempo) <= 0.04 * tempo:
            if not self.bpm or abs(tempo - self.bpm) > 0.03 * self.bpm:
                self.bpm, self.anchor, self.off = tempo, beat_time, []                   # another tempo: another row
            else:
                self.bpm += 0.3 * (tempo - self.bpm)
                period = 60.0 / self.bpm
                self.anchor += round((beat_time - self.anchor) / period) * period        # the kept row, brought up to now
                err = beat_time - self.anchor
                if abs(err) <= 0.15 * period:
                    self.anchor += 0.3 * err
                    self.off = []
                else:
                    self.off = (self.off + [err / period])[-4:]
                    if len(self.off) == 4 and abs(np.mean(np.exp(2j * np.pi * np.array(self.off)))) > 0.9:
                        self.anchor, self.off = beat_time, []
            self.fresh = now
        elif self.bpm and (heard < SILENCE or now - self.fresh > HOLD):
            self.bpm, self.off = 0.0, []
        return self.bpm, self.anchor


def delay_between(a_times, a, b_times, b, longest: float = 0.4) -> tuple:
    """How long after `a` the same sound shows in `b`: (seconds, how alike the two then are, -1..1). Each is a
    beat-strength series with the time of every step."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if len(a) < 200 or len(b) < 200:
        return 0.0, 0.0
    a = a - a.mean()
    lags = np.arange(0.0, longest + 1e-9, HOP / RATE)
    scores = []
    for d in lags:
        shifted = np.interp(np.asarray(a_times) + d, b_times, b, left=np.nan, right=np.nan)
        ok = ~np.isnan(shifted)
        if ok.sum() < 200:
            scores.append(0.0)
            continue
        y = shifted[ok] - shifted[ok].mean()
        x = a[ok]
        scores.append(float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12)))
    i = int(np.argmax(scores))
    fine = 0.0
    if 0 < i < len(scores) - 1:
        p, c, q = scores[i - 1], scores[i], scores[i + 1]
        fine = 0.5 * (p - q) / (p - 2 * c + q) if p - 2 * c + q < 0 else 0.0
    return float(lags[i] + fine * HOP / RATE), scores[i]


class Listener:
    """One sound source: a parecord stream feeding a tracker on its own thread, started again if it ends. `device`
    is the source's name, or a function giving it (asked every time the stream is opened: a sink may not be there
    yet when the robot starts). It keeps the stream's clock: a sample's time is the earliest any tenth of a second
    of late has arrived, less its place in the stream (what arrives late is late, never early)."""

    def __init__(self, name: str, device, log=print):
        self.name, self.device, self.log = name, device, log
        self.lock = threading.Lock()
        self._fresh()
        self.proc, self.stop = None, threading.Event()
        self.thread = threading.Thread(target=self._run, name=f"tempo-{name}", daemon=True)
        self.thread.start()

    def _fresh(self):
        with self.lock:
            self.tracker, self.keeper = TempoTracker(), BeatKeeper()
            self.starts = collections.deque(maxlen=300)          # when the stream would have begun, by each of the last chunks

    def _run(self):
        chunk = HOP * 10 * 2                                      # a tenth of a second of 16-bit samples
        while not self.stop.is_set():
            try:
                self.proc = subprocess.Popen(["parecord", "--raw", "--format=s16le", f"--rate={RATE}", "--channels=1", "--latency-msec=40",
                                              f"--device={self.device() if callable(self.device) else self.device}", "--client-name=rd_tempo"],
                                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
            except OSError as e:
                self.log(f"tempo: cannot listen to {self.name} ({e})")
                self.stop.wait(30.0)
                continue
            self._fresh()
            buf = b""
            while not self.stop.is_set():
                data = self.proc.stdout.read(chunk - len(buf))
                if not data:
                    break
                buf += data
                if len(buf) == chunk:
                    now = time.time()
                    with self.lock:
                        self.tracker.feed(np.frombuffer(buf, dtype="<i2"))
                        self.starts.append(now - self.tracker.samples / RATE)
                    buf = b""
            self.close_stream()
            if not self.stop.is_set():
                self.log(f"tempo: the {self.name} stream ended; opening it again in 5 s")
                self.stop.wait(5.0)

    def close_stream(self):
        p, self.proc = self.proc, None
        if p is not None and p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                p.kill()

    def read(self) -> tuple:
        """(bpm or 0, the time of a beat (unix seconds, as this stream has it), the level heard): once a second."""
        with self.lock:
            if not self.starts:
                return 0.0, 0.0, 0.0
            bpm, confidence = self.tracker.estimate()
            heard = self.tracker.heard()
            fine, ago = self.tracker.beat(bpm) if confidence >= CONFIDENT else (bpm, 0.0)
            newest = min(self.starts) + self.tracker.samples / RATE
            bpm, beat = self.keeper.add(time.time(), fine, confidence, newest - ago, heard)
        return bpm, beat, heard

    def series(self, seconds: float = 8.0) -> tuple:
        """(times, beat strength) of the last seconds, for laying this stream against another."""
        with self.lock:
            if not self.starts:
                return np.zeros(0), np.zeros(0)
            x = np.asarray(self.tracker.strength, dtype=np.float64)[-int(seconds * FPS):]
            last = self.tracker.steps
            start = min(self.starts)
        return start + ((np.arange(last - len(x) + 1, last + 1)) * HOP + WIN / 2) / RATE, x

    def close(self):
        self.stop.set()
        self.close_stream()


def main():
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rclpy.qos import QoSDurabilityPolicy, QoSProfile, ReliabilityPolicy
    from std_msgs.msg import Bool, Float32, Float64MultiArray

    from rd_bringup import config
    from rd_bringup.process import exit_with_parent

    exit_with_parent()
    rclpy.init()
    node = Node("tempo")
    node.declare_parameter("capture", "parecord")                 # parecord | none (the rig: nothing to listen to)
    node.declare_parameter("sink", str(config.get("audio.sink", "")))
    node.declare_parameter("microphone", True)                    # listen to the room as well, while the robot plays nothing
    node.declare_parameter("speaker_delay", 0.05)                 # seconds from the speaker's stream to the sound in the room, until the microphone has told
    pub = node.create_publisher(Float32, "/audio/bpm", 10)
    beat_pub = node.create_publisher(Float64MultiArray, "/audio/beat", 10)
    ears = {"speaker": None, "mic": None, "on": True}

    def listen(on: bool):
        """Open the streams, or close them: switched off, nothing is listened to."""
        for key in ("speaker", "mic"):
            if ears[key]:
                ears[key].close()
                ears[key] = None
        ears["on"] = on
        if not on or node.get_parameter("capture").value != "parecord":
            return
        from . import audio_sink
        sink = node.get_parameter("sink").value                   # the speaker, as the Say server names it: a name or a part of one

        def monitor() -> str:
            name = audio_sink.resolve_sink(sink)
            return f"{name}.monitor" if name else "@DEFAULT_MONITOR@"
        ears["speaker"] = Listener("speaker", monitor, log=node.get_logger().info)
        if node.get_parameter("microphone").value:
            ears["mic"] = Listener("microphone", "@DEFAULT_SOURCE@", log=node.get_logger().info)

    def on_enabled(m):
        if bool(m.data) != ears["on"]:
            node.get_logger().info(f"tempo: switched {'on' if m.data else 'off'}")
            listen(bool(m.data))
    listen(True)
    node.create_subscription(Bool, "/audio/beat_enabled", on_enabled,
                             QoSProfile(depth=1, durability=QoSDurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE))
    said = [None]
    delays = collections.deque(maxlen=7)
    delay = [float(node.get_parameter("speaker_delay").value), None]      # in use, and the one last spoken of
    ticks = [0]

    def tick():
        ticks[0] += 1
        bpm, beat, source = 0.0, 0.0, ""
        speaker, mic = ears["speaker"], ears["mic"]
        s = speaker.read() if speaker else (0.0, 0.0, 0.0)
        m = mic.read() if mic else (0.0, 0.0, 0.0)
        if s[2] >= SILENCE:                                       # the speaker before the room
            bpm, beat, source = s[0], s[1] + delay[0], "speaker"
            if mic and bpm and ticks[0] % 5 == 0:                 # how far behind the stream is the sound in the room?
                d, alike = delay_between(*speaker.series(), *mic.series())
                if alike >= 0.3:
                    delays.append(d)
                    if len(delays) >= 3:
                        delay[0] = float(np.median(delays))
                        if delay[1] is None or abs(delay[0] - delay[1]) >= 0.015:
                            delay[1] = delay[0]
                            node.get_logger().info(f"tempo: the room hears the speaker {delay[0] * 1000:.0f} ms after its stream")
        elif m[2] >= SILENCE:
            bpm, beat, source = m[0], m[1], "microphone"
        pub.publish(Float32(data=float(bpm)))
        hears = {"speaker": 1.0, "microphone": 0.0}.get(source, -1.0) if ears["on"] else -2.0
        beat_pub.publish(Float64MultiArray(data=[float(bpm), float(beat), hears]))
        now = (round(bpm), source if bpm else "")
        if now != said[0] and (said[0] is None or not bpm or not said[0][0] or abs(now[0] - said[0][0]) >= 3 or now[1] != said[0][1]):
            said[0] = now
            node.get_logger().info(f"tempo: {bpm:.1f} BPM from the {source}" if bpm else "tempo: no steady beat")

    node.create_timer(1.0, tick)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        listen(False)


if __name__ == "__main__":
    main()
