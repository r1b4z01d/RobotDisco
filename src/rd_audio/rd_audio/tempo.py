"""The tempo of the music, for whatever wants to move in time with it (the tail's Groove and Raise the roof).

  pub  /audio/bpm   std_msgs/Float32   beats per minute of the music being heard, once a second; 0 = no steady beat

What is heard: first what the robot itself is playing (the speaker sink's monitor: clean, and nothing in the room
gets into it), and while that is silent, the microphone (music from somewhere else in the room). Each is one
`parecord` stream, mono at 16 kHz; nothing is kept or written anywhere, only the last twelve seconds' beat strength.

How: TempoTracker is the ROS-free part. The sound is cut into 10 ms steps; each step's "onset strength" is how much
louder the spectrum got since the step before (a drum hit is a jump, a held note is not). A steady beat makes that
strength repeat at the beat's interval, so its autocorrelation has a peak there: the interval scored best over 70
to 180 BPM is the tempo, and how tall the peak stands is the confidence. Speech and noise repeat at no interval and
give none. A tempo is only reported when the last few estimates agree.

Only the tempo is found, not where the beats fall: a mover gets the right speed, not the downbeat.
"""
from __future__ import annotations

import collections
import subprocess
import threading

import numpy as np

RATE = 16000                 # Hz, mono
HOP = 160                    # samples per step: 10 ms, 100 steps a second
WIN = 512                    # samples in a spectrum
FPS = RATE / HOP
SECONDS = 12.0               # how much beat strength is kept
MIN_SECONDS = 6.0            # ... and how much is needed before a tempo is given
BPM_MIN, BPM_MAX = 70.0, 180.0
SILENCE = 0.003              # the mean level (full scale = 1) below which there is nothing to listen to
CONFIDENT = 0.30             # how tall the autocorrelation must stand at the beat's interval and its multiples (0..1) to count as a steady beat


class TempoTracker:
    """Feed it sound (int16 mono at RATE); ask it for the tempo. Not thread-safe: one feeder, and estimate() under
    the same lock as feed()."""

    def __init__(self):
        self.tail = np.zeros(0, dtype=np.float32)                 # samples not yet made into steps
        self.prev = None                                          # the last step's spectrum (log magnitude)
        self.strength = collections.deque(maxlen=int(SECONDS * FPS))
        self.level = collections.deque(maxlen=int(SECONDS * FPS))
        self.window = np.hanning(WIN).astype(np.float32)

    def feed(self, samples) -> None:
        x = np.concatenate([self.tail, np.asarray(samples, dtype=np.float32) / 32768.0])
        n = (len(x) - WIN) // HOP + 1 if len(x) >= WIN else 0
        for i in range(n):
            frame = x[i * HOP:i * HOP + WIN]
            mag = np.log1p(100.0 * np.abs(np.fft.rfft(frame * self.window)) / (WIN / 4))
            if self.prev is not None:
                self.strength.append(float(np.maximum(mag - self.prev, 0.0).sum()))
                self.level.append(float(np.abs(frame).mean()))
            self.prev = mag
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


class Steady:
    """A tempo worth acting on: the middle of the last few estimates, once most of them agree within 4 %."""

    def __init__(self, keep: int = 5, agree: int = 3):
        self.last = collections.deque(maxlen=keep)
        self.agree = agree

    def add(self, bpm: float, confidence: float) -> float:
        self.last.append(bpm if confidence >= CONFIDENT else 0.0)
        good = sorted(b for b in self.last if b > 0.0)
        if len(good) < self.agree:
            return 0.0
        mid = good[len(good) // 2]
        near = [b for b in good if abs(b - mid) <= 0.04 * mid]
        return float(np.mean(near)) if len(near) >= self.agree else 0.0


class Listener:
    """One sound source: a parecord stream feeding a tracker on its own thread, started again if it ends. `device`
    is the source's name, or a function giving it (asked every time the stream is opened: a sink may not be there
    yet when the robot starts)."""

    def __init__(self, name: str, device, log=print):
        self.name, self.device, self.log = name, device, log
        self.tracker, self.steady, self.lock = TempoTracker(), Steady(), threading.Lock()
        self.proc, self.stop = None, threading.Event()
        self.thread = threading.Thread(target=self._run, name=f"tempo-{name}", daemon=True)
        self.thread.start()

    def _run(self):
        chunk = HOP * 10 * 2                                      # a tenth of a second of 16-bit samples
        while not self.stop.is_set():
            try:
                self.proc = subprocess.Popen(["parecord", "--raw", "--format=s16le", f"--rate={RATE}", "--channels=1", "--latency-msec=100",
                                              f"--device={self.device() if callable(self.device) else self.device}", "--client-name=rd_tempo"],
                                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
            except OSError as e:
                self.log(f"tempo: cannot listen to {self.name} ({e})")
                self.stop.wait(30.0)
                continue
            buf = b""
            while not self.stop.is_set():
                data = self.proc.stdout.read(chunk - len(buf))
                if not data:
                    break
                buf += data
                if len(buf) == chunk:
                    with self.lock:
                        self.tracker.feed(np.frombuffer(buf, dtype="<i2"))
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
        """(steady bpm or 0, the level heard): called once a second."""
        with self.lock:
            bpm, confidence = self.tracker.estimate()
            heard = self.tracker.heard()
        return self.steady.add(bpm, confidence), heard

    def close(self):
        self.stop.set()
        self.close_stream()


def main():
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from std_msgs.msg import Float32

    from rd_bringup import config
    from rd_bringup.process import exit_with_parent

    exit_with_parent()
    rclpy.init()
    node = Node("tempo")
    node.declare_parameter("capture", "parecord")                 # parecord | none (the rig: nothing to listen to)
    node.declare_parameter("sink", str(config.get("audio.sink", "")))
    node.declare_parameter("microphone", True)                    # listen to the room as well, while the robot plays nothing
    pub = node.create_publisher(Float32, "/audio/bpm", 10)
    listeners = []
    if node.get_parameter("capture").value == "parecord":
        from . import audio_sink
        sink = node.get_parameter("sink").value                   # the speaker, as the Say server names it: a name or a part of one

        def monitor() -> str:
            name = audio_sink.resolve_sink(sink)
            return f"{name}.monitor" if name else "@DEFAULT_MONITOR@"
        listeners.append(Listener("speaker", monitor, log=node.get_logger().info))
        if node.get_parameter("microphone").value:
            listeners.append(Listener("microphone", "@DEFAULT_SOURCE@", log=node.get_logger().info))
    said = [None]

    def tick():
        bpm, source = 0.0, ""
        readings = [(ls.name,) + ls.read() for ls in listeners]
        for name, b, heard in readings:                           # the first that hears something decides: the speaker before the room
            if heard >= SILENCE:
                bpm, source = b, name
                break
        pub.publish(Float32(data=float(bpm)))
        now = (round(bpm), source if bpm else "")
        if now != said[0] and (said[0] is None or not bpm or not said[0][0] or abs(now[0] - said[0][0]) >= 3 or now[1] != said[0][1]):
            said[0] = now
            node.get_logger().info(f"tempo: {bpm:.0f} BPM from the {source}" if bpm else "tempo: no steady beat")

    node.create_timer(1.0, tick)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        for ls in listeners:
            ls.close()


if __name__ == "__main__":
    main()
