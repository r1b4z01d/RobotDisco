"""The Elgato Stream Deck (15 keys) as the teleop's control surface: v1 teleop/streamdeck.py and the key logic of
manual_panel.py. Needs the `streamdeck` pip package and Pillow in the interpreter the teleop runs under, and the
udev rule that opens the deck's hidraw node. Without a deck, or without the library, the teleop runs as before.

While teleop is off (not enabled, not in freedrive, nothing being recorded or rated) the deck is the robot's remote:

    row 1   0 TELEOP on     1 speaker mute     2 volume -     3 volume +     4 HALT
    row 2   5 microphone mute                  6..9   landmarks 1..4: press, then press again within 3 s to go
    row 3  10..14  landmarks 5..9

Those keys go through the manager's HTTP API on this machine (halt, volume, landmarks, the microphone), so they do
what the pages' buttons do. With teleop on:

    row 1   0 ● REC  (recording: + flag a re-grasp, END closes the flagged stretch)
            1 ⌂ HOME (recording: 💾 SAVE)      2 🆓 FREEDRIVE (recording: 🗑 DISCARD)
            3 ⟳ recover the arm                4 ✖ teleop off
    row 2   5 🖐 open the hand     6..9   open finger 1..4     (held)
    row 3  10 ✊ close the hand   11..14  close finger 1..4    (held)
    after a save, for 30 s: row 3 is 1..5 stars for that episode

While a policy run has the arm the keys that would take it away are refused and drawn dim (Bryan, 2026-12-06): TELEOP
ON, HOME and switching freedrive on. On 2026-12-02 four such presses in the first seconds of a run left the arm in
freedrive under it. HALT and the off key always work, and so does switching freedrive off.

The Backdoor page's Stream Deck section has a switch for the whole deck and a picture of it. Off, every key is dark
and does nothing (HALT and the off key too) until it is switched on again; the choice is kept by the node. The picture
is `Deck.keys()`: what each key shows now, worked out with or without a deck plugged in.

Fingers are numbered as they sit on the hand, thumb first: 1 thumb, 2 index, 3 middle, 4 pinky. The curl channels
(the dataset's action columns) are in servo order: channel 0 is the index (servos 1-2), 1 the middle finger (3-4),
2 the pinky (5-6), 3 the thumb (7-8) (checked on the hand, Bryan, 2026-11-20; rd_arm/hand_protocol.py), so the
keys map a finger number to its channel.
"""
from __future__ import annotations

import json
import queue
import threading
import time
import urllib.request

FINGER_CHANNEL = {1: 3, 2: 0, 3: 1, 4: 2}
# key -> (curl channel or -1 for the whole hand, +1 close / -1 open)
FINGER_KEYS = {5: (-1, -1), **{5 + n: (FINGER_CHANNEL[n], -1) for n in (1, 2, 3, 4)},
               10: (-1, +1), **{10 + n: (FINGER_CHANNEL[n], +1) for n in (1, 2, 3, 4)}}
FINGER_LABELS = {5: "🖐", 6: "1", 7: "2", 8: "3", 9: "4", 10: "✊", 11: "1", 12: "2", 13: "3", 14: "4"}
RATING_KEYS = (10, 11, 12, 13, 14)
RATING_SECONDS = 30.0
EMOJI_FONT = "/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf"
EMOJI_EXTRA = {"✊", "✋", "👍", "👎", "✅"}
RED, WHITE, DARK = (225, 45, 45), (240, 240, 240), (25, 25, 25)
BLACK, DIM = (0, 0, 0), (95, 95, 95)
KEYS = 15


class StreamDeckPad:
    """The device: open it, draw a label on a key, report key presses. flip = mounted upside down."""

    def __init__(self, flip: bool = False):
        self.deck = None
        self.key_count = 0
        self.flip = flip
        self._images: dict = {}                 # (text, bg, fg) -> the key image in the deck's own format, drawn once
        self._io = threading.Lock()             # one image on the wire at a time: two interleaved arrive as garbage

    def _phys(self, key: int) -> int:
        return (self.key_count - 1 - key) if self.flip else key

    def open(self) -> "StreamDeckPad":
        from StreamDeck.DeviceManager import DeviceManager
        decks = DeviceManager().enumerate()
        if not decks:
            raise RuntimeError("no Stream Deck found")
        self.deck = decks[0]
        self.deck.open()
        self.deck.reset()
        self.deck.set_brightness(60)
        self.key_count = self.deck.key_count()
        return self

    def set_label(self, key: int, text: str, bg=DARK, fg=WHITE) -> None:
        if self.deck is None or not 0 <= key < self.key_count:
            return
        cached = self._images.get((text, bg, fg))
        if cached is not None:                    # a blinking key is the same two pictures over and over
            with self._io:
                self.deck.set_key_image(self._phys(key), cached)
            return
        self._drawing = (text, bg, fg)
        from PIL import Image, ImageDraw, ImageFont
        from StreamDeck.ImageHelpers import PILHelper
        img = PILHelper.create_image(self.deck, background=bg)
        draw = ImageDraw.Draw(img)
        lines = text.split("\n")
        w, h = img.size
        if len(lines) == 1 and text and all(ord(c) >= 0x1F000 or c in EMOJI_EXTRA or c == "️" for c in text):
            try:                                  # a lone emoji: the colour font exists only as 109 px bitmaps
                big = Image.new("RGBA", (160, 160), (0, 0, 0, 0))
                ImageDraw.Draw(big).text((20, 10), text, font=ImageFont.truetype(EMOJI_FONT, 109), embedded_color=True)
                bb = big.getbbox()
                if bb:
                    glyph = big.crop(bb)
                    scale = min(w, h) * 0.78 / max(glyph.width, glyph.height)
                    glyph = glyph.resize((max(1, int(glyph.width * scale)), max(1, int(glyph.height * scale))), Image.LANCZOS)
                    img = img.convert("RGBA")
                    img.alpha_composite(glyph, ((w - glyph.width) // 2, (h - glyph.height) // 2))
                    img = img.convert("RGB")
                    self._show(key, img)
                    return
            except Exception:  # noqa: BLE001  no emoji font here: draw the text instead
                pass
        font = None
        for size in (44, 36, 30, 26, 22, 20, 18, 16, 14, 12):     # as large as the widest line allows
            try:
                cand = ImageFont.truetype("DejaVuSans-Bold.ttf", size)
            except Exception:  # noqa: BLE001
                break
            font = cand
            widest = max((cand.getbbox(ln)[2] - cand.getbbox(ln)[0]) for ln in lines) if lines else 0
            if widest <= w - 8 and (cand.getbbox("Ag")[3] - cand.getbbox("Ag")[1] + 4) * len(lines) <= h - 6:
                break
        font = font or ImageFont.load_default()
        line_h = (font.getbbox("Ag")[3] - font.getbbox("Ag")[1]) + 3
        y = (h - line_h * len(lines)) // 2
        for ln in lines:
            bb = draw.textbbox((0, 0), ln, font=font)
            draw.text(((w - (bb[2] - bb[0])) // 2, y), ln, font=font, fill=fg)
            y += line_h
        self._show(key, img)

    def _show(self, key: int, img) -> None:
        from PIL import Image
        from StreamDeck.ImageHelpers import PILHelper
        if self.flip:
            img = img.transpose(Image.ROTATE_180)
        native = PILHelper.to_native_format(self.deck, img)
        what = getattr(self, "_drawing", None)
        if what is not None:
            self._images[what] = native
        with self._io:
            self.deck.set_key_image(self._phys(key), native)

    def on_key(self, callback) -> None:
        self.deck.set_key_callback(lambda _deck, key, state: callback(self._phys(key), bool(state)))

    def close(self) -> None:
        if self.deck is not None:
            try:
                self.deck.reset()
                self.deck.close()
            except Exception:  # noqa: BLE001
                pass
            self.deck = None


LANDMARK_KEYS = (6, 7, 8, 9, 10, 11)
VERDICT_SECONDS = 15.0        # after a policy run: how long PASS / FAIL stay up on the idle keys
VERDICT_KEYS = {6: 1, 8: 0}   # key -> successes; key 7 between them names the run
MUSIC_KEYS = {12: "previous", 13: "toggle", 14: "next"}      # the bottom row's last three: previous, pause / play, next
ARM_SECONDS = 3.0             # a landmark key drives the robot: the second press must follow the first this soon
VOLUME_STEP = 10


class Remote:
    """The idle keys' line to the manager (http://127.0.0.1:<port>): its state fetched every two seconds on a thread,
    its commands sent on threads, so no key ever waits on the network. `fetch` is injectable for the tests."""

    def __init__(self, base: str, log=print, fetch=None):
        self.base, self.log = base.rstrip("/"), log
        self.fetch = fetch or self._http
        self.volume, self.muted, self.mic_muted, self.landmarks = None, False, False, []
        self.eval = None                         # the newest eval run (the manager's /api/evals/latest); None until first heard
        self.music = "stopped"                    # playing / paused / stopped (the manager's /api/music)
        self._stop = threading.Event()
        self._thread = None

    def _http(self, path: str, body: dict | None = None, timeout: float = 4.0) -> dict:
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Content-Type": "application/json"}, method="POST" if body is not None else "GET")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read() or b"{}")

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, daemon=True, name="deck-remote")
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def refresh(self) -> None:
        try:
            v = self.fetch("/api/volume")
            self.volume, self.muted = v.get("volume"), bool(v.get("muted"))
            self.mic_muted = bool(self.fetch("/api/voice").get("mic_muted"))
            d = self.fetch("/api/landmarks")
            here = d.get("map")
            self.landmarks = [(lm["id"], lm.get("name") or lm["id"]) for lm in d.get("landmarks", []) if lm.get("map") == here]
            self.music = self.fetch("/api/music").get("state", "stopped")
            self.eval = self.fetch("/api/evals/latest")
        except Exception:  # noqa: BLE001  the manager is away: keep what was known
            pass

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.refresh()
            self._stop.wait(2.0)

    def send(self, what: str, path: str, body: dict) -> None:
        def work():
            try:
                self.fetch(path, body)
                self.log(f"deck: {what}")
            except Exception as e:  # noqa: BLE001
                self.log(f"deck: {what} failed ({e})")
            self.refresh()
        threading.Thread(target=work, daemon=True, name="deck-send").start()


class Deck:
    """The keys' behaviour. `teleop` is the node (command(), nudge(), rate(), recording, freedrive, ...); `pad` may
    be handed in (the tests' fake), else the device is opened here and looked for again every few seconds."""

    def __init__(self, teleop, flip: bool = True, pad=None, clock=time.monotonic, remote=None):
        self.t, self.flip, self.clock = teleop, flip, clock
        self.remote = remote                # the idle keys' line to the manager; None = teleop keys only (the old deck)
        self._armed = (None, 0.0)           # (landmark key, until): pressed once, waiting for the second press
        self._eval_seen = None              # the newest run's name when the deck first heard of one: no keys for old runs
        self._verdict = (None, 0.0)         # (run name, until): PASS / FAIL are up for it
        self._was_idle = None
        self.pad = pad
        self.events: queue.Queue = queue.Queue()
        self.held: dict = {}
        self.rating_until = 0.0
        self.save_flash_until = 0.0
        self._shown: dict = {}
        self._tried = -1e9
        self._want_rating = False
        self._unavailable = False
        self.on = True                      # the Backdoor's switch: off, the keys are dark and do nothing
        self._polling = threading.Lock()
        if pad is not None:
            self._attach()

    # ---- the device
    def _attach(self) -> None:
        self._shown.clear()
        self._was_idle = None
        self.pad.on_key(lambda key, down: self.events.put((key, down)))
        if self.remote is not None:
            self.remote.start()

    def idle(self) -> bool:
        """Teleop off and nothing of it pending: the keys are the robot's remote."""
        t = self.t
        return self.remote is not None and not (t.enabled or t.freedrive or t.recording or getattr(t, "saving", False) or getattr(t, "homing", False)
                                                or self.rating_until or self._want_rating)

    def _open(self) -> None:
        now = self.clock()
        if self._unavailable or now - self._tried < 5.0:
            return
        self._tried = now
        try:
            self.pad = StreamDeckPad(flip=self.flip).open()
            self._attach()
            self.t.log(f"Stream Deck ready ({self.pad.key_count} keys)")
        except ImportError as e:
            self._unavailable = True                    # no library in this interpreter: do not keep asking
            self.t.log(f"Stream Deck: python package missing ({e}); provision.sh venvs installs it")
        except Exception:  # noqa: BLE001  not plugged in, or busy: look again later
            self.pad = None

    def _label(self, key: int, text: str, bg=DARK, fg=WHITE) -> None:
        if self._shown.get(key) != (text, bg, fg):
            self._shown[key] = (text, bg, fg)
            if self.pad is None:                # no deck plugged in: the keys are still worked out, for the page's picture
                return
            try:
                self.pad.set_label(key, text, bg=bg, fg=fg)
            except Exception:  # noqa: BLE001  unplugged while drawing
                self.pad = None

    def close(self) -> None:
        if self.pad is not None:
            self.pad.close()
            self.pad = None

    # ---- the Backdoor's section: the switch and the picture
    def set_on(self, on: bool) -> None:
        """Off: every key is dark and does nothing (HALT and the off key too), and nothing stays held or armed."""
        self.on = bool(on)
        self.held.clear()
        self._armed, self._verdict = (None, 0.0), (None, 0.0)
        self._want_rating, self.rating_until = False, 0.0
        self._was_idle = None

    def layout(self) -> str:
        """Which set of keys is up: off | remote | rating | teleop."""
        return "off" if not self.on else "remote" if self.idle() else "rating" if self.rating_until else "teleop"

    def keys(self) -> list:
        """What each key shows now, row by row from the top left: [{text, bg, fg}] (colours as r, g, b)."""
        shown = dict(self._shown)
        return [{"text": t, "bg": list(bg), "fg": list(fg)} for t, bg, fg in (shown.get(k, ("", BLACK, WHITE)) for k in range(KEYS))]

    def _run(self) -> bool:
        """A policy run has the arm (the node's policy_running)."""
        return bool(getattr(self.t, "policy_running", False))

    def _refuse(self, what: str) -> None:
        self.t.log(f"deck: {what} refused: a policy run has the arm (Stop or HALT ends it)")

    # ---- the keys
    def enter_rating(self) -> None:
        """Called by the node (its save thread) when an episode has been written: the stars come up on the next poll."""
        self._want_rating = True

    def _press_idle(self, key: int, down: bool) -> None:
        if not down:
            return
        r, now = self.remote, self.clock()
        armed_key, until = self._armed
        self._armed = (None, 0.0)                       # any other key disarms a landmark
        run, v_until = self._verdict
        if run and now < v_until and key in (6, 7, 8):
            if key in VERDICT_KEYS:
                won = VERDICT_KEYS[key]
                r.send(f"eval {run}: {'pass' if won else 'fail'}", f"/api/evals/{run}/annotate", {"episodes": 1, "successes": won, "judged": True})
                self._verdict = (None, 0.0)
            return
        if key == 0:
            if self._run():
                self._refuse("TELEOP ON")
            else:
                self.t.command("enable", {"on": True})
        elif key == 1:
            r.muted = not r.muted
            r.send("speaker muted" if r.muted else "speaker on", "/api/volume", {"muted": r.muted})
        elif key in (2, 3):
            if r.volume is not None:
                r.volume = max(0, min(100, int(r.volume) + (VOLUME_STEP if key == 3 else -VOLUME_STEP)))
                r.send(f"volume {r.volume} %", "/api/volume", {"volume": r.volume})
        elif key == 4:
            r.send("HALT", "/api/halt", {})
        elif key == 5:
            r.mic_muted = not r.mic_muted
            r.send("microphone muted" if r.mic_muted else "microphone on", "/api/voice/mic", {"muted": r.mic_muted})
        elif key in MUSIC_KEYS:
            action = MUSIC_KEYS[key]
            if action == "toggle":                # always live: with nothing loaded the manager starts the music
                r.music = "paused" if r.music == "playing" else "playing"
                r.send("music play / pause", "/api/music/toggle", {})
            elif r.music != "stopped":
                r.send(f"music {action}", f"/api/music/{action}", {})
        elif key in LANDMARK_KEYS:
            i = LANDMARK_KEYS.index(key)
            if i < len(r.landmarks):
                lid, name = r.landmarks[i]
                if armed_key == key and now < until:
                    r.send(f"going to {name}", f"/api/landmarks/{lid}/goto", {})
                else:
                    self._armed = (key, now + ARM_SECONDS)

    def _render_idle(self) -> None:
        r, now = self.remote, self.clock()
        if self._run():                              # refused while the run has the arm
            self._label(0, "POLICY\nRUN", bg=DARK, fg=DIM)
        else:
            self._label(0, "TELEOP\nON", bg=(25, 90, 40))
        self._label(1, "🔇" if r.muted else "🔊", bg=(120, 30, 30) if r.muted else DARK)
        vol = "—" if r.volume is None else f"{int(r.volume)}"
        self._label(2, f"VOL −\n{vol}")
        self._label(3, f"VOL +\n{vol}")
        self._label(4, "HALT", bg=(190, 25, 25))
        self._label(5, "MIC\nOFF" if r.mic_muted else "MIC\nON", bg=(120, 30, 30) if r.mic_muted else DARK)
        on = r.music != "stopped"                    # dim until something is playing
        bg, fg = ((60, 30, 90), WHITE) if on else (DARK, (90, 90, 90))
        self._label(12, "PREV", bg=bg, fg=fg)
        self._label(13, "PAUSE" if r.music == "playing" else "PLAY", bg=(110, 50, 160) if r.music == "playing" else (60, 30, 90), fg=WHITE)
        self._label(14, "NEXT", bg=bg, fg=fg)
        # a policy run has just finished: PASS / FAIL for it, over three landmark keys, for fifteen seconds
        latest = (r.eval or {}).get("name") if r.eval is not None else None
        if r.eval is not None and self._eval_seen is None:
            self._eval_seen = latest or ""
        elif latest and latest != self._eval_seen:
            self._eval_seen, self._verdict = latest, (latest, now + VERDICT_SECONDS)
        run, v_until = self._verdict
        verdict = bool(run) and now < v_until
        if run and not verdict:
            self._verdict = (None, 0.0)
        armed_key, until = self._armed
        if armed_key is not None and now >= until:
            self._armed, armed_key = (None, 0.0), None
        if verdict:
            own = "pass" if (r.eval or {}).get("successes") else "fail"
            self._label(6, "PASS", bg=(25, 120, 45))
            self._label(7, f"EVAL\n{own}?\n{max(0, int(v_until - now))} s")
            self._label(8, "FAIL", bg=(170, 30, 30))
        for i, key in enumerate(LANDMARK_KEYS):
            if verdict and key in (6, 7, 8):
                continue
            if i < len(r.landmarks):
                name = r.landmarks[i][1]
                if key == armed_key:
                    self._label(key, "GO?\n" + name.split()[0][:8], bg=(200, 130, 0))
                else:
                    self._label(key, "\n".join(w[:9] for w in name.split()[:3]), bg=(30, 50, 90))
            else:
                self._label(key, "")

    def _press(self, key: int, down: bool) -> None:
        t = self.t
        if self.idle():
            self.held.clear()
            self._press_idle(key, down)
            return
        if self.rating_until and key in RATING_KEYS:
            if down:
                t.log(t.rate(RATING_KEYS.index(key) + 1))
                self.rating_until = 0.0
            return
        if key in FINGER_KEYS:
            self.held[key] = down
            return
        if not down:
            return
        if key == 0:
            t.command("grasp_mark" if t.recording else "rec")
        elif key == 1:
            if t.recording:
                self.save_flash_until = self.clock() + 1.5
                t.command("save")
            elif self._run():
                self._refuse("HOME")
            else:
                t.command("home")
        elif key == 2:
            if not t.recording and not t.freedrive and self._run():       # off is always allowed
                self._refuse("FREEDRIVE")
            else:
                t.command("discard" if t.recording else "freedrive")
        elif key == 3:
            t.command("reconnect")
        elif key == 4:
            t.command("quit")

    def poll(self) -> None:
        # One poll at a time. The node's timer may fire again on another executor thread while this one is still at
        # work (a key that starts a recording waits for the first frames): two at once drew over each other's key
        # images, which arrived distorted, and started the same recording twice (2026-11-15).
        if not self._polling.acquire(blocking=False):
            return
        try:
            self._poll()
        except Exception as e:  # noqa: BLE001  a key's handler failing must not end the node it runs in
            self.t.log(f"deck: {type(e).__name__}: {e}")
        finally:
            self._polling.release()

    def _poll(self) -> None:
        if self.pad is None:
            self._open()
        if self.remote is not None:
            self.remote.start()                         # also with no deck: the picture on the page shows the same keys
        while True:
            try:
                key, down = self.events.get_nowait()
            except queue.Empty:
                break
            if self.on:
                self._press(key, down)
        if not self.on:                                 # switched off: dark, and a key held across the switch lets go
            self.held.clear()
            for key in range(KEYS):
                self._label(key, "", bg=BLACK)
            return
        t = self.t
        close_rate, open_rate = float(t.p("grasp_close_rate")), float(t.p("grasp_open_rate"))
        scale = 0.1 * float(t.p("fps"))                 # the rates are per teleop tick; this runs every 0.1 s
        for key, down in self.held.items():
            if down and not (self.rating_until and key in RATING_KEYS):
                finger, sign = FINGER_KEYS[key]
                t.nudge((close_rate if sign > 0 else -open_rate) * scale, finger)
        self._render()

    def _render(self) -> None:
        t, now = self.t, self.clock()
        if self._want_rating:
            self._want_rating, self.rating_until = False, now + RATING_SECONDS
        if self.rating_until and now > self.rating_until:
            self.rating_until = 0.0
        idle = self.idle()
        if idle != self._was_idle:                      # the other set of keys: nothing stays held or armed across it
            self._was_idle, self._armed = idle, (None, 0.0)
            self.held.clear()
        if idle:
            self._render_idle()
            return
        for key in (5, 6, 7, 8, 9):
            self._label(key, FINGER_LABELS[key])
        self._label(3, "⟳")
        blink = int(time.time() * 1.5) % 2 == 0
        rec = bool(t.recording)
        if rec:
            open_range = t._regrasp_open is not None
            grasps = len(t.regrasp_ranges) + 1
            bg = ((200, 130, 0) if blink else (60, 38, 0)) if open_range else ((200, 30, 30) if blink else (45, 0, 0))
            self._label(0, f"END\n{grasps + 1}" if open_range else f"+\n{grasps}", bg=bg)
            self._label(1, "💾", bg=((20, 170, 20) if blink else (0, 55, 0)) if now < self.save_flash_until else DARK)
            self._label(2, "🗑")
        else:
            run = self._run()                           # HOME and freedrive-on are refused while a policy run has the arm
            self._label(0, "●", fg=RED)
            self._label(1, "⌂", bg=DARK if run else (150, 112, 22), fg=DIM if run else WHITE)
            self._label(2, "🆓", bg=(30, 90, 175) if t.freedrive else DARK if run else (60, 60, 64))
        self._label(4, "✖", bg=(90, 20, 20) if (t.enabled or t.freedrive) else DARK, fg=WHITE if (t.enabled or t.freedrive) else RED)
        for i, key in enumerate(RATING_KEYS):
            if self.rating_until:
                self._label(key, f"{i + 1}\n★", bg=(70, 55, 10), fg=(245, 210, 60))
            else:
                self._label(key, FINGER_LABELS[key])
