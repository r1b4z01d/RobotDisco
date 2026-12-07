"""The voice assistant: ears (Whisper in its venv; the rig types on /voice/text_in) -> the wake phrase ->
the brain (rules, then Claude or Ollama with the skills as tools) -> the Say action. Navigation is
rd_nav's GoToLandmark (the places are the landmarks), landmark tasks are GoToLandmark + rd_vla's RunPolicy.

  sub  /voice/text_in     String   a transcript (the rig, the manager's text box)
  sub  /voice/run_task    String   "landmark_id/task_id" (the manager's Landmarks tab)
  sub  /speaking          Bool     the Say server: mute the ears while the robot talks
  sub  /face/person       String   who is in view (the brain's "person" context)
  pub  /voice/heard, /voice/command, /voice/reply, /voice/state   String
  pub  /voice/music       String   JSON once a second: {source: local | plex, state: playing | paused | stopped, artist, title}
  sub  /voice/music_cmd   String   toggle | play | pause | resume | next | previous | stop: for whatever is playing (the
                                   console's music box and the Stream Deck's keys; nothing is said)
  sub  /voice/debrief     String   JSON {id, about: run | episode}: ask how it went, a rating of 1 to 5 and any notes
                                   (debrief.py); {id, cancel: true} ends the question. The manager asks (after_run.py)
  pub  /voice/debrief_result  String  JSON {id, rating} and {id, notes} as each is answered, then {id, done: true, ended}
"""
from __future__ import annotations
from rd_bringup.process import exit_with_parent

import json
import os
import subprocess
import threading
import time
from typing import List, Optional

import rclpy
from action_msgs.msg import GoalStatus
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import Bool, String
from std_srvs.srv import SetBool, Trigger

from rd_bringup import config
from rd_interfaces.action import GoToLandmark, RunPolicy, Say
from rd_nav.landmarks import LandmarkStore

from . import debrief, home_config
from .brain import Brain
from .ears_mute import EarsMute
from .skills import ClockSkill, HomeAssistantSkill, MusicSkill, NewsSkill, VolumeSkill, WeatherSkill, default_player
from .tasks import TaskRunner
from .wake import WakeMatcher


class ActionCall:
    """One blocking action call with a cancel handle (the task thread waits on it)."""

    def __init__(self, client, goal, timeout: float):
        self.client, self.goal, self.timeout = client, goal, timeout
        self.handle = None
        self.done = threading.Event()
        self.result = None
        self.status = None

    def run(self) -> tuple[bool, str]:
        if not self.client.wait_for_server(timeout_sec=5.0):
            return False, "the server is not running"
        fut = self.client.send_goal_async(self.goal)
        t0 = time.monotonic()
        while not fut.done():
            if time.monotonic() - t0 > 10:
                return False, "no answer from the server"
            time.sleep(0.05)
        self.handle = fut.result()
        if not self.handle.accepted:
            return False, "the server is busy"
        res = self.handle.get_result_async()
        while not res.done():
            if time.monotonic() - t0 > self.timeout:
                self.cancel()
                return False, "it took too long"
            time.sleep(0.1)
        r = res.result()
        self.status, self.result = r.status, r.result
        if r.status == GoalStatus.STATUS_SUCCEEDED and getattr(r.result, "success", True):
            return True, getattr(r.result, "message", "done")
        return False, getattr(r.result, "message", f"status {r.status}")

    def cancel(self):
        if self.handle is not None:
            self.handle.cancel_goal_async()


class Navigator:
    """The brain's Navigator over GoToLandmark; places = the landmarks of the active map."""

    def __init__(self, node, store: LandmarkStore, timeout: float = 300.0):
        self.node, self.store, self.timeout = node, store, timeout
        self.client = ActionClient(node, GoToLandmark, "go_to_landmark", callback_group=node.cb)
        self._call: Optional[ActionCall] = None
        self._last = ""

    def places(self) -> List[str]:
        return [str(lm.get("name") or lm["id"]) for lm in self.store.all()]

    def go_to(self, place: str) -> str:
        lm = self.store.find(place)
        if lm is None:
            return f"I don't know where {place} is."
        self._last = str(lm.get("name") or lm["id"])
        threading.Thread(target=self._drive, args=(lm,), daemon=True).start()
        return f"Heading to the {self._last}."

    def _drive(self, lm):
        ok, why = self.go_to_landmark(lm)
        self.node.on_navigation_done(self._last if ok else None, why)

    def go_to_landmark(self, lm: dict) -> tuple[bool, str]:
        call = ActionCall(self.client, GoToLandmark.Goal(landmark=lm["id"]), self.timeout)
        self._call = call
        try:
            return call.run()
        finally:
            self._call = None

    def stop(self, quiet: bool = False) -> str:
        c = self._call
        if c is not None:
            c.cancel()
            return "Stopping."
        return "" if quiet else "I'm not moving."

    def status(self) -> str:
        return f"I'm driving to the {self._last}." if self._call is not None else "I'm not moving."


class Asking:
    """A question of the robot's own that is waiting for its answer: what is heard next goes to it, wake word or not."""

    def __init__(self, ident: str, talk: "debrief.Debrief"):
        self.id, self.talk = ident, talk
        self.listening = False
        self.cancelled = threading.Event()
        self._said = threading.Event()
        self._text: Optional[str] = None

    def give(self, text: str) -> None:
        self._text = text
        self._said.set()

    def wait(self, seconds: float) -> Optional[str]:
        """What was said within `seconds`, or None (nothing, or the question was cancelled)."""
        t0 = time.monotonic()
        while time.monotonic() - t0 < seconds and not self.cancelled.is_set():
            if self._said.wait(0.1):
                self._said.clear()
                return self._text
        return None


class VoiceNode(Node):
    def __init__(self):
        super().__init__("voice")
        dp = self.declare_parameter
        dp("ears_enabled", True)
        dp("ears_python", "~/.robot_face/voice-venv/bin/python")
        dp("asr_model", "base.en"); dp("asr_device", "cpu"); dp("asr_compute_type", "int8"); dp("asr_threads", 4)
        dp("audio_source", str(config.get("audio.mic", ""))); dp("vad_min_rms", 0.012); dp("vad_end_ms", 900)
        dp("wake_phrases", ["robot disco"]); dp("wake_threshold", 0.74); dp("follow_up_seconds", 6.0)
        # what was heard without the wake word goes to the log cut short (so "it did not answer" can be told from "it
        # heard nothing"); the ears never stay shut for a sentence that is not being spoken
        dp("log_heard", True); dp("log_heard_chars", 60); dp("ears_shut_start_within", 25.0); dp("ears_shut_longest", 180.0)
        dp("llm_enabled", True); dp("llm_model", "claude-opus-5-5"); dp("llm_backend", "auto")
        dp("ollama_url", f"http://{config.get('gpu.ip')}:{config.get('gpu.ports.ollama', 11434)},http://127.0.0.1:{config.get('robot.ports.ollama', 11434)}")
        dp("ollama_model", "qwen2.5:7b"); dp("persona", "Robot Disco"); dp("location_name", str(config.get("site.name", "")))
        dp("weather_latitude", float(config.get("site.weather.latitude", 0.0))); dp("weather_longitude", float(config.get("site.weather.longitude", 0.0)))
        dp("weather_place", str(config.get("site.weather.place", ""))); dp("units", "fahrenheit")
        dp("news_feeds", ["NPR=https://feeds.npr.org/1001/rss.xml", "BBC=https://feeds.bbci.co.uk/news/world/rss.xml"])
        # Home Assistant: its address, token and spoken names are the robot's own (HASS_URL, HASS_TOKEN, HASS_ALIASES in
        # ~/.robot_face/voice.env, set on the console's Backdoor page), not this repository's. These three stay empty
        # unless a launch file has a reason to override them.
        dp("hass_url", ""); dp("hass_token", ""); dp("hass_aliases", [""])
        dp("music_dir", "~/Music"); dp("player_cmd", default_player())      # ffplay, or gst-play-1.0 where there is none
        dp("music_continuous", True); dp("music_duck", 0.6)
        # Music from a Plex server through Plexamp headless on the robot (rd_voice/plexamp.py; the `plexamp` unit, started
        # when music is asked for). The server's address comes from the robot's own environment (RD_PLEX_SERVER in
        # ~/.robot_face/voice.env), not from this repository; "" = the local music folder only.
        # the LED panels show this WLED effect while music plays and go back to their own afterwards ("" = left alone)
        dp("panels_music_effect", "Waverly"); dp("panels_host", str(config.get("panels.ip", "")))
        dp("plex_server", os.environ.get("RD_PLEX_SERVER", "")); dp("plexamp_url", "http://127.0.0.1:32500"); dp("plexamp_unit", "plexamp")
        dp("volume_sink", str(config.get("audio.sink", ""))); dp("volume_step", 10); dp("volume_max", 100)
        dp("landmarks_dir", ""); dp("task_nav_timeout", 300.0); dp("task_run_timeout", 600.0)
        p = lambda n: self.get_parameter(n).value  # noqa: E731
        self.cb = ReentrantCallbackGroup()
        self.pub_heard = self.create_publisher(String, "/voice/heard", 10)
        self.pub_command = self.create_publisher(String, "/voice/command", 10)
        self.pub_reply = self.create_publisher(String, "/voice/reply", 10)
        self.pub_state = self.create_publisher(String, "/voice/state", 10)
        self.create_subscription(String, "/voice/text_in", self.on_text_in, 10, callback_group=self.cb)
        self.create_subscription(String, "/voice/run_task", self.on_run_task, 10, callback_group=self.cb)
        # "how did that go?" after a run or a take (debrief.py): asked for by the manager, answered to it
        self._asking: Optional[Asking] = None
        self._spoke = 0                                         # how many times the Say server has started a sentence
        self.pub_debrief = self.create_publisher(String, "/voice/debrief_result", 10)
        self.create_subscription(String, "/voice/debrief", self.on_debrief, 10, callback_group=self.cb)
        # the microphone's mute (the Stream Deck's MIC key, the manager): what the ears hear is dropped while it is on;
        # typed text and tasks started from the pages still go through
        from rclpy.qos import QoSDurabilityPolicy, QoSProfile
        self.mic_muted = False
        self.pub_muted = self.create_publisher(Bool, "/voice/muted", QoSProfile(depth=1, durability=QoSDurabilityPolicy.TRANSIENT_LOCAL))
        self.pub_muted.publish(Bool(data=False))
        self.create_service(SetBool, "/voice/mute", self.on_mute, callback_group=self.cb)
        self.create_service(Trigger, "/voice/reload_home", self.on_reload_home, callback_group=self.cb)
        self.create_subscription(Bool, "/speaking", self.on_speaking, 10, callback_group=self.cb)
        from sensor_msgs.msg import BatteryState
        self._battery = None                                   # (message, monotonic) from rd_base's battery_monitor
        self.create_subscription(BatteryState, "/battery", lambda m: setattr(self, "_battery", (m, time.monotonic())), 10, callback_group=self.cb)
        self.create_subscription(String, "/face/person", self.on_person, 10, callback_group=self.cb)
        self.say_client = ActionClient(self, Say, "say", callback_group=self.cb)
        self.policy_client = ActionClient(self, RunPolicy, "run_policy", callback_group=self.cb)
        feeds = dict(item.split("=", 1) for item in (p("news_feeds") or []) if "=" in item)
        aliases = (dict(item.split("=", 1) for item in (p("hass_aliases") or []) if "=" in item)
                   or home_config.parse_aliases(os.environ.get("HASS_ALIASES", "")))
        self.weather = WeatherSkill(float(p("weather_latitude")), float(p("weather_longitude")), str(p("weather_place")), str(p("units")))
        self.news = NewsSkill({k.strip(): v.strip() for k, v in feeds.items()} or None)
        self.home = HomeAssistantSkill(str(p("hass_url")), str(p("hass_token")), {k.strip(): v.strip() for k, v in aliases.items()})
        self.music = MusicSkill(str(p("music_dir")), list(p("player_cmd")), sink=str(p("volume_sink")),
                                continuous=bool(p("music_continuous")), duck_level=float(p("music_duck")))
        if str(p("plex_server")).strip():
            from rd_bringup import units
            from .plexamp import MusicSources, PlexampSkill
            unit = str(p("plexamp_unit")).strip()
            plex = PlexampSkill(str(p("plex_server")).strip(), str(p("plexamp_url")), duck_level=float(p("music_duck")),
                                start_unit=(lambda: units.start(unit)) if unit else None)
            self.music = MusicSources(plex, self.music, log=lambda s: self.get_logger().info(s))
            self.get_logger().info(f"music: the local folder; Plexamp at {p('plexamp_url')} (unit '{unit}') when asked for by name")
        # what is playing, for the console's music box and the Stream Deck's keys, and their orders for it: the source
        # that started the music (the robot's folder, Plex) is the one they pause, carry on and skip
        self.pub_music = self.create_publisher(String, "/voice/music", 10)
        self.create_subscription(String, "/voice/music_cmd", self.on_music_cmd, 10, callback_group=self.cb)
        self.create_timer(1.0, self._music_tick, callback_group=self.cb)
        self.panels = None
        if str(p("panels_music_effect")).strip() and str(p("panels_host")).strip():
            from .wled import MusicPanels
            self.panels = MusicPanels(str(p("panels_host")).strip(), str(p("panels_music_effect")).strip(),
                                      memory=config.data_dir() / "outputs" / "panels_before_music.json",
                                      log=lambda s: self.get_logger().info(s))
            self.create_timer(3.0, self._panels_tick, callback_group=self.cb)
        self.clock = ClockSkill()
        self.volume = VolumeSkill(str(p("volume_sink")) or "@DEFAULT_SINK@", int(p("volume_step")), int(p("volume_max")), defer=self.after_speech)
        self.landmarks = LandmarkStore(p("landmarks_dir") or None)
        self.nav = Navigator(self, self.landmarks, float(p("task_nav_timeout")))
        self._prepare = self.create_publisher(String, "/vla/prepare", 5)
        self._policy_call: Optional[ActionCall] = None
        self.tasks = TaskRunner(self.landmarks, navigate=self.nav.go_to_landmark, run_policy=self.run_policy, say=self.say,
                                cancel=self.cancel_task, log=lambda m: self.get_logger().info(m), prepare=self.prepare_policy)
        self.brain = Brain(self.weather, self.news, self.home, self.music, self.clock, self.nav, volume=self.volume, tasks=self.tasks,
                           persona=str(p("persona")), location_name=str(p("location_name")), model=str(p("llm_model")),
                           llm_enabled=bool(p("llm_enabled")), llm_backend=str(p("llm_backend")), ollama_url=str(p("ollama_url")),
                           ollama_model=str(p("ollama_model")), log=lambda m: self.get_logger().info(m))
        self.brain.battery = self.battery_sentence
        self.wake = WakeMatcher(list(p("wake_phrases")), float(p("wake_threshold")))
        self.follow_up_seconds = float(p("follow_up_seconds"))
        self._follow_up_until = 0.0
        self._person: Optional[str] = None
        self._person_time = 0.0
        self._speaking = False
        self._after: List = []
        self._after_lock = threading.Lock()
        self._queue: List[str] = []
        self._queue_lock = threading.Lock()
        self._worker: Optional[threading.Thread] = None
        self._ears: Optional[subprocess.Popen] = None
        self._mute = EarsMute(float(p("ears_shut_start_within")), float(p("ears_shut_longest")))
        self.log_heard, self.log_heard_chars = bool(p("log_heard")), int(p("log_heard_chars"))
        self.create_timer(2.0, self._mute_tick, callback_group=self.cb)
        if bool(p("ears_enabled")):
            threading.Thread(target=self.ears_loop, daemon=True).start()
        self.set_state("idle")
        self.get_logger().info(f"brain: {self.brain.active_backend}; places: {', '.join(self.nav.places()) or 'none'}; "
                               f"tasks: {', '.join(self.tasks.names()) or 'none'}")

    # ---- ears (the Whisper worker in its venv)
    def ears_loop(self):
        p = lambda n: self.get_parameter(n).value  # noqa: E731
        python = os.path.expanduser(str(p("ears_python")))
        worker = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ears_worker.py")
        if not os.path.exists(python):
            self.get_logger().warn(f"ears disabled: no {python} (provision setup_voice.sh); use /voice/text_in")
            return
        args = [python, worker, "--model", str(p("asr_model")), "--device", str(p("asr_device")), "--compute-type", str(p("asr_compute_type")),
                "--threads", str(p("asr_threads")), "--min-rms", str(p("vad_min_rms")), "--end-ms", str(p("vad_end_ms"))]
        if p("audio_source"):
            args += ["--source", str(p("audio_source"))]
        while rclpy.ok():
            try:
                self._ears = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
                for line in self._ears.stdout:
                    try:
                        ev = json.loads(line)
                    except ValueError:
                        continue
                    self.on_ears_event(ev)
            except Exception as e:  # noqa: BLE001
                self.get_logger().error(f"ears: {e}")
            if not rclpy.ok():
                return
            time.sleep(3.0)

    def ears_cmd(self, cmd: dict):
        proc = self._ears
        if proc is not None and proc.poll() is None:
            try:
                proc.stdin.write(json.dumps(cmd) + "\n")
                proc.stdin.flush()
            except OSError:
                pass

    def on_ears_event(self, ev: dict):
        kind = ev.get("event")
        if kind == "ready":
            self.get_logger().info(f"ears ready: {ev.get('model')} on {ev.get('device')} from {ev.get('source')}")
        elif kind == "utterance":
            text = str(ev.get("text", "")).strip()
            if text and not self.mic_muted:
                self.pub_heard.publish(String(data=text))
                self.handle_transcript(text)
        elif kind == "discarded" and ev.get("reason"):
            # Whisper wrote its own prompt down instead of what was said (noise does that): not a command
            self.get_logger().info(f"ears: dropped {ev.get('text')!r} ({ev.get('reason')})")
        elif kind == "error":
            self.get_logger().warn(f"ears: {ev.get('error')}")
        elif kind == "info":
            self.get_logger().info(f"ears: {ev.get('info')}")

    # ---- inputs
    def on_mute(self, req, res):
        self.mic_muted = bool(req.data)
        self.pub_muted.publish(Bool(data=self.mic_muted))
        self.get_logger().info("microphone muted" if self.mic_muted else "microphone on")
        res.success, res.message = True, "muted" if self.mic_muted else "listening"
        return res

    def on_reload_home(self, _req, res):
        """The Home Assistant settings were saved (the Backdoor page): take them from the file, no restart needed."""
        cfg = home_config.load()
        self.home.configure(cfg["url"], cfg["token"], cfg["aliases"])
        res.success = self.home.available()
        res.message = (f"Home Assistant at {cfg['url']}, {len(cfg['aliases'])} custom names" if res.success
                       else "Home Assistant is not set up (no address or no token)")
        self.get_logger().info(res.message)
        return res

    def on_text_in(self, m: String):
        text = m.data.strip()
        if text:
            self.pub_heard.publish(String(data=text))
            self.handle_transcript(text)

    def music_status(self) -> dict:
        try:
            st = dict(self.music.status())
        except Exception:  # noqa: BLE001  (a player that does not answer is a player that is not playing)
            st = {"state": "stopped", "artist": "", "title": ""}
        st.setdefault("source", "local")
        return st

    def _music_tick(self):
        self.pub_music.publish(String(data=json.dumps(self.music_status())))

    def on_music_cmd(self, m: String):
        """A key or a button: acted on, not answered out loud."""
        cmd = m.data.strip().lower()
        try:
            state = self.music_status()["state"]
            if cmd == "toggle":
                cmd = "pause" if state == "playing" else "resume" if state == "paused" else "play"
            if cmd == "play":
                self.music.play("")
            elif cmd in ("pause", "resume"):
                getattr(self.music, cmd)()
            elif cmd in ("next", "previous", "stop"):
                self.brain.music_action(cmd)
            else:
                self.get_logger().warn(f"music: no such order {m.data!r}")
        except Exception as e:  # noqa: BLE001
            self.get_logger().warn(f"music {cmd}: {type(e).__name__}: {e}")
        self._music_tick()

    def on_run_task(self, m: String):
        if "/" in m.data:
            lm, t = m.data.strip().split("/", 1)
            self.say(self.tasks.run_ids(lm, t))
        else:
            self.say(self.tasks.run(m.data))

    def on_person(self, m: String):
        try:
            d = json.loads(m.data)
        except ValueError:
            return
        if d.get("name"):
            self._person, self._person_time = str(d["name"]), time.monotonic()

    # ---- "how did that go?" (debrief.py)
    def on_debrief(self, m: String):
        try:
            req = json.loads(m.data)
            ident = str(req["id"])
        except (ValueError, KeyError, TypeError):
            return
        cur = self._asking
        if req.get("cancel"):
            if cur is not None and cur.id == ident:
                cur.cancelled.set()
            return
        if cur is not None:                                     # a newer question takes the older one's place
            cur.cancelled.set()
        ask = Asking(ident, debrief.Debrief(str(req.get("about", "run"))))
        self._asking = ask
        threading.Thread(target=self._debrief, args=(ask,), daemon=True, name="debrief").start()

    def _debrief_tell(self, ask: "Asking", **fields) -> None:
        self.pub_debrief.publish(String(data=json.dumps({"id": ask.id, **fields})))

    def _debrief(self, ask: "Asking") -> None:
        talk, ended = ask.talk, ""
        try:
            if self.mic_muted:
                ended = "not asked: the microphone is muted"
                return
            sentence = talk.open()
            while sentence and not ask.cancelled.is_set():
                if not self._speak_and_wait(sentence, ask):
                    ended = ended or ("cancelled" if ask.cancelled.is_set() else "not asked: the sentence could not be spoken")
                    return
                if talk.stage is None:
                    break
                ask.listening = True
                self.set_state("listening")
                text = ask.wait(talk.wait_s)
                ask.listening = False
                self.set_state("idle")
                if ask.cancelled.is_set():
                    break
                had = (talk.rating, talk.notes)
                sentence = talk.heard(text)
                if talk.rating is not None and talk.rating != had[0]:
                    self._debrief_tell(ask, rating=talk.rating)
                if talk.notes and talk.notes != had[1]:
                    self._debrief_tell(ask, notes=talk.notes)
            ended = "cancelled" if ask.cancelled.is_set() else talk.ended
        except Exception as e:  # noqa: BLE001
            ended = f"failed: {type(e).__name__}: {e}"
        finally:
            ask.listening = False
            if self._asking is ask:
                self._asking = None
            # what was said is not put in the log: the rating, and how long the notes are
            self.get_logger().info(f"debrief {ask.id}: {ended or 'ended'}; rating {talk.rating}, notes of {len(talk.notes)} characters")
            self._debrief_tell(ask, done=True, ended=ended, rating=talk.rating, notes=talk.notes)

    def _speak_and_wait(self, sentence: str, ask: "Asking") -> bool:
        """Say it once nobody else is being answered, and come back when it has been spoken. False: it could not be."""
        def until(cond, seconds: float) -> bool:
            t0 = time.monotonic()
            while time.monotonic() - t0 < seconds:
                if ask.cancelled.is_set():
                    return False
                if cond():
                    return True
                time.sleep(0.05)
            return False
        for _attempt in range(2):
            until(lambda: not self._speaking, 30.0)             # the end of a task has its own sentence first
            if ask.cancelled.is_set():
                return False
            before = self._spoke
            self.say(sentence)
            if until(lambda: self._spoke != before, 4.0):
                until(lambda: not self._speaking, 30.0)
                time.sleep(0.3)                                 # the ears open a moment after the last word
                return not ask.cancelled.is_set()
            if ask.cancelled.is_set():
                return False
            time.sleep(1.5)                                     # the Say server was busy with another sentence: once more
        return False

    def handle_transcript(self, text: str):
        now = time.monotonic()
        res = self.wake.match(text)
        ask = self._asking
        if ask is not None and ask.listening:
            said = res.command if res.woke else text
            if said.strip() and (not res.woke or ask.talk.is_answer(said)):
                ask.give(said)
                return
            if res.woke and said.strip():                       # an order of its own: the question is dropped for it
                ask.cancelled.set()
        if res.woke:
            command = res.command
            self.get_logger().info(f"wake ({res.matched!r}, {res.score:.2f}): {command!r}")
        elif now < self._follow_up_until:
            command = text
            self._follow_up_until = 0.0
        else:
            if self.log_heard:
                n = self.log_heard_chars
                self.get_logger().info(f"heard, no wake word: {text[:n] + ('...' if len(text) > n else '')!r}")
            return
        if not command.strip():
            self._follow_up_until = now + self.follow_up_seconds
            self.set_state("listening")
            return
        self.pub_command.publish(String(data=command))
        with self._queue_lock:
            if len(self._queue) >= 2:
                return
            self._queue.append(command)
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(target=self.respond_loop, daemon=True)
                self._worker.start()

    def respond_loop(self):
        while True:
            with self._queue_lock:
                if not self._queue:
                    return
                command = self._queue.pop(0)
            try:
                self.set_state("thinking")
                person = self._person if (time.monotonic() - self._person_time) < 60.0 else None
                reply = self.brain.handle(command, person)
                self.pub_reply.publish(String(data=reply))
                self.say(reply)
            except Exception as e:  # noqa: BLE001
                self.get_logger().error(f"responding failed: {e}")
                self.say("Something went wrong.")
            finally:
                self.set_state("idle")

    # ---- actions
    def run_policy(self, lm: dict, task: dict) -> tuple[bool, str]:
        goal = RunPolicy.Goal(task=str(task.get("task") or task.get("name")), checkpoint=str(task.get("model", "")),
                              backend=str(task.get("backend", "")), max_seconds=float(task.get("seconds") or 120.0),
                              max_steps=int(task.get("steps") or 0), home_first=bool(task.get("home", True)),
                              record=bool(task.get("record", False)), landmark=str(lm.get("id", "")),
                              done_when=str(task.get("done_when", "") or ""), still_seconds=float(task.get("still") or 0.0))
        call = ActionCall(self.policy_client, goal, float(task.get("seconds") or 120.0) + float(self.get_parameter("task_run_timeout").value))
        self._policy_call = call
        try:
            ok, msg = call.run()
            return ok, msg
        finally:
            self._policy_call = None

    def prepare_policy(self, lm: dict, task: dict) -> None:
        """A landmark task is setting off: tell the policy runner which model it will want, so its server is started
        and that model loaded by the time the robot arrives (the server does not run at boot, and it comes up with
        whichever model it served last). Fire and forget."""
        if self._prepare.get_subscription_count() == 0:
            self.get_logger().info("nobody on /vla/prepare (rd_vla not running): the policy server starts when the run does")
        self._prepare.publish(String(data=str(task.get("model", "") or "")))

    def cancel_task(self):
        self.nav.stop(quiet=True)
        c = self._policy_call
        if c is not None:
            c.cancel()

    def on_navigation_done(self, where: Optional[str], why: str = ""):
        if where:
            self.say("I'm at the charger." if where.lower() == "charger" else f"I've arrived at the {where}.")
        elif why and why not in ("cancelled",):
            self.say(f"I couldn't get there: {why}.")

    # ---- output
    def say(self, text: str):
        text = (text or "").strip()
        if not text:
            return
        self.get_logger().info(f"say: {text!r}")
        self.shut_ears()
        if self.say_client.wait_for_server(timeout_sec=1.0):
            self.say_client.send_goal_async(Say.Goal(text=text)).add_done_callback(self._on_say_sent)
        else:
            self.get_logger().warn("no Say server")
            self.open_ears()

    # ---- the ears shut while the robot talks, and open again whatever became of the sentence
    def shut_ears(self):
        self._mute.shut(time.monotonic())
        self.ears_cmd({"cmd": "mute"})

    def open_ears(self):
        self._mute.opened()
        self.ears_cmd({"cmd": "unmute"})

    def _on_say_sent(self, future):
        """The Say server's answer to a sentence: one it will not speak has no "stopped talking" to wait for."""
        try:
            handle = future.result()
        except Exception as e:  # noqa: BLE001
            handle = None
            self.get_logger().warn(f"say: {type(e).__name__}: {e}")
        if handle is None or not handle.accepted:
            self.get_logger().info("say: not spoken (the Say server is busy with another sentence)")
            if not self._speaking:
                self.open_ears()
            return
        handle.get_result_async().add_done_callback(self._on_say_done)

    def _on_say_done(self, future):
        try:
            res = future.result().result
            if not res.success:
                self.get_logger().info(f"say: not spoken to the end ({res.message})")
        except Exception as e:  # noqa: BLE001
            self.get_logger().warn(f"say: {type(e).__name__}: {e}")
        if not self._speaking:
            self.open_ears()

    def _mute_tick(self):
        held = self._mute.overdue(time.monotonic(), self._speaking)
        if held is not None:
            self.get_logger().warn(f"the ears were shut for {held:.0f} s with {'the speaker still reported busy' if self._speaking else 'nothing being said'}: opened again")
            self.open_ears()

    def battery_sentence(self) -> str:
        b = self._battery
        if b is None or not b[0].present or time.monotonic() - b[1] > 10.0:
            return "I can't hear my battery monitor right now."
        m = b[0]
        level = f"{round(m.percentage * 100)} percent, " if m.percentage == m.percentage else ""
        doing = " and charging" if m.current > 0.2 else f", drawing {abs(m.current):.1f} amps" if m.current < -0.05 else ""
        return f"My battery is at {level}{m.voltage:.1f} volts{doing}."

    def _panels_tick(self):
        """Is music playing (asked of Plexamp itself where there is one: it may have been started from a phone)?"""
        try:
            plex = getattr(self.music, "plex", None)
            playing = bool((plex is not None and plex.is_playing(fresh=True)) or getattr(self.music, "local", self.music).is_playing())
            self.panels.update(playing)
        except Exception as e:  # noqa: BLE001  never the timer's last tick
            self.get_logger().warn(f"panels: {type(e).__name__}: {e}", throttle_duration_sec=30.0)

    def on_speaking(self, m: Bool):
        self._speaking = bool(m.data)
        if m.data:
            self._spoke += 1
            self.shut_ears()
        else:
            self.open_ears()
            with self._after_lock:
                fns, self._after = self._after, []
            for fn in fns:
                try:
                    fn()
                except Exception as e:  # noqa: BLE001
                    self.get_logger().warn(f"after-speech action failed: {e}")

    def after_speech(self, fn):
        with self._after_lock:
            self._after.append(fn)

    def set_state(self, state: str):
        self.pub_state.publish(String(data=state))

    def destroy_node(self):
        if self._ears is not None and self._ears.poll() is None:
            self.ears_cmd({"cmd": "quit"})
            try:
                self._ears.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self._ears.kill()
        super().destroy_node()


def main():
    rclpy.init()
    exit_with_parent()   # end with the launch that started us (rd_bringup.process)
    node = VoiceNode()
    ex = MultiThreadedExecutor(num_threads=6)
    ex.add_node(node)
    try:
        ex.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
