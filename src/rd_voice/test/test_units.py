"""ROS-free: the wake matcher, task matching, the task runner's state machine with fakes, the brain's rules."""
import threading
import time
from pathlib import Path

from rd_nav.landmarks import LandmarkStore
from rd_voice.brain import Brain
from rd_voice.skills import ClockSkill, HomeAssistantSkill, MusicSkill, NewsSkill, WeatherSkill, spoken_name
from rd_voice.tasks import NoTaskRunner, TaskRunner, match_task, normalise
from rd_voice.wake import WakeMatcher

LANDMARKS = Path(__file__).resolve().parents[2] / "rd_nav" / "landmarks"


def test_wake_matcher():
    w = WakeMatcher(["robot disco"], 0.74)
    r = w.match("robot disco what time is it")
    assert r.woke and r.command == "what time is it"
    assert w.match("robot disco").woke and w.match("robot disco").command == ""
    assert w.match("hey robot disco, turn on the light").woke
    assert w.match("robot disco turn on the light").command == "turn on the light"
    assert not w.match("the weather is nice").woke


def test_normalise_and_match():
    store = LandmarkStore(LANDMARKS)
    tasks = store.tasks()
    assert normalise("Could you please pick up tigger now?") == "pick up tigger"
    lm, t = match_task("could you pick up tiger please", tasks)      # the command after the wake phrase, Whisper's spelling
    assert lm["id"] == "dining-room" and t["id"] == "pick-up-tigger"
    assert match_task("did you pick up tigger?", tasks) is None       # a question is not an order
    assert match_task("make coffee", tasks) is None


def test_task_runner_drives_then_runs():
    store = LandmarkStore(LANDMARKS)
    said, log = [], []
    gate = threading.Event()

    def navigate(lm):
        log.append(("nav", lm["id"]))
        return True, "arrived"

    def run_policy(lm, task):
        log.append(("policy", task["model"], task["task"]))
        gate.wait(5)
        return True, "done"
    r = TaskRunner(store, navigate, run_policy, said.append, log=lambda m: None)
    assert "pick up tigger" in r.names()[0]
    assert r.run("make coffee").startswith("I don't know how to make coffee")
    reply = r.run("pick up tigger")
    assert reply == "Heading to the Dining Room to pick up tigger."
    time.sleep(0.3)
    assert r.busy and "driving" not in r.status() and "doing pick up tigger" in r.status()
    assert r.run("pick up tigger").startswith("I'm busy")
    gate.set()
    time.sleep(0.3)
    assert not r.busy and r.last["ok"] and log == [("nav", "dining-room"), ("policy", "tigger_1_merged_smolvla_1", "Grab and hold tigger")]
    assert said == ["I'm at the Dining Room. Here goes: pick up tigger.", "Done with pick up tigger."]
    assert "last job was pick up tigger" in r.status()


def test_task_runner_stop_and_failure():
    store = LandmarkStore(LANDMARKS)
    said = []
    cancelled = threading.Event()

    def navigate(lm):
        cancelled.wait(5)
        return False, "cancelled"
    r = TaskRunner(store, navigate, lambda lm, t: (True, "done"), said.append, cancel=cancelled.set)
    r.run("pick up tigger")
    time.sleep(0.2)
    assert r.stop().startswith("Stopping on the way")
    time.sleep(0.3)
    assert not r.busy and r.last["reason"] == "cancelled on the way"
    r2 = TaskRunner(store, lambda lm: (False, "not localized"), lambda lm, t: (True, "done"), said.append)
    said.clear()
    r2.run("pick up tigger")
    time.sleep(0.3)
    assert said == ["I couldn't get to the Dining Room: not localized."] and not r2.last["ok"]


class FakeNav:
    def __init__(self):
        self.calls = []

    def go_to(self, place):
        self.calls.append(place)
        return f"Heading to the {place}."

    def stop(self, quiet=False):
        return "Stopping."

    def places(self):
        return ["Charger", "Dining Room", "Hallway"]

    def status(self):
        return "I'm not moving."


def test_brain_rules_without_an_llm():
    nav = FakeNav()
    store = LandmarkStore(LANDMARKS)
    tasks = TaskRunner(store, lambda lm: (True, "arrived"), lambda lm, t: (True, "done"), lambda s: None)
    b = Brain(WeatherSkill(), NewsSkill(), HomeAssistantSkill(), MusicSkill(music_dir="/nonexistent"), ClockSkill(),
              navigator=nav, tasks=tasks, llm_enabled=False, llm_backend="none")
    assert b.active_backend in ("rules", "none", "rules only") or not b.llm_available
    assert ":" in b.handle("what time is it")
    assert b.handle("go to the hallway") == "Heading to the Hallway." and nav.calls == ["Hallway"]
    assert b.handle("pick up tigger").startswith("Heading to the Dining Room")
    time.sleep(0.3)
    assert b.handle("stop") in ("Stopping.", "")
    reply = b.handle("how far is the moon")
    assert isinstance(reply, str) and reply
    assert NoTaskRunner().run("x").startswith("Arm jobs")


def test_a_task_prepares_the_policy_before_it_drives():
    """The inference server does not run at boot: the task runner asks for it as it sets off, ahead of the drive."""
    import threading
    order, done = [], threading.Event()
    store = type("S", (), {"load": lambda self: [], "tasks": lambda self: []})()
    r = TaskRunner(store, lambda lm: (order.append("navigate"), (True, "arrived"))[1],
                   lambda lm, t: (order.append("run"), (True, "done"))[1], lambda s: None,
                   on_done=lambda *a: done.set(), prepare=lambda lm, t: order.append("prepare"))
    r.start({"id": "left-bookshelf", "name": "Left Bookshelf"}, {"id": "pick-up-tigger", "name": "pick up tigger"})
    assert done.wait(5.0)
    assert order == ["prepare", "navigate", "run"]
    # a failing prepare costs time at the landmark, not the task
    order.clear(); done.clear()
    def boom(lm, t):
        raise RuntimeError("no supervisor")
    r2 = TaskRunner(store, lambda lm: (order.append("navigate"), (True, "arrived"))[1],
                    lambda lm, t: (order.append("run"), (True, "done"))[1], lambda s: None, on_done=lambda *a: done.set(), prepare=boom)
    r2.start({"id": "a", "name": "A"}, {"id": "b", "name": "b"})
    assert done.wait(5.0) and order == ["navigate", "run"]


def test_music_player_falls_back_to_gstreamer_without_ffplay():
    from rd_voice.skills import default_player
    assert default_player(lambda name: "/usr/bin/" + name)[0] == "ffplay"
    assert default_player(lambda name: "/usr/bin/gst-play-1.0" if name == "gst-play-1.0" else None) == ["gst-play-1.0", "--no-interactive", "-q"]
    assert default_player(lambda name: None)[0] == "ffplay"


def test_plexamp_skill_plays_from_the_plex_server_when_asked_for_by_name():
    """rd_voice/plexamp.py against a fake server and player: search, the play queue, the companion call, the volume
    for ducking, and the local player when Plexamp does not answer."""
    import json
    import urllib.parse
    from rd_voice.plexamp import MusicSources, PlexampSkill
    calls, state = [], {"state": "stopped", "volume": 80, "up": True}

    def http(url, method="GET", headers=None, timeout=8.0):
        u = urllib.parse.urlparse(url); q = dict(urllib.parse.parse_qsl(u.query))
        calls.append((u.netloc, method, u.path, q))
        assert headers["X-Plex-Token"] == "tok"
        if u.netloc == "player:32500":
            if not state["up"]:
                raise OSError("refused")
            if u.path.endswith("playMedia"):
                state["state"] = "playing"
            elif u.path.endswith("/stop"):
                state["state"] = "stopped"
            elif u.path.endswith("setParameters"):
                state["volume"] = int(q["volume"])
            track = '<Track title="Taxman" grandparentTitle="The Beatles" parentTitle="Revolver"/>' if state["state"] == "playing" else ""
            return f'<MediaContainer><Timeline type="music" state="{state["state"]}" volume="{state["volume"]}">{track}</Timeline></MediaContainer>'.encode()
        if u.path == "/identity":
            return json.dumps({"MediaContainer": {"machineIdentifier": "abc"}}).encode()
        if u.path == "/library/sections":
            return json.dumps({"MediaContainer": {"Directory": [{"key": "1", "type": "movie"}, {"key": "3", "type": "artist"}]}}).encode()
        if u.path == "/hubs/search":
            hubs = [{"type": "artist", "Metadata": [{"type": "artist", "title": "The Beatles", "key": "/library/metadata/7/children"}]}] if q["query"] == "beatles" else []
            return json.dumps({"MediaContainer": {"Hub": hubs}}).encode()
        if u.path == "/library/sections/3/all" and q.get("type") == "8":
            return json.dumps({"MediaContainer": {"Metadata": [{"type": "artist", "title": "deadmau5", "key": "/library/metadata/40/children"},
                                                                {"type": "artist", "title": "Dead Kennedys", "key": "/library/metadata/41/children"}]}}).encode()
        if u.path == "/playQueues":
            return json.dumps({"MediaContainer": {"playQueueID": 9, "Metadata": [{"key": "/library/metadata/55"}]}}).encode()
        raise AssertionError(url)

    class Local:
        def __init__(self): self.played, self.stopped = [], 0
        def play(self, q=""): self.played.append(q); return "local"
        def stop(self, quiet=False): self.stopped += 1; return ""
        def is_playing(self): return False
        def duck(self): pass
        def unduck(self): pass
    plex = PlexampSkill("http://server:32400", "http://player:32500", duck_level=0.25, token=lambda: "tok", http=http)
    local = Local()
    m = MusicSources(plex, local)
    assert m.play_plex("beatles") == "Playing The Beatles."
    pq = [c for c in calls if c[2] == "/playQueues"][-1]
    assert pq[1] == "POST" and pq[3]["uri"] == "server://abc/com.plexapp.plugins.library/library/metadata/7" and pq[3]["shuffle"] == "1"
    pm = [c for c in calls if c[2].endswith("playMedia")][-1][3]
    assert pm["address"] == "server" and pm["port"] == "32400" and pm["containerKey"].startswith("/playQueues/9") and pm["key"] == "/library/metadata/55"
    assert m.is_playing() and m.now() == "This is Taxman by The Beatles."
    m.duck(); assert state["volume"] == 20
    m.unduck(); assert state["volume"] == 80
    assert m.play_plex("nobody at all") == "I couldn't find nobody at all in the music library."
    assert m.play_plex("dead mouse") == "Playing deadmau5." and m.play_plex("dead mile 5") == "Playing deadmau5."      # heard wrong, found by sound
    assert m.play_plex("") == "Playing music." and [c for c in calls if c[2] == "/playQueues"][-1][3]["uri"].endswith("/library/sections/3/all?type=10")
    assert m.stop() == "Music stopped." and state["state"] == "stopped"
    assert m.play("beatles") == "local" and local.played == ["beatles"]      # nothing said about where from: the robot's own folder
    state["up"] = False                                   # Plexamp gone, and asked for by name: said so, the folder is not played instead
    assert m.play_plex("beatles") == "Plex is not answering." and local.played == ["beatles"]


def test_panels_show_geq_while_music_plays_and_go_back(tmp_path):
    from rd_voice.wled import MusicPanels
    segs = [{"id": 0, "start": 0, "stop": 32, "fx": 7}, {"id": 1, "start": 32, "stop": 64, "fx": 7}]
    posts = []

    def http(url, body=None, timeout=3.0):
        if url.endswith("/json/effects"):
            return ["Solid"] * 7 + ["Black Hole"] + ["x"] * 131 + ["GEQ"]
        if body is None:
            return {"seg": [dict(s) for s in segs]}
        posts.append(body)
        for ch in body["seg"]:
            segs[ch["id"]]["fx"] = ch["fx"]
        return {}
    mem = tmp_path / "before.json"
    p = MusicPanels("wled", "GEQ", memory=mem, http=http)
    p.update(False); assert posts == []                                 # nothing playing, nothing of ours showing
    p.update(True); assert [s["fx"] for s in segs] == [139, 139]        # music: GEQ on both panels
    p.update(True); assert len(posts) == 1                              # no change, no call
    p.update(False); assert [s["fx"] for s in segs] == [7, 7]           # stopped: back to what it showed
    p.update(True)
    p2 = MusicPanels("wled", "GEQ", memory=mem, http=http)             # the assistant restarted during a song...
    p2.update(False); assert [s["fx"] for s in segs] == [7, 7]          # ...and still puts the effect back
    segs[0]["fx"] = segs[1]["fx"] = 139
    mem.unlink(); p3 = MusicPanels("wled", "GEQ", memory=mem, http=http)
    p3.update(True); p3.update(False); assert [s["fx"] for s in segs] == [139, 139]    # GEQ by the user's own choice: left alone


def test_music_is_the_robots_own_folder_unless_plex_or_spotify_is_named(tmp_path):
    """"play carl" is carl.mp3 in the robot's own folder, with Plex answering or not; "play carl on Plex" is Plex;
    "on Spotify" is Spotify (not set up: said so, and nothing else is played in its place)."""
    from rd_voice.brain import split_source
    from rd_voice.plexamp import MusicSources
    for name in ("carl.mp3", "03 Watercolour (deadmau5 remix).flac"):
        (tmp_path / name).write_bytes(b"x")
    local = MusicSkill(music_dir=str(tmp_path), player_cmd=["true"])

    class Plex:
        asked, stopped, up = [], 0, True

        def available(self): return self.up
        def play(self, q=""): self.asked.append(q); return f"Playing {q or 'music'} from Plex."
        def stop(self, quiet=False): Plex.stopped += 1; return ""
        def is_playing(self, fresh=False): return False

    plex = Plex()
    b = Brain(WeatherSkill(), NewsSkill(), HomeAssistantSkill(), MusicSources(plex, local), ClockSkill(),
              navigator=FakeNav(), llm_enabled=False, llm_backend="none")
    # the folder is where music comes from when nothing is said about it
    assert b.handle("play carl") == "Playing carl." and plex.asked == [] and local.now_playing.endswith("carl.mp3")
    assert b.handle("play music").startswith("Playing ") and b.handle("play some music").startswith("Playing ") and plex.asked == []
    assert b.handle("play watercolour") == "Playing Watercolour (deadmau5 remix)."
    assert b.handle("play nothing like this") == "I couldn't find nothing like this in my music." and plex.asked == []   # no quiet detour to Plex
    # said out loud, the same
    assert b.handle("play carl from your local music") == "Playing carl." and b.handle("play some local music").startswith("Playing ")
    # Plex by name: the folder stops, Plex plays; and the folder again stops Plex
    assert b.handle("play carl on plex") == "Playing carl from Plex." and plex.asked == ["carl"] and not local.is_playing()
    assert b.handle("play music on Plex") == "Playing music from Plex." and plex.asked == ["carl", ""]
    assert b.handle("play daft punk from the plex library") == "Playing daft punk from Plex."
    assert b.handle("play carl") == "Playing carl." and plex.stopped == 1
    # Plex does not answer: that is said, the folder is not played in its place
    plex.up = False
    local.stop(quiet=True)
    assert b.handle("play carl on plex") == "Plex is not answering." and not local.is_playing()
    # Spotify by name: there is none yet
    assert b.handle("play daft punk on spotify") == "Spotify is not set up on me yet." and not local.is_playing()
    assert split_source("carl from your local music") == ("carl", "local") and split_source("music from boards of canada") == ("music from boards of canada", "")
    assert split_source("local music") == ("", "local") and split_source("carl locally") == ("carl", "local")
    assert split_source("carl on plex") == ("carl", "plex") and split_source("Around the World on Spotify") == ("Around the World", "spotify")
    assert split_source("plex") == ("", "plex") and split_source("something from my plexamp library") == ("something", "plex")
    assert split_source("spotify") == ("", "spotify") and split_source("songs about plexiglass") == ("songs about plexiglass", "")
    # a robot with no Plex at all: the folder, and Plex by name is said not to be there
    plain = Brain(WeatherSkill(), NewsSkill(), HomeAssistantSkill(), local, ClockSkill(), navigator=FakeNav(), llm_enabled=False, llm_backend="none")
    assert plain.handle("play carl") == "Playing carl." and plain.handle("play carl on plex") == "Plex is not set up on me."
    local.stop(quiet=True)


def test_the_keys_and_the_music_box_follow_whatever_is_playing(tmp_path):
    """Pause, carry on and "what is on" go to the source that is playing: the robot's own folder (a real pause: the
    player is held, not ended) or Plex, also when Plex was started from somewhere else."""
    import sys
    from rd_voice.plexamp import MusicSources
    (tmp_path / "Daft Punk").mkdir()
    (tmp_path / "Daft Punk" / "01 Around the World.mp3").write_bytes(b"x")
    local = MusicSkill(music_dir=str(tmp_path), player_cmd=[sys.executable, "-c", "import time; time.sleep(30)"])
    assert local.status() == {"state": "stopped", "artist": "", "title": ""} and local.pause() == "Nothing is playing."
    local.play("around the world")
    assert local.status() == {"state": "playing", "artist": "Daft Punk", "title": "Around the World"} and local.is_playing()
    pid = local._proc.pid
    held = lambda: open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[0] == "T"      # noqa: E731
    assert local.pause() == "Paused." and local.status()["state"] == "paused" and not local.is_playing()
    for _ in range(50):
        if held():
            break
        time.sleep(0.02)
    assert held()                                                 # the same process, held where it was
    assert local.resume() == "Playing." and local.status()["state"] == "playing" and local._proc.pid == pid and not held()
    local.pause()
    assert local.stop() == "Music stopped." and local.status()["state"] == "stopped"      # a held player still stops

    class Plex:
        state, did = "stopped", []

        def available(self): return True
        def play(self, q=""): Plex.state = "playing"; return "Playing from Plex."
        def stop(self, quiet=False): Plex.state = "stopped"; return ""
        def pause(self): Plex.state = "paused"; self.did.append("pause"); return "Paused."
        def resume(self): Plex.state = "playing"; self.did.append("resume"); return "Playing."
        def next(self, auto=False): self.did.append("next"); return "Next song."
        def is_playing(self, fresh=False): return Plex.state == "playing"
        def status(self): return {"state": Plex.state, "artist": "EPMD" if Plex.state != "stopped" else "", "title": "Hardcore" if Plex.state != "stopped" else ""}

    plex = Plex()
    m = MusicSources(plex, local)
    assert m.status() == {"source": "local", "state": "stopped", "artist": "", "title": ""}
    m.play("around the world")                                    # the folder: the keys are the folder's
    assert m.status() == {"source": "local", "state": "playing", "artist": "Daft Punk", "title": "Around the World"}
    m.pause()
    assert m.status()["state"] == "paused" and plex.did == []
    m.resume()
    assert m.status()["state"] == "playing"
    m.play_plex("hardcore")                                       # Plex by name: the folder stops, the keys are Plex's
    assert m.status() == {"source": "plex", "state": "playing", "artist": "EPMD", "title": "Hardcore"} and local.status()["state"] == "stopped"
    m.pause(); m.resume(); m.next()
    assert plex.did == ["pause", "resume", "next"]
    m.stop()
    # Plex started from its own app while nothing was started from here: found, and the keys are Plex's
    m2 = MusicSources(plex, local)
    Plex.state = "playing"
    assert m2.status()["source"] == "plex" and m2.status()["title"] == "Hardcore"
    m2.pause()
    assert Plex.state == "paused"
    local.stop(quiet=True)


def test_a_job_heard_wrong_still_runs_and_a_model_that_only_says_so_is_made_to_do_it():
    """"Pickup tigger" reaches the robot as "pick up taker" or "pick up figure". The rule matches by sound, so the job
    does not depend on the language model; and when a local model answers "I'm driving to ..." without calling its
    tool, the job it names is started for real (2026-12-01: it said so four times and the robot stood still)."""
    job = ({"id": "left-bookshelf", "name": "Left Bookshelf"}, {"id": "pickup-tigger", "name": "pickup tigger"})
    for heard in ("pickup tigger", "pick up tigger", "pick up the taker", "pick up taker", "pick up figure", "pick up the ticker", "please pick up taker now"):
        assert match_task(heard, [job]) == job, heard
    for heard in ("pick up", "pick up the phone", "pick up the toys", "pick up the pace", "pick up sticks", "put down tigger", "play tigger",
                  "did you pick up tigger", "what time is it"):
        assert match_task(heard, [job]) is None, heard
    # two jobs that sound alike: neither is guessed at
    twin = ({"id": "kitchen", "name": "Kitchen"}, {"id": "pickup-ticker", "name": "pickup ticker"})
    assert match_task("pick up figure", [job, twin]) is None and match_task("pickup tigger", [job, twin]) == job

    class Runner(NoTaskRunner):
        busy, started = False, []

        def names(self): return ["pickup tigger"]
        def match(self, text): return match_task(text, [job])
        def run(self, text): self.started.append(text); return "Heading to the Left Bookshelf to pickup tigger."
        def start(self, lm, t): self.started.append(t["name"]); return "Heading to the Left Bookshelf to pickup tigger."

    runner = Runner()
    b = Brain(WeatherSkill(), NewsSkill(), HomeAssistantSkill(), MusicSkill(music_dir="/nonexistent", player_cmd=["true"]), ClockSkill(),
              navigator=FakeNav(), tasks=runner, llm_enabled=False, llm_backend="none")
    assert b.handle("pick up taker") == "Heading to the Left Bookshelf to pickup tigger." and runner.started == ["pickup tigger"]   # by rule, no model
    # the model's sentence without a tool call: the job is started, and the runner's words are the answer
    said = "I'm driving to the Left Bookshelf to pick up Tigger. Run_task: picking up Tigger."
    assert b._said_not_done("get the tiger", said) == "Heading to the Left Bookshelf to pickup tigger." and len(runner.started) == 2
    assert b._said_not_done("did you get the tiger", said) is None                       # a question: its answer is a report
    assert b._said_not_done("get the tiger", "Tigger is a character from Winnie the Pooh.") is None      # no setting off in it
    assert b._said_not_done("get the tiger", "I'm driving to the kitchen.") is None       # no job named
    runner.busy = True
    assert b._said_not_done("get the tiger", said) is None and len(runner.started) == 2    # already at it: the sentence is a report


def test_whisper_echoing_its_prompt_is_not_a_command():
    """Noise makes Whisper write its prompt down. The old prompt held "turn on the kitchen light", and the robot did."""
    from rd_voice.ears_worker import INITIAL_PROMPT, prompt_echo
    assert "light" not in INITIAL_PROMPT.lower() and "weather" not in INITIAL_PROMPT.lower()
    assert INITIAL_PROMPT.lower().startswith("robot disco")              # it still carries the wake phrase's spelling
    for echo in ("Robot Disco, testing.", "robot disco testing", "Robot Disco, one two three.", "Robot Disco, one, two, three!",
                 "Robot Disco, testing. Robot Disco, one two three.", "Robot Disco, testing. Robot Disco"):
        assert prompt_echo(echo, INITIAL_PROMPT), echo
    for speech in ("Robot Disco", "Robot Disco, turn on the kitchen light", "Robot Disco, play carl from your local music",
                   "Robot Disco, testing the microphone", "one two three", ""):
        assert not prompt_echo(speech, INITIAL_PROMPT), speech
    old = "Robot Disco, turn on the kitchen light. Robot Disco, what's the weather?"
    assert prompt_echo("Robot Disco, turn on the kitchen light.", old)   # what kept happening, had the check been there


def test_the_ears_do_not_stay_shut_for_a_sentence_that_is_never_spoken():
    """2026-12-02: nothing heard for 35 minutes after a sentence, and nothing in the log to say why."""
    from rd_voice.ears_mute import EarsMute
    m = EarsMute(start_within=25.0, longest=180.0)
    assert m.overdue(100.0, speaking=False) is None                 # open: nothing to be overdue
    m.shut(100.0)
    m.shut(110.0)                                                   # shut again while shut: still counted from the first
    assert m.overdue(120.0, speaking=False) is None                 # the speaker may still be about to start
    assert m.overdue(126.0, speaking=False) == 26.0                 # it never did: overdue
    assert m.overdue(200.0, speaking=True) is None                  # a long sentence being spoken is not overdue
    assert m.overdue(281.0, speaking=True) == 181.0                 # no sentence is that long: the report was lost
    m.opened()
    assert m.overdue(1000.0, speaking=False) is None


def test_home_assistant_settings_file_and_check(tmp_path, monkeypatch):
    """The robot's own Home Assistant settings: three lines of its voice.env, written so bash reads them back, the
    other lines untouched; and the skill's check against a stand-in Home Assistant."""
    import http.server
    import json
    import subprocess
    import threading

    from rd_voice import home_config

    env = tmp_path / "voice.env"
    env.write_text("# secrets\nANTHROPIC_API_KEY=sk-keep-me\nHASS_URL=\nexport RD_PLEX_SERVER=\"http://plex:32400\"\n")
    monkeypatch.setenv("RD_VOICE_ENV", str(env))
    assert home_config.load() == {"url": "", "token": "", "aliases": {}}
    got = home_config.save("http://ha.local:8123/", "tok en'with$odd \"chars", {"reading lamp": "light.den_lamp", "the tree": "switch.outlet_3"})
    assert got == {"url": "http://ha.local:8123", "token": "tok en'with$odd \"chars", "aliases": {"reading lamp": "light.den_lamp", "the tree": "switch.outlet_3"}}
    text = env.read_text()
    assert text.startswith("# secrets\nANTHROPIC_API_KEY=sk-keep-me\nHASS_URL=http://ha.local:8123\nexport RD_PLEX_SERVER=") and (env.stat().st_mode & 0o777) == 0o600
    # bash, which is what the units read it with, sees the same values
    out = subprocess.run(["bash", "-c", f'set -a; . {env}; printf "%s|%s|%s|%s" "$HASS_URL" "$HASS_TOKEN" "$HASS_ALIASES" "$RD_PLEX_SERVER"'],
                         capture_output=True, text=True, check=True).stdout
    assert out == "http://ha.local:8123|tok en'with$odd \"chars|reading lamp=light.den_lamp; the tree=switch.outlet_3|http://plex:32400"
    assert home_config.save(token="")["token"] == "" and home_config.load()["url"] == "http://ha.local:8123"     # None leaves, "" clears
    for bad in ("ha.local:8123", "ftp://ha.local", "http://"):
        try:
            home_config.check_url(bad)
            raise AssertionError(bad)
        except ValueError:
            pass
    assert home_config.parse_aliases("A = light.a\nb=switch.b; nonsense") == {"a": "light.a", "b": "switch.b"}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if self.headers.get("Authorization") != "Bearer good":
                self.send_response(401); self.end_headers(); return
            body = {"/api/config": {"location_name": "Test House", "version": "2026.11.1"},
                    "/api/states": [{"entity_id": "light.den_lamp", "state": "off", "attributes": {"friendly_name": "Den Lamp"}},
                                    {"entity_id": "sensor.temp", "state": "20", "attributes": {}},
                                    {"entity_id": "switch.kitchen_light_switch_kitchen_light_switch", "state": "on",
                                     "attributes": {"friendly_name": "Kitchen Light Switch Kitchen Light Switch"}},
                                    {"entity_id": "switch.outlet_3", "state": "on", "attributes": {}}]}.get(self.path)
            self.send_response(200 if body is not None else 404); self.send_header("Content-Type", "application/json"); self.end_headers()
            self.wfile.write(json.dumps(body).encode())

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            posted.append(self.path)
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
            self.wfile.write(b"[]")

        def log_message(self, *a):
            pass

    posted = []
    # a name is said once: Home Assistant doubles it where a device and its control are called the same
    assert spoken_name("Kitchen Light Switch Kitchen Light Switch") == "Kitchen Light Switch"
    assert spoken_name("kitchen_light_switch_kitchen_light_switch") == "kitchen light switch"
    assert spoken_name("Office Dimmer Office Dimmer Light") == "Office Dimmer Light"
    assert spoken_name("Den Lamp") == "Den Lamp" and spoken_name("Tom Tom") == "Tom" and spoken_name("Hall Light Hall") == "Hall Light Hall"
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{srv.server_port}"
        h = HomeAssistantSkill("", "")
        assert h.check()["ok"] is False
        h.configure(url, "good", {"Reading Lamp": "light.den_lamp"})
        c = h.check()
        assert c["ok"] and c["name"] == "Test House" and c["things"] == 3 and "2026.11.1" in c["message"]
        assert h.resolve("reading lamp") == "light.den_lamp" and h.state_of("den lamp") == "Den Lamp is off."
        # the confirmation says the thing's name, once: not its entity id, which is the device's name and the control's
        assert h.turn("kitchen light switch", "off") == "Okay, Kitchen Light Switch off."
        assert h.turn("the kitchen light", "on") == "Okay, Kitchen Light Switch on."
        assert posted == ["/api/services/switch/turn_off", "/api/services/switch/turn_on"]
        assert h.state_of("kitchen light switch") == "Kitchen Light Switch is on."
        assert "Kitchen Light Switch" in h.names() and "Kitchen Light Switch Kitchen Light Switch" not in h.names()
        assert h.turn("outlet 3", "toggle") == "Okay, outlet 3 toggled."          # no name in Home Assistant: the id's words
        h.configure(url, "bad")
        c = h.check()
        assert not c["ok"] and "does not accept the token" in c["message"] and "bad" not in c["message"]
        h.configure("http://127.0.0.1:9", "good")
        assert not h.check()["ok"] and "no answer" in h.check()["message"]
    finally:
        srv.shutdown()


def test_the_battery_question_is_answered_however_it_is_asked():
    """It is the robot's own answer, from its battery monitor, never the language model's guess ("I don't have a
    battery", 2026-12-04). Whisper drops words, so the short forms count too."""
    from rd_voice.brain import _R_BATTERY
    for asked in ("what is your battery level", "what's your battery", "what's your battery level?", "battery level", "battery", "how's your battery",
                  "how is the battery doing", "what is the battery percentage", "what's your battery at", "how much battery do you have left",
                  "how much charge is left", "are you charged", "are you low on battery", "do you need to charge", "what percent are you at",
                  "tell me your battery level", "check battery", "how charged are you"):
        assert _R_BATTERY.match(asked), asked
    for other in ("turn on the battery charger", "play battery by metallica", "what time is it", "where is the battery", "go to the charger",
                  "what is your name", "battery park weather"):
        assert not _R_BATTERY.match(other), other


def test_how_did_that_go_takes_a_rating_and_notes():
    """Bryan, 2026-12-06: after a run or a take RD asks how it went, a rating and any notes (debrief.py)."""
    from rd_voice import debrief
    from rd_voice.debrief import SKIP, Debrief, parse_notes, parse_rating
    for said, stars in (("four", 4), ("Four.", 4), ("4", 4), ("I'd say a three", 3), ("5 stars", 5), ("four out of five", 4),
                        ("2/5", 2), ("3.5", 4), ("one", 1), ("For.", 4), ("to", 2), ("that was a five for sure", 5),
                        ("it went to the left", None), ("ten", None), ("0", None), ("9", None), ("", None), ("pretty good", None),
                        ("skip", SKIP), ("never mind", SKIP), ("no rating", SKIP)):
        assert parse_rating(said) == stars, said
    assert parse_notes("The grip slipped once.") == "The grip slipped once." and len(parse_notes("word " * 200)) == debrief.NOTES_MAX
    for nothing in ("no", "Nope.", "none", "No notes.", "nothing", "Thank you.", "", "that's all"):
        assert parse_notes(nothing) == "", nothing

    d = Debrief("run")
    assert d.open() == "How did that run go, one to five?" and d.stage == "rating"
    assert d.heard("Four.") == "Any notes?" and d.rating == 4 and d.stage == "notes"
    assert d.heard("It dropped it on the way up.") == "Noted." and d.notes == "It dropped it on the way up." and d.stage is None and d.ended == "rated"
    assert d.heard("more") is None

    d = Debrief("episode")                               # a take: its own words, and "no" is no notes
    assert d.open() == "How was that take, one to five?"
    assert d.heard("two") == "Any notes?" and d.heard("no") == "Okay, 2." and d.notes == "" and d.ended == "rated"

    d = Debrief()                                        # not understood: asked once more, then left unrated
    assert d.heard("the dog is barking") == debrief.AGAIN and d.stage == "rating"
    assert d.heard("what") == "Okay, no rating." and d.rating is None and d.ended == "not understood"
    d = Debrief()
    assert d.heard("um") == debrief.AGAIN and d.heard("five") == "Any notes?" and d.rating == 5

    d = Debrief()                                        # nobody answers: nothing more is said
    assert d.heard(None) is None and d.ended == "no answer" and d.rating is None
    d = Debrief()
    assert d.heard("3") and d.heard(None) == "Okay, 3." and d.rating == 3 and d.ended == "rated"      # the rating stands without notes
    d = Debrief()
    assert d.heard("skip it") == "Okay." and d.ended == "skipped"

    # said WITH the wake word: an answer to the open question, or an order of its own that ends the question
    d = Debrief()
    assert d.is_answer("four") and not d.is_answer("what time is it")
    d.heard("four")
    assert d.is_answer("no notes") and not d.is_answer("go to the kitchen")
