# rd_voice

"Robot Disco, ..." : Whisper ears (faster-whisper in its venv, `ears_worker.py` unchanged), the wake phrase,
the brain (rules first, then Claude or the local Ollama model with the skills as tools: weather, news, Home
Assistant, music, volume, clock, navigation, arm jobs), and landmark tasks that drive with `GoToLandmark` and
run the policy with `RunPolicy` instead of spawning scripts.

```
ros2 launch rd_voice voice.launch.py                  # robot
ros2 launch rd_voice voice.launch.py sim_mode:=true   # rig: no ears, rules only
ros2 topic pub --once /voice/text_in std_msgs/msg/String "{data: 'robot disco pick up tigger'}"
```

| Piece | From v1 |
|---|---|
| `wake.py`, `brain.py`, `skills.py`, `ears_worker.py` | unchanged (skills import the sink helpers from rd_audio) |
| `tasks.py` | the task state machine over callables (`navigate`, `run_policy`, `cancel`) instead of `vla_action.py` subprocesses |
| `voice_node.py` | `voice_assistant_node.py`: Say action instead of the face's `say` topic, GoToLandmark instead of its own Nav2 client, landmarks from rd_nav's store |

Tests: wake / matching / task runner / brain rules with fakes (ROS-free); a launch test with rd_audio's fake
voice and stub nav + policy servers: "robot disco, could you pick up tigger please" answers, drives to the
dining room, runs the tigger checkpoint with its task string. Hardware only: the microphone and Whisper venv,
Claude / Ollama (keys and the GPU box), music and Home Assistant.

### How did that go?

When a policy run or a recorded take ends, the robot can ask how it went: "How did that run go, one to five?", then
"Any notes?". The answers are said with no wake phrase. The rating is the 1 to 5 stars the Evals and Datasets pages
already show; "skip" leaves it unrated; a number it cannot make out is asked for once more. The notes are what is said
next, as Whisper wrote it ("no" is no notes). An order said WITH the wake phrase ends the question and is carried out.
Nothing is asked with the microphone muted. What was answered is not written to the log, only the rating and the
length of the notes.

`debrief.py` holds the words and the parsing; the node speaks and listens for it on `/voice/debrief`
(`{id, about: run | episode}`, `{id, cancel: true}`) and answers on `/voice/debrief_result` (`{id, rating}`,
`{id, notes}`, then `{id, done, ended}`). The manager decides when to ask and keeps the answers
(`rd_manager/after_run.py`): a run's in its `eval.json`, a take's in its dataset's `meta/annotations.json`. It is off
until the "Ask How It Went" chip on the console's VLA Teleop page is switched on.

### Home Assistant

The address, a long-lived access token and any spoken names (`reading lamp = light.den_lamp`) are set on the
console's Backdoor page, in the Home Assistant card: Test tries them, Save writes them to the robot's own
`~/.robot_face/voice.env` (`HASS_URL`, `HASS_TOKEN`, `HASS_ALIASES`; `home_config.py`) and calls
`/voice/reload_home`, so the assistant has them at once with no restart. The token goes in and is never shown
again. Nothing of it is in this repository.

### Where music comes from

The robot's own folder (`~/Music`, which is also its network share `smb://<robot>/music`) unless another source is
named:

| Said | Plays from |
|---|---|
| "play music", "play carl" | the robot's own folder (a title it does not have is said so; nothing else is tried) |
| "play carl on Plex", "play music on Plex" | Plex, through Plexamp (started if it is not running); "Plex is not answering" when it is not |
| "play carl on Spotify" | Spotify: not set up yet, and the robot says so |
| "play carl from your local music" | the folder, said out loud |

Skip, back, pause, "what is this" and stop go to whichever source started the music. So do the console's music box
and the Stream Deck's three music keys: the assistant publishes what is playing on `/voice/music` (source, state,
artist, title) and takes their orders on `/voice/music_cmd`; the manager's `/api/music` is that, and asks Plexamp itself
only when the assistant is not running. Pausing local music holds the player where it is. Until 2026-12-01 Plex was the
default and the folder its fallback.
