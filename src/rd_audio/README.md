# rd_audio

The robot's one voice and speaker: the `Say` action (text → Kokoro / espeak / the rig's fake voice → the
speaker, with the samples streamed to `/mouth/audio` for the face), `/speaking`, the sink watchdog that keeps
the C-Media adapter the default sink, volume and mute.

```
ros2 launch rd_audio audio.launch.py [sim_mode:=true]
ros2 action send_goal /say rd_interfaces/action/Say "{text: 'hello there'}"
ros2 topic pub --once /say_text std_msgs/msg/String "{data: 'hi'}"
ros2 param set /say_server volume 0.6
```

The music's tempo: `tempo.py` (node `tempo`, in the same launch) listens to what the robot is playing (the
speaker sink's monitor) and, while that is silent, to the microphone, and publishes the beats per minute on
`/audio/bpm` once a second (0 = no steady beat). The tail's Groove and Raise the roof time their sways to it
(`rd_arm/gestures.py`), and the Backdoor's Tail heading shows it. It finds the tempo only, not where the beats
fall, and it may be the music's half or double. Nothing it hears is kept: only twelve seconds of "how much
louder did it just get".

From v1: `audio_sink.py`, `audio_utils.py`, `tts_engines.py` (+ `FakeTTS`), `kokoro_worker.py` (unchanged, runs
in the Kokoro venv), and the face node's `_speak` / `_play_wav_with_mouth` as `say_server.py`. The voice
node's duplicate copies are gone.

Tests: the fake voice and the chunking (units); a launch test that speaks through the fake voice with no
audio device and checks `/speaking`, the 25 Hz mouth feed, the duration and interruption; the tempo listener on made-up drum
patterns, noise and speech-like bursts (`test_tempo.py`). Hardware only:
Kokoro in its venv, paplay on the C-Media sink (aplay's ALSA default ignores PULSE_SINK under PipeWire), the lead-in silence the adapter needs,
and the tempo of real music.
