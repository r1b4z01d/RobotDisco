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

Words at set moments: `"[[at 0]] one [[at 0.9]] two [[at 1.8]] three"` (seconds from the first sound). Each part is
made by itself, trimmed of the quiet round it and laid at its moment in one clip, so the spacing does not depend on
how the voice paces a sentence; a part still sounding at the next one's moment pushes that one back. As each part
starts to sound the server says so on `/say/mark` (String, `{"text": "two", "n": 2, "of": 3}`): the arm's Count raises
a finger at each.

The music's beat: `tempo.py` (node `tempo`, in the same launch) listens to what the robot is playing (the
speaker sink's monitor) and, while that is silent, to the microphone. Once a second it publishes the tempo on
`/audio/bpm` and the tempo with the time of a beat on `/audio/beat` (0 = no steady beat). The tail's Groove and
Raise the roof sway on that beat (`rd_arm/gestures.py`). The beats are placed by the bass (the kick drum), the
tempo and the row of beats are kept through a breakdown, and the delay from the speaker's stream to the sound
in the room is measured with the microphone while both are heard. The tempo may be the music's half or double.
Its switch is `/audio/beat_enabled` (latched; the checkbox at the right of the Backdoor's Expressions title
bar, which also shows what it hears): off, it listens to nothing. Nothing it hears is kept: only twelve seconds
of "how much louder did it just get".

From v1: `audio_sink.py`, `audio_utils.py`, `tts_engines.py` (+ `FakeTTS`), `kokoro_worker.py` (unchanged, runs
in the Kokoro venv), and the face node's `_speak` / `_play_wav_with_mouth` as `say_server.py`. The voice
node's duplicate copies are gone.

Tests: the fake voice and the chunking (units); a launch test that speaks through the fake voice with no
audio device and checks `/speaking`, the 25 Hz mouth feed, the duration and interruption; the tempo listener on made-up drum
patterns, noise and speech-like bursts (`test_tempo.py`). Hardware only:
Kokoro in its venv, paplay on the C-Media sink (aplay's ALSA default ignores PULSE_SINK under PipeWire), the lead-in silence the adapter needs,
and the beat on real music from the speaker and through the room (checked only on the tracks' own samples, 2026-12-05).
