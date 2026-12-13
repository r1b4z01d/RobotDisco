# rd_arm

The UR5e and the AmazingHand: the driver's controller manager (always on, under `/ur5e`), MoveIt, the pose
and motion libraries, and rd_arm's servers.

```
ros2 launch rd_arm arm.launch.py                         # robot
ros2 launch rd_arm arm.launch.py sim_mode:=true          # rig: mock arm, fake dashboard, fake hand
ros2 launch rd_arm arm.launch.py sim_mode:=true cumotion:=true   # + Isaac ROS cuMotion as MoveIt's default planner (what sim.launch.py does)
ros2 service call /arm/power rd_interfaces/srv/ArmPower "{command: 1}"          # STATUS 0, POWER_ON 1, POWER_OFF 2, UNLOCK 3, SHUTDOWN 4
ros2 action send_goal /wave rd_interfaces/action/Wave "{motion: wave, return_to: home}" --feedback
ros2 service call /hand/close std_srvs/srv/Trigger ;  ros2 topic pub /hand/curls std_msgs/msg/Float32MultiArray "{data: [0.5, 0.5, 0.5, 0]}"
ros2 service call /arm/stream std_srvs/srv/SetBool "{data: true}"  # then /arm/target_pose or /arm/target_joints at ~10 Hz
```

| Piece | Does | From v1 |
|---|---|---|
| `arm.launch.py` | controller manager `/ur5e` on the shared URDF (`ur_control:=true base_control:=false`), spawners, the driver's dashboard / stopper / urscript nodes, MoveIt, the servers | `robot_disco_ur5e_driver` unit + three ur_rtde owners |
| `config/ur_controllers.yaml` | jsb, io/status, speed scaling, FT, scaled JTC (robot) / JTC (rig), `forward_position_controller` (inactive until streaming) | driver defaults, `ur_` prefix |
| `moveit.launch.py` + `config/robot.srdf`, `kinematics.yaml`, `ompl_planning.yaml`, `moveit_controllers.yaml` | move_group on the whole-robot model: chassis, lidars, platform and hand are obstacles; OMPL always, and with `cumotion:=true` Isaac ROS cuMotion as the default pipeline (a `cumotion_container` with the planner and its static planning scene server) | none (staged ramps by hand) |
| `config/ur5e_hand.xrdf` | cuMotion's robot description: NVIDIA's `ur5e.xrdf` with rd_description's `ur_` names plus the hand's spheres; its base frame is `base_link`, MoveIt's planning frame, because cuMotion takes the scene's collision objects in its own base frame as they come | |
| `config/keepout.yaml` | the boxes the Wave server adds to the planning scene: the body, the lidar on it and the GPS antenna at their real size plus 3 cm (until 2026-12-05 one box to 1.43 m: v1's rule, nothing passes above the body) | `ur_motion.py` stage orders |
| `rd_arm/arm_power.py` | `ArmPower` service: dashboard power-up / protective-stop + fault recovery / power-off, then the driver's `resend_robot_program`. It does not set the tool voltage: PolyScope keeps the hand's 12 V (`robot.yaml arm.tool_voltage` is 12, never 24) | `ur_power.py`, `ur_dashboard.py`, eval_hw's startup |
| `rd_arm/wave_server.py` | `Wave` action: MoveIt plan to the recording's first sample, the samples as one trajectory at `speed_scale` with the finger wiggle, MoveIt plan back to `home` / `start` / `none` | `ur_motion.py` (servoJ) |
| `rd_arm/gestures.py` | the tail's gestures (receive, deliver, raise the roof, thumbs up, point, fist bump, high five, groove, count) as steps between a few poses with the hand over the robot; the wave server plays them by name (`motion: thumbs_up`, `point:-45`, `count:3`); Groove and Raise the roof sway on the music's beat (`/audio/beat`, rd_audio's `tempo.py`): two beats to a Groove sway from 90 to 180 BPM and a Raise the roof push on every beat up to about 145, started so that the hand is at an end of its swing on a beat; both take a run length (`groove:30`), which the console's Expressions header sends; the wave server learns from each such sway how far the arm runs behind and allows for it (`beat_trim` adjusts by eye) | new |
| `rd_arm/mirror.py`, `hand_pose.py`, `hand_tracker_worker.py` | the mirror: `/mirror/enable` starts MediaPipe's hand landmarker in its own venv, feeds it the camera's picture and sends the four curls of the nearest hand to `/hand/curls` | new |
| `rd_arm/hand_node.py` + `hand_link.py` + `hand_protocol.py` + `hand_recovery.py` | the hand over UDP with the liveness probe; `/hand/curls`, `/hand/offsets`, `/hand/state`, open / close / wiggle services. A hand that has not answered a minute after a start (the node's own, or the arm coming up), with its 12 V seen on, has its supply cycled by the node itself through `/hand/power_cycle`: three times at most, never a hand that has answered since (it may be holding something); `auto_recover: false` switches it off | `amazing_hand_client.py`, `hand_wiggle.py` |
| `rd_arm/stream.py` | 50 Hz streaming on `forward_position_controller`: IK once per new target (`/compute_ik`), per-tick step cap, branch-flip rejection; `/arm/stream` switches controllers | `rtde_arm.py`'s servoJ thread |
| `rd_arm/motions.py`, `motions/wave.json`, `config/poses.yaml` | recorded motions (`$RD_MOTIONS_DIR` for the robot's own) and named poses; `vla_home` is the robot's recorded home (v1's `home_pose.json`, 2026-10-11) | `~/.robot_face/motions`, `VLA/outputs/home_pose.json` |
| `rd_arm/freedrive.py` | `/arm/freedrive` (the driver's `freedrive_mode_controller` switched in and kept alive; it drops out by itself a second after the node stops asking; `/arm/freedrive_state` says whether that controller is in, and while it is, home, stow and waves are refused with "the arm is in freedrive") and `/hand/power_cycle` (the tool connector off for two seconds and back at 12 V, refused if robot.yaml says anything else) | the panel's freedrive mode and hand recovery |
| `rd_arm/fake_dashboard.py`, `fake_hand.py` | the rig's UR dashboard and hand on loopback | |

cuMotion (`cumotion:=true`, needs the Isaac ROS 4.6 debs from `provision/isaac-packages.txt`): the Wave plans its two
moves through `/cumotion/move_group` (16 points in 0.06 s on the 4090) and plays the whole gesture on the mock arm
(2026-11-09). Two things the integration had to get right: cuMotion does not transform the planning scene, so the
XRDF's base frame must be MoveIt's planning frame (`base_link`; with `set_base_frame: ur_base_link` the keepout
box landed on the arm column and every plan failed `INVALID_INITIAL_CSPACE_POSITION`); and its last trajectory
sample keeps a residual velocity the controller rejects, so `MoveItClient.execute` ends every trajectory at rest.
The robot keeps OMPL (`cumotion` defaults to false) until the arm is validated on the Orin.

Tests (`rig/rig.sh test rd_arm`): protocol / link / dashboard / motion units against the fakes (incl. protective
stop and fault recovery), and a launch test on mock hardware: controllers up, `ArmPower` to RUNNING, hand
closed and reported back, the wave with MoveIt-planned moves to the transport pose and home, streaming at
50 Hz with a joint target and a Cartesian target through IK, controllers switched back.

Hardware only (phase 8): the real dashboard and PolyScope's remote-control mode, headless mode's program
resend, the tool voltage, speed scaling, servo smoothness against v1's servoJ (the plan's gate), the keepout
box against the CAD, cuMotion's trajectories on the scaled JTC (validated on the rig's JTC, below).

### Gestures

```
ros2 action send_goal /wave rd_interfaces/action/Wave "{motion: thumbs_up, return_to: start}" --feedback
ros2 action send_goal /wave rd_interfaces/action/Wave "{motion: 'point:-45', return_to: start}"      # 45 degrees to its right
```

A gesture (`rd_arm/gestures.py`) is played like the recorded wave: MoveIt plans to its first pose, its samples go to
the controller as one trajectory, MoveIt plans back. Three things are added:

- **Checked before the arm leaves.** Every tenth sample goes to MoveIt's collision check. The way there and back is
  the most direct of a few plans. The planner keeps the hand's box from touching anything; each plan is also checked
  here for room: one that brings the hand within 8 cm of the body is thrown away.
- **The fingers.** `/hand/curls` is set before the arm leaves and at the times the gesture names; the hand is opened
  again when it ends, however it ends (not after a Receive that closed on something, or a Deliver nobody tapped).
- **A touch.** The fist bump, the high five and receive hold the hand out for ten seconds (phase `waiting`) and feel
  for a touch: the force at the flange leaving its value at rest by `touch_force` (4 N; at rest it wanders 0.4 N).
  Touched, the fist gives way backwards and the high five's hand goes 6 cm straight up; not touched, the arm just goes
  back. Receive feels for less (1.5 N: what is laid in the palm), closes the hand on it and leaves it closed when the
  gesture ends and after the arm is back. Deliver is its other half: the hand held out palm down with the fingers as
  they are, opened by a tap (2.5 N); not tapped, it goes back still holding. A wait that ends logs the most it felt (`touch: none; the most felt was ...`), to set the forces by.

The hand is held out over the robot's own body, 0.9 to 1.25 m above `base_link` (the chassis top is at 0.8 m, the
lidar on it reaches 0.92 m): palm up, the fist and the raised hand are over the middle of the top. Everything stays
inside the footprint. The arm stands on the rear deck and is nearly at full stretch up there, so the hand gets no
further forward than the middle of the body. Pointing is the exception: the level hand turns round the arm's column
over the rear deck and at some bearings reaches up to 18 cm outside the footprint.

**The keep-out and the hand's box.** `config/keepout.yaml` is what the planner keeps the arm out of: three boxes, the
chassis (with the camera on its front), the lidar on top and the GPS antenna in the top's back right corner, each as
it really is plus 3 cm. Until 2026-12-05 it
was one box 0.7 x 0.7 m reaching 1.43 m ("nothing passes above the chassis"), which also stood in for the hand,
because the planner could not see the hand at all. The hand now has a collision box of its own in the URDF
(`rd_description/urdf/amazing_hand.xacro`), so every planned move (home, stow, the wave, a gesture) keeps the hand
off the robot too. The hand sits on the flange turned 225 degrees about the tool's axis (found at the gestures' first
run on the arm, 2026-12-05: palm up came out palm down); `gestures.py` `HAND_YAW` and the hand's mount in
`rd_description/urdf/robot.urdf.xacro` carry that angle and a test holds them together.
**Anything else put on top of the robot needs a box in `keepout.yaml`.** Teleop and policy runs
stream to the arm without the planner: neither box holds them back.

No gesture runs while the base is moving, while the arm is in freedrive, or while teleop or a policy is streaming to
it. Count is a count down from three (`count:2` from two): three fingers, two, one. The thumb is not counted.

**Count is counted aloud and on the LED panels.** Its counting is a segment of its own that carries the words
(`[[at 0]] three [[at 0.9]] two [[at 1.8]] one`, the Say server's timed form) and a cue at each finger. The wave server
sends the words to `/say`, holds the arm still until the voice announces the first on `/say/mark` (the voice makes the
clip first and plays a lead-in to wake the speaker), and only then starts the fingers, so finger and word fall
together. Each cue goes out on `/arm/gesture_cue` (String, `{"gesture": "count", "n": 2, "of": 3, "seconds": 0.9}`);
the console puts that number on the panels for that long (`rd_manager`, the Number expression on Backdoor). With no
voice within `say_wait` (8 s), or `say_aloud: false`, it counts silently and the result says "not said aloud". A count
that is cancelled stops the voice too.

The fist bump waits 2 cm lower than Deliver holds its hand (`fist_low`), and the high five 1 cm lower than it did,
its palm turned 5 degrees (Bryan, 2026-12-13, who asked for 2 cm on both). Under the upright hand is the wrist: MoveIt
has it in the keep-out over the chassis's top from 1.4 cm down, and this file's points do not see that.

### Mirror

```
ros2 action send_goal /wave rd_interfaces/action/Wave "{motion: 'mirror:60', return_to: start}" --feedback
ros2 service call /mirror/enable std_srvs/srv/SetBool "{data: true}"      # the fingers alone, the arm where it is
ros2 topic echo /mirror/state
```

The `mirror` gesture holds the hand up (the high five's pose) for half a minute, or the seconds given (5 to 120),
and for that time the robot's fingers copy those of a hand held up to the camera. The arm does not follow: only the
fingers move.

`rd_arm/mirror.py` does the copying. While it is off it reads no camera and runs no tracker. Switched on, it starts
`hand_tracker_worker.py` (MediaPipe's hand landmarker) and hands it the newest colour picture each time it is ready
for one. Of the hands it finds, the nearest is taken; each finger's curl is how far its bones turn from the back of
the hand to the tip, and the robot's third finger takes the person's ring and little fingers together
(`rd_arm/hand_pose.py`). No hand for 1.5 s and the robot's hand opens. No picture is kept.

MediaPipe needs a newer numpy and OpenCV than ROS's Python has, so it lives in its own venv
(`provision/setup_handtrack.sh`: `~/.robot_face/handtrack-venv` and the model beside it) and only ever runs as that
worker. On the Orin it takes 60 ms a 1280x720 picture, so the fingers follow at the camera's 15 pictures a second,
for a little over half a core while it is on. A hand is found out to about 1.3 m from the camera. Without the
tracker installed, or with the hand not answering, the gesture is refused in words and the arm stays where it is.

### Going home

`/arm/go_home` takes the arm back **the way it came** when it can (`rd_arm/retrace.py`). The joint path is recorded from
the moment the arm leaves `vla_home` (a point every 0.015 rad of travel, with its time); going home plays it backwards:

- without its **last second** (`retrace_skip_seconds`): what the arm did at the very end of the job, setting the thing
  down and hunting about over it, is not gone through again; the first move is to where the arm was a second before;
- with its dithering cut out (never more than 0.03 rad a joint from what the arm really did: a hesitation is skipped,
  a detour round something is not);
- with only what brings the hand **nearer home** (`retrace_nearer_only`): a policy often reaches out past the place it
  ends at, and the way back does not go out there again. Every waypoint has the hand nearer its home position than the
  one before, starting from where the arm is;
- boiled down to **a few waypoints** (`retrace_points`, four at most between the arm and home: the places the path
  bends at), which the trajectory controller joins with a smooth spline, at half a radian a second from rest to rest.

After a pick or a place that is the policy's own approach in reverse, so the arm folds back the way it reached out.

When there is no usable recording (the arm did not start from home, the joint states had a gap, or the way it came is
more than two and a half times a direct move, as after a wave or a long teleoperation) the move is planned, and the
most direct of up to four plans is taken: a sampling planner's paths differ from call to call, and the one that swings
the arm out wide has far more joint travel. `retrace_home: false` on the wave server plans every time.
