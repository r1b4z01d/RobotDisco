# rd_nav

Navigation: Nav2 (Jazzy) with v1's tuning, maps and no-go zones, SLAM, landmarks, the `GoToLandmark` action
and the AprilTag pose corrector.

```
ros2 launch rd_nav nav.launch.py                      # robot: localization (map server + AMCL) + navigation
ros2 launch rd_nav slam.launch.py                     # mapping instead of localization (Maps tab request)
ros2 launch rd_nav loopback_sim.launch.py             # rig: the simulator in place of base + lidars + AMCL
ros2 launch rd_nav navigation.launch.py use_sim_time:=true tag_corrector:=true
ros2 action send_goal /go_to_landmark rd_interfaces/action/GoToLandmark "{landmark: hallway}" --feedback
ros2 service call /tag_corrector/teach_landmarks std_srvs/srv/Trigger
rd_keepout                                            # rebuild maps/keepout_mask.* from keepout_zones.yaml
```

| Piece | From v1 | Notes |
|---|---|---|
| `config/nav2.yaml` | `nav2_params.yaml` | Jazzy names; every cmd_vel stamped; FollowPath = MPPI, v1's DWB kept as `FollowPathDWB`; global costmap at the map's 0.05 m |
| `config/slam.yaml` | `mapper_params_online_async.yaml` | |
| `maps/` | `robot_disco/maps` | `demo`, a synthetic three-room map for the rig and the sim (a robot's own maps live in `$RD_MAPS_DIR`, outside the repository), `keepout_zones.yaml` → mask, `active_map` |
| `rd_nav/maps_store.py` | `Scripts/maps_store.py` | shared by the launches and rd_manager |
| `rd_nav/landmarks.py` | `Scripts/route_editor.py` + `robot_voice/tasks.py` | one store for places and their tasks |
| `rd_nav/go_to_landmark.py` | `path.py` + the voice assistant's own Nav2 client | the `GoToLandmark` server over `navigate_to_pose` |
| `rd_nav/tag_corrector.py` | `apriltag_relocalizer.py` | same maths; reads `rd_interfaces/TagDetectionArray` on `/tags/detections` |

### Doors

A doorway leaves this robot a few centimetres each side (81 cm of door, 64 cm of robot, a metre of it to get
through), so it has to pass square to the door and centred in it. Three things make that happen:

- **The route planner is given a cell of slack** (`nav2.yaml`, global costmap `footprint_padding: -0.05`). A map draws
  walls two or three cells thick, and an 81 cm door came out 58 to 62 cm wide: no route. The controller and the
  collision monitor still check the robot at full size.
- **The door pass** (`door_pass.py`, pure; `door_navigator.py`, the ROS side). A narrow opening on the planned route
  (walls close on both sides, under 85 cm in the map; a neck leading to it counts as part of it) is taken in three
  steps: Nav2 to about two metres before the door; the two jambs are found in the live scans, which give the
  opening's real middle and width, the direction of the wall it is in and where its near face is; the robot rolls
  onto that axis (never more than 15 degrees off it, less beside a wall: its corners swing out half a metre per
  radian) and, lined up to 3 cm and 2 degrees with its nose 12 cm short of the door, drives through at 0.12 m/s
  holding the middle. Not lined up in time, it backs straight out and tries again, three times. A door that is not
  seen, is blocked, is too narrow or will not line up is handed back to Nav2.
- **Settings** (`door_config.py`): the switch, the widest opening taken, the run-up, the speed through and the time
  limit. The Backdoor page's *Doors* section saves them in a file on the data disk (`robot.yaml base.door_file`),
  which `navigation.launch.py` hands to the landmark server, and sets them on the running node, so a save is in use
  at the next door. With no file: `robot.yaml base.door_pass` for the switch and the node's own values for the rest.
  *Restart Service* there restarts `rd_nav` and gives AMCL the robot's pose back (`rd_manager/nav_restart.py`).

A landmark Go and a goal clicked on the console's map both go through it: the landmark server also serves
`navigate_with_doors` (`nav2_msgs/NavigateToPose`), which the console uses when it is there.

The final approach (`final_approach.py`: turn, drive, align onto the landmark to 3 cm after Nav2 arrives) is off
since 2026-11-30; `final_approach: true` on the landmark server brings it back.

What runs at a landmark instead (Nav2 calls it reached within 25 cm and 0.5 rad): the robot squares up to the
landmark's heading (`final_align`), then creeps straight onto the landmark's line (`final_creep`): forwards when it
stopped short, backwards when it stopped past it (`final_reverse`) and only while the back lidar shows more than
15 cm free behind the rear edge.

A landmark with a **taught view** is finished by the view, not by the map pose (`taught_view.py`, `final_view`).
The view is the back lidar's scan from the right spot, saved to `<landmarks dir>/views/<id>.npz` when the landmark is
captured or recaptured from the robot's pose (or `POST /api/landmarks/<id>/view` with the robot standing at it;
`DELETE` forgets it). On arrival the scan is laid over the view (a trimmed point-to-line ICP) and that says how far
ahead of, behind and beside the taught spot the robot stands, to about a centimetre and without the map in between;
the moves run on odometry from there and a second look confirms. A scan that does not fit the view (under half of it)
falls back to the map pose, and the log says so. The landmark server's log line tells what was done:
`by the back lidar's view, from 20 cm ahead, 6 cm left, 19.9 deg of the landmark: crept 19 cm back onto the
landmark's line; ends 0 cm behind, 6 cm left, 0.2 deg of it (fit 0.96)`. The sideways offset is reported, not
corrected. A view is the home's geometry: it stays on the robot.

Topics in: `/rp_s1_lidar/scan_filtered`, `/rp_s2e_lidar/scan_filtered`, `/velodyne_points` (local costmap only),
`/diff_cont/odom`, `/tags/detections`. Out: `/cmd_vel_nav` (TwistStamped) into rd_base's twist_mux, `/initialpose`.

Tests (`rig/rig.sh test rd_nav`): the stores and the keepout builder on temp copies, the corrector's maths,
and a launch test in Nav2's loopback simulator: Nav2 comes up on the v1 map, `GoToLandmark` drives to the
hallway landmark, rejects an unknown one, and a detection of a taught tag relocates the robot.
Only hardware can verify: AMCL on the real lidars, the keepout zones against the real room, MPPI's feel
against DWB, the grid-localizer bootstrap (Isaac, rd_perception).
