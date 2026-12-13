# rd_perception

The sensors as ROS 2 topics, and the Isaac ROS layer behind launch arguments.

```
ros2 launch rd_perception perception.launch.py                      # robot: lidars + RealSense + webcams
ros2 launch rd_perception perception.launch.py isaac:=true apriltag:=true grid_localizer:=true nvblox:=true
ros2 launch rd_perception perception.launch.py sim_mode:=true       # rig: no drivers, the fake tag detector
```

| Topic | From |
|---|---|
| `/rp_s1_lidar/scan_filtered` | S1 driver → `scan_range_offset` (the faulty unit's range error, measured on every scan against the wheel housings: robot.yaml `body_reference`) → body polygon + speckle filter. The filters need the robot's TF: started alone, `lidars.launch.py` publishes no `scan_filtered` until `robot_state_publisher` runs |
| `/rp_s2e_lidar/scan_filtered` | S2E driver (UDP) → filter. The lidar drops off the network now and then and comes back idle; the driver leaves after `silent_restart_s` (robot.yaml, 10 s) without a scan and launch starts it again, which reconnects (`provision/patches/rplidar_ros-exit-when-silent.patch`, `test/test_lidar_reconnect.py` with a stand-in lidar). |
| `/scan_merged` | `scan_merger`: the two filtered RPLidar scans and the Velodyne's scan as one 360 degree scan in the base frame, for AMCL. Each scan is carried to the output's moment through odometry, a silent lidar is left out, and returns inside the robot's own outline are dropped. About 17% of one Orin core in Python (2026-11-13) |
| `/velodyne_points`, `/velodyne/scan` | velodyne driver + transform + laserscan |
| `/camera/camera/color/image_raw`, `.../depth/color/points`, `.../infra*` | realsense2_camera (1280x720 @ 15 colour, 848x480 depth, IR only with `visual_slam`) |
| `/cameras/{scene,wrist,side}/image_raw`, `/image` (rotated upright, scene and side cut to v1's 0.40 / 0.30 squares) | usb_cam by USB port path + `image_rotate` (robot.yaml `rotate`, `square`); replaces v1's multicast camera service, whose square crop the policies were trained on |
| `/tags/detections` (`rd_interfaces/TagDetectionArray`) | `tag_adapter` from Isaac's `/tag_detections`, or `fake_tags` in the rig |

`isaac.launch.py` holds the Isaac ROS 4.6 pieces (image rectify + AprilTag, occupancy-grid localizer, nvblox,
visual SLAM), each off by default: the robot runs on lidars + AMCL and gains a layer when it is proven. It
cannot run in the rig; the GPU box (phase 7) validates it and the node / parameter names are expected to move.
Validated on the GPU box 2026-11-08 (Isaac ROS 4.6 debs, no camera): `ros2 run rd_perception fake_tag_image` renders a
tag36h11 on the RealSense colour topics and `isaac.launch.py apriltag:=true` detects it (id 3, centre, 0.571 m,
10 Hz through rectify, detector and adapter; the detector's pose orientation is a 180 degree turn about the optical
axis, which cancels in the corrector because tags are taught with the same detector). `grid_localizer:=true` loads
the LaserScan to FlatScan converter and the localizer wired scan_filtered -> /flatscan -> /initialpose, with
`/trigger_grid_search_localization` and is validated against Isaac Sim (`rd_sim/scripts/grid_kidnap_test.py`: AMCL pushed
6.8 m / 120 deg off, the localizer returned within 1.7 cm / 0.5 deg of the sim's ground truth in 2 sim seconds, AMCL
followed). The localizer has two scan inputs: `flatscan` is buffered for the trigger service, while every message on
`flatscan_localization` starts a localization and publishes /initialpose with zero covariance. Leave that one
unconnected: remapped onto /flatscan it re-seeded AMCL every 2 sim seconds on a 5 cm grid and defeated the kidnap
test. nvblox and visual SLAM were validated against Isaac Sim on 2026-11-09 (below).

Tests: the range correction, the Isaac→ours conversion, the rotation and the configs (ROS-free); a launch test
of the offset node and the fake detector against a static TF. Hardware only: USB ports, the S1 constant, camera
rotations, the RealSense profiles on the Orin.

nvblox and cuVSLAM against Isaac Sim (2026-11-09, `rd_sim/scripts/isaac_percep_check.py`): nvblox on the 4.6 names
(`camera_0/depth/...`, `esdf_mode: "2d"`, `static_mapper.esdf_slice_*`) integrates the D435 depth and publishes the ESDF
slice at 4 Hz; its zero-crossing cells sit a median 3.9 cm from the lidar returns (79% within 15 cm), and at the lidar
returns it reports a median distance of 0.0 m (87% within 15 cm). cuVSLAM on the stereo IR pair tracks without a lost
frame once the cameras have light and `image_jitter_threshold_ms` allows 15 fps (75 ms; the default 34 expects 30 fps):
7.7 cm and 0.4 deg off the sim's ground truth after a 2.1 m drive. Caveat for the robot: the D435 is mounted 46 deg up for
faces, so its depth sees walls only above about 0.6 m and never the floor; at that pitch nvblox adds little to a
floor-level costmap (ledger row 24).
