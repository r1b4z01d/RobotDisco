# rd_gps

The robot's GPS: a Septentrio mosaic-X5 on USB, through Septentrio's own ROS driver (`septentrio_gnss_driver`, apt),
and a small node that says the state of the fix in a few words.

    ros2 launch rd_gps gps.launch.py [sim_mode:=true]

| | |
|---|---|
| `config/gps.yaml` | the driver's parameters |
| `launch/gps.launch.py` | the driver in the namespace `/gps` and the state node (`sim_mode`: the state node alone) |
| `rd_gps/status.py` | `/gps/gpsfix` to `/gps/state` |

## The receiver

On USB it shows up as a network link and two serial ports. The network link is the one used: the receiver is always
192.168.3.1 on it and gives the robot an address (the interface is `enx...`, by its MAC). The driver talks to its
command port, `tcp://192.168.3.1:28784`; the receiver's web page is at the same address on port 80. The serial ports
(`/dev/serial/by-id/usb-Septentrio_*`) are left alone, and so is the receiver's own disk.

Each time it connects, the driver sets the receiver up: rover mode and the blocks it needs, five positions a second,
on its own connection. It saves nothing on the receiver (`persist_configuration: false`), so the receiver's boot
configuration stays whatever it was. Unplugged, the driver keeps trying and the unit stays up.

## Topics

| | | |
|---|---|---|
| `/gps/gpsfix` | `gps_msgs/GPSFix` | position, the kind of fix, satellites, the receiver's estimate of its errors, speed and track |
| `/gps/navsatfix` | `sensor_msgs/NavSatFix` | the same position, for what wants the standard message |
| `/gps/twist_gnss` | `geometry_msgs/TwistWithCovarianceStamped` | velocity |
| `/gps/pvtgeodetic`, `/gps/poscovgeodetic`, `/gps/velcovgeodetic` | `septentrio_gnss_driver/*` | the receiver's own blocks |
| `/gps/state` | `std_msgs/String` (JSON) | once a second: `receiver`, `fix` (`none`, `gps`, `sbas`, `dgps`, `rtk_float`, `rtk_fixed`), `label`, `satellites`, `visible`, `h_err`, `v_err`, `hdop`, `speed`, `lat`, `lon`, `alt`, `age` |

The messages' frame is `gps_link`. The antenna's place on the robot is not in the model yet, so positions are the
antenna's own and no transform is published for it.

One antenna: there is a position and a velocity, and no heading while the robot stands still.

## Not done yet

- RTK corrections (an NTRIP caster's address and login go in `rtk_settings` in `config/gps.yaml`; the login must not
  be committed).
- The antenna's place in the robot's model, and anything that uses the position (`robot_localization` is installed).
- The receiver can serve the time (`ntp_server: true` switches that on); the robot's clock does not use it yet.

## Where the robot is, is private

The position says where the robot lives. It is on the topics above and on the console, and nowhere else: `status.py`
logs the kind of fix when it changes and never the position. Keep positions, recorded tracks and screenshots that show
them out of this repository and the wiki.

## Tests

    python3 -m pytest src/rd_gps/test/test_gps_status.py
    launch_test src/rd_gps/test/test_gps_launch.py
