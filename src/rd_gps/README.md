# rd_gps

The robot's GPS: a Septentrio mosaic-X5 on USB with a Tallysman TW7972 antenna, through Septentrio's own ROS driver (`septentrio_gnss_driver`, apt),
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
command port, `tcp://192.168.3.1:28784` (`gps.device` in `config/robot.yaml`, which the launch file hands to the
driver: no address is typed in this package); the receiver's web page is at the same address on port 80. The serial ports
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

The messages' frame is `gps_link`, which the robot's model has on the top plate in its back right corner
(`rd_description/urdf/gps.xacro`; estimated, not measured). Positions are the antenna's own: with one antenna the
receiver does not know which way the robot faces, so whatever uses the position takes the offset out with that frame.
The arm keeps away from the antenna by a box in `rd_arm/config/keepout.yaml`.

One antenna: there is a position and a velocity, and no heading while the robot stands still.

## RTK corrections

The receiver hangs on a USB link with no way to the internet, so the robot fetches the corrections for it:
`rd_gps/ntrip.py` (started by the launch file as `ntrip_relay`, not a ROS node) is an NTRIP client that hands what the
caster sends to a port the driver opens on the receiver (`rtk_settings.ip_server_1` in `config/gps.yaml`, port 28785).

- The caster, port, mountpoint and NTRIP version are `gps.rtk` in `config/robot.yaml` (onocoy's nearest-station
  mountpoint until the home's own base antenna is up: then only that block changes).
- The login is a file on the robot only, `gps.rtk.login_file`: two lines, `NTRIP_USERNAME=...` and
  `NTRIP_PASSWORD=...`, readable by the robot's user alone. It is never a parameter, a command line or in this
  repository. Without the file the relay connects to nothing and says so once in `rd_gps`'s log.
- The caster picks the base station by the rover's position. The relay sends it rounded to `gga_round_deg` (0.01
  degrees, about a kilometre): the corrections are the base station's own measurements, so this costs no accuracy and
  the caster is not told where the robot lives to the metre.
- The log (`ntrip: ...` lines in `rd_gps`'s) says what state it is in: no login, the receiver's port not open, waiting
  for a first position, connected, the login refused (401), the login known but not served (403: on onocoy the credential has to be
  enabled in its console, which takes data credits; the relay asks again every five minutes), the link dropped. It never holds the login or a position.
- That it works shows as the fix: `/gps/state` goes from `gps` to `dgps`, `rtk_float` and `rtk_fixed` under open sky.

## Not done yet

- RTK is wired but not proven: it needs open sky, and the antenna's place below.
- The antenna's place in the model is an estimate: measure it before RTK is relied on.
- Anything that uses the position (`robot_localization` is installed).
- The receiver can serve the time (`ntp_server: true` switches that on); the robot's clock does not use it yet.

## Where the robot is, is private

The position says where the robot lives. It is on the topics above and on the console, and nowhere else: `status.py`
logs the kind of fix when it changes and never the position. Keep positions, recorded tracks and screenshots that show
them out of this repository and the wiki.

## Tests

    python3 -m pytest src/rd_gps/test/test_gps_status.py
    launch_test src/rd_gps/test/test_gps_launch.py
