"""The mobile base: robot_state_publisher, ros2_control (RoboClaw diff drive or mock hardware), twist_mux,
the Nav2 collision monitor and the gamepad.

    ros2 launch rd_base base.launch.py                                   # the robot
    ros2 launch rd_base base.launch.py sim_mode:=true joystick:=false    # the rig
    ros2 launch rd_base base.launch.py sim_mode:=true joystick:=false controllers:=false   # rd_sim: Isaac drives the wheels,
                                                                          # only rsp + twist_mux + collision monitor run

Velocity path:  cmd_vel_joy (100) / cmd_vel_web (90) / cmd_vel_cal (50) / cmd_vel_nav (10)  -> twist_mux -> cmd_vel_raw
                -> collision_monitor -> /diff_cont/cmd_vel -> diff_cont -> wheels, /odom, odom->base_link
Every cmd_vel topic carries geometry_msgs/TwistStamped (Jazzy's twist_mux speaks nothing else).
Lidar scans for the collision monitor come from rd_perception (/rp_s1_lidar/scan_filtered, /rp_s2e_lidar/scan_filtered).

The URDF is generated here from the xacro (not read back from robot_state_publisher): v1 learned that the
parameter read raced rsp and silently dropped the controller manager (RD, 2026-10-08).
"""
import os
import tempfile

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, RegisterEventHandler, Shutdown, TimerAction
from launch.conditions import IfCondition, UnlessCondition
from launch.event_handlers import OnProcessStart
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

from rd_bringup import config


def generate_launch_description():
    share = get_package_share_directory('rd_base')
    desc_share = get_package_share_directory('rd_description')
    sim_mode = LaunchConfiguration('sim_mode')
    use_sim_time = LaunchConfiguration('use_sim_time')
    joystick = LaunchConfiguration('joystick')
    collision_monitor = LaunchConfiguration('collision_monitor')
    controllers = LaunchConfiguration('controllers')
    quiet = ['--ros-args', '--log-level', 'WARN']

    rsp = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(desc_share, 'launch', 'rsp.launch.py')),
        launch_arguments=[('use_sim_time', use_sim_time), ('sim_mode', sim_mode)])

    xacro_file = os.path.join(desc_share, 'urdf', 'robot.urdf.xacro')
    # the RoboClaw's serial link (header UART ttyTHS1 at 115200 since 2026-11-08) from robot.yaml; ignored in sim_mode
    roboclaw = [' roboclaw_port:=', str(config.get('sensors.roboclaw.port', '/dev/ttyTHS1')),
                ' roboclaw_baud:=', str(config.get('sensors.roboclaw.baud', 115200))]
    robot_description = ParameterValue(Command(['xacro ', xacro_file, ' sim_mode:=', sim_mode] + roboclaw + [config.ur_kinematics_arg()]), value_type=str)

    # Wheel odometry calibration (rd_base/odom_check.py): the wheel controller's three multipliers, from a small file
    # on the data disk that the check writes. The controller reads them once, when it is configured, so a change takes
    # a restart of this launch; the check is given the same numbers, so it knows what the wheels are really using.
    from rd_base.odom_check import load_multipliers
    odom_file = os.environ.get('RD_ODOM_CALIBRATION') or str(config.get('base.odometry_file', '/mnt/data/odom_calibration.yaml'))
    multipliers = load_multipliers(odom_file)
    with tempfile.NamedTemporaryFile('w', prefix='rd_odom_', suffix='.yaml', delete=False) as f:
        yaml.safe_dump({'diff_cont': {'ros__parameters': multipliers}}, f)
    controllers_yaml = os.path.join(share, 'config', 'controllers.yaml')
    wheel_separation = float(yaml.safe_load(open(controllers_yaml))['diff_cont']['ros__parameters']['wheel_separation'])

    # No respawn: v1 saw the OnProcessStart spawners re-run on a respawn and take the whole launch down.
    controller_manager = Node(
        package='controller_manager', executable='ros2_control_node',
        parameters=[{'robot_description': robot_description, 'use_sim_time': use_sim_time}, controllers_yaml, f.name],
        output='screen', arguments=quiet, condition=IfCondition(controllers))
    spawners = [
        Node(package='controller_manager', executable='spawner',
             arguments=[name, '--controller-manager-timeout', '30'] + quiet, output='screen')
        for name in ('joint_broad', 'diff_cont')]

    # ros2_control never reactivates a hardware component that reported an error, and the controller manager stays
    # up without it: this node exits once the wheel hardware has been down for 5 s, that ends the launch, and the
    # unit's autorestart starts a fresh one (rd_base/hardware_watchdog.py)
    watchdog = Node(package='rd_base', executable='hardware_watchdog', name='hardware_watchdog', output='screen',
                    parameters=[{'use_sim_time': use_sim_time}], condition=IfCondition(controllers),
                    on_exit=Shutdown(reason='the wheel hardware went down'))

    # The arm guard (rd_base/arm_guard.py): while the arm or the hand is outside the footprint nothing drives the base.
    # twist_mux takes the guard's Bool as a lock above every velocity topic, and a lock that goes silent for a second
    # counts as set, so a dead guard holds the base too. On the robot only: the rig's arm sits at its home pose, which
    # is outside the footprint, and its base tests drive.
    guard_on = PythonExpression(["'", LaunchConfiguration('arm_guard'), "' == 'true' and '", sim_mode, "' != 'true'"])
    mux_params = [os.path.join(share, 'config', 'twist_mux.yaml'), {'use_sim_time': use_sim_time}]
    mux_lock = {'locks.arm_out.topic': '/arm/outside_footprint', 'locks.arm_out.timeout': 1.0, 'locks.arm_out.priority': 255}
    twist_mux = Node(
        package='twist_mux', executable='twist_mux', parameters=mux_params,
        remappings=[('/cmd_vel_out', '/cmd_vel_raw')], arguments=quiet, condition=UnlessCondition(guard_on))
    twist_mux_guarded = Node(
        package='twist_mux', executable='twist_mux', parameters=mux_params + [mux_lock],
        remappings=[('/cmd_vel_out', '/cmd_vel_raw')], arguments=quiet, condition=IfCondition(guard_on))
    guard_cfg = config.get('arm.drive_guard', None) or {}
    arm_guard = Node(package='rd_base', executable='arm_guard', name='arm_guard', output='screen', respawn=True, respawn_delay=2.0,
                     parameters=[{'use_sim_time': use_sim_time, 'footprint': str(config.get('base.footprint')),
                                  'outline': str(guard_cfg.get('outline', 'hull')), 'margin': float(guard_cfg.get('margin_m', 0.0)),
                                  'hand_length': float(guard_cfg.get('hand_length_m', 0.22)),
                                  'override_seconds': float(guard_cfg.get('override_seconds', 600.0))}],
                     condition=IfCondition(guard_on))

    # A lidar that robot.yaml marks enabled: false is not waited for: the monitor stops the base when any of its sources
    # goes quiet, so a unit that is off the robot would hold it still for good. The rig keeps both (it simulates both).
    from rd_bringup import config as _robot
    off = [name for name, key in (('rp_s1_lidar', 'sensors.rplidar_s1'), ('rp_s2e_lidar', 'sensors.rplidar_s2e'))
           if not (_robot.get(key) or {}).get('enabled', True)]
    monitor_sources = {'observation_sources': [n for n in ('rp_s1_lidar', 'rp_s2e_lidar') if n not in off]} if off else {}
    lidars = [(n, label) for n, label in (('rp_s2e_lidar', 'back lidar'), ('rp_s1_lidar', 'front lidar')) if n not in off]
    odom_check = Node(package='rd_base', executable='odom_check', name='odom_check', output='screen', respawn=True, respawn_delay=2.0,
                      parameters=[{'use_sim_time': use_sim_time, 'calibration_file': odom_file, 'wheel_separation': wheel_separation,
                                   'scans': [f'/{n}/scan_filtered' for n, _ in lidars], 'scan_names': [label for _, label in lidars],
                                   **multipliers}],
                      condition=IfCondition(controllers))
    monitor = Node(
        package='nav2_collision_monitor', executable='collision_monitor', name='collision_monitor',
        parameters=[os.path.join(share, 'config', 'collision_monitor.yaml'), {'use_sim_time': use_sim_time}, monitor_sources],
        output='screen', condition=IfCondition(collision_monitor))
    monitor_lifecycle = Node(
        package='nav2_lifecycle_manager', executable='lifecycle_manager', name='lifecycle_manager_collision_monitor',
        parameters=[{'use_sim_time': use_sim_time, 'autostart': True, 'node_names': ['collision_monitor']}],
        output='screen', arguments=quiet, condition=IfCondition(collision_monitor))
    joy_params = os.path.join(share, 'config', 'joystick.yaml')
    joy = Node(
        package='joy', executable='joy_node',
        # joy 3.x (SDL2) segfaults when the pad re-enumerates while running (the 2.4 GHz receiver does that
        # on every sleep/wake): come back by itself.
        respawn=True, respawn_delay=1.0,
        parameters=[joy_params, {'use_sim_time': use_sim_time,
                                 'device_name': config.get('gamepad.device_name', '8BitDo Ultimate 2C Wireless Controller')}],
        arguments=quiet, condition=IfCondition(joystick))
    teleop = Node(
        package='teleop_twist_joy', executable='teleop_node', name='teleop_node',
        # the deadman and turbo buttons have other indices on Bluetooth than on the 2.4 GHz receiver, so they sit
        # in robot.yaml beside the device name they belong to (joystick.yaml holds the receiver's as the default)
        parameters=[joy_params, {'use_sim_time': use_sim_time},
                    {key: int(config.get(f'gamepad.{key}')) for key in ('enable_button', 'enable_turbo_button')
                     if config.get(f'gamepad.{key}', None) is not None}],
        # teleop reads the guarded pad: joy republishes a pad's last state after the pad is gone (rd_base/joy_guard.py)
        remappings=[('/cmd_vel', '/cmd_vel_joy'), ('joy', '/joy_guarded'), ('/joy', '/joy_guarded')], arguments=quiet,
        condition=IfCondition(joystick))
    joy_guard = Node(package='rd_base', executable='joy_guard', name='joy_guard', output='screen',
                     parameters=[{'use_sim_time': use_sim_time}], condition=IfCondition(joystick))

    # the pack's voltage and current from the monitor board over UDP -> /battery, and the low-battery warnings
    battery = Node(package='rd_base', executable='battery_monitor', name='battery_monitor', output='screen',
                   parameters=[{'use_sim_time': use_sim_time}], condition=IfCondition(LaunchConfiguration('battery')))

    return LaunchDescription([
        DeclareLaunchArgument('sim_mode', default_value='false', description='mock ros2_control hardware'),
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        DeclareLaunchArgument('joystick', default_value='true', description='joy + teleop_twist_joy'),
        DeclareLaunchArgument('collision_monitor', default_value='true',
                              description='gate cmd_vel through the Nav2 collision monitor (needs the lidar scans)'),
        DeclareLaunchArgument('controllers', default_value='true',
                              description='ros2_control (controller manager + diff_cont): false when a simulator moves the wheels'),
        DeclareLaunchArgument('battery', default_value='true', description='listen for the battery monitor board (UDP) and publish /battery'),
        DeclareLaunchArgument('arm_guard', default_value='true' if (config.get('arm.drive_guard', None) or {}).get('enabled', False) else 'false',
                              description='lock the base while the arm is outside the footprint (robot.yaml arm.drive_guard; never in sim_mode)'),
        rsp,
        TimerAction(period=2.0, actions=[controller_manager]),
        RegisterEventHandler(OnProcessStart(target_action=controller_manager, on_start=spawners)),
        twist_mux, twist_mux_guarded, arm_guard, watchdog, odom_check,
        monitor, monitor_lifecycle,
        joy, joy_guard, teleop, battery,
    ])
