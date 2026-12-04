"""Nav2 (planner, MPPI controller, behaviours, bt_navigator, waypoint follower, velocity smoother, keepout
filter servers) plus rd_nav's own servers: GoToLandmark and the AprilTag pose corrector.

    ros2 launch rd_nav navigation.launch.py [keepout_mask:=...] [use_sim_time:=true] [tag_corrector:=false]

Output: /cmd_vel_nav (TwistStamped) into rd_base's twist_mux. Needs TF map->odom->base_footprint from
localization.launch.py (or a simulator) and the two lidar scans.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, SetEnvironmentVariable
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from nav2_common.launch import RewrittenYaml

from rd_nav.keepout import mask_for
from rd_nav.maps_store import MapsStore


def generate_launch_description():
    share = get_package_share_directory('rd_nav')
    maps_dir = MapsStore().dir
    # The no-go zones belong to the map they were drawn on: on that map their mask (rebuilt here when the zones are
    # newer), on any other map a mask with nothing in it (rd_nav/keepout.py mask_for).
    try:
        keepout_mask = mask_for(maps_dir, MapsStore().active())
    except Exception as e:  # noqa: BLE001  (navigation comes up either way)
        print(f'keepout mask: {e}; using {maps_dir / "keepout_mask.yaml"}')
        keepout_mask = maps_dir / 'keepout_mask.yaml'
    keepout_note = ('no-go zones: ' + ('none for the active map ' + str(MapsStore().active()) if keepout_mask.stem == 'keepout_none'
                                       else f'{keepout_mask}'))
    use_sim_time = LaunchConfiguration('use_sim_time')
    autostart = LaunchConfiguration('autostart')
    # A lidar that robot.yaml marks enabled: false is taken out of the costmaps' observation sources: a costmap waits
    # for every source it lists, and one that never comes keeps the controller from running.
    nav2_yaml = os.path.join(share, 'config', 'nav2.yaml')
    from rd_bringup import config as _robot
    from rd_nav import door_config
    _door = door_config.load()
    off = [src for src, key in (('scan_s1', 'sensors.rplidar_s1'), ('scan_s2e', 'sensors.rplidar_s2e'))
           if not (_robot.get(key) or {}).get('enabled', True)]
    if off:
        import re
        import tempfile
        text = open(nav2_yaml).read()
        text = re.sub(r'^(\s*observation_sources:)(.*)$',
                      lambda m: m.group(1) + ' ' + ' '.join(w for w in m.group(2).split() if w not in off), text, flags=re.M)
        with tempfile.NamedTemporaryFile('w', prefix='nav2_', suffix='.yaml', delete=False) as f:
            f.write(text)
        nav2_yaml = f.name
    params = RewrittenYaml(
        source_file=nav2_yaml, root_key='',
        param_rewrites={'use_sim_time': use_sim_time, 'autostart': autostart}, convert_types=True)
    # nav2.yaml carries no use_sim_time keys, so the rewrite above sets none: every node gets it explicitly (under
    # Isaac's clock a wall-time node stamps goals the others cannot transform; the loopback sim's clock hid this)
    sim_time = {'use_sim_time': use_sim_time}
    quiet = ['--ros-args', '--log-level', 'WARN']
    lifecycle_nodes = ['filter_mask_server', 'costmap_filter_info_server', 'controller_server',
                       'smoother_server', 'planner_server', 'behavior_server', 'bt_navigator',
                       'waypoint_follower', 'velocity_smoother']

    def nav2(package, executable, name=None, remappings=(), extra_params=()):
        return Node(package=package, executable=executable, name=name or executable, output='screen',
                    respawn=True, respawn_delay=2.0, parameters=[params, sim_time, *extra_params],
                    arguments=quiet, remappings=list(remappings))

    return LaunchDescription([
        SetEnvironmentVariable('RCUTILS_LOGGING_BUFFERED_STREAM', '1'),
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        DeclareLaunchArgument('autostart', default_value='true'),
        DeclareLaunchArgument('keepout_mask', default_value=str(keepout_mask),
                              description='keepout filter mask (built from keepout_zones.yaml for the map it names)'),
        LogInfo(msg=keepout_note),
        DeclareLaunchArgument('tag_corrector', default_value='true'),
        # the door pass's settings: the file the Backdoor page writes (rd_nav/door_config.py), robot.yaml's
        # base.door_pass and the node's own values where there is no file
        DeclareLaunchArgument('door_pass', default_value='true' if _door['door_pass'] else 'false',
                              description='take narrow openings on a route straight on (rd_nav/door_pass.py)'),
        # the robot keeps its taught tags outside the source tree (RD_TAG_POSES_FILE, set in the units' common.env)
        DeclareLaunchArgument('tag_poses_file', default_value=os.environ.get('RD_TAG_POSES_FILE') or os.path.join(share, 'config', 'tag_poses.yaml')),
        # the lidars' filtered scans once more as point clouds: what the costmaps read (rd_nav/scan_to_cloud.py says
        # why they must not read two LaserScans)
        Node(package='rd_nav', executable='scan_to_cloud', name='scan_to_cloud', output='screen',
             respawn=True, respawn_delay=2.0, parameters=[sim_time]),
        # keepout servers first: the costmaps' keepout_filter waits for /costmap_filter_info + /filter_mask
        nav2('nav2_map_server', 'map_server', 'filter_mask_server',
             extra_params=[{'yaml_filename': LaunchConfiguration('keepout_mask')}]),
        nav2('nav2_map_server', 'costmap_filter_info_server'),
        nav2('nav2_controller', 'controller_server', remappings=[('cmd_vel', 'cmd_vel_nav_raw')]),
        nav2('nav2_smoother', 'smoother_server'),
        nav2('nav2_planner', 'planner_server'),
        nav2('nav2_behaviors', 'behavior_server', remappings=[('cmd_vel', 'cmd_vel_nav')]),
        nav2('nav2_bt_navigator', 'bt_navigator'),
        nav2('nav2_waypoint_follower', 'waypoint_follower'),
        nav2('nav2_velocity_smoother', 'velocity_smoother',
             remappings=[('cmd_vel', 'cmd_vel_nav_raw'), ('cmd_vel_smoothed', 'cmd_vel_nav')]),
        Node(package='nav2_lifecycle_manager', executable='lifecycle_manager', name='lifecycle_manager_navigation',
             output='screen', arguments=quiet,
             parameters=[{'use_sim_time': use_sim_time, 'autostart': autostart, 'node_names': lifecycle_nodes}]),
        Node(package='rd_nav', executable='go_to_landmark', name='go_to_landmark', output='screen',
             parameters=[{k: float(v) for k, v in _door.items() if k != 'door_pass'},
                         {'use_sim_time': use_sim_time, 'door_pass': ParameterValue(LaunchConfiguration('door_pass'), value_type=bool)}]),
        Node(package='rd_nav', executable='tag_corrector', name='tag_corrector', output='screen',
             parameters=[os.path.join(share, 'config', 'tag_corrector.yaml'),
                         {'use_sim_time': use_sim_time, 'tag_poses_file': LaunchConfiguration('tag_poses_file')}],
             condition=IfCondition(LaunchConfiguration('tag_corrector'))),
    ])
