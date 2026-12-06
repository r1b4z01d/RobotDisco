"""The GPS.   ros2 launch rd_gps gps.launch.py [sim_mode:=true]   (sim: no receiver, only the state, which says so)"""
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.conditions import UnlessCondition
from launch.substitutions import FindExecutable, LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    sim = LaunchConfiguration('sim_mode')
    return LaunchDescription([
        DeclareLaunchArgument('sim_mode', default_value='false'),
        DeclareLaunchArgument('config', default_value=get_package_share_directory('rd_gps') + '/config/gps.yaml'),
        # Septentrio's own driver: /gps/gpsfix, /gps/navsatfix, /gps/twist_gnss and the receiver's blocks. It keeps
        # trying when the receiver is not there, so the unit stays up with the receiver unplugged
        Node(package='septentrio_gnss_driver', executable='septentrio_gnss_driver_node', name='gps_driver', namespace='gps',
             output='screen', parameters=[LaunchConfiguration('config')], condition=UnlessCondition(sim), respawn=True, respawn_delay=5.0),
        # RTK corrections from the caster in robot.yaml (gps.rtk) to the receiver's corrections port (rd_gps/ntrip.py);
        # it connects to nothing until the login file is on the robot. Not a ROS node: it is given no ROS arguments
        ExecuteProcess(cmd=[FindExecutable(name='ros2'), 'run', 'rd_gps', 'ntrip_relay'], name='ntrip_relay', output='screen',
                       condition=UnlessCondition(sim), respawn=True, respawn_delay=10.0),
        # /gps/state: the fix in a few words, once a second (rd_gps/status.py)
        Node(package='rd_gps', executable='gps_status', name='gps_status', output='screen'),
    ])
