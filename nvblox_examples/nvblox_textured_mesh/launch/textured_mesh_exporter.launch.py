import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def nodes(context):
    share = get_package_share_directory('nvblox_textured_mesh')
    configs = [os.path.join(share, 'config', 'textured_mesh_exporter.yaml')]
    robot = LaunchConfiguration('robot').perform(context)
    if robot:
        configs.append(os.path.join(share, 'config', f'textured_mesh_exporter_{robot}.yaml'))
    extra = LaunchConfiguration('config').perform(context)
    if extra:
        configs.append(extra)
    overrides = {'use_sim_time': LaunchConfiguration('use_sim_time').perform(context) == 'true'}
    export_dir = LaunchConfiguration('export_dir').perform(context)
    if export_dir:
        overrides['export_dir'] = export_dir
    return [Node(package='nvblox_textured_mesh', executable='textured_mesh_exporter',
                 name='textured_mesh_exporter', output='screen', parameters=configs + [overrides])]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('robot', default_value='',
                              description='robot preset on top of the defaults, e.g. athena'),
        DeclareLaunchArgument('config', default_value='', description='additional params file'),
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        DeclareLaunchArgument('export_dir', default_value='',
                              description='publish an existing export (no nvblox needed)'),
        OpaqueFunction(function=nodes),
    ])
