# Copyright 2026 TU Darmstadt
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0
"""
Multi-modal mapping example: LiDAR geometry with color and temperature.

Data source:
  - rosbag:=<path>  plays a recording, e.g. one written by
        ros2 run nvblox_examples_bringup multimodal_test_data.py --bag <path>
  - otherwise the synthetic data is generated live (slower than real time, uses sim time).

Modality input (modality_input:=...):
  - pointcloud: color/temperature come from the per-point `rgb` / `temperature` fields of the
                LiDAR pointcloud (registered upstream).
  - camera:     the LiDAR only provides geometry; the RGB and thermal camera images are projected
                onto the map.
  - both:       both inputs are fused into the same layers.

Visualization: RViz with the thermal mesh (~/thermal_mesh), the color mesh (~/mesh), the voxel
layers, the pointcloud and the camera images.
"""

import isaac_ros_launch_utils as lu
from isaac_ros_launch_utils.all_types import LaunchDescription, SetParameter
from launch import Action
from launch_ros.actions import Node

MODALITY_INPUTS = ['pointcloud', 'camera', 'both']


def add_multimodal_example(args: lu.ArgumentContainer) -> list[Action]:
    modality_input = str(args.modality_input)
    assert modality_input in MODALITY_INPUTS, f'Invalid modality_input: {modality_input}'
    use_pointcloud_attributes = modality_input in ('pointcloud', 'both')
    use_cameras = modality_input in ('camera', 'both')

    base_config = lu.get_path('nvblox_examples_bringup', 'config/nvblox/nvblox_base.yaml')
    multimodal_config = lu.get_path('nvblox_examples_bringup',
                                    'config/nvblox/specializations/nvblox_multimodal.yaml')
    modality_parameters = {
        'lidar_color_field': 'rgb' if use_pointcloud_attributes else '',
        'lidar_thermal_field': 'temperature' if use_pointcloud_attributes else '',
        'use_color': use_cameras,
        'use_thermal_camera': use_cameras,
    }

    remappings = [
        ('pointcloud', '/lidar/points'),
        ('camera_0/color/image', '/rgb_camera/image_raw'),
        ('camera_0/color/camera_info', '/rgb_camera/camera_info'),
        ('thermal_camera_0/image', '/thermal_camera/image_raw'),
        ('thermal_camera_0/camera_info', '/thermal_camera/camera_info'),
    ]

    actions = [
        lu.log_info(f"Multi-modal example with modality input '{modality_input}'."),
        Node(
            package='nvblox_ros',
            executable='nvblox_node',
            name='nvblox_node',
            parameters=[base_config, multimodal_config, modality_parameters],
            remappings=remappings,
            arguments=['--ros-args', '--log-level', str(args.log_level)],
            output='screen',
        ),
    ]

    if lu.is_valid(args.rosbag):
        actions.append(
            lu.play_rosbag(bag_path=args.rosbag, additional_bag_play_args=args.rosbag_args))
    else:
        actions.append(lu.log_info('No rosbag given, generating the synthetic data live.'))
        actions.append(
            Node(
                package='nvblox_examples_bringup',
                executable='multimodal_test_data.py',
                name='multimodal_test_data',
                # The generator publishes /clock itself and paces with the wall clock.
                parameters=[{'use_sim_time': False}],
                output='screen',
            ))

    if lu.is_true(args.run_rviz):
        rviz_config = lu.get_path('nvblox_examples_bringup',
                                  'config/visualization/multimodal_example.rviz')
        actions.append(
            Node(package='rviz2', executable='rviz2', arguments=['-d', str(rviz_config)],
                 output='screen'))
    return actions


def generate_launch_description() -> LaunchDescription:
    args = lu.ArgumentContainer()
    args.add_arg('rosbag', 'None',
                 description='Path to rosbag (synthetic data is generated live if not set).',
                 cli=True)
    args.add_arg('rosbag_args', '', description='Additional args for ros2 bag play.', cli=True)
    args.add_arg('modality_input', 'pointcloud', choices=MODALITY_INPUTS,
                 description='Where color/temperature come from: pointcloud attributes, '
                 'projected camera images, or both.',
                 cli=True)
    args.add_arg('run_rviz', 'True', description='Start RViz.', cli=True)
    args.add_arg('log_level', 'info', choices=['debug', 'info', 'warn'], cli=True)

    actions = args.get_launch_actions()
    # Bag playback and the live generator both provide /clock.
    actions.append(SetParameter('use_sim_time', True))
    actions.append(args.add_opaque_function(add_multimodal_example))
    return LaunchDescription(actions)
