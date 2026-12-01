# SPDX-FileCopyrightText: NVIDIA CORPORATION & AFFILIATES
# Copyright (c) 2021-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

cmake_minimum_required(VERSION 3.22.1)
project(nvblox_examples_bringup)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_auto REQUIRED)
ament_auto_find_build_dependencies()

install(DIRECTORY config launch
  DESTINATION share/${PROJECT_NAME})

# Synthetic multi-modal (LiDAR + RGB + thermal) test data generator, the ground truth
# evaluation of the resulting meshes and the automated benchmark (they import each other, so
# they go to the same folder).
install(PROGRAMS scripts/multimodal_test_data.py scripts/evaluate_multimodal_mesh.py
  scripts/multimodal_benchmark.py scripts/fisheye_camera_relay.py scripts/fisheye_self_mask.py
  DESTINATION lib/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(isaac_ros_test_cmake)
  find_package(ament_cmake_copyright REQUIRED)
  ament_copyright()
  find_package(ament_cmake_lint_cmake REQUIRED)
  ament_lint_cmake()

  add_subdirectory(test)
endif()

ament_package()
