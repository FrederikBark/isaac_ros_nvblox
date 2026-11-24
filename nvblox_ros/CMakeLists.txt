# SPDX-FileCopyrightText: NVIDIA CORPORATION & AFFILIATES
# Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

cmake_minimum_required(VERSION 3.24)
# Prefer NVIDIA's CUDA toolkit in /usr/local/cuda over the distro's nvidia-cuda-toolkit
# (e.g. CUDA 12.4 on Ubuntu 26.04), which is found first via /usr/bin/nvcc and /usr/lib.
if(EXISTS "/usr/local/cuda/bin/nvcc")
  if(NOT DEFINED CMAKE_CUDA_COMPILER AND NOT DEFINED ENV{CUDACXX})
    set(CMAKE_CUDA_COMPILER "/usr/local/cuda/bin/nvcc")
  endif()
  if(NOT DEFINED CUDAToolkit_ROOT AND NOT DEFINED ENV{CUDAToolkit_ROOT})
    set(CUDAToolkit_ROOT "/usr/local/cuda")
  endif()
  if(NOT DEFINED CUDA_TOOLKIT_ROOT_DIR)
    set(CUDA_TOOLKIT_ROOT_DIR "/usr/local/cuda" CACHE PATH "CUDA toolkit root")
  endif()
endif()

# project() initializes CMAKE_CUDA_ARCHITECTURES to nvcc's default (sm_75 only, CMP0104),
# so remember whether the user chose the architectures before calling it.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
  set(NVBLOX_ROS_DEFAULT_CUDA_ARCHITECTURES TRUE)
endif()

# C is required because the linked rosidl typesupport imported targets
# (via ${<pkg>_TARGETS}) propagate C compile features.
project(nvblox_ros LANGUAGES C CXX CUDA)

# By default only the GPU of the build machine is targeted. To build for all architectures
# supported by Isaac ROS (set in isaac_ros_common), e.g. on a build server, use
#    colcon build --cmake-args "-DBUILD_ALL_CUDA_ARCHITECTURES=ON"
# An explicit -DCMAKE_CUDA_ARCHITECTURES=... always takes precedence.
option(BUILD_ALL_CUDA_ARCHITECTURES
  "Build for all Isaac ROS CUDA architectures instead of only the native GPU" OFF)
if(NVBLOX_ROS_DEFAULT_CUDA_ARCHITECTURES)
  unset(CMAKE_CUDA_ARCHITECTURES CACHE)
  if(NOT BUILD_ALL_CUDA_ARCHITECTURES)
    # Use the detected value rather than the "native" keyword, which only works as the sole list
    # entry and nvblox appends architectures between targets.
    if(NOT CMAKE_CUDA_ARCHITECTURES_NATIVE)
      message(FATAL_ERROR "No CUDA-capable GPU found. Use -DBUILD_ALL_CUDA_ARCHITECTURES=ON "
                          "or -DCMAKE_CUDA_ARCHITECTURES=XY to select the target architectures.")
    endif()
    set(CMAKE_CUDA_ARCHITECTURES ${CMAKE_CUDA_ARCHITECTURES_NATIVE})
  endif()
endif()

# Default to release build
if(NOT CMAKE_BUILD_TYPE OR CMAKE_BUILD_TYPE STREQUAL "")
  set(CMAKE_BUILD_TYPE "Release" CACHE STRING "" FORCE)
endif()
message( STATUS "CMAKE_BUILD_TYPE: ${CMAKE_BUILD_TYPE}" )

# Setup dependencies. Note that will also setup cuda architecture flags in CMAKE_CUDA_ARCHITECTURES
find_package(ament_cmake_auto REQUIRED)
ament_auto_find_build_dependencies()
include(nvblox_core/cmake/cuda/setup_compute_capability.cmake)
message(STATUS "nvblox_ros is built for the following CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")


# Don't build the pytorch wrapper
set(BUILD_PYTORCH_WRAPPER false)

# The standalone fuser visualizer is unused in the ROS build.
set(BUILD_RENDERER false)

# Use system version of these dependencies to avoid conflicts
set(USE_SYSTEM_GLOG true)
set(USE_SYSTEM_GFLAGS true)
set(USE_SYSTEM_GTEST true)
set(USE_SYSTEM_BENCHMARK true)

# The core nvblox lib is built together with nvblox_ros.
# ament_cmake defaults BUILD_SHARED_LIBS to ON, which would turn nvblox_core's
# vendored sqlite3 (add_library with no explicit type) into a shared library;
# CMake then refuses to install(EXPORT) nvblox_lib because its private shared
# dependency is in no export set. Build the core subtree with its upstream
# default (static, PIC-enabled sqlite3 linked privately into nvblox_lib).
set(_nvblox_ros_build_shared_libs ${BUILD_SHARED_LIBS})
set(BUILD_SHARED_LIBS OFF)
add_subdirectory(nvblox_core)
set(BUILD_SHARED_LIBS ${_nvblox_ros_build_shared_libs})

################
# DEPENDENCIES #
################
find_package(ament_cmake REQUIRED)
find_package(ament_cmake_auto REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_components REQUIRED)
find_package(rosbag2_cpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(tf2_eigen REQUIRED)
find_package(nvblox_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(libstatistics_collector REQUIRED)
find_package(message_filters REQUIRED)
find_package(Threads REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(nvblox_ros_common REQUIRED)
find_package(isaac_ros_common REQUIRED)
find_package(CUDAToolkit REQUIRED)
find_package(cuda_buffer REQUIRED)
find_package(message_filters REQUIRED)

#############
# LIBRARIES #
#############
add_library(${PROJECT_NAME}_lib SHARED
  src/lib/conversions/image_conversions.cpp
  src/lib/conversions/image_conversions_thrust.cu
  src/lib/conversions/mesh_conversions.cpp
  src/lib/conversions/pointcloud_conversions.cu
  src/lib/conversions/esdf_slice_conversions.cu
  src/lib/conversions/esdf_and_gradients_conversions.cu
  src/lib/conversions/transform_conversions.cpp
  src/lib/layer_publishing.cpp
  src/lib/camera_cache.cpp
  src/lib/visualization.cpp
  src/lib/transformer.cpp
  src/lib/utils.cpp
  src/lib/mapper_initialization.cpp
  src/lib/nvblox_node.cpp
  src/lib/keyframe_recorder.cpp
  src/lib/fuser_node.cpp
  src/lib/node_params.cpp
  src/lib/terminal_reading.cpp
  src/lib/rosbag_data_loader.cpp
  src/lib/rosbag_reading.cpp
)
set_nvblox_compiler_options(${PROJECT_NAME}_lib)
target_link_libraries(${PROJECT_NAME}_lib PUBLIC nvblox_lib nvblox_eigen nvblox_datasets nvblox_fuser pthread glog)
target_link_libraries(${PROJECT_NAME}_lib PRIVATE nvblox_gpu_hash nvblox_stdgpu)
# This ROS distro drops ament_target_dependencies; link the modern imported
# targets directly. ${<pkg>_TARGETS} carries transitive include dirs (e.g.
# cuda_buffer pulls in rosidl_buffer), populated by ament_auto_find_build_dependencies.
target_link_libraries(${PROJECT_NAME}_lib PUBLIC
  rclcpp::rclcpp
  rclcpp_components::component
  rosbag2_cpp::rosbag2_cpp
  ${sensor_msgs_TARGETS}
  ${geometry_msgs_TARGETS}
  ${nvblox_msgs_TARGETS}
  ${std_msgs_TARGETS}
  ${nav_msgs_TARGETS}
  ${visualization_msgs_TARGETS}
  ${std_srvs_TARGETS}
  tf2_ros::tf2_ros
  tf2_eigen::tf2_eigen
  message_filters::message_filters
  cv_bridge::cv_bridge
  ${cuda_buffer_TARGETS}
  ${nvblox_ros_common_LIBRARIES}
  ${isaac_ros_common_LIBRARIES}
)
# nvblox_ros_common and isaac_ros_common use old-style ament exports
# (ament_export_libraries/include_directories, no ${pkg}_TARGETS), so their
# include directories must be added explicitly.
target_include_directories(${PROJECT_NAME}_lib PUBLIC
  ${nvblox_ros_common_INCLUDE_DIRS}
  ${isaac_ros_common_INCLUDE_DIRS}
)
target_include_directories(${PROJECT_NAME}_lib PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_include_directories(${PROJECT_NAME}_lib BEFORE PRIVATE
  $<TARGET_PROPERTY:nvblox_eigen,INTERFACE_INCLUDE_DIRECTORIES>)

rclcpp_components_register_nodes(${PROJECT_NAME}_lib "nvblox::NvbloxNode")
rclcpp_components_register_nodes(${PROJECT_NAME}_lib "nvblox::NvbloxHumanNode")

# NOTE(alexmillane 14.02.2024): This is needed at the moment to find libgxf_isaac_optimizer.so
# See: https://nvidia.slack.com/archives/C023NB2F7SN/p1707529762925559.
# TODO(alexmillane): Move to a generic Isaac ROS-wide solution at some point.
set_target_properties(${PROJECT_NAME}_lib PROPERTIES
  BUILD_WITH_INSTALL_RPATH TRUE
  BUILD_RPATH_USE_ORIGIN TRUE
  INSTALL_RPATH_USE_LINK_PATH TRUE)

if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.18)
  get_target_property(CUDA_ARCHS nvblox_lib CUDA_ARCHITECTURES)
  set_property(TARGET ${PROJECT_NAME}_lib APPEND PROPERTY CUDA_ARCHITECTURES ${CUDA_ARCHS})
endif()

############
# BINARIES #
############
add_executable(nvblox_node
  src/nvblox_node_main.cpp
)
target_link_libraries(nvblox_node ${PROJECT_NAME}_lib)
set_target_properties(nvblox_node PROPERTIES
  BUILD_WITH_INSTALL_RPATH TRUE
  BUILD_RPATH_USE_ORIGIN TRUE
  INSTALL_RPATH_USE_LINK_PATH TRUE)

add_executable(fuser_node
  src/fuser_node_main.cpp
)
target_link_libraries(fuser_node ${PROJECT_NAME}_lib)
set_target_properties(fuser_node PROPERTIES
  BUILD_WITH_INSTALL_RPATH TRUE
  BUILD_RPATH_USE_ORIGIN TRUE
  INSTALL_RPATH_USE_LINK_PATH TRUE)

###########
# INSTALL #
###########
# Install includes.
install(
  DIRECTORY include/
  DESTINATION include
)

# Install the library target.
install(
  TARGETS ${PROJECT_NAME}_lib nvblox_lib nvblox_eigen nvblox_datasets nvblox_fuser
  EXPORT ${PROJECT_NAME}Targets
  LIBRARY DESTINATION lib
  ARCHIVE DESTINATION lib
  RUNTIME DESTINATION bin
  INCLUDES DESTINATION include
)

# Install nodes which live in lib for some reason.
install(
  TARGETS nvblox_node fuser_node fuse_cusfm
  DESTINATION lib/${PROJECT_NAME}
)

# Install tests
install(DIRECTORY
  test
  DESTINATION share/${PROJECT_NAME}
)

install(DIRECTORY
  scripts
  DESTINATION share/${PROJECT_NAME}/scripts/
)

if(BUILD_TESTING)
  # Linting
  # NOTE(alexmillane): We can't use ament_lint_auto because the ignore paths are not fully respected in humble.
  #                    We therefore manually run the common linters we excludes configured where applicable.
  #                    This is fixed in later versions of ROS. See for example here: https://github.com/ament/ament_lint/issues/423
  #                    Once we move to a more recent version of ROS put the lines below back in.
  # find_package(ament_lint_auto REQUIRED)
  # Exclude submodule from linting tests
  # file(GLOB_RECURSE AMENT_LINT_AUTO_FILE_EXCLUDE
  #   nvblox_core/*
  # )
  # ament_lint_auto_find_test_dependencies()
  find_package(ament_cmake_copyright REQUIRED)
  ament_copyright("include" "scripts" "src" "test")
  find_package(ament_cmake_cppcheck REQUIRED)
  ament_cppcheck("include" "src" "test")
  find_package(ament_cmake_cpplint REQUIRED)
  ament_cpplint("include" "src" "test")
  find_package(ament_cmake_flake8 REQUIRED)
  ament_flake8("test" "scripts")
  find_package(ament_cmake_lint_cmake REQUIRED)
  ament_lint_cmake("CMakeLists.txt" "test")
  find_package(ament_cmake_pep257 REQUIRED)
  ament_pep257("test" "scripts")
  find_package(ament_cmake_uncrustify REQUIRED)
  ament_uncrustify("include" "src" "test")
  find_package(ament_cmake_xmllint REQUIRED)
  ament_xmllint()

  # The FindPythonInterp and FindPythonLibs modules are removed.
  if(POLICY CMP0148)
    cmake_policy(SET CMP0148 OLD)
  endif()

  # Integrations tests
  add_subdirectory(test/integration_tests)

  # Unit Tests
  add_subdirectory(test/unit_tests)
endif()

##########
# EXPORT #
##########
ament_export_include_directories(
  include
)
ament_export_libraries(
  ${PROJECT_NAME}_lib
)
ament_export_targets(
  ${PROJECT_NAME}Targets
)

ament_export_dependencies(
  nvblox
  nav_msgs
  tf2_ros
  message_filters
  libstatistics_collector
  visualization_msgs
  cv_bridge
  cuda_buffer
  nvblox_ros_common
  nvblox_msgs
  std_srvs
  tf2_eigen
  CUDAToolkit
)

ament_package()
