// SPDX-FileCopyrightText: NVIDIA CORPORATION & AFFILIATES
// Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// SPDX-License-Identifier: Apache-2.0

#ifndef NVBLOX_ROS__CONVERSIONS__IMAGE_CONVERSIONS_HPP_
#define NVBLOX_ROS__CONVERSIONS__IMAGE_CONVERSIONS_HPP_


#include <nvblox/nvblox.h>

#include <string>

#include <cv_bridge/cv_bridge.hpp>

#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>

#include <optional>

#include <rclcpp/rclcpp.hpp>

#include "nvblox_ros/conversions/image_conversions_thrust.hpp"

namespace nvblox
{
namespace conversions
{
/// Convert camera info message to NVBlox camera object
/// @param camera_info  InputROS message
/// @returns Nvblox camera object
Camera cameraFromMessage(const sensor_msgs::msg::CameraInfo & camera_info);

/// Convert a camera info message to a camera model:
///   - distortion_model "double_sphere" (or "ds") with D = [xi, alpha]:
///     DoubleSphereCamera (fisheye, depth = range along the ray);
///   - otherwise a pinhole Camera from K. Distortion coefficients are not
///     applied (use rectified images); a warning is printed once if they are
///     non-zero.
/// @returns std::nullopt (with an error) for an invalid double sphere message.
std::optional<CameraModel> cameraModelFromMessage(
  const sensor_msgs::msg::CameraInfo & camera_info, const rclcpp::Logger & logger);

/// Convert ROS image message to depth frame object
///
/// Output and staging images will be allocated internally if necessary.
///
/// @param image_msg          Input ROS message
/// @param depth_image        Output Nvblox depth image
/// @param image_tmp          Scratch image
/// @param logger             ROS2 logger
/// @param cuda_stream        Cuda stream used for copying data
/// @return True on success, False on failure.
bool depthImageFromRosMessageAsync(
  const sensor_msgs::msg::Image & image_msg,
  DepthImage * depth_image, Image<int16_t> * image_tmp, rclcpp::Logger logger,
  const CudaStream & cuda_stream);

/// Convert ROS image message to color image object
/// See @depthImageFromImageMessageAsync for params
bool colorImageFromImageMessageAsync(
  const sensor_msgs::msg::Image & image_msg,
  ColorImage * color_image, Image<Rgb> * rgb_image_tmp,
  Image<Bgra> * bgra_image_tmp, rclcpp::Logger logger,
  const CudaStream & cuda_stream);

/// Convert ROS image message to mono image object
/// See @depthImageFromImageMessageAsync for params
bool monoImageFromImageMessageAsync(
  const sensor_msgs::msg::Image & image_msg,
  MonoImage * mono_image, const CudaStream & cuda_stream);

/// Convert depth frame to image message
///
/// @param depth_frame  Input nvblox depth frame
/// @param frame_id     ROS frame ID
/// @param image_msg    Resulting image message
/// @param cuda_stream  Cuda stream used for data copy. Will be synchronized
void imageMessageFromDepthImage(
  const DepthImage & depth_frame,
  const std::string & frame_id,
  sensor_msgs::msg::Image * image_msg, const CudaStream & cuda_stream);

/// Convert color frame to image message.
/// See @imageMessageFromDepthImage for params
void imageMessageFromColorImage(
  const ColorImage & color_image,
  const std::string & frame_id,
  sensor_msgs::msg::Image * image_msg, const CudaStream & cuda_stream);


/// Convert a ROS image message to a depth frame object, reading the pixel
/// payload through its rosidl::Buffer (zero-copy for CUDA-backed buffers).
///
/// Output and staging images will be allocated internally if necessary.
///
/// @param image        Input ROS image message
/// @param depth_image  Output Nvblox depth image
/// @param logger       ROS2 logger
/// @param cuda_stream  Cuda stream used for copying data
/// @return True on success, False on failure.
bool depthImageFromImageBufferAsync(
  const sensor_msgs::msg::Image & image,
  DepthImage * depth_image, rclcpp::Logger logger,
  const CudaStream & cuda_stream);

/// Convert a ROS image message to a color frame object, reading the pixel
/// payload through its rosidl::Buffer (zero-copy for CUDA-backed buffers).
///
/// Output and staging images will be allocated internally if necessary.
///
/// @param image        Input ROS image message
/// @param color_image  Output Nvblox color image
/// @param logger       ROS2 logger
/// @param cuda_stream  Cuda stream used for copying data
/// @return True on success, False on failure.
bool colorImageFromImageBufferAsync(
  const sensor_msgs::msg::Image & image,
  ColorImage * color_image,
  rclcpp::Logger logger, const CudaStream & cuda_stream);

bool monoImageFromImageBufferAsync(
  const sensor_msgs::msg::Image & image, MonoImage * mono_image,
  rclcpp::Logger logger, const CudaStream & cuda_stream);

/// Convert a thermal image message to a device image of temperatures (in the unit given by
/// scale/offset, nvblox uses degrees Celsius): temperature = scale * raw + offset.
/// Supported encodings: mono16 / 16UC1 (raw counts, e.g. centi-Kelvin) and 32FC1.
/// Invalid pixels (raw 0 for 16 bit images, non-finite, below absolute zero) are NaN.
bool thermalImageFromImageBufferAsync(
  const sensor_msgs::msg::Image & image, const float scale, const float offset,
  ThermalImage * thermal_image, rclcpp::Logger logger, const CudaStream & cuda_stream);

}  // namespace conversions
}  // namespace nvblox

#endif  // NVBLOX_ROS__CONVERSIONS__IMAGE_CONVERSIONS_HPP_
