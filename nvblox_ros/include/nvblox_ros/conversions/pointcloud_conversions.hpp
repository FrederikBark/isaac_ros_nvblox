// SPDX-FileCopyrightText: NVIDIA CORPORATION & AFFILIATES
// Copyright (c) 2022-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#ifndef NVBLOX_ROS__CONVERSIONS__POINTCLOUD_CONVERSIONS_HPP_
#define NVBLOX_ROS__CONVERSIONS__POINTCLOUD_CONVERSIONS_HPP_

#include <nvblox/nvblox.h>

#include <memory>
#include <string>
#include <vector>
#include <unordered_set>

#include <sensor_msgs/msg/point_cloud2.hpp>
#include <visualization_msgs/msg/marker.hpp>

namespace nvblox
{
namespace conversions
{

// Helper struct for storing PCL points.
// 16-byte alignment to match what PCL does internally:
// https://pointclouds.org/documentation/point__types_8hpp_source.html
struct alignas (16) PclPointXYZI
{
  float x;
  float y;
  float z;
  float intensity;
};

void copyDevicePointcloudToMsg(
  const device_vector<PclPointXYZI> & pcl_pointcloud_device,
  sensor_msgs::msg::PointCloud2 * pointcloud_msg);

/// Get the scan duration (which is equal to the max relative timestamp) from
/// a pointcloud with per-point timestamps.
/// This function uses GPU acceleration to find the maximum timestamp efficiently.
/// @param pointcloud Pointcloud with per-point timestamps
/// @param cuda_stream CUDA stream to use for the operation
/// @return The maximum timestamp (scan duration) in milliseconds, or Time(0) if no timestamps
Time getPointcloudScanDurationMs(const Pointcloud & pointcloud, const CudaStream & cuda_stream);

/// Names of the PointCloud2 fields holding per-point attributes that should be
/// loaded in addition to the points. An empty name disables the attribute.
struct PointcloudAttributeFields
{
  /// Packed color field ("rgb" or "rgba", PCL convention 0xAARRGGBB stored as FLOAT32 or UINT32).
  /// Points without a color are marked by a NaN (FLOAT32 fields) or, for "rgba", by alpha = 0.
  std::string color_field;
  /// Temperature field (any numeric PointField datatype). Points without a temperature are
  /// marked by a non-finite value or a value at or below absolute zero after conversion (e.g. a
  /// raw 0 in centi-Kelvin).
  std::string thermal_field;
  /// Raw thermal values are converted to degrees Celsius as: temperature = scale * raw + offset.
  /// The defaults convert centi-Kelvin (as delivered by the thermal camera) to Celsius.
  float thermal_scale = 0.01F;
  float thermal_offset = -273.15F;
};

// Helper class to store all the buffers.
class PointcloudConverter
{
public:
  PointcloudConverter();
  explicit PointcloudConverter(std::shared_ptr<CudaStream> cuda_stream);

  // Internal pointcloud representation to a ROS pointcloud
  void pointcloudMsgFromPointcloud(
    const Pointcloud & pointcloud,
    sensor_msgs::msg::PointCloud2 * pointcloud_msg);

  // ROS pointcloud to internal pointcloud representation.
  // Attributes listed in attribute_fields are loaded if the message contains the field. Missing
  // fields are skipped with a warning.
  void pointcloudFromPointcloudMsg(
    const sensor_msgs::msg::PointCloud2::ConstSharedPtr & pointcloud_msg,
    Pointcloud * pointcloud, bool load_per_point_timestamps = true,
    bool pointcloud2_timestamps_are_relative = true,
    const PointcloudAttributeFields & attribute_fields = PointcloudAttributeFields());

  // This function returns true if the pointcloud passed in is consistent with
  // the LiDAR intrinsics model.
  bool checkLidarPointcloud(
    const sensor_msgs::msg::PointCloud2::ConstSharedPtr & pointcloud,
    const Lidar & lidar);

  // Write the pointcloud to file
  void writeLidarPointcloudToFile(
    const std::string filepath,
    const sensor_msgs::msg::PointCloud2::ConstSharedPtr & pointcloud);

  /// Generates a marker with a bunch of cubes in it. Note that the resultant
  /// marker has does not have a frame or timestamp set (this is left to
  /// caller).
  ///
  /// @param points Voxel centers
  /// @param cube_size Edge length of the cubes in Marker msg
  /// @param color What color the cubes appear
  /// @param[out] marker_ptr Output marker
  void pointsToCubesMarkerMsg(
    const std::vector<Vector3f> & points,
    const float cube_size, const Color & color,
    visualization_msgs::msg::Marker * marker_ptr);

private:
  /// Helper functions to copy points and timestamps from a ROS pointcloud message to a pointcloud.
  void copyPointsFromPointcloudMsgAsync(
    const sensor_msgs::msg::PointCloud2::ConstSharedPtr & pointcloud_msg,
    Pointcloud * pointcloud);
  void copyTimestampsFromPointcloudMsgAsync(
    const sensor_msgs::msg::PointCloud2::ConstSharedPtr & pointcloud_msg,
    Pointcloud * pointcloud, bool pointcloud2_timestamps_are_relative);
  /// Helper functions to copy per-point attributes. Return false if the field is missing or has
  /// an unsupported datatype.
  bool copyColorsFromPointcloudMsgAsync(
    const sensor_msgs::msg::PointCloud2::ConstSharedPtr & pointcloud_msg,
    const std::string & color_field, Pointcloud * pointcloud);
  bool copyTemperaturesFromPointcloudMsgAsync(
    const sensor_msgs::msg::PointCloud2::ConstSharedPtr & pointcloud_msg,
    const PointcloudAttributeFields & attribute_fields, Pointcloud * pointcloud);

  std::unordered_set<Lidar, Lidar::Hash> checked_lidar_models_;

  std::shared_ptr<CudaStream> cuda_stream_;

  // Buffers
  unified_vector<Vector3f> points_host_{MemoryType::kHost};
  unified_vector<Time> timestamps_host_{MemoryType::kHost};
  unified_vector<Color> colors_host_{MemoryType::kHost};
  unified_vector<uint8_t> color_valid_host_{MemoryType::kHost};
  unified_vector<float> temperatures_host_{MemoryType::kHost};
  Pointcloud pointcloud_device_{MemoryType::kDevice};
  device_vector<PclPointXYZI> pcl_pointcloud_device_;
};

}  // namespace conversions
}  // namespace nvblox

#endif  // NVBLOX_ROS__CONVERSIONS__POINTCLOUD_CONVERSIONS_HPP_
