// SPDX-FileCopyrightText: NVIDIA CORPORATION & AFFILIATES
// Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include "nvblox_ros/node_params.hpp"
#include "nvblox_ros/mapper_initialization.hpp"

namespace nvblox
{

// Declare a ROS parameter and assign its value to param
template<typename ParamType, typename RosParamType = ParamType>
void initParam(
  rclcpp::Node * node, Param<ParamType> * param,
  std::optional<nvblox::parameters::ParameterTreeNode *> tree = std::nullopt)
{
  const auto desc = param->description();
  rcl_interfaces::msg::ParameterDescriptor ros_desc;
  ros_desc.description = desc.help_string;

  *param = static_cast<ParamType>(node->declare_parameter<RosParamType>(
      desc.name, static_cast<RosParamType>(desc.default_value), ros_desc));

  // Add to the tree, if requested
  if (tree.has_value()) {
    CHECK(tree.value()->children().has_value())
      << "Declare parameter requires an initialized non-leaf ParameterTreeNode.";
    tree.value()->children().value().push_back(
      nvblox::parameters::ParameterTreeNode(desc.name, static_cast<ParamType>(*param)));
  }
}

// Declare a ROS string parameter and assign its value to param
void initStringParam(
  rclcpp::Node * node, StringParam * param,
  std::optional<nvblox::parameters::ParameterTreeNode *> tree = std::nullopt)
{
  const auto desc = param->description();
  rcl_interfaces::msg::ParameterDescriptor ros_desc;
  ros_desc.description = desc.help_string;

  *param = node->declare_parameter<std::string>(desc.name, desc.default_value, ros_desc);

  // Add to the tree, if requested
  if (tree.has_value()) {
    CHECK(tree.value()->children().has_value())
      << "Declare parameter requires an initialized non-leaf ParameterTreeNode.";
    tree.value()->children().value().push_back(
      nvblox::parameters::ParameterTreeNode(desc.name, std::string(*param)));
  }
}

// Declare a ROS parameter with a runtime-constructed name (used for per-lidar overrides,
// where the parameter name contains the lidar index) and return its value.
template<typename ParamType>
ParamType declareIndexedParam(
  rclcpp::Node * node, const std::string & name, const ParamType & default_value,
  const char * help_string,
  std::optional<nvblox::parameters::ParameterTreeNode *> tree = std::nullopt)
{
  rcl_interfaces::msg::ParameterDescriptor ros_desc;
  ros_desc.description = help_string;

  const ParamType value =
    node->declare_parameter<ParamType>(name, default_value, ros_desc);

  // Add to the tree, if requested
  if (tree.has_value()) {
    CHECK(tree.value()->children().has_value())
      << "Declare parameter requires an initialized non-leaf ParameterTreeNode.";
    tree.value()->children().value().push_back(
      nvblox::parameters::ParameterTreeNode(name, value));
  }
  return value;
}

RosDatasetType dataset_type_from_string(const std::string & dataset_str, rclcpp::Node * node)
{
  if (dataset_str == "3dmatch") {
    return RosDatasetType::kThreedMatch;
  } else if (dataset_str == "redwood") {
    return RosDatasetType::kRedwood;
  } else if (dataset_str == "replica") {
    return RosDatasetType::kReplica;
  } else if (dataset_str == "rosbag") {
    return RosDatasetType::kRosbag;
  } else {
    RCLCPP_WARN_STREAM(
      node->get_logger(), "Requested dataset type: \""
        << dataset_str
        << "\" not recognized. Defaulting to: "
        << toString(RosDatasetType::kThreedMatch));
    return RosDatasetType::kThreedMatch;
  }
}

void initializeBaseNodeParams(
  rclcpp::Node * node, BaseNodeParams * params,
  std::optional<nvblox::parameters::ParameterTreeNode *> parameter_tree)
{
  initParam<CudaStreamType, int>(node, &params->cuda_stream_type, parameter_tree);
  initStringParam(node, &params->global_frame, parameter_tree);
  initParam<float>(node, &params->voxel_size, parameter_tree);
  initParam<float>(node, &params->max_back_projection_distance, parameter_tree);
  initParam<float>(node, &params->layer_visualization_min_tsdf_weight, parameter_tree);
  initParam<float>(node, &params->layer_visualization_exclusion_height_m, parameter_tree);
  initParam<float>(node, &params->layer_visualization_exclusion_radius_m, parameter_tree);
  initParam<float>(node, &params->layer_visualization_thermal_min, parameter_tree);
  initParam<float>(node, &params->layer_visualization_thermal_max, parameter_tree);
  initParam<float>(node, &params->layer_streamer_bandwidth_limit_mbps, parameter_tree);
  initParam<float>(node, &params->distance_map_unknown_value_optimistic, parameter_tree);
  initParam<float>(node, &params->distance_map_unknown_value_pessimistic, parameter_tree);
  initStringParam(node, &params->esdf_mode_str, parameter_tree);
  params->esdf_mode = esdf_mode_from_string(params->esdf_mode_str, node);
  initStringParam(node, &params->mapping_type_str, parameter_tree);
  params->mapping_type = mapping_type_from_string(params->mapping_type_str, node);
}

void initializeNvbloxNodeParams(
  rclcpp::Node * node, NvbloxNodeParams * params,
  std::optional<nvblox::parameters::ParameterTreeNode *> parameter_tree)
{
  initializeBaseNodeParams(node, params, parameter_tree);

  initStringParam(node, &params->pose_frame, parameter_tree);
  initStringParam(node, &params->map_clearing_frame_id, parameter_tree);
  initStringParam(node, &params->after_shutdown_map_save_path, parameter_tree);
  initStringParam(
    node, &params->esdf_slice_bounds_visualization_attachment_frame_id,
    parameter_tree);
  initStringParam(
    node, &params->workspace_height_bounds_visualization_attachment_frame_id,
    parameter_tree);
  initStringParam(
    node, &params->ground_plane_visualization_attachment_frame_id,
    parameter_tree);

  initParam<bool>(node, &params->publish_esdf_distance_slice, parameter_tree);
  initParam<bool>(node, &params->use_color, parameter_tree);
  initParam<bool>(node, &params->use_thermal_camera, parameter_tree);
  initParam<bool>(node, &params->use_depth, parameter_tree);
  initParam<bool>(node, &params->use_segmentation, parameter_tree);
  initStringParam(node, &params->segmentation_mask_type, parameter_tree);
  initParam<bool>(node, &params->use_lidar, parameter_tree);
  initParam<bool>(node, &params->use_non_equal_vertical_fov_lidar_params, parameter_tree);
  initParam<bool>(node, &params->print_timings_to_console, parameter_tree);
  initParam<bool>(node, &params->print_rates_to_console, parameter_tree);
  initParam<bool>(node, &params->print_queue_drops_to_console, parameter_tree);
  initParam<bool>(node, &params->print_delays_to_console, parameter_tree);
  initParam<bool>(node, &params->layer_visualization_undo_gamma_correction, parameter_tree);
  initParam<bool>(node, &params->output_pessimistic_distance_map, parameter_tree);

  initParam<int>(node, &params->num_cameras, parameter_tree);
  initParam<int>(node, &params->num_thermal_cameras, parameter_tree);
  initParam<float>(node, &params->thermal_image_scale, parameter_tree);
  initParam<float>(node, &params->thermal_image_offset, parameter_tree);
  initParam<bool>(node, &params->keyframes_enable, parameter_tree);
  initStringParam(node, &params->keyframes_directory, parameter_tree);
  initStringParam(node, &params->static_image_mask_directory, parameter_tree);
  initParam<float>(node, &params->keyframes_min_translation_m, parameter_tree);
  initParam<float>(node, &params->keyframes_min_rotation_deg, parameter_tree);
  initParam<int>(node, &params->keyframes_max_count, parameter_tree);
  initParam<float>(node, &params->post_coloring_max_view_angle_deg, parameter_tree);
  initParam<float>(node, &params->post_coloring_weight_exponent, parameter_tree);
  initParam<float>(node, &params->post_coloring_occlusion_tolerance_m, parameter_tree);
  initParam<bool>(node, &params->post_coloring_estimate_exposure, parameter_tree);
  initParam<bool>(node, &params->post_coloring_estimate_vignetting, parameter_tree);
  initParam<bool>(node, &params->use_coarse_layer, parameter_tree);
  initParam<float>(node, &params->coarse_voxel_size, parameter_tree);
  initParam<bool>(node, &params->coarse_integrate_color, parameter_tree);
  initParam<float>(node, &params->coarse_mesh_publish_rate_hz, parameter_tree);
  initParam<float>(node, &params->coarse_fill_surface_radius, parameter_tree);
  initParam<float>(node, &params->coarse_fill_min_component_area, parameter_tree);
  initStringParam(node, &params->coarse_fill_drop, parameter_tree);
  initParam<bool>(node, &params->mesh_ply_binary, parameter_tree);
  initParam<float>(node, &params->coarse_fill_back_facing_angle_deg, parameter_tree);
  initStringParam(node, &params->coarse_fill_unseen_color, parameter_tree);
  initParam<int>(node, &params->lidar_width, parameter_tree);
  initParam<int>(node, &params->lidar_height, parameter_tree);
  initParam<int>(node, &params->tick_period_ms, parameter_tree);
  initParam<int>(node, &params->print_statistics_on_console_period_ms, parameter_tree);
  initParam<int>(node, &params->maximum_input_queue_length, parameter_tree);
  initParam<int>(node, &params->back_projection_subsampling, parameter_tree);

  initParam<float>(node, &params->lidar_vertical_fov_rad, parameter_tree);
  initParam<float>(node, &params->lidar_min_valid_range_m, parameter_tree);
  initParam<float>(node, &params->min_angle_below_zero_elevation_rad, parameter_tree);
  initParam<float>(node, &params->max_angle_above_zero_elevation_rad, parameter_tree);
  initParam<float>(
    node, &params->lidar_linear_interpolation_max_allowable_difference_vox, parameter_tree);
  initParam<float>(
    node, &params->lidar_nearest_interpolation_max_allowable_dist_to_ray_vox, parameter_tree);
  initParam<bool>(node, &params->use_lidar_motion_compensation, parameter_tree);
  initParam<bool>(node, &params->pointcloud2_timestamps_are_relative, parameter_tree);
  initStringParam(node, &params->lidar_color_field, parameter_tree);
  initStringParam(node, &params->lidar_thermal_field, parameter_tree);
  initParam<float>(node, &params->lidar_thermal_scale, parameter_tree);
  initParam<float>(node, &params->lidar_thermal_offset, parameter_tree);

  // Per-lidar intrinsics. The lidar_<i>.* parameters default to the global lidar_*
  // parameters, so setups where all lidars share one model only need to set num_lidars.
  initParam<int>(node, &params->num_lidars, parameter_tree);
  CHECK_GE(params->num_lidars.get(), 1);
  CHECK_LE(params->num_lidars.get(), kMaxNumLidars);
  params->lidar_intrinsics.clear();
  for (int i = 0; i < params->num_lidars; ++i) {
    const std::string prefix = "lidar_" + std::to_string(i) + ".";
    LidarIntrinsicsParams lidar;
    lidar.width = declareIndexedParam<int>(
      node, prefix + "width", params->lidar_width, kLidarWidthParamDesc.help_string,
      parameter_tree);
    lidar.height = declareIndexedParam<int>(
      node, prefix + "height", params->lidar_height, kLidarHeightParamDesc.help_string,
      parameter_tree);
    lidar.vertical_fov_rad = declareIndexedParam<float>(
      node, prefix + "vertical_fov_rad", params->lidar_vertical_fov_rad,
      kLidarVerticalFovRadParamDesc.help_string, parameter_tree);
    lidar.min_valid_range_m = declareIndexedParam<float>(
      node, prefix + "min_valid_range_m", params->lidar_min_valid_range_m,
      kLidarMinRangeM.help_string, parameter_tree);
    lidar.use_non_equal_vertical_fov = declareIndexedParam<bool>(
      node, prefix + "use_non_equal_vertical_fov",
      params->use_non_equal_vertical_fov_lidar_params,
      kUseNonEqualVerticalFovLidarParamsParamDesc.help_string, parameter_tree);
    lidar.min_angle_below_zero_elevation_rad = declareIndexedParam<float>(
      node, prefix + "min_angle_below_zero_elevation_rad",
      params->min_angle_below_zero_elevation_rad,
      kMinAngleBelowZeroElevationRadParamDesc.help_string, parameter_tree);
    lidar.max_angle_above_zero_elevation_rad = declareIndexedParam<float>(
      node, prefix + "max_angle_above_zero_elevation_rad",
      params->max_angle_above_zero_elevation_rad,
      kMaxAngleAboveZeroElevationRadParamDesc.help_string, parameter_tree);
    lidar.linear_interpolation_max_allowable_difference_vox = declareIndexedParam<float>(
      node, prefix + "linear_interpolation_max_allowable_difference_vox",
      params->lidar_linear_interpolation_max_allowable_difference_vox,
      kLidarLinearInterpolationMaxAllowableDifferenceVoxParamDesc.help_string, parameter_tree);
    lidar.nearest_interpolation_max_allowable_dist_to_ray_vox = declareIndexedParam<float>(
      node, prefix + "nearest_interpolation_max_allowable_dist_to_ray_vox",
      params->lidar_nearest_interpolation_max_allowable_dist_to_ray_vox,
      kLidarNearestInterpolationMaxAllowableDistToRayVoxParamDesc.help_string, parameter_tree);
    params->lidar_intrinsics.push_back(lidar);
  }
  initParam<float>(node, &params->esdf_slice_bounds_visualization_side_length, parameter_tree);
  initParam<float>(
    node, &params->workspace_height_bounds_visualization_side_length,
    parameter_tree);
  initParam<float>(
    node, &params->ground_plane_visualization_side_length,
    parameter_tree);
  initParam<float>(node, &params->integrate_depth_rate_hz, parameter_tree);
  initParam<float>(node, &params->integrate_color_rate_hz, parameter_tree);
  initParam<float>(node, &params->integrate_thermal_rate_hz, parameter_tree);
  initParam<float>(node, &params->integrate_lidar_rate_hz, parameter_tree);
  initParam<float>(node, &params->update_mesh_rate_hz, parameter_tree);
  initParam<float>(node, &params->update_esdf_rate_hz, parameter_tree);
  initParam<float>(node, &params->publish_layer_rate_hz, parameter_tree);
  initParam<float>(node, &params->publish_debug_vis_rate_hz, parameter_tree);
  initParam<float>(node, &params->decay_tsdf_rate_hz, parameter_tree);
  initParam<float>(node, &params->decay_dynamic_occupancy_rate_hz, parameter_tree);
  initParam<float>(node, &params->clear_map_outside_radius_rate_hz, parameter_tree);
  initParam<float>(node, &params->map_clearing_radius_m, parameter_tree);
  initParam<float>(node, &params->esdf_and_gradients_unobserved_value, parameter_tree);
}

void initializeFuserNodeParams(
  rclcpp::Node * node, FuserNodeParams * params,
  std::optional<nvblox::parameters::ParameterTreeNode *> parameter_tree)
{
  initializeBaseNodeParams(node, params, parameter_tree);
  initStringParam(node, &params->dataset_type_str, parameter_tree);
  params->dataset_type = dataset_type_from_string(params->dataset_type_str, node);
  initStringParam(node, &params->dataset_path, parameter_tree);
  initParam<int>(node, &params->number_of_frames_to_integrate, parameter_tree);
  initParam<bool>(node, &params->update_on_key, parameter_tree);
  initStringParam(node, &params->depth_topic, parameter_tree);
  initStringParam(node, &params->depth_camera_info_topic, parameter_tree);
  initStringParam(node, &params->color_topic, parameter_tree);
  initStringParam(node, &params->color_camera_info_topic, parameter_tree);
  initParam<float>(node, &params->tf_lead_time_s, parameter_tree);
}

}  // namespace nvblox
