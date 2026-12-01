// Copyright 2026 TU Darmstadt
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

#include "nvblox_ros/keyframe_recorder.hpp"

#include <chrono>
#include <cmath>
#include <ctime>
#include <iomanip>
#include <optional>
#include <sstream>

namespace nvblox
{
namespace
{

constexpr size_t kMaxQueuedKeyframes = 64;

std::string defaultDirectory()
{
  const std::time_t now = std::time(nullptr);
  std::stringstream stream;
  stream << "/tmp/nvblox_keyframes/" << std::put_time(std::localtime(&now), "%Y%m%d_%H%M%S");
  return stream.str();
}

}  // namespace

KeyframeRecorder::KeyframeRecorder(
  const KeyframeRecorderParams & params,
  const rclcpp::Logger & logger)
: params_(params),
  logger_(logger),
  directory_(params.directory.empty() ? defaultDirectory() : params.directory)
{
  writer_ = std::make_unique<KeyframeWriter>(directory_);
  num_recorded_ = static_cast<int>(writer_->size());
  RCLCPP_INFO_STREAM(
    logger_, "Recording keyframes for post coloring to " << directory_ <<
      (num_recorded_ > 0 ? " (appending to " + std::to_string(num_recorded_) + " keyframes)" :
      ""));
  worker_ = std::thread(&KeyframeRecorder::writerLoop, this);
}

KeyframeRecorder::~KeyframeRecorder()
{
  flush();
  {
    std::lock_guard<std::mutex> lock(mutex_);
    stop_ = true;
  }
  queue_condition_.notify_all();
  worker_.join();
}

void KeyframeRecorder::maybeRecord(
  const ColorImage & image, const Transform & T_L_C, const CameraModel & camera, int64_t stamp_ns,
  const std::string & frame_id, const CudaStream & cuda_stream, const MonoImage * mask)
{
  if (params_.record_color) {
    maybeRecordImpl(
      image, KeyframeModality::kColor, T_L_C, camera, stamp_ns, frame_id, cuda_stream, mask);
  }
}

void KeyframeRecorder::maybeRecord(
  const ThermalImage & image, const Transform & T_L_C, const CameraModel & camera,
  int64_t stamp_ns,
  const std::string & frame_id, const CudaStream & cuda_stream)
{
  if (params_.record_thermal) {
    maybeRecordImpl(
      image, KeyframeModality::kThermal, T_L_C, camera, stamp_ns, frame_id, cuda_stream,
      nullptr);
  }
}

template<typename ImageType>
void KeyframeRecorder::maybeRecordImpl(
  const ImageType & image, KeyframeModality modality, const Transform & T_L_C,
  const CameraModel & camera, int64_t stamp_ns, const std::string & frame_id,
  const CudaStream & cuda_stream, const MonoImage * mask)
{
  const std::string key = toString(modality) + "/" + frame_id;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (num_recorded_ >= params_.max_keyframes) {
      if (!budget_warning_printed_) {
        RCLCPP_WARN_STREAM(
          logger_, "Keyframe budget of " << params_.max_keyframes <<
            " reached, not recording more keyframes.");
        budget_warning_printed_ = true;
      }
      return;
    }
    // Pose novelty with respect to the last keyframe of this camera and modality.
    const auto last = last_keyframe_poses_.find(key);
    if (last != last_keyframe_poses_.end()) {
      const Transform T_last_current = last->second.inverse() * T_L_C;
      const float translation = T_last_current.translation().norm();
      const float rotation_deg =
        Eigen::AngleAxisf(T_last_current.rotation()).angle() * 180.0F / static_cast<float>(M_PI);
      if (translation < params_.min_translation_m && rotation_deg < params_.min_rotation_deg) {
        return;
      }
    }
    if (queue_.size() >= kMaxQueuedKeyframes) {
      RCLCPP_WARN_THROTTLE(
        logger_, *rclcpp::Clock::make_shared(RCL_STEADY_TIME), 5000,
        "Keyframe writer is falling behind, dropping keyframes.");
      return;
    }
    last_keyframe_poses_[key] = T_L_C;
    num_recorded_++;
  }

  // Copy to the host here (the caller reuses its device image); the disk write happens in the
  // worker thread.
  ImageType host_image(MemoryType::kHost);
  host_image.copyFromAsync(image.rows(), image.cols(), image.dataConstPtr(), cuda_stream);
  std::optional<MonoImage> host_mask;
  if (mask != nullptr) {
    host_mask.emplace(MemoryType::kHost);
    host_mask->copyFromAsync(mask->rows(), mask->cols(), mask->dataConstPtr(), cuda_stream);
  }
  cuda_stream.synchronize();

  Keyframe keyframe;
  keyframe.stamp_ns = stamp_ns;
  keyframe.frame_id = frame_id;
  keyframe.modality = modality;
  keyframe.T_L_C = T_L_C;
  keyframe.camera = camera;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    queue_.push_back(Job{keyframe, HostImage(std::move(host_image)), std::move(host_mask)});
  }
  queue_condition_.notify_one();
}

void KeyframeRecorder::recordMask(const std::string & frame_id, const MonoImage & mask)
{
  if (!writer_->writeMask(frame_id, mask)) {
    RCLCPP_WARN_STREAM(logger_, "Failed to write the mask of " << frame_id << " to " << directory_);
  }
}

void KeyframeRecorder::writerLoop()
{
  while (true) {
    // Images have no default constructor.
    std::optional<Job> job;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      queue_condition_.wait(lock, [this] {return stop_ || !queue_.empty();});
      if (queue_.empty()) {
        return;  // stop_ and nothing left to write
      }
      job.emplace(std::move(queue_.front()));
      queue_.pop_front();
      writing_ = true;
    }
    const bool success = std::visit(
      [&](const auto & image) {
        return writer_->write(
          job->keyframe, image, job->mask.has_value() ? &job->mask.value() : nullptr);
      }, job->image);
    if (!success) {
      RCLCPP_WARN_STREAM(logger_, "Failed to write keyframe to " << directory_);
    }
    {
      std::lock_guard<std::mutex> lock(mutex_);
      writing_ = false;
    }
    idle_condition_.notify_all();
  }
}

void KeyframeRecorder::flush()
{
  std::unique_lock<std::mutex> lock(mutex_);
  idle_condition_.wait(lock, [this] {return queue_.empty() && !writing_;});
}

int KeyframeRecorder::numRecorded() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return num_recorded_;
}

}  // namespace nvblox
