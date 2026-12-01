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

#ifndef NVBLOX_ROS__KEYFRAME_RECORDER_HPP_
#define NVBLOX_ROS__KEYFRAME_RECORDER_HPP_

#include <nvblox/post_coloring/keyframe_store.h>

#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <variant>

#include <rclcpp/rclcpp.hpp>

namespace nvblox
{

struct KeyframeRecorderParams
{
  /// Directory for the keyframes. Empty: /tmp/nvblox_keyframes/<date_time>.
  std::string directory;
  /// A camera image becomes a keyframe if the camera moved at least this far or rotated at least
  /// this much since the last keyframe of the same camera and modality.
  float min_translation_m = 0.2F;
  float min_rotation_deg = 10.0F;
  /// Recording stops (with a warning) after this many keyframes.
  int max_keyframes = 5000;
  bool record_color = true;
  bool record_thermal = true;
};

/// Records camera keyframes (image, pose, intrinsics) for post coloring.
///
/// Selection is cheap and happens in the caller's thread; the images are copied to the host and
/// written to disk by a worker thread (see nvblox::KeyframeWriter for the layout), so the
/// integration is not blocked by disk I/O. If the writer falls behind, keyframes are dropped
/// with a warning.
class KeyframeRecorder
{
public:
  KeyframeRecorder(const KeyframeRecorderParams & params, const rclcpp::Logger & logger);
  ~KeyframeRecorder();

  KeyframeRecorder(const KeyframeRecorder &) = delete;
  KeyframeRecorder & operator=(const KeyframeRecorder &) = delete;

  /// Record the image as keyframe if the camera moved enough (see KeyframeRecorderParams).
  /// @param mask Optional validity mask of this image (e.g. a robot self mask), stored with
  ///   the keyframe.
  void maybeRecord(
    const ColorImage & image, const Transform & T_L_C, const CameraModel & camera,
    int64_t stamp_ns, const std::string & frame_id, const CudaStream & cuda_stream,
    const MonoImage * mask = nullptr);
  void maybeRecord(
    const ThermalImage & image, const Transform & T_L_C, const CameraModel & camera,
    int64_t stamp_ns, const std::string & frame_id, const CudaStream & cuda_stream);

  /// Store the static validity mask of a camera with the keyframes (once per frame_id).
  void recordMask(const std::string & frame_id, const MonoImage & mask);

  /// Wait until all queued keyframes are written.
  void flush();

  const std::string & directory() const {return directory_;}
  /// Number of keyframes recorded (queued or written).
  int numRecorded() const;

private:
  using HostImage = std::variant<ColorImage, ThermalImage>;
  struct Job
  {
    Keyframe keyframe;
    HostImage image;
    std::optional<MonoImage> mask;
  };

  template<typename ImageType>
  void maybeRecordImpl(
    const ImageType & image, KeyframeModality modality, const Transform & T_L_C,
    const CameraModel & camera, int64_t stamp_ns, const std::string & frame_id,
    const CudaStream & cuda_stream, const MonoImage * mask);
  void writerLoop();

  KeyframeRecorderParams params_;
  rclcpp::Logger logger_;
  std::string directory_;
  std::unique_ptr<KeyframeWriter> writer_;

  // Last keyframe pose per camera frame and modality.
  std::unordered_map<std::string, Transform> last_keyframe_poses_;
  int num_recorded_ = 0;
  bool budget_warning_printed_ = false;

  mutable std::mutex mutex_;
  std::condition_variable queue_condition_;
  std::condition_variable idle_condition_;
  std::deque<Job> queue_;
  bool writing_ = false;
  bool stop_ = false;
  std::thread worker_;
};

}  // namespace nvblox

#endif  // NVBLOX_ROS__KEYFRAME_RECORDER_HPP_
