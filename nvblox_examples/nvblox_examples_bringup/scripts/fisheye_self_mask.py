#!/usr/bin/env python3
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
Estimate a robot self-mask for a camera from a recording.

Parts of the robot that are rigidly attached to the camera (chassis, flippers, a parked arm,
markers) look the same in every image while the scene changes as the robot moves. The script
samples images over the recording, removes the brightness changes of the auto exposure (each
image is divided by its median), computes the per-pixel relative temporal variation
(standard deviation / mean) and marks pixels below a threshold as robot (0); everything else is
valid (255). Large uniform
regions (e.g. clear sky) can be masked too; there is no geometry there, so that costs nothing.
Check the result (--preview) and edit the PNG by hand if needed.

Example:
  fisheye_self_mask.py /path/to/bag --topic /athena/front_wideangle/image_raw/compressed \\
      --output front_wideangle_robot_mask.png --preview front_preview.jpg

Use the output as robot_mask_file of fisheye_camera_relay.py.
"""

import argparse

import cv2
import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import CompressedImage


def read_frames(bag, topic, reduction, num_samples, skip_start_s):
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=bag, storage_id=''),
                rosbag2_py.ConverterOptions('', ''))
    metadata = reader.get_metadata()
    count = next((t.message_count for t in metadata.topics_with_message_count
                  if t.topic_metadata.name == topic), 0)
    if count == 0:
        raise SystemExit(f'Topic {topic} not found in {bag}.')
    reader.set_filter(rosbag2_py.StorageFilter(topics=[topic]))
    flag = {1: cv2.IMREAD_GRAYSCALE, 2: cv2.IMREAD_REDUCED_GRAYSCALE_2,
            4: cv2.IMREAD_REDUCED_GRAYSCALE_4, 8: cv2.IMREAD_REDUCED_GRAYSCALE_8}[reduction]
    step = max(count // num_samples, 1)
    frames, color_frames, index, start = [], [], 0, None
    while reader.has_next():
        _, data, t = reader.read_next()
        start = start if start is not None else t
        index += 1
        if (t - start) * 1e-9 < skip_start_s or index % step:
            continue
        msg = deserialize_message(data, CompressedImage)
        buffer = np.frombuffer(msg.data, np.uint8)
        frames.append(cv2.imdecode(buffer, flag).astype(np.float32))
        if len(color_frames) < 1:
            color_frames.append(cv2.imdecode(buffer, flag | cv2.IMREAD_COLOR))
    return np.stack(frames), color_frames[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('bag')
    parser.add_argument('--topic', required=True, help='CompressedImage topic')
    parser.add_argument('--output', required=True, help='mask PNG (255 = valid, 0 = robot)')
    parser.add_argument('--reduction', type=int, default=4, choices=[1, 2, 4, 8])
    parser.add_argument('--samples', type=int, default=80, help='number of sampled images')
    parser.add_argument('--skip-start', type=float, default=0.0,
                        help='ignore the first seconds (robot standing still)')
    parser.add_argument('--variation-threshold', type=float, default=0.1,
                        help='pixels with a relative temporal variation (std / mean of the '
                        'exposure normalized images) below this are robot')
    parser.add_argument('--min-area', type=float, default=0.002,
                        help='drop robot regions smaller than this fraction of the image')
    parser.add_argument('--dilate', type=float, default=0.006,
                        help='grow the robot regions by this fraction of the image width')
    parser.add_argument('--preview', help='write a preview image (robot regions in red)')
    args = parser.parse_args()

    frames, color = read_frames(args.bag, args.topic, args.reduction, args.samples,
                                args.skip_start)
    # Remove the exposure changes: normalize each image by its median over the pixels that
    # are not black (outside a fisheye image circle).
    lit = frames.mean(axis=0) > 10.0
    for frame in frames:
        frame /= max(float(np.median(frame[lit])), 1.0)
    variation = frames.std(axis=0) / np.maximum(frames.mean(axis=0), 1e-3)
    robot = ((variation < args.variation_threshold) | ~lit).astype(np.uint8)
    # Clean up: close small gaps, drop small regions.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    robot = cv2.morphologyEx(robot, cv2.MORPH_OPEN, kernel)
    robot = cv2.morphologyEx(robot, cv2.MORPH_CLOSE, kernel)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(robot)
    min_area = args.min_area * robot.size
    keep = np.zeros(num, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    robot = keep[labels].astype(np.uint8)
    grow = int(round(args.dilate * robot.shape[1]))
    if grow > 0:
        robot = cv2.dilate(robot, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                            (2 * grow + 1, 2 * grow + 1)))
    mask = np.where(robot > 0, 0, 255).astype(np.uint8)
    cv2.imwrite(args.output, mask)
    print(f'{len(frames)} frames, {robot.mean() * 100:.1f} % of the image masked as robot '
          f'-> {args.output}')
    if args.preview:
        preview = color.copy()
        preview[robot > 0] = (0.5 * preview[robot > 0] + [0, 0, 127]).astype(np.uint8)
        cv2.imwrite(args.preview, preview)


if __name__ == '__main__':
    main()
