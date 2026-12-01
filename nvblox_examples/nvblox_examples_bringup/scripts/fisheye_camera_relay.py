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
Relay for double sphere (fisheye) cameras described by an ExtendedCameraInfo message.

nvblox reads double sphere cameras from a standard CameraInfo with
distortion_model = "double_sphere" and D = [xi, alpha]. This node converts a camera that
publishes
  - <image_topic>                   sensor_msgs/CompressedImage (JPEG/PNG), and
  - <extended_camera_info_topic>    extended_image_geometry_msgs/ExtendedCameraInfo
                                    (camera_model "ds", intrinsics [xi, alpha, fx, fy, cx, cy],
                                    image circle mask; usually published once)
into
  - ~/image          sensor_msgs/Image (rgb8), decoded at reduced size,
  - ~/camera_info    sensor_msgs/CameraInfo (double_sphere, intrinsics scaled to the image),
and writes the static validity mask for nvblox (static_image_mask_directory) as
<mask_directory>/<frame_id>.png: the image circle of the ExtendedCameraInfo mask (shrunk by
mask_erode_fraction to drop the dark rim), optionally combined with robot_mask_file
(mono8, any resolution, > 0 = valid, e.g. from fisheye_self_mask.py).

Parameters:
  image_topic, extended_camera_info_topic
  frame_id             frame of the output (default: frame_id of the ExtendedCameraInfo; the
                       image headers of some drivers are empty)
  reduction            1, 2, 4 or 8: decode at 1/reduction of the resolution (fast for JPEG)
  max_rate_hz          drop images to at most this rate (0: all)
  size_multiple        crop the decoded image (right/bottom) to a multiple of this; nvblox's
                       sphere tracing subsamples by 4 (default 8)
  mask_directory       where to write <frame_id>.png ('' = no mask)
  mask_threshold       ExtendedCameraInfo mask values >= this are valid (default 128)
  mask_erode_fraction  shrink the valid region by this fraction of the image width
  robot_mask_file      optional additional mask (> 0 = valid)
"""

import os

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, CompressedImage, Image

try:
    from extended_image_geometry_msgs.msg import ExtendedCameraInfo
except ImportError:  # pragma: no cover
    ExtendedCameraInfo = None

REDUCED_FLAGS = {1: cv2.IMREAD_COLOR, 2: cv2.IMREAD_REDUCED_COLOR_2,
                 4: cv2.IMREAD_REDUCED_COLOR_4, 8: cv2.IMREAD_REDUCED_COLOR_8}


class FisheyeCameraRelay(Node):

    def __init__(self):
        super().__init__('fisheye_camera_relay')
        if ExtendedCameraInfo is None:
            raise RuntimeError('extended_image_geometry_msgs is not available.')
        self.image_topic = self.declare_parameter('image_topic', 'image_raw/compressed').value
        info_topic = self.declare_parameter('extended_camera_info_topic',
                                            'extended_camera_info').value
        self.frame_id = self.declare_parameter('frame_id', '').value
        self.reduction = int(self.declare_parameter('reduction', 4).value)
        if self.reduction not in REDUCED_FLAGS:
            raise ValueError('reduction must be 1, 2, 4 or 8')
        self.max_rate_hz = float(self.declare_parameter('max_rate_hz', 0.0).value)
        self.size_multiple = int(self.declare_parameter('size_multiple', 8).value)
        self.mask_directory = self.declare_parameter('mask_directory', '').value
        self.mask_threshold = int(self.declare_parameter('mask_threshold', 128).value)
        self.mask_erode_fraction = float(
            self.declare_parameter('mask_erode_fraction', 0.01).value)
        self.robot_mask_file = self.declare_parameter('robot_mask_file', '').value

        self.info = None          # ExtendedCameraInfo
        self.camera_info = None   # output CameraInfo template (set on the first image)
        self.last_stamp_ns = None
        self.num_waiting = 0

        self.image_pub = self.create_publisher(Image, '~/image', 5)
        self.info_pub = self.create_publisher(CameraInfo, '~/camera_info', 5)
        self.create_subscription(ExtendedCameraInfo, info_topic, self.on_info, 1)
        self.create_subscription(CompressedImage, self.image_topic, self.on_image, 5)
        self.get_logger().info(
            f'Relaying {self.image_topic} with {info_topic} (reduction {self.reduction}).')

    def on_info(self, msg):
        if self.info is not None:
            return
        if msg.camera_model != 'ds' or len(msg.intrinsics) < 6:
            self.get_logger().error(
                f'Unsupported camera model "{msg.camera_model}" (expected "ds" with '
                '[xi, alpha, fx, fy, cx, cy]).')
            return
        self.info = msg
        if not self.frame_id:
            self.frame_id = msg.frame_id or msg.header.frame_id
        xi, alpha, fx, fy, cx, cy = msg.intrinsics[:6]
        self.get_logger().info(
            f'{msg.camera_name}: double sphere xi={xi:.4f} alpha={alpha:.4f} fx={fx:.1f} '
            f'fy={fy:.1f} cx={cx:.1f} cy={cy:.1f}, {msg.resolution[0]}x{msg.resolution[1]}, '
            f'frame {self.frame_id}')

    def make_camera_info(self, width, height):
        xi, alpha, fx, fy, cx, cy = self.info.intrinsics[:6]
        full_width, full_height = self.info.resolution[0], self.info.resolution[1]
        # Reduced decoding scales by 1/reduction (rounded up); the crop keeps the origin.
        scale = 1.0 / self.reduction
        info = CameraInfo()
        info.header.frame_id = self.frame_id
        info.width, info.height = width, height
        info.distortion_model = 'double_sphere'
        info.d = [float(xi), float(alpha)]
        # Pixel centers: u_reduced + 0.5 = (u_full + 0.5) * scale.
        fx_s, fy_s = fx * scale, fy * scale
        cx_s = (cx + 0.5) * scale - 0.5
        cy_s = (cy + 0.5) * scale - 0.5
        info.k = [fx_s, 0.0, cx_s, 0.0, fy_s, cy_s, 0.0, 0.0, 1.0]
        info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        info.p = [fx_s, 0.0, cx_s, 0.0, 0.0, fy_s, cy_s, 0.0, 0.0, 0.0, 1.0, 0.0]
        self.get_logger().info(
            f'Output {width}x{height} (from {full_width}x{full_height}).')
        if self.mask_directory:
            self.write_mask(width, height)
        return info

    def write_mask(self, width, height):
        mask_msg = self.info.mask
        if mask_msg.width > 0 and mask_msg.height > 0:
            full = np.frombuffer(bytes(mask_msg.data), np.uint8).reshape(
                mask_msg.height, mask_msg.step)[:, :mask_msg.width]
            valid = (full >= self.mask_threshold).astype(np.uint8) * 255
        else:
            valid = np.full((self.info.resolution[1], self.info.resolution[0]), 255, np.uint8)
        valid = cv2.resize(valid, (valid.shape[1] // self.reduction,
                                   valid.shape[0] // self.reduction),
                           interpolation=cv2.INTER_AREA)
        valid = np.where(valid >= 255, 255, 0).astype(np.uint8)
        erode_px = int(round(self.mask_erode_fraction * valid.shape[1]))
        if erode_px > 0:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                               (2 * erode_px + 1, 2 * erode_px + 1))
            valid = cv2.erode(valid, kernel)
        if self.robot_mask_file:
            robot = cv2.imread(self.robot_mask_file, cv2.IMREAD_GRAYSCALE)
            if robot is None:
                self.get_logger().error(f'Could not read robot mask {self.robot_mask_file}')
            else:
                robot = cv2.resize(robot, (valid.shape[1], valid.shape[0]),
                                   interpolation=cv2.INTER_NEAREST)
                valid = np.where(robot > 0, valid, 0).astype(np.uint8)
        mask = np.zeros((height, width), np.uint8)
        h, w = min(height, valid.shape[0]), min(width, valid.shape[1])
        mask[:h, :w] = valid[:h, :w]
        os.makedirs(self.mask_directory, exist_ok=True)
        path = os.path.join(self.mask_directory, self.frame_id.replace('/', '_') + '.png')
        cv2.imwrite(path, mask)
        self.get_logger().info(
            f'Wrote mask {path} ({(mask > 0).mean() * 100:.0f} % valid).')

    def on_image(self, msg):
        if self.info is None:
            self.num_waiting += 1
            if self.num_waiting % 30 == 1:
                self.get_logger().warning('Waiting for the extended camera info.')
            return
        stamp_ns = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        if (self.max_rate_hz > 0 and self.last_stamp_ns is not None and
                stamp_ns - self.last_stamp_ns < 1e9 / self.max_rate_hz):
            return
        image = cv2.imdecode(np.frombuffer(msg.data, np.uint8), REDUCED_FLAGS[self.reduction])
        if image is None:
            self.get_logger().warning('Could not decode an image.')
            return
        self.last_stamp_ns = stamp_ns
        m = max(self.size_multiple, 1)
        height, width = image.shape[0] // m * m, image.shape[1] // m * m
        image = cv2.cvtColor(image[:height, :width], cv2.COLOR_BGR2RGB)
        if self.camera_info is None:
            self.camera_info = self.make_camera_info(width, height)

        out = Image()
        out.header.stamp = msg.header.stamp
        out.header.frame_id = self.frame_id
        out.height, out.width = height, width
        out.encoding = 'rgb8'
        out.step = width * 3
        out.data = np.ascontiguousarray(image).tobytes()
        self.camera_info.header.stamp = msg.header.stamp
        self.image_pub.publish(out)
        self.info_pub.publish(self.camera_info)


def main():
    rclpy.init()
    node = FisheyeCameraRelay()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
