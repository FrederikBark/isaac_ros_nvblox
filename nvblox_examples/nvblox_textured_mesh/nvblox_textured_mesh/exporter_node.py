# SPDX-FileCopyrightText: Copyright 2026 TU Darmstadt
# SPDX-License-Identifier: Apache-2.0
"""ROS 2 node: exports the nvblox map as a simplified, textured mesh in chunks, on request.

Interfaces (relative to the node):
  ~/export  std_srvs/Trigger   start an export (returns at once; false if one is running)
  ~/resync  std_srvs/Trigger   republish all current chunks and the index
  ~/chunks  nvblox_msgs/TexturedMeshChunk   new / changed / removed chunks (reliable, transient_local)
  ~/index   nvblox_msgs/TexturedMeshIndex   all chunk keys + versions (latched), after the chunks
  ~/status  std_msgs/String    latched JSON: state, step, timing, counts

An export: nvblox's ~/save_ply writes the current mesh, the pipeline (pipeline.py, a separate process
in its own Python environment, see the parameter python) simplifies, chunks, unwraps and bakes the
texture from the keyframes nvblox records (keyframes.enable), then the changed chunks are published.
Chunk versions are content hashes: unchanged chunks are not sent again.

Keyframes (the camera images the texture is baked from), parameter keyframe_source:
  live    recorded by this node from the camera topics (cameras: list of names, each with
          <name>.image_topic, <name>.info_topic, <name>.compressed, <name>.frame_id), poses from tf
          in the global frame; kept as JPEG per keyframe_storage (memory | memory+disk | disk, see
          keyframe_recorder.py) and handed to the pipeline through a pipe (no file system needed);
          ~/save_keyframes (nvblox_msgs/FilePath) writes them in nvblox's keyframe format for later
  nvblox  nvblox's own keyframe directory (keyframes.enable / keyframes.directory, or keyframes_dir)

With the parameter export_dir the node publishes an existing export (pipeline output directory)
at start and on ~/resync, without nvblox: a test source for receivers.
"""

import array
import json
import os
import shutil
import subprocess
import threading
import time

import collections

import numpy as np
import rclpy
from nvblox_msgs.msg import TexturedMeshChunk, TexturedMeshIndex
from nvblox_msgs.srv import FilePath
from rcl_interfaces.srv import GetParameters
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.duration import Duration
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformListener

from nvblox_textured_mesh.keyframe_recorder import KeyframeRecorder, quat_to_rot

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     reliability=ReliabilityPolicy.RELIABLE)


def image_to_rgb(msg):
    """sensor_msgs/Image (rgb8, bgr8, rgba8, bgra8, mono8) -> RGB uint8 array."""
    import cv2
    channels = {'rgb8': 3, 'bgr8': 3, 'rgba8': 4, 'bgra8': 4, 'mono8': 1}.get(msg.encoding)
    if channels is None:
        return None
    a = np.frombuffer(bytes(msg.data), np.uint8).reshape(msg.height, msg.step)[:, :msg.width * channels]
    a = a.reshape(msg.height, msg.width, channels)
    if msg.encoding == 'rgb8':
        return a
    if msg.encoding == 'bgr8':
        return a[:, :, ::-1]
    if msg.encoding == 'rgba8':
        return a[:, :, :3]
    if msg.encoding == 'bgra8':
        return a[:, :, 2::-1]
    return cv2.cvtColor(a[:, :, 0], cv2.COLOR_GRAY2RGB)


def as_array(code, values, dtype):
    out = array.array(code)
    out.frombytes(np.ascontiguousarray(values, dtype=dtype).tobytes())
    return out


class TexturedMeshExporter(Node):

    def __init__(self):
        super().__init__('textured_mesh_exporter')
        p = self.declare_parameter
        self.nvblox_node = p('nvblox_node', '/nvblox_node').value
        self.mesh_file = p('mesh_file', '').value            # instead of calling save_ply
        self.keyframes_dir = p('keyframes_dir', '').value    # empty: nvblox's keyframes.directory
        self.frame_id = p('frame_id', '').value              # empty: nvblox's global_frame
        self.export_dir = p('export_dir', '').value          # publish an existing export
        self.work_root = os.path.expanduser(
            p('work_dir', '~/.ros/nvblox_textured_mesh').value)
        self.python = os.path.expanduser(
            p('python', '~/ISAAC_ROS_WS/venvs/sam/bin/python').value)
        self.pipeline_args = dict(
            chunk_size=p('chunk_size', 8.0).value, keep=p('keep', 0.1).value,
            texel_size=p('texel_size', 0.02).value, smoothing_steps=p('smoothing_steps', 3).value,
            min_component=p('min_component', 0.25).value, jpeg_quality=p('jpeg_quality', 85).value,
            gpu_gb=p('gpu_gb', 3.0).value, workers=p('workers', 6).value,
            mode=p('mode', 'global').value, margin=p('margin', 0.5).value,
            smoothing=p('smoothing', 'gpu').value)
        self.write_glb = p('write_glb', False).value
        # incremental: start from the last export, rebuild only chunks whose part of the nvblox
        # mesh changed and re-texture chunks seen by new keyframes (~/export_full: everything)
        self.incremental = bool(p('incremental', True).value)
        self.incremental_args = dict(
            change_tolerance=p('change_tolerance', 0.02).value,
            change_min_vertices=p('change_min_vertices', 20).value,
            change_margin=p('change_margin', 1.0).value,
            update_distance=p('update_distance', 15.0).value)
        self.force_full = False
        # Interval mode: an export is due export_interval s after the END of the last export
        # (automatic, ~/export or failed; at first: after node start), 0 = only on request. With
        # export_on_new_keyframes, only if new keyframes arrived since the last export (a robot
        # standing still costs no GPU time). Nothing is queued: while an export runs, ~/export
        # returns success=false and the interval check skips. Unchanged chunks keep their
        # version, so receivers only get what changed. ~/status shows next_export_in while idle.
        self.keyframe_source = p('keyframe_source', 'live').value      # live | nvblox
        self.export_interval = float(p('export_interval', 0.0).value)
        self.export_on_new_keyframes = bool(p('export_on_new_keyframes', True).value)
        self.last_keyframe_count = -1
        depth = p('chunks_qos_depth', 64).value
        self.recorder = None
        if self.keyframe_source == 'live':
            self.recorder = KeyframeRecorder(
                storage=p('keyframe_storage', 'memory').value,
                directory=p('keyframe_directory', '').value,
                memory_budget_mb=p('keyframe_memory_budget_mb', 2000.0).value,
                min_translation_m=p('keyframe_min_translation_m', 0.2).value,
                min_rotation_deg=p('keyframe_min_rotation_deg', 10.0).value,
                jpeg_quality=p('keyframe_jpeg_quality', 90).value,
                mask_directory=p('mask_directory', '').value, logger=self.get_logger())
            # Images wait up to tf_wait s for their transform (localization can lag the sensor
            # stamps by many seconds). They wait as JPEG (raw images are encoded on arrival), at
            # most max_pending_images per camera.
            self.tf_wait = p('tf_wait', 1.0).value
            self.max_pending = int(p('max_pending_images', 150).value)
            self.jpeg_quality = int(self.get_parameter('keyframe_jpeg_quality').value)
            # SENSOR_DATA (best effort, connects to any publisher; large raw images can get lost
            # when a fragment is lost), RELIABLE (needs a reliable publisher), SYSTEM_DEFAULT
            qos_name = p('input_qos', 'SENSOR_DATA').value.upper()
            self.input_qos = {'SENSOR_DATA': qos_profile_sensor_data,
                              'RELIABLE': QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE),
                              'SYSTEM_DEFAULT': QoSProfile(depth=5)}[qos_name]
            self.counts = collections.Counter()
            self.mask_lock = threading.Lock()
            self.cameras = {}
            for name in p('cameras', ['']).value:
                if not name:
                    continue
                self.cameras[name] = dict(
                    image_topic=p(f'{name}.image_topic', '').value,
                    info_topic=p(f'{name}.info_topic', '').value,
                    compressed=p(f'{name}.compressed', False).value,
                    frame_id=p(f'{name}.frame_id', '').value, info=None,
                    # per-image validity mask (e.g. the robot self filter, > 0 = valid), paired
                    # with the image by stamp; images wait for it like for their tf
                    mask_topic=p(f'{name}.mask_topic', '').value,
                    masks=collections.OrderedDict(), static=None,
                    pending=collections.deque(maxlen=self.max_pending))

        chunk_qos = QoSProfile(depth=depth, history=HistoryPolicy.KEEP_LAST,
                               durability=DurabilityPolicy.TRANSIENT_LOCAL,
                               reliability=ReliabilityPolicy.RELIABLE)
        self.chunk_pub = self.create_publisher(TexturedMeshChunk, '~/chunks', chunk_qos)
        self.index_pub = self.create_publisher(TexturedMeshIndex, '~/index', LATCHED)
        self.status_pub = self.create_publisher(String, '~/status', LATCHED)
        cb = ReentrantCallbackGroup()
        if self.recorder is not None:
            self.tf_buffer = Buffer(cache_time=Duration(seconds=30.0))
            self.tf_listener = TransformListener(self.tf_buffer, self)
            for name, cam in self.cameras.items():
                # best effort: connects to best-effort and reliable publishers
                self.create_subscription(CameraInfo, cam['info_topic'],
                                         lambda m, c=cam: self.on_info(c, m), self.input_qos)
                kind = CompressedImage if cam['compressed'] else Image
                self.create_subscription(kind, cam['image_topic'],
                                         lambda m, c=cam: self.on_image(c, m), self.input_qos)
                if cam['mask_topic']:
                    self.create_subscription(Image, cam['mask_topic'],
                                             lambda m, c=cam: self.on_mask(c, m), self.input_qos)
            self.create_timer(0.1, self.process_images, callback_group=cb)
            self.create_service(FilePath, '~/save_keyframes', self.on_save_keyframes, callback_group=cb)
            self.create_timer(5.0, lambda: self.set_status(
                keyframes=dict(self.recorder.stats(), **{f'images_{k}': v for k, v in self.counts.items()})))
            if not self.cameras:
                self.get_logger().warning('keyframe_source live, but no cameras configured')
        self.create_service(Trigger, '~/export', self.on_export, callback_group=cb)
        self.create_service(Trigger, '~/export_full', self.on_export_full, callback_group=cb)
        self.create_service(Trigger, '~/resync', self.on_resync, callback_group=cb)
        self.save_ply = self.create_client(FilePath, f'{self.nvblox_node}/save_ply', callback_group=cb)
        self.get_params = self.create_client(GetParameters, f'{self.nvblox_node}/get_parameters',
                                             callback_group=cb)

        self.lock = threading.Lock()
        self.running = False
        self.export_id = 0
        self.current = {}      # key -> (version, export directory)
        self.current_dir = None
        self.publish_lock = threading.Lock()
        self.status = dict(state='idle')
        self.export_keys = set()     # status keys set by the pipeline; cleared when an export starts
        self.set_status(state='idle')
        self.last_export_end = time.monotonic()
        self.shown_countdown = None
        if self.export_interval > 0:
            self.create_timer(1.0, self.on_interval, callback_group=cb)
        if self.export_dir:
            self.adopt(os.path.expanduser(self.export_dir))

    # ------------------------------------------------------------------------------ status
    def set_status(self, **kw):
        if kw.get('state') == 'running':
            self.status.pop('next_export_in', None)
            self.status.pop('waiting_for', None)
        self.status.update({k: v for k, v in kw.items() if v is not None})
        for k, v in kw.items():
            if v is None:
                self.status.pop(k, None)
        self.status_pub.publish(String(data=json.dumps(self.status)))

    # ----------------------------------------------------------------------- live keyframes
    def on_info(self, cam, msg):
        model = 'double_sphere' if msg.distortion_model == 'double_sphere' else 'pinhole'
        cam['info'] = dict(width=msg.width, height=msg.height, fu=msg.k[0], fv=msg.k[4], cu=msg.k[2],
                           cv=msg.k[5], model=model,
                           xi=float(msg.d[0]) if model == 'double_sphere' else 0.0,
                           alpha=float(msg.d[1]) if model == 'double_sphere' else 0.0)
        if not cam['frame_id']:
            cam['frame_id'] = msg.header.frame_id

    def on_image(self, cam, msg):
        """Queue an image (as JPEG) until its transform is available."""
        import cv2
        self.counts['received'] += 1
        if cam['info'] is None:
            self.counts['no_info'] += 1
            return
        if isinstance(msg, CompressedImage):
            jpeg = bytes(msg.data)
        else:
            rgb = image_to_rgb(msg)
            if rgb is None:
                self.counts['unsupported_encoding'] += 1
                return
            ok, enc = cv2.imencode('.jpg', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                                   [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
            if not ok:
                return
            jpeg = enc.tobytes()
        if len(cam['pending']) == cam['pending'].maxlen:
            self.counts['queue_full'] += 1   # the oldest waiting image is dropped
        cam['pending'].append((Time.from_msg(msg.header.stamp), cam['frame_id'] or msg.header.frame_id,
                               dict(cam['info']), jpeg))

    def on_mask(self, cam, msg):
        """Keep a per-image mask (as PNG) until its image is processed."""
        import cv2
        if msg.encoding not in ('mono8', '8UC1'):
            self.counts['mask_unsupported_encoding'] += 1
            return
        a = np.frombuffer(bytes(msg.data), np.uint8).reshape(msg.height, msg.step)[:, :msg.width]
        ok, enc = cv2.imencode('.png', a)
        if not ok:
            return
        with self.mask_lock:
            cam['masks'][Time.from_msg(msg.header.stamp).nanoseconds] = enc.tobytes()
            while len(cam['masks']) > 2 * self.max_pending:
                cam['masks'].popitem(last=False)

    def find_mask(self, cam, stamp_ns, tolerance_ns=5_000_000):
        """PNG of the per-image mask with the stamp closest to stamp_ns (within 5 ms), or None."""
        with self.mask_lock:
            masks = cam['masks']
            if stamp_ns in masks:
                return masks[stamp_ns]
            best = min(masks, key=lambda s: abs(s - stamp_ns), default=None)
            return masks[best] if best is not None and abs(best - stamp_ns) <= tolerance_ns else None

    def combined_mask(self, cam, child, mask_png):
        """Per-image mask AND the camera's static mask (mask_directory), as PNG."""
        import cv2
        m = cv2.imdecode(np.frombuffer(mask_png, np.uint8), cv2.IMREAD_GRAYSCALE)
        if cam['static'] is None:
            self.recorder.load_mask(child)
            data = self.recorder.masks.get(child)
            cam['static'] = (cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
                             if data else False)
        valid = m > 0
        if cam['static'] is not False:
            st = cam['static']
            if st.shape != m.shape:
                st = cv2.resize(st, (m.shape[1], m.shape[0]), interpolation=cv2.INTER_NEAREST)
            valid &= st > 0
        ok, enc = cv2.imencode('.png', valid.astype(np.uint8) * 255)
        return enc.tobytes() if ok else None

    def global_frame(self):
        if not self.frame_id:
            if time.monotonic() - getattr(self, '_frame_try', -1e9) < 5.0:
                return ''
            self._frame_try = time.monotonic()
            try:
                self.frame_id = self.nvblox_param('global_frame')
                self.get_logger().info(f'global frame {self.frame_id} (from {self.nvblox_node})')
            except Exception:  # noqa: BLE001  (nvblox not up yet)
                return ''
        return self.frame_id

    def process_images(self):
        frame = self.global_frame()
        now = self.get_clock().now()
        for cam in self.cameras.values():
            while cam['pending']:
                stamp, child, info, jpeg = cam['pending'][0]
                if not frame or not child:
                    break
                if not self.tf_buffer.can_transform(frame, child, stamp):
                    if (now - stamp).nanoseconds * 1e-9 < self.tf_wait:
                        break                       # localization lags: try again later
                    cam['pending'].popleft()        # too old
                    self.counts['no_tf'] += 1
                    continue
                mask_png = None
                if cam['mask_topic']:
                    mask_png = self.find_mask(cam, stamp.nanoseconds)
                    if mask_png is None:
                        if (now - stamp).nanoseconds * 1e-9 < self.tf_wait:
                            break                   # the self filter lags: wait like for the tf
                        cam['pending'].popleft()    # no mask: dropped (would texture the robot)
                        self.counts['no_mask'] += 1
                        continue
                cam['pending'].popleft()
                tr = self.tf_buffer.lookup_transform(frame, child, stamp).transform
                R = quat_to_rot(tr.rotation.x, tr.rotation.y, tr.rotation.z, tr.rotation.w)
                t = np.array([tr.translation.x, tr.translation.y, tr.translation.z])
                if not self.recorder.wants(child, R, t):
                    self.counts['not_selected'] += 1
                    continue
                self.counts['recorded'] += 1
                if mask_png is not None:
                    mask_png = self.combined_mask(cam, child, mask_png)
                self.recorder.add(stamp.nanoseconds, child, info, R, t, jpeg=jpeg, mask_png=mask_png)

    def on_save_keyframes(self, request, response):
        try:
            n = self.recorder.save(request.file_path)
            self.get_logger().info(f'Saved {n} keyframes to {request.file_path}')
            response.success = n > 0
        except Exception as e:  # noqa: BLE001
            self.get_logger().error(f'save_keyframes failed: {e}')
            response.success = False
        return response

    # ---------------------------------------------------------------------------- services
    def on_export_full(self, request, response):
        return self.on_export(request, response, full=True)

    def on_export(self, request, response, full=False):
        with self.lock:
            if self.running:
                response.success, response.message = False, 'an export is already running'
                return response
            if self.recorder is not None and self.recorder.stats()['keyframes'] == 0:
                response.success = False
                response.message = 'no keyframes recorded yet (see ~/status keyframes)'
                return response
            self.running = True
            self.force_full = full
        threading.Thread(target=self.export, daemon=True).start()
        response.success, response.message = True, 'export started, progress on ~/status'
        return response

    def on_resync(self, request, response):
        if self.current_dir is None:
            response.success, response.message = False, 'no export yet'
            return response
        n = self.publish(self.current_dir, resend_all=True)
        response.success, response.message = True, f'republished {n} chunks'
        return response

    def keyframes_directory(self):
        return os.path.expanduser(self.keyframes_dir) or self.nvblox_param('keyframes.directory')

    def current_keyframe_count(self):
        if self.recorder is not None:
            return self.recorder.next_id
        return self.keyframe_count(self.keyframes_directory())

    def keyframe_count(self, directory):
        try:
            with open(os.path.join(directory, 'keyframes.csv')) as fh:
                return sum(1 for _ in fh) - 1
        except OSError:
            return -1

    def show_countdown(self, seconds, waiting_for=None):
        value = (seconds, waiting_for)
        if value != self.shown_countdown:      # publish only when the displayed value changes
            self.shown_countdown = value
            self.set_status(next_export_in=seconds, waiting_for=waiting_for)

    def on_interval(self):
        with self.lock:
            if self.running:
                return                          # never queued: the next one counts from its end
        remaining = self.export_interval - (time.monotonic() - self.last_export_end)
        if remaining > 0:
            self.show_countdown(int(np.ceil(remaining)))
            return
        if self.export_on_new_keyframes:
            try:
                count = self.current_keyframe_count()
            except Exception as e:  # noqa: BLE001  (nvblox not reachable)
                self.get_logger().warning(f'interval export skipped: {e}', throttle_duration_sec=60.0)
                self.show_countdown(0, 'keyframe source')
                return
            if count <= 0 or count == self.last_keyframe_count:
                self.show_countdown(0, 'new keyframes')
                return
        with self.lock:
            if self.running:
                return
            self.running = True
        threading.Thread(target=self.export, daemon=True).start()

    # ------------------------------------------------------------------------------ export
    def call(self, client, request, timeout):
        if not client.wait_for_service(timeout_sec=5.0):
            raise RuntimeError(f'service {client.srv_name} not available')
        future = client.call_async(request)
        t0 = time.monotonic()
        while not future.done():
            if time.monotonic() - t0 > timeout:
                raise RuntimeError(f'service {client.srv_name} timed out')
            time.sleep(0.05)
        return future.result()

    def nvblox_param(self, name):
        req = GetParameters.Request(names=[name])
        res = self.call(self.get_params, req, 10.0)
        return res.values[0].string_value if res.values else ''

    def export(self):
        t0 = time.monotonic()
        try:
            self.export_id += 1
            # per-export keys of the last export (pipeline progress, counts) must not leak into this one
            for k in self.export_keys | {'changed', 'seconds', 'done', 'of'}:
                self.status.pop(k, None)
            self.export_keys = set()
            self.set_status(state='running', export_id=self.export_id, step='start')
            os.makedirs(self.work_root, exist_ok=True)
            out = os.path.join(self.work_root, f'export_{self.export_id}')
            shutil.rmtree(out, ignore_errors=True)
            # mesh
            mesh = os.path.expanduser(self.mesh_file)
            if not mesh:
                mesh = os.path.join(self.work_root, f'source_{self.export_id}.ply')
                self.set_status(state='running', export_id=self.export_id, step='save_ply')
                res = self.call(self.save_ply, FilePath.Request(file_path=mesh), 300.0)
                if not res.success or not os.path.exists(mesh):
                    raise RuntimeError(f'{self.nvblox_node}/save_ply failed')
            if self.recorder is not None:
                if self.recorder.stats()['keyframes'] == 0:
                    raise RuntimeError('no keyframes recorded yet (check cameras, tf and frame_id)')
                keyframes = '-'
                self.last_keyframe_count = self.recorder.next_id
            else:
                keyframes = self.keyframes_directory()
                if not keyframes or not os.path.exists(os.path.join(keyframes, 'keyframes.csv')):
                    raise RuntimeError('no keyframes: enable keyframes.enable in nvblox and set '
                                       'keyframes.directory (or this node\'s keyframes_dir)')
                self.last_keyframe_count = self.keyframe_count(keyframes)
            if not self.frame_id:
                self.frame_id = self.nvblox_param('global_frame') if not self.mesh_file else ''
            if not self.frame_id:
                raise RuntimeError('frame_id unknown: set the parameter frame_id (with mesh_file)')
            # pipeline (separate process, own Python environment)
            cmd = [self.python, '-m', 'nvblox_textured_mesh.pipeline', '--mesh', mesh,
                   '--keyframes', keyframes, '--out', out]
            cmd += ['--frame_id', self.frame_id]
            for k, v in self.pipeline_args.items():
                cmd += [f'--{k}', str(v)]
            if self.incremental and not self.force_full and self.current_dir:
                cmd += ['--previous', self.current_dir]
                for k, v in self.incremental_args.items():
                    cmd += [f'--{k}', str(v)]
            self.force_full = False
            if self.write_glb:
                cmd.append('--glb')
            env = dict(os.environ, PYTHONPATH=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            self.get_logger().info('Export %d: %s' % (self.export_id, ' '.join(cmd)))
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env,
                                    stdin=subprocess.PIPE if keyframes == '-' else subprocess.DEVNULL)
            if keyframes == '-':
                def feed():
                    try:
                        n = self.recorder.stream(proc.stdin.buffer)
                        self.get_logger().info(f'Export {self.export_id}: {n} keyframes streamed')
                    except BrokenPipeError:
                        pass
                    finally:
                        proc.stdin.close()
                threading.Thread(target=feed, daemon=True).start()
            tail = []
            for line in proc.stdout:
                line = line.strip()
                if line.startswith('{'):
                    try:
                        info = json.loads(line)
                        # done / of are the progress counter of the current step only
                        if 'done' not in info:
                            self.status.pop('done', None)
                            self.status.pop('of', None)
                        self.export_keys |= set(info)
                        self.set_status(state='running', export_id=self.export_id, **info)
                    except json.JSONDecodeError:
                        pass
                tail = (tail + [line])[-20:]
            if proc.wait() != 0:
                raise RuntimeError('pipeline failed:\n' + '\n'.join(tail))
            changed = self.publish(out)
            if self.current_dir and self.current_dir != out and self.current_dir.startswith(self.work_root):
                shutil.rmtree(self.current_dir, ignore_errors=True)
            self.current_dir = out
            self.set_status(state='idle', step='done', export_id=self.export_id, chunks=len(self.current),
                            changed=changed, seconds=round(time.monotonic() - t0, 1))
            self.get_logger().info(f'Export {self.export_id}: {len(self.current)} chunks, '
                                   f'{changed} changed, {time.monotonic() - t0:.0f} s')
        except Exception as e:  # noqa: BLE001
            self.get_logger().error(f'Export failed: {e}')
            self.set_status(state='failed', step=str(e)[:2000], seconds=round(time.monotonic() - t0, 1))
        finally:
            with self.lock:
                self.running = False
                self.last_export_end = time.monotonic()
                self.shown_countdown = None

    # ---------------------------------------------------------------------------- publish
    def adopt(self, directory):
        """Publish an existing export directory (export_dir parameter)."""
        if not os.path.exists(os.path.join(directory, 'index.json')):
            self.get_logger().error(f'export_dir {directory}: no index.json')
            return
        stored = json.load(open(os.path.join(directory, 'index.json'))).get('frame_id', '')
        if self.frame_id and stored and self.frame_id != stored:
            self.get_logger().warning(f'frame_id parameter {self.frame_id} overrides the export\'s {stored}')
        self.frame_id = self.frame_id or stored
        if not self.frame_id:
            self.get_logger().error('export_dir: index.json has no frame_id; set the parameter frame_id')
            return
        self.export_id = max(self.export_id, 1)
        n = self.publish(directory)
        self.current_dir = directory
        self.set_status(state='idle', step='published export_dir', export_id=self.export_id, chunks=n)
        self.get_logger().info(f'Published {n} chunks from {directory}')

    def publish(self, directory, resend_all=False):
        """Publish new / changed / removed chunks of an export, then the index. Returns the number
        of chunks sent."""
        with self.publish_lock:
            index = json.load(open(os.path.join(directory, 'index.json')))
            size = float(index['chunk_size'])
            stamp = self.get_clock().now().to_msg()
            new = {tuple(c['key']): c for c in index['chunks']}
            sent = 0
            for key, c in new.items():
                old = self.current.get(key)
                if not resend_all and old is not None and old[0] == c['version']:
                    continue
                d = np.load(os.path.join(directory, 'chunks', c['name'] + '.npz'))
                msg = TexturedMeshChunk()
                msg.header.stamp = stamp
                msg.header.frame_id = self.frame_id
                msg.export_id = self.export_id
                msg.version = int(c['version'])
                msg.x, msg.y, msg.z = (int(k) for k in key)
                msg.chunk_size = size
                msg.positions = as_array('f', d['positions'], np.float32)
                msg.normals = as_array('f', d['normals'], np.float32)
                msg.uvs = as_array('f', d['uvs'], np.float32)
                msg.triangles = as_array('I', d['triangles'], np.uint32)
                msg.texture_format = 'jpeg'
                with open(os.path.join(directory, 'chunks', c['name'] + '.jpg'), 'rb') as fh:
                    msg.texture = array.array('B', fh.read())
                msg.texture_width, msg.texture_height = (int(s) for s in c['texture'])
                self.chunk_pub.publish(msg)
                sent += 1
            for key in [k for k in self.current if k not in new]:
                msg = TexturedMeshChunk()
                msg.header.stamp = stamp
                msg.header.frame_id = self.frame_id
                msg.export_id = self.export_id
                msg.x, msg.y, msg.z = (int(k) for k in key)
                msg.chunk_size = size
                msg.removed = True
                self.chunk_pub.publish(msg)
                sent += 1
            self.current = {k: (int(c['version']), directory) for k, c in new.items()}
            idx = TexturedMeshIndex()
            idx.header.stamp = stamp
            idx.header.frame_id = self.frame_id
            idx.export_id = self.export_id
            idx.chunk_size = size
            for k, c in new.items():
                idx.keys.extend(int(x) for x in k)
                idx.versions.append(int(c['version']))
            self.index_pub.publish(idx)
            return sent


def main(args=None):
    rclpy.init(args=args)
    node = TexturedMeshExporter()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
