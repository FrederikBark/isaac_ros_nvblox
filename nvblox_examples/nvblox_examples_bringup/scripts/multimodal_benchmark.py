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
Automated mesh benchmark on the synthetic multi-modal data.

For every run in a benchmark file it
  1. starts nvblox_node headless with the demo config plus the run's parameters,
  2. plays the recording (with /clock),
  3. saves the meshes (save_ply service),
  4. scores them against the ground truth (evaluate_multimodal_mesh.py),
and finally prints a comparison table and writes results.json / results.md.

Besides the quality metrics it reports the mean time per color / thermal integration
("color ms", "thermal ms", from the nvblox timers; camera and LiDAR attribute integration are
summed per call) and the GPU memory of nvblox_node at the end of the playback.

All runs use their own ROS domain (--domain-id), so they don't interfere with other ROS nodes.

Benchmark file (YAML):
  runs:
    - name: camera_sharp
      modality_input: camera            # pointcloud | camera | both
      parameters:                       # optional nvblox_node parameter overrides
        voxel_size: 0.03
        static_mapper.projective_appearance_integrator_depth_sigma_vox: 0.5
      post_coloring: true               # optional: also score ~/colorize_mesh (camera/both)
      limits:                           # optional, the benchmark fails if exceeded
        thermal.edge.mae: 3.5
        color.edge.mae_gain_corrected: 16.0
        thermal.coverage: {min: 0.35}
        post.thermal.edge.mae: 2.0      # limits on the post-colored meshes

Usage:
  ros2 run nvblox_examples_bringup multimodal_benchmark.py [benchmark.yaml] \\
      [--bag <dir>] [--output <dir>] [--domain-id 42] [--runs name1,name2]
"""

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate_multimodal_mesh as evaluation  # noqa: E402

PACKAGE = 'nvblox_examples_bringup'
MODALITY_PARAMETERS = {
    'pointcloud': {'lidar_color_field': 'rgb', 'lidar_thermal_field': 'temperature',
                   'use_color': False, 'use_thermal_camera': False},
    'camera': {'lidar_color_field': '', 'lidar_thermal_field': '',
               'use_color': True, 'use_thermal_camera': True},
    'both': {'lidar_color_field': 'rgb', 'lidar_thermal_field': 'temperature',
             'use_color': True, 'use_thermal_camera': True},
}
REMAPPINGS = [
    ('pointcloud', '/lidar/points'),
    ('camera_0/color/image', '/rgb_camera/image_raw'),
    ('camera_0/color/camera_info', '/rgb_camera/camera_info'),
    ('thermal_camera_0/image', '/thermal_camera/image_raw'),
    ('thermal_camera_0/camera_info', '/thermal_camera/camera_info'),
]


def package_share():
    from ament_index_python.packages import get_package_share_directory
    return get_package_share_directory(PACKAGE)


def default_bag():
    workspace = os.environ.get('ISAAC_ROS_WS', os.path.expanduser('~/ISAAC_ROS_WS'))
    return os.path.join(workspace, 'isaac_ros_assets', 'isaac_ros_nvblox', 'multimodal_lab')


def nested(parameters):
    """{'a.b': 1} -> {'a': {'b': 1}} for a ROS parameter file."""
    result = {}
    for key, value in parameters.items():
        node = result
        parts = key.split('.')
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value
    return result


def voxel_size_of(parameters, config_files):
    if 'voxel_size' in parameters:
        return float(parameters['voxel_size'])
    voxel_size = 0.05
    for path in config_files:
        with open(path) as f:
            values = yaml.safe_load(f).get('/**', {}).get('ros__parameters', {})
        voxel_size = float(values.get('voxel_size', voxel_size))
    return voxel_size


class Ros:
    """Minimal rclpy client for the save_ply and colorize_mesh services."""

    def __init__(self):
        import rclpy
        from nvblox_msgs.srv import FilePath
        self.rclpy = rclpy
        self.FilePath = FilePath
        rclpy.init()
        self.node = rclpy.create_node('multimodal_benchmark')
        self.client = self.node.create_client(FilePath, '/nvblox_node/save_ply')
        self.colorize_client = self.node.create_client(FilePath, '/nvblox_node/colorize_mesh')

    def wait_for_nvblox(self, timeout_s):
        return self.client.wait_for_service(timeout_sec=timeout_s)

    def _call(self, client, folder, timeout_s):
        request = self.FilePath.Request()
        request.file_path = folder
        future = client.call_async(request)
        self.rclpy.spin_until_future_complete(self.node, future, timeout_sec=timeout_s)
        return future.done() and future.result() is not None and future.result().success

    def save_ply(self, folder, timeout_s=120.0):
        return self._call(self.client, folder, timeout_s)

    def colorize_mesh(self, folder, timeout_s=600.0):
        return self._call(self.colorize_client, folder, timeout_s)

    def shutdown(self):
        self.node.destroy_node()
        self.rclpy.shutdown()


def stop(process, timeout_s=10.0):
    """Stop a process started in its own session (incl. children, e.g. of `ros2 run`)."""
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGINT)
        process.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()
    except ProcessLookupError:
        pass


# Timer table printed by nvblox: "<name>  <count>  <total s>  (<mean s> +- <std s>) [min, max]".
TIMER_LINE = re.compile(r'^\s*(\S+)\s+(\d+)\s+(\d+\.\d+)\s+\((\d+\.\d+)\s+\+-')
TIMERS = {'color': 'color/integrate', 'thermal': 'thermal/integrate',
          'lidar_tsdf': 'ros/lidar/integration', 'mesh': 'mesh/gpu/integrate'}


def parse_timings(log_path):
    """Last (cumulative) value of the nvblox timers of interest from the node log."""
    timers = {}
    with open(log_path, errors='replace') as f:
        for line in f:
            match = TIMER_LINE.match(line)
            if match and match.group(1) in TIMERS.values():
                timers[match.group(1)] = (int(match.group(2)), float(match.group(3)),
                                          float(match.group(4)))
    result = {}
    for key, name in TIMERS.items():
        if name in timers:
            count, total_s, mean_s = timers[name]
            result[key] = {'calls': count, 'total_s': total_s, 'mean_ms': 1e3 * mean_s}
    return result


def gpu_memory_mib(process):
    """GPU memory used by the processes in the session of `process` (MiB), None if unknown."""
    try:
        pids = subprocess.run(['ps', '-o', 'pid=', '-s', str(process.pid)], capture_output=True,
                              text=True, check=True).stdout.split()
        usage = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory',
                                '--format=csv,noheader,nounits'], capture_output=True,
                               text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    total = 0
    for line in usage.splitlines():
        pid, memory = (field.strip() for field in line.split(','))
        if pid in pids:
            total += int(memory)
    return total or None


def lookup(result, path):
    """result['thermal']['edge']['mae'] for 'thermal.edge.mae'."""
    value = result
    for part in path.split('.'):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def check_limits(result, limits):
    """List of violated limits. A plain number is a maximum; {min: x} / {max: x} also work."""
    violations = []
    for path, limit in (limits or {}).items():
        value = lookup(result, path)
        bounds = limit if isinstance(limit, dict) else {'max': limit}
        if value is None:
            violations.append(f'{path}: missing')
            continue
        if 'max' in bounds and value > bounds['max']:
            violations.append(f"{path} = {value:.3f} > {bounds['max']}")
        if 'min' in bounds and value < bounds['min']:
            violations.append(f"{path} = {value:.3f} < {bounds['min']}")
    return violations


def run_one(run, args, ros, share):
    name = run['name']
    modality_input = run.get('modality_input', 'both')
    parameters = dict(run.get('parameters') or {})
    out = os.path.join(args.output, name)
    os.makedirs(out, exist_ok=True)

    config_files = [os.path.join(share, 'config', 'nvblox', 'nvblox_base.yaml'),
                    os.path.join(share, 'config', 'nvblox', 'specializations',
                                 'nvblox_multimodal.yaml')]
    # Timers (printed periodically to the log, parsed after the run).
    timing_parameters = {'print_timings_to_console': True,
                         'print_statistics_on_console_period_ms': 2000}
    # Keyframes are only recorded for post coloring runs (the demo config enables them).
    post_coloring = bool(run.get('post_coloring', False))
    keyframe_directory = os.path.join(out, 'keyframes')
    if os.path.exists(keyframe_directory):
        shutil.rmtree(keyframe_directory)  # fresh keyframes for every run
    parameters = {'keyframes.enable': post_coloring, 'keyframes.directory': keyframe_directory,
                  **parameters}
    run_parameters = {**MODALITY_PARAMETERS[modality_input], 'use_sim_time': True,
                      **timing_parameters, **parameters}
    run_config = os.path.join(out, 'parameters.yaml')
    with open(run_config, 'w') as f:
        yaml.safe_dump({'/**': {'ros__parameters': nested(run_parameters)}}, f)

    command = ['ros2', 'run', 'nvblox_ros', 'nvblox_node', '--ros-args',
               '-r', '__node:=nvblox_node']
    for path in config_files + [run_config]:
        command += ['--params-file', path]
    for source, target in REMAPPINGS:
        command += ['-r', f'{source}:={target}']

    print(f'[{name}] mode {modality_input}, parameters {parameters or "-"}', flush=True)
    started = time.time()
    with open(os.path.join(out, 'nvblox_node.log'), 'w') as node_log:
        node = subprocess.Popen(command, stdout=node_log, stderr=subprocess.STDOUT,
                                start_new_session=True)
    result = {'name': name, 'modality_input': modality_input, 'parameters': parameters}
    try:
        if not ros.wait_for_nvblox(args.startup_timeout):
            result['error'] = 'nvblox_node did not start (see nvblox_node.log)'
            return result
        play = ['ros2', 'bag', 'play', args.bag, '--clock']
        if args.rate != 1.0:
            play += ['--rate', str(args.rate)]
        with open(os.path.join(out, 'bag_play.log'), 'w') as bag_log:
            bag = subprocess.Popen(play, stdout=bag_log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
            try:
                bag.wait(timeout=args.playback_timeout)
            except subprocess.TimeoutExpired:
                stop(bag)
                result['error'] = 'bag playback timed out'
                return result
        time.sleep(args.settle)  # let nvblox finish the queued messages
        if node.poll() is not None:
            result['error'] = 'nvblox_node died (see nvblox_node.log)'
            return result
        result['gpu_memory_mib'] = gpu_memory_mib(node)
        if not ros.save_ply(out):
            result['error'] = 'save_ply failed'
            return result
        if post_coloring:
            post_started = time.time()
            if not ros.colorize_mesh(out):
                result['error'] = 'colorize_mesh failed (see nvblox_node.log)'
                return result
            result['post_coloring_s'] = time.time() - post_started
    finally:
        stop(node)
    result['duration_s'] = time.time() - started

    result['timing'] = parse_timings(os.path.join(out, 'nvblox_node.log'))
    voxel_size = voxel_size_of(parameters, config_files)
    scores = evaluation.evaluate(out, args.edge_radius, args.rgb_threshold,
                                 args.temp_threshold, voxel_size, args.max_geometry_error)
    result.update({k: v for k, v in scores.items() if k != 'folder'})
    result['voxel_size'] = voxel_size
    if post_coloring:
        post_scores = evaluation.evaluate(
            out, args.edge_radius, args.rgb_threshold, args.temp_threshold, voxel_size,
            args.max_geometry_error, color_mesh='post_colored_mesh.ply',
            thermal_mesh='post_colored_thermal_mesh.ply')
        result['post'] = {k: v for k, v in post_scores.items() if k != 'folder'}
    result['limit_violations'] = check_limits(result, run.get('limits'))
    if not args.keep_ply:
        for filename in ('ros2_tsdf.ply', 'ros2_esdf.ply'):
            path = os.path.join(out, filename)
            if os.path.exists(path):
                os.remove(path)
    return result


COLUMNS = [
    ('color cov', 'color.coverage', '{:.1%}'),
    ('color edge', 'color.edge.mae_gain_corrected', '{:.2f}'),
    ('(floor)', 'color.edge.voxel_floor_mae', '{:.2f}'),
    ('thermal cov', 'thermal.coverage', '{:.1%}'),
    ('thermal MAE', 'thermal.all.mae', '{:.2f}'),
    ('thermal edge', 'thermal.edge.mae', '{:.2f}'),
    ('edge P95', 'thermal.edge.p95', '{:.1f}'),
    ('(floor)', 'thermal.edge.voxel_floor_mae', '{:.2f}'),
    ('geometry excl.', 'thermal.geometry.excluded', '{:.1%}'),
    ('color ms', 'timing.color.mean_ms', '{:.2f}'),
    ('thermal ms', 'timing.thermal.mean_ms', '{:.2f}'),
    ('GPU MiB', 'gpu_memory_mib', '{:.0f}'),
]


def table(results):
    """Markdown table of the main metrics."""
    header = ['run', 'mode', 'voxel'] + [c[0] for c in COLUMNS] + ['status']
    lines = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    for r in results:
        cells = [r['name'], r['modality_input'], f"{r.get('voxel_size', float('nan')):.3f}"]
        for _, path, fmt in COLUMNS:
            value = lookup(r, path)
            cells.append(fmt.format(value) if isinstance(value, (int, float)) else '-')
        if 'error' in r:
            status = 'ERROR: ' + r['error']
        elif r['limit_violations']:
            status = 'FAIL: ' + '; '.join(r['limit_violations'])
        else:
            status = 'ok'
        cells.append(status)
        lines.append('| ' + ' | '.join(cells) + ' |')
        if 'post' in r:
            # Post-colored meshes: same metrics, same geometry; cost = post coloring time.
            post = r['post']
            cells = [r['name'] + '/post', r['modality_input'],
                     f"{r.get('voxel_size', float('nan')):.3f}"]
            for _, path, fmt in COLUMNS:
                value = lookup(post, path) if not path.startswith(('timing', 'gpu')) else None
                cells.append(fmt.format(value) if isinstance(value, (int, float)) else '-')
            cells.append(f"post coloring {r.get('post_coloring_s', float('nan')):.1f} s")
            lines.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('benchmark', nargs='?',
                        help='Benchmark YAML (default: config/benchmark/multimodal_benchmark.yaml '
                        'of nvblox_examples_bringup).')
    parser.add_argument('--bag', default=default_bag(), help='Recording to play.')
    parser.add_argument('--output', default=None,
                        help='Output folder (default: /tmp/multimodal_benchmark_<time>).')
    parser.add_argument('--runs', help='Comma-separated subset of run names.')
    parser.add_argument('--domain-id', type=int, default=42,
                        help='ROS domain for the benchmark (isolates it from other nodes).')
    parser.add_argument('--rate', type=float, default=1.0, help='Bag playback rate.')
    parser.add_argument('--settle', type=float, default=2.0,
                        help='Seconds to wait after playback before saving.')
    parser.add_argument('--startup-timeout', type=float, default=60.0)
    parser.add_argument('--playback-timeout', type=float, default=600.0)
    parser.add_argument('--keep-ply', action='store_true',
                        help='Keep the (large) TSDF/ESDF PLYs, not only the meshes.')
    parser.add_argument('--edge-radius', type=float, default=0.05)
    parser.add_argument('--rgb-threshold', type=float, default=25.0)
    parser.add_argument('--temp-threshold', type=float, default=2.0)
    parser.add_argument('--max-geometry-error', type=float, default=0.02)
    args = parser.parse_args(argv)

    share = package_share()
    benchmark_file = args.benchmark or os.path.join(share, 'config', 'benchmark',
                                                    'multimodal_benchmark.yaml')
    with open(benchmark_file) as f:
        runs = yaml.safe_load(f)['runs']
    if args.runs:
        selected = set(args.runs.split(','))
        runs = [r for r in runs if r['name'] in selected]
    if not os.path.exists(args.bag):
        parser.error(f'Recording {args.bag} not found. Create it with: ros2 run {PACKAGE} '
                     f'multimodal_test_data.py --bag {args.bag}')
    args.output = args.output or tempfile.mkdtemp(
        prefix=time.strftime('multimodal_benchmark_%Y%m%d_%H%M%S_'))
    os.makedirs(args.output, exist_ok=True)

    # Everything (nvblox, bag playback, this client) on an isolated domain.
    os.environ['ROS_DOMAIN_ID'] = str(args.domain_id)
    ros = Ros()
    results = []
    try:
        for run in runs:
            result = run_one(run, args, ros, share)
            results.append(result)
            with open(os.path.join(args.output, 'results.json'), 'w') as f:
                json.dump(results, f, indent=2)
    except KeyboardInterrupt:
        print('Interrupted.')
    finally:
        ros.shutdown()

    markdown = table(results)
    with open(os.path.join(args.output, 'results.md'), 'w') as f:
        f.write(f'Benchmark `{benchmark_file}` on `{args.bag}`\n\n' + markdown + '\n')
    print('\n' + markdown)
    print(f'\nResults in {args.output} (results.json, results.md, meshes and logs per run).')
    failed = [r for r in results if 'error' in r or r.get('limit_violations')]
    return 1 if failed or len(results) < len(runs) else 0


if __name__ == '__main__':
    sys.exit(main())
