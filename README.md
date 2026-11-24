# Isaac ROS Nvblox

Nvblox ROS 2 integration for local 3D scene reconstruction and mapping.

<div align="center"><a class="reference internal image-reference" href="https://media.githubusercontent.com/media/NVIDIA-ISAAC-ROS/.github/release-5.0/resources/isaac_ros_docs/repositories_and_packages/isaac_ros_nvblox/isaac_sim_nvblox_humans.gif/"><img alt="image" src="https://media.githubusercontent.com/media/NVIDIA-ISAAC-ROS/.github/release-5.0/resources/isaac_ros_docs/repositories_and_packages/isaac_ros_nvblox/isaac_sim_nvblox_humans.gif/" width="600px"/></a></div>

## Overview

Isaac ROS Nvblox contains ROS 2 packages for 3D reconstruction and cost
maps for navigation. `isaac_ros_nvblox` processes depth and pose to
reconstruct a 3D scene in real-time and outputs a 2D costmap for
[Nav2](https://github.com/ros-navigation/navigation2). The costmap is
used in planning during navigation as a vision-based solution to avoid
obstacles.

`isaac_ros_nvblox` is designed to work with depth-cameras and/or 3D LiDAR.
The package uses GPU acceleration to compute a 3D reconstruction and 2D costmaps using
[nvblox](https://github.com/nvidia-isaac/nvblox), the underlying
framework-independent C++ library.

<div align="center"><a class="reference internal image-reference" href="https://media.githubusercontent.com/media/NVIDIA-ISAAC-ROS/.github/release-5.0/resources/isaac_ros_docs/repositories_and_packages/isaac_ros_nvblox/isaac_ros_nvblox_nodegraph.png/"><img alt="image" src="https://media.githubusercontent.com/media/NVIDIA-ISAAC-ROS/.github/release-5.0/resources/isaac_ros_docs/repositories_and_packages/isaac_ros_nvblox/isaac_ros_nvblox_nodegraph.png/" width="750px"/></a></div>

Above is a typical graph that uses `isaac_ros_nvblox`.
Nvblox takes a depth image, a color image, and a pose as input, with
which it computes a 3D scene reconstruction on the GPU. In this graph
the pose is computed using `visual_slam`, or some other pose estimation
node. The reconstruction
is sliced into an output cost map which is provided through a cost map plugin
into [Nav2](https://github.com/ros-navigation/navigation2).
An optional colorized 3D reconstruction is delivered into `rviz`
using the mesh visualization plugin. Nvblox streams mesh updates
to RViz to update the reconstruction in real-time as it is built.

`isaac_ros_nvblox` offers several modes of operation. In its default mode
the environment is assumed to be static. Two additional modes of operation are provided
to support mapping scenes which contain dynamic elements: people reconstruction, for
mapping scenes containing people, and dynamic reconstruction, for mapping
scenes containing more general dynamic objects.
The graph above shows `isaac_ros_nvblox` operating in people reconstruction
mode. The color image corresponding to the depth image is processed with `unet`, using
the PeopleSemSegNet DNN model to estimate a segmentation mask for
persons in the color image. Nvblox uses this mask to separate reconstructed persons into a
separate people-only part of the reconstruction. The [Technical Details](https://nvidia-isaac-ros.github.io/concepts/scene_reconstruction/nvblox/technical_details.html)
provide more information on these three types of mapping.

## Performance

The following tables provides timings for various functions of
[nvblox core](https://github.com/nvidia-isaac/nvblox) on various platforms.

<table class="docutils align-default">
    <thead>
        <tr class="row-odd">
            <th class="head">Dataset</th>
            <th class="head">Voxel Size (m)</th>
            <th class="head">Component</th>
            <th class="head">x86_64 + 5090 (Desktop)</th>
            <th class="head">x86_64 + 3090 (Desktop)</th>
            <th class="head">x86_64 + A3000 (Laptop)</th>
            <th class="head">AGX Thor</th>
            <th class="head">AGX Orin</th>
            <th class="head">Orin Nano</th>
        </tr>
    </thead>
    <tbody>
        <tr class="row-even">
            <td rowspan="5">Replica</td>
            <td rowspan="5">0.05</td>
            <td>TSDF</td> <!-- tsdf/integrate -->
            <td>0.1 ms</td>
            <td>0.5 ms</td>
            <td>0.3 ms</td>
            <td>0.4 ms</td>
            <td>0.8 ms</td>
            <td>2.1 ms</td>
        </tr>
        <tr class="row-odd">
            <td>Color</td> <!-- color/integrate -->
            <td>0.3 ms</td>
            <td>0.7 ms</td>
            <td>0.7 ms</td>
            <td>0.8 ms</td>
            <td>1.1 ms</td>
            <td>3.6 ms</td>
        </tr>
        <tr class="row-even">
            <td>Meshing</td> <!-- mesh/integrate -->
            <td>0.3 ms</td>
            <td>0.7 ms</td>
            <td>1.3 ms</td>
            <td>1.4 ms</td>
            <td>2.3 ms</td>
            <td>13 ms</td>
        </tr>
        <tr class="row-odd">
            <td>ESDF</td> <!-- esdf/integrate -->
            <td>0.3 ms</td>
            <td>0.8 ms</td>
            <td>1.2 ms</td>
            <td>1.0 ms</td>
            <td>1.7 ms</td>
            <td>6.2 ms</td>
        </tr>
        <tr class="row-even">
            <td>Dynamics</td> <!-- sum(multi_mapper/integrate_depth/dynamic_block) -->
            <td>0.7 ms</td>
            <td>1.7 ms</td>
            <td>1.4 ms</td>
            <td>1.4 ms</td>
            <td>2.0 ms</td>
            <td>N/A(\*)</td>
        </tr>
        <tr class="row-even">
            <td rowspan="5">Redwood</td>
            <td rowspan="5">0.05</td>
            <td>TSDF</td>
            <td>0.09 ms</td>
            <td>0.2 ms</td>
            <td>0.2 ms</td>
            <td>0.2 ms</td>
            <td>0.5 ms</td>
            <td>1.2 ms</td>
        </tr>
        <tr class="row-odd">
            <td>Color</td>
            <td>0.3 ms</td>
            <td>0.5 ms</td>
            <td>0.5 ms</td>
            <td>0.6 ms</td>
            <td>0.8 ms</td>
            <td>2.6 ms</td>
        </tr>
        <tr class="row-even">
            <td>Meshing</td>
            <td>0.2 ms</td>
            <td>0.3 ms</td>
            <td>0.5 ms</td>
            <td>0.8 ms</td>
            <td>0.9 ms</td>
            <td>4.2 ms</td>
        </tr>
        <tr class="row-odd">
            <td>ESDF</td>
            <td>0.3 ms</td>
            <td>0.8 ms</td>
            <td>1.0 ms</td>
            <td>1.0 ms</td>
            <td>1.5 ms</td>
            <td>5.1 ms</td>
        </tr>
        <tr class="row-even">
            <td>Dynamics</td>
            <td>0.4 ms</td>
            <td>1.0 ms</td>
            <td>0.7 ms</td>
            <td>0.8 ms</td>
            <td>1.2 ms</td>
            <td>N/A(\*)</td>
        </tr>
     </tbody>
</table>

(\*): Dynamics not supported on Jetson Nano.

---

## Documentation

Please visit the [Isaac ROS Documentation](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_nvblox/index.html) to learn how to use this repository.

---

## Multi-Modal Mapping Demo (LiDAR + RGB + Thermal)

This demo maps a room from LiDAR geometry and adds color and temperature to the map. It produces
a color mesh and a thermal mesh. The thermal mesh stores the temperature in °C for each vertex.

### Data

The demo uses **synthetic** data from
`nvblox_examples/nvblox_examples_bringup/scripts/multimodal_test_data.py`:

- **Scene:** a 12 × 8 m lab built from simple shapes (boxes, cylinders, spheres).
  - The lab contains windows, radiators, desks with a laptop and monitor, a server rack, a 3D
    printer, a kettle, pipes, lamps, a plant and two people.
  - Colors and temperatures are hand-picked plausible values, not measurements.
- **Robot:** drives a 30 s loop through the lab.
- **Sensors** (rays cast against the scene, with noise):
  - LiDAR, OS0-64 like: 512 × 64 beams at 10 Hz. Per-point timestamps allow motion compensation.
  - RGB camera: 424 × 240 at 5 Hz.
  - Radiometric thermal camera: 320 × 256 at 9 Hz, `mono16` in centi-Kelvin.
- **Pointcloud fields:** the LiDAR points also carry `rgb` and `temperature` fields, but only
  where the cameras see them. This mimics an upstream camera-LiDAR fusion.

Write a 30 s recording (mcap, about 300 MB, takes about 1 min):

```bash
ros2 run nvblox_examples_bringup multimodal_test_data.py \
  --bag $ISAAC_ROS_WS/isaac_ros_assets/isaac_ros_nvblox/multimodal_lab
```

### Run

```bash
source $ISAAC_ROS_WS/install/setup.bash
ros2 launch nvblox_examples_bringup multimodal_example.launch.py \
  rosbag:=$ISAAC_ROS_WS/isaac_ros_assets/isaac_ros_nvblox/multimodal_lab \
  modality_input:=both
```

Without `rosbag:=...`, the data is generated live. Live generation runs at about 0.4x real time
and publishes its own `/clock`. Use `run_rviz:=False` to run without RViz.

`modality_input` selects where color and temperature come from:

| `modality_input` | Source of color / temperature | Inputs |
|---|---|---|
| `pointcloud` (default) | Per-point fields of the LiDAR cloud, written directly into the map | `rgb` (packed float, NaN = none) and `temperature` (raw, 0 = none) in the `PointCloud2` |
| `camera` | Camera images projected onto the LiDAR geometry. Occlusion comes from the map, so no depth image is needed | RGB camera, thermal camera |
| `both` | Both sources, fused into the same color and thermal layers | All of the above |

### What you see

The RViz view opens in frame `odom` with the ceiling cut away:

- **Shown by default:** the thermal mesh (`/nvblox_node/thermal_mesh`, Turbo colormap from 15 to
  45 °C) and the camera images.
- **Available in the display list:** the color mesh (`/nvblox_node/mesh`), the thermal and color
  voxel layers, and the LiDAR cloud.
- **Gray mesh parts:** surfaces without a color or temperature observation. In this data, this
  includes the middle of the floor, because the cameras look forward along the loop.

Save the meshes as PLY, for example for MeshLab or CloudCompare:

```bash
ros2 service call /nvblox_node/save_ply nvblox_msgs/srv/FilePath "{file_path: '/tmp/multimodal'}"
```

The service writes the following files:

- `ros2_mesh.ply`: the color mesh.
- `ros2_thermal_mesh.ply`: vertex colors from the Turbo colormap, plus a `temperature` scalar per
  vertex in °C, NaN where unobserved.

### Post coloring

The online meshes take one color or temperature per voxel, averaged over all views. Post
coloring colors the final mesh instead from recorded camera keyframes. Each vertex is
sampled in the keyframe images where it is visible, and the frontal, close and central views
dominate.

The demo config records keyframes (`keyframes.enable: true`) from the RGB and thermal cameras
(`modality_input:=camera` or `both`). A new keyframe is taken after 0.2 m or 10° of camera
motion and written to `/tmp/nvblox_keyframes/<date_time>` (`keyframes.directory`). After the
playback, run:

```bash
ros2 service call /nvblox_node/colorize_mesh nvblox_msgs/srv/FilePath "{file_path: '/tmp/multimodal'}"
```

This writes `post_colored_mesh.ply` and `post_colored_thermal_mesh.ply`, in the same format as
the `save_ply` meshes. Vertices that no keyframe sees keep their online value.

- **Exposure and vignetting:** before coloring, the service estimates a per-keyframe exposure
  (thermal: offset) and the radial vignetting of each camera from the keyframes, and corrects
  the samples. The service log prints the estimate.
- **Accuracy on the test data:** edge errors drop by about 40 % compared to the online meshes
  (thermal: 2.6 → 1.5 °C, 95th percentile 15 → 9 °C; color 14.8 → 7.4), and the colors have
  the right brightness (without the calibration they were 9 % too dark).
- **Runtime:** about 1.5 s.
- **Score it:** `evaluate_multimodal_mesh.py /tmp/multimodal --color-mesh post_colored_mesh.ply
  --thermal-mesh post_colored_thermal_mesh.ply`
- **Tuning** (`post_coloring.*`):
  - `max_view_angle_deg`: maximum angle between surface normal and viewing direction.
  - `weight_exponent`: how strongly the best views dominate.
  - `occlusion_tolerance_m`: how far a vertex may be behind the rendered surface and still count
    as visible.
  - `estimate_exposure`, `estimate_vignetting`: the photometric calibration (both on by default).

### Compare with the ground truth

The synthetic data has an exact ground truth. The evaluation script scores a `save_ply` folder:

```bash
ros2 run nvblox_examples_bringup evaluate_multimodal_mesh.py /tmp/multimodal
```

It reports coverage and errors for color and temperature. Errors are given overall and at edges
(vertices near a boundary), where blur shows up. For comparison it also prints the error a
perfect map would still have at the given voxel size (`--voxel-size`, default 0.05).

The demo config enables `static_mapper.projective_appearance_integrator_depth_sigma_vox: 0.5`.
This weights color and temperature measurements by how well each voxel lies on the measured
surface, which reduces blur at edges. Smaller voxels (`voxel_size: 0.03`) sharpen further. See
the "Blur at edges" section in [MultiModalLidar.MD](MultiModalLidar.MD) for the measurements.

### Automated mesh benchmark

The benchmark runs the whole chain without RViz for a list of configurations. For each one it
starts nvblox, plays the recording, saves the meshes and scores them against the ground truth.
Then it prints a comparison table:

```bash
ros2 run nvblox_examples_bringup multimodal_benchmark.py            # all runs, ~1 min each
ros2 run nvblox_examples_bringup multimodal_benchmark.py --runs both,both_legacy
ros2 run nvblox_examples_bringup multimodal_benchmark.py my_runs.yaml --output /tmp/bench
```

The runs are defined in
`nvblox_examples/nvblox_examples_bringup/config/benchmark/multimodal_benchmark.yaml`:

- `pointcloud`, `camera`, `both`: the demo config.
- `*_legacy`: the previous fusion behavior, as a reference.
- `both_3cm`: 3 cm voxels.

Each run can have:

- **`parameters`:** nvblox parameter overrides, e.g. `voxel_size` or `static_mapper.*`.
- **`post_coloring: true`:** also record keyframes, call `~/colorize_mesh` and score the
  post-colored meshes (extra table row `<run>/post`, metrics `post.*`).
- **`limits`:** maximum (or `{min: ...}`) values for metrics from `results.json`, e.g.
  `thermal.edge.mae`. If a limit is exceeded, the benchmark exits with code 1, so it can serve as
  a regression check.

The benchmark uses its own ROS domain (`--domain-id`, default 42), so it can run next to other
ROS nodes. Results are written to the output folder:

- `results.json` and `results.md`;
- per run: the meshes, the parameter file and the logs.

Besides the quality metrics, the table shows the cost per run:

- `color ms` / `thermal ms`: mean time per color / thermal integration, from the nvblox timers;
- `GPU MiB`: the GPU memory of nvblox_node at the end of the playback.

### Using your own sensors

The nvblox settings are in
`nvblox_examples/nvblox_examples_bringup/config/nvblox/specializations/nvblox_multimodal.yaml`.

**Pointcloud attributes**
- `lidar_color_field`: name of the packed color field, e.g. `rgb` or `rgba`.
- `lidar_thermal_field`: name of the temperature field.
- `lidar_thermal_scale` / `lidar_thermal_offset`: convert raw values to °C. The defaults convert
  centi-Kelvin.

**Thermal camera**
- `use_thermal_camera`: enables the thermal camera input.
- Topics: `thermal_camera_<i>/image` and `thermal_camera_<i>/camera_info`.
- `thermal_image_scale` / `thermal_image_offset`: convert raw values to °C. Supported image
  encodings are `mono16`, `16UC1` and `32FC1`.

**Visualization**
- `layer_visualization_thermal_min` / `layer_visualization_thermal_max`: temperature range of the
  colormap.

Camera images must be rectified, because lens distortion is ignored. Implementation details and
open points are in [MultiModalLidar.MD](MultiModalLidar.MD).

---

## Packages

* [`isaac_ros_nvblox`](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_nvblox/isaac_ros_nvblox/index.html)
  * [Quickstart](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_nvblox/isaac_ros_nvblox/index.html#quickstart)
    * [Set Up Development Environment](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_nvblox/isaac_ros_nvblox/index.html#set-up-development-environment)
    * [Download Quickstart Assets](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_nvblox/isaac_ros_nvblox/index.html#download-quickstart-assets)
    * [Set Up `isaac_ros_nvblox`](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_nvblox/isaac_ros_nvblox/index.html#set-up-package-name)
    * [Run Example Launch File](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_nvblox/isaac_ros_nvblox/index.html#run-example-launch-file)
  * [Try More Examples](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_nvblox/isaac_ros_nvblox/index.html#try-more-examples)
  * [API](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_nvblox/isaac_ros_nvblox/index.html#api)
    * [ROS Parameters](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_nvblox/isaac_ros_nvblox/api/parameters.html)
    * [ROS Topics and Services](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_nvblox/isaac_ros_nvblox/api/topics_and_services.html)
  * [Troubleshooting](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_nvblox/isaac_ros_nvblox/index.html#troubleshooting)
    * [Isaac Sim Issues](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_nvblox/isaac_ros_nvblox/troubleshooting/troubleshooting_nvblox_isaac_sim.html)
    * [RealSense Issues](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_nvblox/isaac_ros_nvblox/troubleshooting/troubleshooting_nvblox_realsense.html)
    * [ROS Communication Issues](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_nvblox/isaac_ros_nvblox/troubleshooting/troubleshooting_nvblox_ros_communication.html)
* [`multi_realsense_emitter_synchronizer`](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_nvblox/multi_realsense_emitter_synchronizer/index.html)
* [`nvblox_examples_bringup`](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_nvblox/nvblox_examples_bringup/index.html)
* [`nvblox_image_padding`](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_nvblox/nvblox_image_padding/index.html)
* [`nvblox_msgs`](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_nvblox/nvblox_msgs/index.html)
* [`nvblox_nav2`](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_nvblox/nvblox_nav2/index.html)
* [`nvblox_ros`](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_nvblox/nvblox_ros/index.html)
* [`nvblox_ros_common`](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_nvblox/nvblox_ros_common/index.html)
* [`nvblox_rviz_plugin`](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_nvblox/nvblox_rviz_plugin/index.html)
* [`realsense_splitter`](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_nvblox/realsense_splitter/index.html)
* [`semantic_label_conversion`](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_nvblox/semantic_label_conversion/index.html)

## Latest

Update 2026-09-21: Compatibility and integration updates for the Isaac ROS 5.0.0 release
