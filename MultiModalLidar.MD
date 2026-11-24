# Multi-modal LiDAR integration (`feature/multiModalLidar`)

Goal:

- **a)** use additional per-point data from LiDAR pointclouds (RGB, thermal, intensity, ...)
  during integration instead of only XYZ.
- **b)** add new voxel layers (starting with a thermal layer) analogous to the existing color
  layer, so this information is stored in the map, meshed, published and saved.

Branches: `feature/multiModalLidar` in `isaac_ros_nvblox` and in the `nvblox_core` submodule
(both branched off `lyrical`).

Paths below are relative to `src/isaac_ros_nvblox/`; `core/` is short for
`nvblox_ros/nvblox_core/nvblox/`.

## Implementation status

Implemented on `feature/multiModalLidar` (uncommitted, for review):

| Step | Status |
|---|---|
| a1 `Pointcloud` color/temperature channels | done (`colors()`, `colorValid()`, `temperatures()`, `clearAttributes()`). Points need not carry every attribute: missing temperature = non-finite, missing color = per-point `colorValid` flag 0 |
| a2 `PointCloud2` fields + params | done: `lidar_color_field` (packed `rgb`/`rgba`), `lidar_thermal_field`, `lidar_thermal_scale`, `lidar_thermal_offset`. The thermal layer stores °C; the scale/offset defaults (`0.01` / `-273.15`) convert the camera's centi-Kelvin. Missing values per point: `rgb` = NaN (FLOAT32 field) or alpha = 0 (`rgba`); temperature non-finite or at/below absolute zero after conversion (raw 0 cK). Global for all lidars (no per-lidar override yet) |
| a3 attribute images | done: 64-bit atomic closest point, `depthAndAttributeImagesFromPointcloudGPU()`, one validity mask per attribute (closest point exists and carries the attribute). The depth-only path is unchanged; both share one projection helper |
| a4 appearance integrator with `Lidar` | done: `integrateFrame<SensorType>()`, depth image required for LiDAR; nearest-neighbour sampling for LiDAR images |
| a5 integrators + mapper | done: `lidar_color_integrator`, `thermal_integrator`, `lidar_thermal_integrator`; `Mapper`/`MultiMapper::integrateDepth(Pointcloud)` integrate attributes after the TSDF; `Mapper::integrateThermal()` |
| b1/b2 `ThermalVoxel` / `ThermalLayer` | done incl. GPU hash, serialization/streaming, map saving (old maps get an empty thermal layer on load) |
| b3 thermal mesh | done as option 2 (raw values): `ThermalMeshLayer = MeshBlockLayer<ScalarArray>` holds the temperature in °C per vertex (NaN where unobserved), `Mapper::updateThermalMesh()`, `ThermalMeshIntegrator`, GPU serializer/streamer. ROS colors it at publish time (`~/thermal_mesh`, Turbo colormap with `layer_visualization_thermal_min/max`), so no `nvblox_msgs` change is needed. `save_ply` (folder mode) also writes `ros2_thermal_mesh.ply` with a `temperature` vertex property plus Turbo vertex colors (same range) for viewing. The voxel topics `~/thermal_layer(_marker)` remain |
| b4 ROS publishing | done (voxel layer + thermal mesh) |
| a6 intensity weighting / thermal masks | not done |
| Thermal camera projection | done, see "Two ways to get modalities into the map" below |
| Dynamic mapping | attributes always go into the background (static) mapper, same as camera color today |

Non-finite temperatures (NaN) are skipped during fusion. Unobserved thermal voxels (weight 0)
read as NaN on the mesh (`AppearanceGetter<ThermalVoxel>`), not as their initial 0 °C.

### Two ways to get modalities into the map

Both feed the same `ColorLayer` / `ThermalLayer`, can be combined, and are chosen per modality by
parameters:

| | a) Multi-modal pointcloud | b) Project the camera images |
|---|---|---|
| Input | `PointCloud2` with `rgb`/`rgba` and/or a temperature field (registered upstream) | Color camera `camera_<i>/color/{image,camera_info}`; thermal camera `thermal_camera_<i>/{image,camera_info}` |
| Parameters | `lidar_color_field`, `lidar_thermal_field`, `lidar_thermal_scale/offset` | `use_color`; `use_thermal_camera`, `num_thermal_cameras`, `integrate_thermal_rate_hz`, `thermal_image_scale/offset` |
| Projection | Into the spherical LiDAR image (closest point per pixel), occlusion from the LiDAR depth | Camera model from `CameraInfo`, occlusion by sphere tracing the TSDF (geometry from LiDAR or depth cameras) |
| Thermal image encodings | - | `mono16`/`16UC1` (raw, default centi-Kelvin, raw 0 = invalid) or `32FC1` (set scale 1, offset 0) |

For b), thermal images are processed after depth/LiDAR in each tick, since they are only painted
onto existing geometry. Like color, the camera intrinsics ignore distortion (rectified images
required, see `DoubleSphereCamera.MD`).

Tests:
- `core/tests/test_lidar_attribute_integration.cpp` (closest point wins, depth identical to the
  depth-only path, color + temperature integration, NaN skipped, thermal mesh vertices carry the
  integrated temperature / NaN without thermal data, thermal camera image projected onto LiDAR
  geometry incl. invalid pixels and NaN mesh vertices for unobserved voxels).
- Verified end to end through `nvblox_node` with a synthetic room (walls, 55 °C radiator, 36 °C
  cylinder) for both a) and b); PLY exports in `ISAAC_ROS_WS/ply_export/`.

### Test data and visualization

`nvblox_examples/nvblox_examples_bringup/scripts/multimodal_test_data.py` generates plausible
synthetic data:
- **Scene:** a 12 × 8 m lab with windows, radiators with warm air plumes, desks, a laptop and monitor,
  a server rack, a 3D printer, a kettle, hot and cold pipes, lamps, a plant and two people.
- **Motion:** a robot drives a 30 s loop.
- **LiDAR:** Ouster OS0-64 like, 512 × 64, 10 Hz, with relative `t` per point (deskewing), range
  noise, dropouts, and no returns through glass.
- **Pointcloud attributes:** `rgb` and `temperature` (centi-Kelvin) are set only on points the
  cameras see, like a real upstream fusion would produce.
- **RGB camera:** 424 × 240, 5 Hz.
- **Thermal camera:** radiometric, `mono16` centi-Kelvin, 320 × 256, 9 Hz. Emissivity is modeled:
  shiny metal looks colder than it is.

A 30 s bag (mcap, about 300 MB) is in `isaac_ros_assets/isaac_ros_nvblox/multimodal_lab`.

```bash
# Regenerate the bag (about 1 min)
ros2 run nvblox_examples_bringup multimodal_test_data.py --bag <dir> [--duration 30]
# Map + RViz. modality_input: pointcloud (a) | camera (b) | both
ros2 launch nvblox_examples_bringup multimodal_example.launch.py \
  rosbag:=$ISAAC_ROS_WS/isaac_ros_assets/isaac_ros_nvblox/multimodal_lab modality_input:=both
# Without rosbag:=..., the data is generated live (about 0.4x real time, on /clock).
```

The config is `config/nvblox/specializations/nvblox_multimodal.yaml`. RViz
(`config/visualization/multimodal_example.rviz`) shows the thermal mesh by default. The color
mesh, the voxel layers, the LiDAR cloud and both camera images can be toggled.

### Blur at edges and its measurement

**Measurement:** `scripts/evaluate_multimodal_mesh.py <save_ply folder>` compares every mesh
vertex with the generator's ground truth.
- **Ground truth:** a short ray from the vertex along its normal, scored against the apparent
  temperature or the shaded color.
- **Edge band:** vertices within 5 cm of a boundary between differently colored materials (color)
  or of a temperature change of more than 2 °C (thermal).
- **Geometry filter:** appearance is only scored where the mesh geometry is right (vertex within
  2 cm of the true surface). The geometry error is reported separately.
- **Voxel floor:** the error a perfect map would still have at that voxel size.
- **Gain-corrected color MAE:** color error after removing a global brightness gain, so camera
  vignetting does not hide blur.

**Causes found:**
1. **Paint band.** Appearance was written to every voxel within the TSDF truncation distance of the
   measured surface (±4 voxels = ±20 cm). Seen at an angle, voxels next to an object lie on rays
   that hit the object, so they get its value. Example: the wall next to a radiator.
2. **Fusion rule.** The exponential filter (measurement weight 0.8) lets the last view win,
   including oblique views whose sample is shifted along the surface by
   (voxel-to-surface distance) × tan(viewing angle).
3. **Unseen faces.** Faces that are never seen consistently (radiator top seen edge-on, radiator
   bottom never seen) took the first sample however poor it was, and kept it.
4. **Resolution limit.** Gaps smaller than a voxel get filled in (radiator against wall), and
   contact points (feet on the floor) cannot be separated by depth.

**New mapper parameters** (`static_mapper.*`; the defaults keep the previous behavior):

| Parameter | Default | Effect |
|---|---|---|
| `projective_appearance_integrator_depth_sigma_vox` | -1 | > 0: weight w = exp(-0.5 (d/σ)²), d = voxel-to-surface distance along the ray; weighted average instead of exponential filter; reject samples beyond 2σ. Addresses 1–3. **Demo: 0.5** |
| `projective_appearance_integrator_truncation_distance_vox` | -1 (= TSDF truncation) | Hard paint band for appearance. Superseded by the sigma weighting |
| `projective_appearance_integrator_sphere_tracing_ray_subsampling_factor` | 4 | Resolution of the occlusion depth for cameras. No measurable effect here |
| `projective_appearance_integrator_measurement_weight` | 0.8 | Exponential filter weight (now settable from ROS) |

**Results** (synthetic lab, 5 cm voxels, edge-band MAE; color gain-corrected; voxel floor in
brackets):

| Mode | Thermal edge, before → after | Color edge, before → after | Thermal coverage |
|---|---|---|---|
| pointcloud | 3.83 → 2.96 °C (0.7) | 15.8 → 15.7 (3.0) | 40.0 → 36.6 % |
| camera | 3.17 → 2.47 °C (0.7) | 16.1 → 13.9 (2.5) | 40.3 → 36.3 % |
| both | 3.58 → 2.62 °C (0.7) | 18.5 → 14.6 (3.2) | 42.0 → 40.1 % |

- **Away from edges:** thermal is 0.14–0.25 °C.
- **95th-percentile thermal edge error:** drops from about 25 °C to 17–24 °C.
- **Camera brightness:** the camera colors get closer to the true brightness (gain 1.13 → 1.08),
  because frontal views now dominate.
- **Coverage:** the lost coverage is faces that are never seen consistently. They now stay
  unobserved instead of wrong.
- **3 cm voxels (with σ = 0.5):**
  - thermal edge: 2.0 °C (pointcloud), 2.9 °C (camera);
  - color edge: 10.0 (pointcloud), 10.8 (camera);
  - geometry errors drop from 7.5 % to 2 % of vertices, and coverage goes up.

**Band width with sigma weighting (tested, not adopted):** blocks are still selected with the full
truncation distance (20 cm), although only voxels within 2σ (5 cm) are updated. The automated
benchmark compared three variants against the full band:

- **Band capped at 2σ:** appearance integration about 20 % faster, but LiDAR thermal edges
  worse: 2.91 → 3.16 °C, P95 17.7 → 20.6. The difference was systematic: 3 repeats spread only
  ±0.02 °C.
- **2σ + 1 voxel:** same loss.
- **Capping only the per-voxel check:** same quality as the full band, and no speedup.

Block selection (subsampled rays, block-level TSDF band test) is coarser than the per-voxel
check. At depth edges it needs the wider band to reach all voxels that can be updated. The full
band was therefore kept (see the note in `projective_appearance_integrator.cu`).

**Remaining:** edge errors are still about 4× the voxel floor. They are concentrated at contact
points and thin features: radiator top/bottom faces, the 5 cm hot bed strip of the printer, and
feet on the floor. Next steps:
- write LiDAR attributes directly into the voxel of each point, instead of via the spherical
  image (pointcloud mode);
- weight by viewing angle using the TSDF gradient.

---

## 1. How LiDAR integration works today

```
PointCloud2 ──► NvbloxNode::pointcloudCallback ──► pointcloud_queue_
                      (nvblox_node.cpp:548)
            ──► NvbloxNode::processLidarPointcloud (nvblox_node.cpp:1271)
                  ├─ TF lookup, Lidar model from lidar_<i>.* params
                  ├─ PointcloudConverter::pointcloudFromPointcloudMsg      ◄── only x,y,z (+ t)
                  │     (conversions/pointcloud_conversions.cu:199/238/269)
                  └─ MultiMapper::integrateDepth(Pointcloud, T_L_S, Lidar, ...)
                        (core/include/nvblox/mapper/internal/impl/multi_mapper_impl.h:159)
                        ├─ depthImageFromPointcloudGPU  ──► spherical DepthImage
                        │     (core/include/nvblox/sensors/internal/cuda/impl/
                        │      pointcloud_to_depth_conversion_impl.cuh:43, atomicMinFloat)
                        └─ integrateDepth(DepthImage, T, Lidar)
                              └─ Mapper: lidar_tsdf_integrator / lidar_occupancy_integrator
                                    (core/src/mapper/mapper_integrators.cpp)
```

Key facts:

1. **All non-geometric fields are dropped at the ROS boundary.**
   `PointcloudConverter::copyPointsFromPointcloudMsgAsync` only iterates `"x"`; the only other
   field read is the per-point timestamp (`"t"`, `"timestamp"`, `"time"`) for motion
   compensation.
2. **`nvblox::Pointcloud`** (`core/include/nvblox/sensors/pointcloud.h`) only holds
   `unified_vector<Vector3f> points_` and an optional `unified_vector<Time> timestamps_ms_`.
3. **LiDAR is never integrated directly as points.** It is projected into a spherical depth
   image (one pixel per beam / azimuth bin, `Lidar` sensor model in
   `core/include/nvblox/sensors/lidar.h`). When several points hit the same pixel,
   `atomicMinFloat` keeps the closest depth, but *which* point won is not recorded.
4. **Color/appearance integration exists only for cameras.**
   - `ProjectiveAppearanceIntegrator<LayerType>`
     (`core/include/nvblox/integrators/projective_appearance_integrator.h`) is instantiated for
     `ColorLayer` and `FeatureLayer`.
   - Its public `integrateFrame(...)` takes a hard-coded `const Camera&`.
   - Without a depth image it falls back to sphere tracing (camera only).
   - So `Mapper::integrateColor<Lidar>` is templated but would not compile.
5. **The GPU kernel underneath is already sensor-generic.** `integrateBlocksKernel<UpdateFunctor,
   VoxelType, SensorType>` (`core/include/nvblox/integrators/internal/cuda/impl/
   projective_integrator_impl.cuh:117`):
   - projects each voxel with `sensor.project()`;
   - looks up depth with `sensor.interpolateDepthImage()`, which `Lidar` implements;
   - occlusion-tests against the truncation band;
   - samples the appearance image and calls the voxel update functor.

   `ViewCalculator::getBlocksInImageViewRaycast<Lidar>` is already instantiated
   (`core/include/nvblox/integrators/internal/instantiate_sensor.cuh`).

**Conclusion:** the cheapest and cleanest path does not integrate attributes point by point.
Instead:

1. Produce **LiDAR-aligned attribute images** (color / thermal / intensity) together with the
   spherical depth image.
2. Run the existing appearance-integration machinery with the `Lidar` sensor and the LiDAR
   depth image. Occlusion then comes for free and no sphere tracing is needed.

---

## 2. Part a) Use per-point attributes during integration

### a1. Carry attributes in `nvblox::Pointcloud` (core)

`core/include/nvblox/sensors/pointcloud.h`, `core/src/sensors/pointcloud.cu`:

- Add optional channels, following the existing `timestamps_ms_` pattern:
  ```cpp
  std::optional<unified_vector<Color>> colors_;
  std::optional<unified_vector<float>> intensities_;
  std::optional<unified_vector<float>> temperatures_;   // thermal, e.g. Kelvin or °C
  ```
- Add accessors (`colors()`, `colorsPtr()`, ...) and `copy*FromAsync`, and extend
  `checkTimestampsConsistency()` to a general "all channels have `points_.size()`" check.
- Handle them in `copyFromAsync`, `resizeAsync` and `transformPointcloudOnGPU` (the attributes
  are just copied through).
- Typed members are preferred over a generic `map<string, vector<float>>`. Kernels need raw
  pointers, and the number of modalities is small.

### a2. Read the fields from `PointCloud2` (ROS)

`nvblox_ros/src/lib/conversions/pointcloud_conversions.cu` and `.hpp`:

- Add `copyColorsFromPointcloudMsgAsync`, `copyScalarFieldFromPointcloudMsgAsync(field_name, ...)`,
  using the same field-lookup loop as the timestamp code (line ~269).
- Field conventions to support:
  - RGB: packed `rgb` / `rgba` (FLOAT32 or UINT32, PCL convention `0x00RRGGBB`) and separate
    `r`, `g`, `b` (UINT8).
  - Scalars (intensity, thermal): FLOAT32 / UINT16 / UINT8, converted to `float`, with an
    optional scale/offset (thermal cameras often deliver raw counts or centi-Kelvin).
- Extend `pointcloudFromPointcloudMsg(...)` with a small options struct (which channels to load)
  instead of more bool parameters.

New parameters in `nvblox_ros/include/nvblox_ros/node_params.hpp` / `node_params.cpp`, global
plus per-lidar overrides like the existing `lidar_<i>.*` intrinsics:

| Parameter | Default | Meaning |
|---|---|---|
| `lidar_color_field` | `""` | `rgb`, `rgba` or `r,g,b`; empty = no color integration |
| `lidar_thermal_field` | `""` | e.g. `temperature`, `thermal`; empty = disabled |
| `lidar_thermal_scale` / `lidar_thermal_offset` | `0.01` / `-273.15` | raw → °C (defaults: centi-Kelvin → °C) |
| `lidar_intensity_field` | `""` | e.g. `intensity`; empty = disabled |

`processLidarPointcloud` (`nvblox_node.cpp:1271`) passes these through. A missing field logs
once and disables that channel for the lidar, like `checkLidarPointcloud`.

### a3. Project attributes into LiDAR-aligned images (core)

`core/include/nvblox/sensors/pointcloud_to_depth_conversion.h` and
`.../cuda/impl/pointcloud_to_depth_conversion_impl.cuh`:

**Problem:** `atomicMinFloat` only writes the depth, so it is unknown which point's attributes
belong to a pixel.

**Proposal:** a 64-bit atomic "argmin".

1. Initialise a `device_vector<uint64_t>` (rows × cols) to `UINT64_MAX`.
2. In the existing kernel, replace `atomicMinFloat` with
   `atomicMin(&buf[pix], (uint64(__float_as_uint(depth)) << 32) | point_idx)`.
   - Positive IEEE floats keep their order as unsigned ints, so this keeps the closest depth
     *and* its point index.
3. In a second gather kernel per pixel:
   - write `depth`;
   - for each enabled channel, write `colors[idx]` / `temperatures[idx]` / `intensities[idx]`
     into the attribute images;
   - write a validity mask (`MonoImage`, 0 where no point hit).
4. The rest of the kernel (motion compensation, projection) stays unchanged, and all channels
   stay consistent with the depth.

Alternative (simpler, slightly slower): keep `atomicMinFloat` and run a second pass over the
points. A point whose depth bit-equals the pixel depth writes its attributes. This needs the
motion-compensation transform factored into a shared `__device__` helper so both passes compute
the same point.

New signature, as an overload so the existing call sites stay unchanged:

```cpp
struct PointcloudAttributeImages {
  ColorImage* color = nullptr;      // optional outputs
  DepthImage* thermal = nullptr;    // Image<float>
  DepthImage* intensity = nullptr;
  MonoImage*  valid_mask = nullptr;
};
template <typename SensorType>
void depthImageFromPointcloudGPU(..., DepthImage* depth_image_ptr,
                                 const PointcloudAttributeImages& attribute_images,
                                 const CudaStream& cuda_stream);
```

Add the instantiation to `NVBLOX_INSTANTIATE_SENSOR` in `instantiate_sensor.cuh`.

### a4. Make the appearance integrator accept a `Lidar` (core)

`core/include/nvblox/integrators/projective_appearance_integrator.h` and
`core/src/integrators/projective_appearance_integrator.cu`:

- Turn `integrateFrame(..., const Camera& camera, ...)` into a template on `SensorType`.
  - Or add an explicit `Lidar` overload, which avoids moving the implementation into a header.
- For `Lidar`, require `depth_image` (assert or `static_assert` via `if constexpr`), because
  `SphereTracer` only supports cameras. The LiDAR depth image from a3 is used directly.
- Instantiate for `Lidar` (in this .cu, or in `instantiate_sensor.cuh` if moved to a `.cuh`).

**Interpolation caveat:** `integrateBlocksKernel` always uses `interpolate2DLinear` on the
appearance image.

- That is fine for dense camera images.
- On a sparse spherical LiDAR image, empty neighbours (black / 0 K) would bleed in.
- Fix: choose the interpolation by `SensorType::sensor_modality()` and use nearest-neighbour for
  LiDAR, like `Lidar::interpolateDepthImage` already does for depth.
- Use the a3 validity mask as the `MaskedImageView` mask, so `is_active` is false for empty
  pixels.

### a5. LiDAR appearance integrators and mapper hooks (core)

1. **`core/include/nvblox/mapper/mapper_integrators.h` / `core/src/mapper/mapper_integrators.cpp`:**
   - Add `lidar_color_integrator` (`ProjectiveColorIntegrator`) and `lidar_thermal_integrator`
     (see part b), next to `lidar_tsdf_integrator`.
   - Configure them in `setLidarProjectiveParams` (lidar max integration distance, weighting,
     `measurement_weight`).
   - Share the viewpoint cache with the LiDAR TSDF integrator in `shareViewpointCaches()`.
   - Add them to `getParameterTreeNodes()`.
2. **`Mapper` (`core/include/nvblox/mapper/mapper.h`, `.../impl/mapper_impl.h:85`):**
   - Keep `color_frame_from_pointcloud_`, `thermal_frame_from_pointcloud_` and
     `valid_mask_from_pointcloud_` next to `depth_frame_from_pointcloud_` (mapper.h:935).
   - Add an `integrateLidarAttributes(...)` helper, modelled on
     `Mapper::integrateColor(color, depth, T, sensor)` (mapper_impl.h:113). It:
     - integrates color into `ColorLayer` and thermal into `ThermalLayer`;
     - calls `updateGpuHash`;
     - marks blocks for `kColorMesh` / `kThermalMesh` / `kLayerStreamer`.
3. **`MultiMapper::integrateDepth(Pointcloud, ...)` (multi_mapper_impl.h:159)** does its own
   pointcloud→image conversion, so the change goes there too:
   - produce the attribute images;
   - call `integrateDepth(depth_image, ...)` **first**, because appearance is only painted
     inside an existing TSDF truncation band;
   - then integrate the attributes into the background (static) mapper, the same way
     `MultiMapper::integrateColor` routes camera color.
4. **ROS:** optionally add a debug publisher `~/lidar_color_image` / `~/lidar_thermal_image`,
   like the existing `~/lidar_image` (nvblox_node.cpp:396/1403).

### a6. Using attributes for geometry (optional, later)

These ideas are out of scope for the first step:

- **Intensity:** usable as a quality weight in the TSDF update (low return intensity → lower
  weight). That means a custom update functor for `lidar_tsdf_integrator`.
- **Thermal:** usable as a semantic mask (e.g. "hot = human/dynamic") into the existing
  `MultiMapper` dynamic/human masking path.

---

## 3. Part b) New thermal layer (analogous to the color layer)

### b1. Voxel type

**Do not reuse `FeatureLayer`.**

- `FeatureArray` is a global compile-time `Array<__half, NVBLOX_FEATURE_ARRAY_NUM_ELEMENTS=128>`,
  so it costs 256 B per voxel and collides with semantic features.
- `LayerCake` indexes layers by `typeid`, so every modality needs **its own voxel struct type**.
  Two aliases of the same `VoxelBlockLayer<ScalarVoxel>` would collide.

Proposal (`core/include/nvblox/map/voxels.h`):

```cpp
/// Single-channel appearance value (e.g. temperature) near the surface.
template <typename Tag>
struct ScalarAppearanceVoxel {
  using ArrayType = Array<float, 1>;
  __host__ __device__ ScalarAppearanceVoxel() : value(0.0f), weight(0.0f) {}
  ArrayType value;
  /// How many observations/how confident we are in this observation.
  float weight;
};
struct ThermalTag {};
struct IntensityTag {};
using ThermalVoxel = ScalarAppearanceVoxel<ThermalTag>;
using IntensityVoxel = ScalarAppearanceVoxel<IntensityTag>;   // optional, same machinery
```

- That is 8 B per voxel. Use `__half` for 4 B if precision allows (thermal ±0.05 K at 300 K
  does not fit in half; keep float).
- Weight 0 means unobserved, so a zeroed block is a valid initial state. No special
  `initAsync` is needed, unlike `ColorVoxel` (gray init in `blox_impl.h:79`).
- **Cameras can feed it too:** the same `ThermalLayer` can later be fed from a thermal *camera*
  through the existing camera path (`ProjectiveAppearanceIntegrator<ThermalLayer>` with a
  `Camera`).

### b2. Files to touch in nvblox_core (mirror every `ColorLayer` occurrence)

| File | Change |
|---|---|
| `core/include/nvblox/map/voxels.h` | `ScalarAppearanceVoxel`, `ThermalVoxel` |
| `core/include/nvblox/map/common_names.h` | `ThermalBlock`, `ThermalLayer` (+ `ThermalImage = Image<float>` if a named alias is wanted) |
| `core/src/map/layer.cu`, `core/src/map/blox.cu` | explicit instantiations (`getVoxelsGPU`, ...) as for `ColorVoxel` |
| `core/src/gpu_hash/thermal_layer_specialization.cu` (new) + `core/CMakeLists.txt` (next to `color_layer_specialization.cu`, line ~59) | `template class GPULayerView<ThermalBlock>;` |
| `core/include/nvblox/core/types.h:82` | `LayerType::kThermal` (+ `kThermalMesh` if a dedicated mesh layer is used) |
| `core/src/integrators/projective_appearance_integrator.cu` | `get/setArrayFromAppearanceVoxel(ThermalVoxel&)` (lines 30–47), `getIntegratorName()` → `"thermal"`, `template class ProjectiveAppearanceIntegrator<ThermalLayer>;` |
| same file, `blendTwoArrays` / `weightedSum` | add a `float` overload. The current call passes `__half` weights, which only matches `uint8_t` and same-type float templates. |
| `.../cuda/impl/projective_integrator_impl.cuh` (~line 312/344) | `integrateBlocks` specialisation for `ThermalVoxel` (copy of the `ColorVoxel` one with `MaskedImageView<const Array<float,1>>`) |
| `core/include/nvblox/interpolation/...` | make sure `interpolate2DLinear` / nearest work for `Array<float,1>` |
| `core/include/nvblox/integrators/projective_appearance_integrator.h:106` | `using ProjectiveThermalIntegrator = ProjectiveAppearanceIntegrator<ThermalLayer>;` |
| `core/include/nvblox/mapper/mapper_integrators.h` / `.cpp` | `lidar_thermal_integrator` (+ camera `thermal_integrator` later), params, parameter tree |
| `core/src/mapper/mapper.cpp:36` | add `ThermalLayer` to `LayerCake::create<...>` and `LayerCakeStreamer::create<...>`; clear it in `clearBlocks` (~line 358); `thermal_layer()` accessors (mapper.h ~439) |
| `core/include/nvblox/mapper/mapper.h` | `integrateThermal(...)`, `serializedThermalLayer()`, `updateThermalMesh()` |
| `core/include/nvblox/map/blocks_to_update_tracker.h:31` | `BlocksToUpdateType::kThermalMesh` |
| `core/include/nvblox/serialization/layer_serializer_gpu.h:46/92`, `core/src/serialization/serialization_gpu.cu:134`, `core/include/nvblox/serialization/internal/layer_streamer_traits.h:69` | `SerializedThermalLayer`, `ThermalLayerSerializerGpu`, instantiation, streamer trait |
| `core/include/nvblox/map_saving/internal/impl/common_types_impl.h:79` | `registerType("thermal_layer", typeid(ThermalLayer), ...)` so maps save/load with thermal |
| `core/include/nvblox/mesh/internal/appearance_getter.h:46` | `AppearanceGetter<ThermalVoxel>` (see b3) + instantiation in `core/src/mesh/mesh_integrator_appearance.cu` |
| `core/tests/` | unit test (see section 5) |
| `nvblox_core/nvblox_torch` | optional, can be skipped |

### b3. Meshing / visualisation of thermal

Two options:

1. **Thermal-colored mesh (recommended to start).**
   - `AppearanceGetter<ThermalVoxel>` maps temperature → `Color` with a colormap (iron/inferno),
     using `thermal_min` / `thermal_max` parameters.
   - Integrate into a second `ColorMeshLayer`-typed layer. It must be a separate struct type for
     `LayerCake`, e.g. `MeshBlockLayer<Color>` wrapped as `ThermalMeshLayer`.
   - This reuses the whole existing mesh → `nvblox_msgs/Mesh` → RViz plugin chain unchanged.
2. **Raw values on the mesh** (`MeshBlockLayer<float>`).
   - Keeps the physical temperature per vertex for downstream consumers.
   - Needs new serializers and a message field. `nvblox_msgs/MeshBlock.msg` only has
     `std_msgs/ColorRGBA[] colors`; add e.g. `float32[] values`.

### b4. ROS side (`nvblox_ros`)

- **`nvblox_ros/src/lib/layer_publishing.cpp`:**
  - add `thermalVoxelToRgb` (reuse `rgbFromScalar`, line 43, with min/max params);
  - add publishers `~/thermal_layer`, `~/thermal_layer_marker`, `~/thermal_mesh`
    (cf. `color_layer_publisher_*`, lines 609–614);
  - add bitmask handling for `LayerType::kThermal` (lines 642–760).
- **`nvblox_ros/include/nvblox_ros/node_params.hpp`:**
  - the `lidar_*_field` params from a2;
  - `thermal_min`, `thermal_max`, `integrate_thermal`;
  - the layer-visualisation switches.
- **`nvblox_rviz_plugin`:** no change for option b3.1. Option b3.2 needs a colormap in the plugin.
- **`nvblox_msgs`:** no change for b3.1. For raw-value export, add a `float32[] values` field or a
  dedicated `VoxelBlockLayer`-style message.
- **Map saving** (`~/save_map` service): works automatically once the layer is registered in
  `common_types_impl.h`.

---

## 4. Proposed implementation order

1. **Plumbing, no new layer.** Do a1, a2 (color only), a3 and a4 → LiDAR RGB into the existing
   `ColorLayer`.
   - This exercises the whole path with existing visualisation (color mesh in RViz).
   - Needs a colorized pointcloud (e.g. a camera-LiDAR colorizer upstream, or a simulated
     RGB-XYZ cloud).
2. **Thermal layer** (b1, b2, b3.1) plus a2 / a3 / a5 for the thermal channel → thermal-colored
   mesh and thermal layer topic.
3. **ROS params, publishers and map saving** (b4).
4. **Optional:**
   - intensity layer (same template, nearly free after step 2);
   - thermal camera input to `ThermalLayer`;
   - raw-value mesh;
   - intensity-weighted TSDF / thermal masks (a6).

## 5. Testing

- **Core unit test** (`core/tests/`, pattern of the existing gtest files):
  1. synthetic scene;
  2. LiDAR pointcloud with constant color / temperature per surface;
  3. integrate;
  4. assert that `ThermalLayer` voxels in the truncation band hold the expected value and
     unobserved voxels keep weight 0.
- **Projection test:** two points on one pixel at different ranges → the attribute image holds
  the closer point's attributes, including with motion compensation enabled.
- **ROS:** a rosbag with a `PointCloud2` containing `rgb` / `temperature` fields, run with a
  launch file like the POL smoke test. Check `~/thermal_mesh` and `~/lidar_thermal_image`.
  - If no real bag is available, synthesise one by adding a temperature field to an existing
    LiDAR bag (e.g. temperature = f(height)).
- **Performance:** compare `ros/lidar/conversion` and `ros/lidar/integration` timers before and
  after. The 64-bit atomic and the extra integrator pass should be small compared to the TSDF
  update.

## 6. Open questions

- **Is the thermal data already registered to the LiDAR points?** This proposal assumes it is
  (camera → LiDAR fusion happens upstream, so parallax/occlusion are already handled).
  - If not, the alternative is a thermal *camera* input into `ThermalLayer` via the existing
    camera appearance path, using the LiDAR TSDF for occlusion. That path needs no pointcloud
    changes.
- **Units and range of the thermal field:** answered: the camera delivers centi-Kelvin. The
  layer stores °C (float), converted with the scale/offset defaults.
- **Fusion rule:** the default exponential filter (`measurement_weight`) suits color.
  - For temperature, a weighted mean or "max over time" may be preferred.
  - Both can be done with a different `UpdateAppearanceVoxelFunctor` specialisation.
- **Dynamic objects:** should thermal also be written into the dynamic mapper
  (`MultiMapper` foreground)? It is not proposed initially.
