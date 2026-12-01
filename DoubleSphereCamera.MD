# Double Sphere camera model (`DoubleSphereCamera`)

Goal:

- Integrate **depth and color/thermal images from wide-FoV fisheye cameras** without
  rectification, using the Double Sphere (DS) model (Usenko, Demmel, Cremers, *The Double Sphere
  Camera Model*, 3DV 2018).
- Support FoV > 180°. Rectifying to pinhole loses the periphery and cannot represent FoV ≥ 180°
  at all.

Branches: `feature/multiModalLidar` in `isaac_ros_nvblox` and in the `nvblox_core` submodule.
DS work can share the branch or go on its own branch off it. It is independent of the
multi-modal LiDAR work, except that thermal *camera* input (section 3, step r4) reuses the
`ThermalLayer` added there.

Paths below are relative to `src/isaac_ros_nvblox/`; `core/` is short for
`nvblox_ros/nvblox_core/nvblox/`.

Status: **color/thermal from double sphere cameras implemented** (2026-11-24), see
"Implementation status" below. Depth images from double sphere cameras are not supported yet.

## Implementation status

Decisions taken (answers to section 6, from the athena `tunnel_loop` recording):

- **Depth source:** none for the fisheyes. Geometry comes from the LiDARs; color is projected
  onto the TSDF by sphere tracing with the DS model (c4 first, depth from DS later).
- **`CameraInfo` producer:** the robot publishes `extended_image_geometry_msgs/ExtendedCameraInfo`
  once per camera (`camera_model: "ds"`, `intrinsics = [xi, alpha, fx, fy, cx, cy]`, an image
  circle mask), and JPEG images with an empty `frame_id`. A relay node converts this to the
  primary path of D3 (`distortion_model: "double_sphere"`, `D = [xi, alpha]`); `nvblox_ros`
  does not depend on the robot-specific message.
- **Resolution:** the 3840x3032 images are decoded at 1/4 (960x752 after cropping to a multiple
  of 8, so the sphere tracing subsampling of 4 divides the size). xi and alpha do not scale.

| Part | Where |
|---|---|
| Sensor `DoubleSphereCamera` (c1): projection, unprojection (unit rays, zero outside the valid region; rays that would not project back are rejected, so both directions are consistent), range depth, `getViewAABB` from a 33x33 ray grid (FoV > 180 deg), `maxViewAngle`, `scaled()` | `core/include/nvblox/sensors/double_sphere_camera.h`, `.../impl/double_sphere_camera_impl.h`, `core/src/sensors/double_sphere_camera.cpp` |
| `CameraModel = std::variant<Camera, DoubleSphereCamera>` | `core/include/nvblox/sensors/camera_model.h` |
| Instantiation (c2): `NVBLOX_INSTANTIATE_SENSOR`, appearance `integrateFrame` for color/feature/thermal | `core/src/integrators/instantiations/double_sphere_camera_inst.cu`, `projective_appearance_integrator.cu` |
| Generic projection block selection (c3): sensor depth instead of z, `project()` result honoured, blocks closer than half a block diagonal always kept; `ViewpointCache` treats other sensor types as a miss instead of a CHECK failure (pinhole and fisheye feeding the same integrator) | `core/include/nvblox/integrators/internal/impl/view_calculator_impl.h` |
| Sphere tracer templated on the sensor (c4): depth = `sensor.getDepth(t * ray)`, invalid rays give -1 | `core/include/nvblox/rays/sphere_tracer.h`, `core/src/rays/sphere_tracer.cu` |
| Appearance integration: sphere tracing for every `kCamera` sensor | `projective_appearance_integrator.cu` |
| Post coloring: `MeshColorizer::addKeyframe/collectObservations` templated on the camera, optional static mask, occlusion test with the sensor depth; keyframes store the model (`keyframes.csv` columns `model, xi, alpha`, old files read as pinhole) and `masks/<frame_id>.png` | `core/.../post_coloring/*` |
| `MultiMapper::integrateColor/integrateThermal` with a validity mask | `multi_mapper.h` |
| ROS (r1, r3): `conversions::cameraModelFromMessage` (`double_sphere`/`ds` with `D = [xi, alpha]`, warning once for ignored pinhole distortion), `std::visit` in color and thermal processing, depth from DS rejected with an error | `nvblox_ros/src/lib/conversions/image_conversions.cpp`, `nvblox_node.cpp` |
| Static masks: `static_image_mask_directory` with `<frame_id>.png` (> 0 = valid), used for integration and stored with the keyframes | `node_params.hpp`, `nvblox_node.cpp` |
| Relay `fisheye_camera_relay.py`: `ExtendedCameraInfo` + compressed image -> `Image` + `CameraInfo` (double_sphere), reduced JPEG decoding, frame id, mask file (image circle + optional robot mask) | `nvblox_examples_bringup/scripts/` |
| `fisheye_self_mask.py`: robot self mask from the temporal variation of exposure-normalized images | `nvblox_examples_bringup/scripts/` |
| Tests: round trip (incl. rays beyond 90 deg), field of view limits, pinhole special case, scaling, view AABB containment, mapping in a room (sphere-traced range vs. truth: median 1.5 cm, 41k of 54k pixels beyond 90 deg; floor/wall colors 100 % correct); keyframe store round trip with a DS camera and a mask | `core/tests/test_double_sphere_camera.cpp`, `test_mesh_colorizer.cpp` |

Not done: depth images from DS cameras (r3 depth path, `depth_is_range`), the per-camera
parameter override (r2), human/dynamic masks with DS cameras, Kannala-Brandt.

Robot self masks: the flipper plates and the arm move relative to the cameras, so a static mask
cannot remove them. Solved with `hector_depth_self_filter` (wideangle type), whose per-image
`self_mask` nvblox uses as validity mask (`segmentation_mask_type: valid`). The arm is not
always covered (e.g. back camera, keyframe 250 of `tunnel_loop`): check the
`wideangle_self_filter_config.yaml` link list.

### TODO: Feature-based fisheye calibration

The athena fisheye calibration (`ExtendedCameraInfo`, the `front/back_wideangle_link` TF) is
only roughly fitted. On `tunnel_loop` (2026-11-25) this is visible

- at the stitching point between the front and the back camera, and
- in the post-colored mesh: window and red sign colors shifted onto facades. The online mesh
  hides it by averaging over many views; best-view post coloring exposes it.

An automatic edge alignment of the mesh against single images (scratchpad experiment) was too
noisy to estimate the error per camera, so a proper calibration is needed:

1. **Intrinsics** (fx, fy, cx, cy, xi, alpha) per camera from a target recording (e.g. Kalibr
   `ds-none` or Basalt), or refined from natural features.
2. **Camera-camera extrinsics** front <-> back from features in the overlap of the two image
   circles (the stitching region): match features (e.g. SuperPoint/LightGlue or ORB) in frames
   taken at the same time, triangulate with the LiDAR depth, minimize the reprojection error
   over the relative pose (and optionally xi, alpha, cx, cy).
3. **Camera-LiDAR extrinsics**: refine against the LiDAR map, e.g. features tracked over
   several keyframes and triangulated, aligned with the mesh; or mutual information between
   image intensity and LiDAR intensity/depth edges.
4. Validation: reprojection error of matched features between keyframes (target < 1 px at
   960 px width), and the window/sign color shifts in the post-colored mesh.

The keyframe store (images, masks, poses, intrinsics) and the saved map (`~/save_map`) already
contain everything needed to run this offline (`post_color_mesh` loads both).

---

## 0. The model

Intrinsics: `fx, fy, cx, cy, xi, alpha` (image `width, height`).

**Projection** of `p = (x, y, z)`:

```
d1 = sqrt(x² + y² + z²)
d2 = sqrt(x² + y² + (xi·d1 + z)²)
den = alpha·d2 + (1 − alpha)·(xi·d1 + z)
u = fx · x / den + cx
v = fy · y / den + cy
```

The projection is valid iff `z > −w2 · d1`, where

```
w1 = alpha / (1 − alpha)   if alpha ≤ 0.5,   else (1 − alpha) / alpha
w2 = (w1 + xi) / sqrt(2·w1·xi + xi² + 1)
```

**Unprojection** of `(u, v)`:

```
mx = (u − cx) / fx,   my = (v − cy) / fy,   r² = mx² + my²
valid iff alpha ≤ 0.5  or  r² ≤ 1 / (2·alpha − 1)
mz = (1 − alpha²·r²) / (alpha·sqrt(1 − (2·alpha − 1)·r²) + 1 − alpha)
s  = (mz·xi + sqrt(mz² + (1 − xi²)·r²)) / (mz² + r²)
ray = s · (mx, my, mz) − (0, 0, xi)      // already unit length
```

Both directions are closed form, cheap, and branch-free apart from the validity tests, so the
model suits CUDA kernels.

Special cases, useful as tests:

- `xi = 0, alpha = 0` gives a pinhole camera.
- `xi = 0` gives the Unified Camera Model (UCM) with parameter `alpha`.

---

## 1. How cameras work today

### 1.1 Core sensor abstraction

- **No common base interface.** Sensors are plain classes passed as a `SensorType` template
  parameter. `SensorBase` (`core/include/nvblox/sensors/sensor.h:28`) only carries
  `kDefaultMinProjectionDepth`.
- **Required interface.** `is_sensor_interface<T>` (`sensor.h:38–64`) checks for `project`,
  `getDepth`, `sensor_modality`, `unprojectFrom{ImagePlaneCoordinates,PixelIndices}`,
  `vectorFrom{ImagePlaneCoordinates,PixelIndices}`, `width/height`, `getViewAABB` and
  `interpolateDepthImage`. It is `static_assert`ed in the integrators.
- **Sensor modalities.** `SensorModality { kCamera, kLidar }` (`sensor.h:23`) is the only
  modality switch. It is used in:
  - `MapperIntegrators::get*Integrator<SensorType>()`
    (`core/include/nvblox/mapper/mapper_integrators.h:54–106`): `kLidar` selects the `lidar_*`
    integrator instance and its parameters; everything else gets the camera instance.
  - The appearance kernel (`core/include/nvblox/integrators/internal/cuda/impl/projective_integrator_impl.cuh:169`):
    nearest-neighbour interpolation for `kLidar`, bilinear for all other sensors.
- **Instantiation.** GPU templates are instantiated per sensor by
  `NVBLOX_INSTANTIATE_SENSOR(SensorType)`
  (`core/include/nvblox/integrators/internal/instantiate_sensor.cuh:28`), called from:
  - `core/src/integrators/instantiations/camera_inst.cu`;
  - `core/src/integrators/instantiations/lidar_inst.cu`;
  - `core/tests/lib/custom_camera_sensor_inst.cu`, which shows that a third sensor type is
    already supported by this mechanism.

  The macro covers the TSDF and occupancy `integrateFrame`, `getBlocksInImageViewRaycast`,
  freespace, both decays, `DepthImageBackProjector`, `DynamicsDetection` and
  `depthImageFromPointcloudGPU`. Appearance `integrateFrame` has its own macro at the end of
  `core/src/integrators/projective_appearance_integrator.cu` (~line 550).
- **Mapper templates.** `Mapper` / `MultiMapper` are header templates on `SensorType`
  (`core/include/nvblox/mapper/internal/impl/mapper_impl.h:22–82`, `multi_mapper_impl.h`). The
  last depth view is stored per sensor *type* in a `TypeIndexedStore`
  (`PosedDepthImage<SensorType>`, `mapper_impl.h:62`). `ViewpointCache` compares sensors with
  `operator==` (`core/include/nvblox/integrators/internal/impl/view_calculator_impl.h:141`).

### 1.2 `Camera` (pinhole + optional Brown–Conrady)

Defined in `core/include/nvblox/sensors/camera.h:33`, with implementation in
`core/include/nvblox/sensors/internal/impl/camera_impl.h` and `core/src/sensors/camera.cpp`.

- **`project`** (`camera_impl.h:37`) requires `z ≥ min_depth`
  (`projectToNormalizedCoordinates`, `:65`). It then applies `applyDistortion`
  (`core/include/nvblox/sensors/distortion.h`, radial k1..k6 + tangential p1,p2) and K, and
  checks the viewport.
- **Depth is z-depth.** `getDepth` returns `p.z()` (`:77`). `vectorFromImagePlaneCoordinates`
  returns `(x', y', 1)` (`:89–105`), so `unproject = depth · vector` reproduces z-depth.
- **`interpolateDepthImage`** is nearest pixel (`:116`).
- **`getViewAABB` / `getViewCorners` / `Frustum`** (`camera.cpp:31–153`) build an 8-corner
  pyramid from the 4 image-corner rays. This only works for FoV < 180°.
- **`getNormalizedViewport`** (`camera.cpp:85`) and the specialisation
  `ViewCalculator::getVisibleBlocksByProjection<Camera>`
  (`core/src/integrators/view_calculator.cu:381`) assume a pinhole with `z > 0`.

### 1.3 `Lidar`, the non-pinhole precedent

`core/include/nvblox/sensors/lidar.h`, with implementation in `.../impl/lidar_impl.h`:

- **Range convention:** `getDepth = p.norm()` (`lidar_impl.h:162`), and
  `vectorFromImagePlaneCoordinates` returns a unit ray (`:186`).
- **`getViewAABB`** (`:203`) is a sensor-centred box; orientation is ignored.
- **Own `interpolateDepthImage`** (`:250`), and `sensor_modality() == kLidar`.

The rest of the pipeline already works with range depth and with views that are not frustums.

### 1.4 Code paths that assume pinhole

| Location | Assumption | Effect for DS |
|---|---|---|
| `core/include/nvblox/integrators/internal/cuda/impl/view_calculator_impl.cuh:62–110` (`combinedBlockIndicesInImageKernel`) | generic: `p_C = (depth + trunc) · sensor.vectorFromPixelIndices(...)` | **works** with unit rays and range depth |
| same file `:137` | `sensor.getViewAABB(T_L_C, 0, max_dist)` bounds the raycast grid | needs a DS-correct AABB (FoV > 180°) |
| `core/include/nvblox/integrators/internal/impl/view_calculator_impl.h:86–117` (generic `getVisibleBlocksByProjection`) | `p3d_cam[2] > min_distance` (`:101`); **return value of `sensor.project` ignored** (`:105`) | drops blocks with `z ≤ 0`; uses an uninitialised `u_c` on failure (latent bug, also for `Lidar`) |
| `core/src/rays/sphere_tracer.cu:192/239` (kernels) | `depth = t · ray.z()` (`:232`, `:282`); API takes `const Camera&` (`core/include/nvblox/rays/sphere_tracer.h:59–163`) | sphere tracing is Camera-only and writes z-depth |
| `core/src/integrators/projective_appearance_integrator.cu:91–163` | `kIsCamera = std::is_same_v<SensorType, Camera>`: projection-based block selection and sphere tracing are used only for `Camera`; other sensors must pass a depth image | DS color/thermal without an aligned depth image would `CHECK`-fail |
| `core/include/nvblox/integrators/internal/cuda/projective_integrators_common.cuh` / `impl/...common_impl.cuh:22–48` (`projectThreadVoxel`, `doesVoxelHaveDepthMeasurement`) | generic: `sensor.project`, `sensor.getDepth`, `sensor.interpolateDepthImage` | **works** |
| `core/include/nvblox/primitives/scene.h:85` (`generateDepthImageFromScene<SensorType>`) | generic: `vectorFromPixelIndices().normalized()` then `getDepth` | **works**, so synthetic DS depth images come for free |
| `core/include/nvblox/semantics/image_masker.h:46/63`, `core/include/nvblox/mapper/multi_mapper.h:193/232`, `Mapper::updateFlat*Mesh` / `getFrustumFilteredIndices` (`mapper.h:317–343, 907`), `projective_texturing/*` | `const Camera&` only | out of scope: human masks, flat mesh, texturing |
| Depth preprocessing (`core/include/nvblox/sensors/depth_preprocessing.h`) | image-only (dilation of invalid pixels) | **works** |

**Conclusion:** the projective integrators (TSDF, occupancy, freespace, decay, dynamics,
back-projection, appearance with a depth image) are already sensor-generic. A new sensor type
plus a correct `getViewAABB` gets depth and RGB-D integration working. Color/thermal *without*
an aligned depth image additionally needs a templated sphere tracer and a fixed
projection-based block selection.

### 1.5 ROS side: `CameraInfo` → `Camera`

- `conversions::cameraFromMessage` (`nvblox_ros/src/lib/conversions/image_conversions.cpp:29`)
  only reads `K` and `width/height`. **`distortion_model` and `D` are silently ignored.** There
  is no check or rejection anywhere, so a fisheye `CameraInfo` today is integrated as a pinhole
  without warning.
- Callers:
  - `NvbloxNode::processDepthImage` (`nvblox_ros/src/lib/nvblox_node.cpp:1027`, mask camera
    `:1030`) → `multi_mapper_->integrateDepth(...)` (`:1054–1058`);
  - `processColorImage` (`:1231`) → `integrateColor(...)` (`:1257–1260`);
  - `CameraCache` (`nvblox_ros/src/lib/camera_cache.cpp:36`, compares only K/size in `:25`);
  - `rosbag_data_loader.cpp:236`.
- Debug output: `publishBackProjectedDepth` is already a template (`nvblox_node.cpp:1150`).
  `publishHumanDebugOutput` takes `const Camera&` (`:1112`).
- There is no thermal *image* subscriber yet. Thermal currently reaches the map only through
  the LiDAR pointcloud (`MultiModalLidar.MD`).
- Per-sensor ROS parameter precedent: `lidar_<i>.*` (`nvblox_ros/src/lib/node_params.cpp:190`).

---

## 2. Design decisions

### D1. New sensor type `DoubleSphereCamera`, not a variant of `Camera` — **recommended**

| | New type `DoubleSphereCamera` | DS as an "optional distortion" inside `Camera` |
|---|---|---|
| Depth convention | own `getDepth` (range) | `Camera::getDepth` would have to switch between z and range at runtime; every caller that assumes z (`getNormalizedViewport`, `Frustum`, sphere tracer, `<Camera>` specialisations) silently breaks |
| FoV > 180° | natural | `project` rejects `z ≤ 0` by construction; needs branches everywhere |
| GPU cost | no runtime branch; separate kernel instantiation | branch in every `project`/`unproject` of every pinhole user |
| Integrator/state separation | own `PosedDepthImage<DoubleSphereCamera>`, own viewpoint cache entries | mixed with pinhole state |
| Cost | `NVBLOX_INSTANTIATE_SENSOR(DoubleSphereCamera)` (compile time), a few explicit instantiations | fewer instantiations |

`sensor_modality()` returns **`kCamera`**. A DS camera then uses the camera integrator instances
and parameters (`max_integration_distance_m`, weighting) and bilinear appearance interpolation,
which is correct for dense images. Do not add a new `SensorModality`. Nothing in the code
equates `kCamera` with the `Camera` class: the only type check is `is_same_v<..., Camera>` in
the appearance integrator, which section 3 replaces.

### D2. Depth convention: **range (Euclidean distance along the ray)**

- z-depth is undefined or negative for FoV ≥ 180° and badly conditioned near 90° off-axis.
- Range matches `Lidar`, and the generic kernels (`depth · vectorFrom…`, `getDepth`) are
  convention-agnostic.
- `getDepth(p) = p.norm()`; `vectorFrom…` returns the unit ray from the unprojection formula;
  `unproject(u, d) = d · ray`.
- For drivers that publish z-depth (e.g. a fisheye *rendered* as z-buffer), add an optional
  ROS-side conversion `range = z / ray.z` (valid only where `ray.z > 0`; other pixels → 0). The
  conversion is a small kernel in `nvblox_ros`, controlled by a parameter (see D3). Default:
  range.

### D3. How `CameraInfo` carries `xi`, `alpha`

`sensor_msgs/CameraInfo` has no DS model, but `distortion_model` is a free string. Proposal:

- **Primary: `distortion_model == "double_sphere"`, `D = [xi, alpha]`**, `K` as usual (`fx, fy,
  cx, cy`). This is self-describing, travels in bags, and needs no extra configuration.
  Upstream drivers or a small relay node fill it from a Kalibr (`ds`) or Basalt calibration.
  Also accept `"ds"` as an alias.
- **Fallback: per-camera ROS parameters** for drivers that cannot be changed:
  `camera_<i>.camera_model` (`"auto"` | `"pinhole"` | `"double_sphere"`),
  `camera_<i>.ds_xi`, `camera_<i>.ds_alpha`, `camera_<i>.depth_is_range` (default `true`). With
  `"double_sphere"` they override `D`; `K` still comes from `CameraInfo`. The indexing follows
  `lidar_<i>.*` and the existing `camera_<i>` topic indexing.
- **Also fix the silent pinhole fallback:**

  | `distortion_model` | `D` | Action |
  |---|---|---|
  | `""`, `plumb_bob`, `rational_polynomial` | all-zero or empty | pinhole (unchanged) |
  | `plumb_bob`, `rational_polynomial` | non-zero | `RCLCPP_WARN_ONCE`, then pinhole, or pass `RadialTangentialDistortionParams` (already supported by `Camera`; separate small change) |
  | `equidistant` / unknown | — | `RCLCPP_ERROR_ONCE` and drop the frame |

### D4. View/block selection for FoV > 180°

- **Raycast path** (`getBlocksInImageViewRaycast`, used by all depth integrators and by
  appearance-with-depth): it is generic. It only needs a correct, reasonably tight
  `getViewAABB`.
- **`DoubleSphereCamera::getViewAABB(T_L_C, min_depth, max_depth)`**:
  1. Precompute, at construction or lazily on the host, a set of boundary unit rays: rays of
     image-border pixels clipped to the valid unprojection region, plus rays on the valid-region
     circle `r² = 1/(2α−1)` if it lies inside the image. Store their maximum off-axis angle
     `theta_max`.
  2. For each layer axis `±e_k`, transform it into the camera frame. If the direction is inside
     the FoV (it projects with `project(..., check_viewport=true)` and unprojects validly), the
     extent along that axis is `max_depth`. Otherwise it is the maximum of `max_depth · <ray_i,
     e_k>` over the boundary rays.
  3. Include the origin. The box is then exact up to boundary sampling; add one block of
     margin.

  This handles FoV < 180° (tight, like the pinhole pyramid) and FoV ≥ 180° (approaches the
  LiDAR-style box) with one algorithm. A simpler first version, sensor-centred
  `[−d, d]³` like `Lidar::getViewAABB` (`lidar_impl.h:203`), is correct but slower for large
  `max_integration_distance_m`. It can be step 1.
- **Projection path** (`getBlocksInImageViewProjection`, used only for appearance integration
  without depth): fix the generic `getVisibleBlocksByProjection` (`view_calculator_impl.h:86`)
  to:
  - test `sensor.getDepth(p) > min_distance` instead of `p.z()`;
  - honour the `project()` return value.

  This also fixes the uninitialised `u_c` bug. The `<Camera>` specialisation stays.
- **`Frustum` / `getViewFrustum`** is not needed. It is only used for flat-mesh/frustum filtering
  (`Mapper::getFrustumFilteredIndices`, Camera-only). Out of scope.

### D5. Invalid pixels / directions

- **Unprojection:** for pixels outside the valid region, `vectorFrom…` returns `Vector3f::Zero()`
  and a new `__host__ __device__ bool isPixelUnprojectable(const Vector2f&)` reports it. All
  existing callers read depth first and skip `depth ≤ 0`:
  - `view_calculator_impl.cuh:92`;
  - `image_projector_impl.cuh:36`;
  - the fisheye area outside the image circle is 0 in practice.

  A zero ray therefore produces no points. The sphere tracer must check explicitly, because it
  normalises the ray.
- **Projection:** `project()` returns `false` if `!allFinite(p)`, if `d1 < min_depth` (min
  *range*, same meaning as `Lidar::isInValidRange`), or if `z ≤ −w2·d1`. The viewport check is
  as in `Camera`. Optional: a circular-mask radius parameter for lenses whose image circle is
  smaller than the sensor.

---

## 3. Proposal

### c1. `DoubleSphereCamera` sensor (core)

New `core/include/nvblox/sensors/double_sphere_camera.h`,
`core/include/nvblox/sensors/internal/impl/double_sphere_camera_impl.h` and
`core/src/sensors/double_sphere_camera.cpp` (host-only: `getViewAABB`, `operator<<`):

```cpp
class DoubleSphereCamera : public SensorBase {
 public:
  DoubleSphereCamera(float fu, float fv, float cu, float cv, float xi, float alpha,
                     int width, int height);
  __host__ __device__ bool project(const Vector3f& p_C, Vector2f* u_C,
                                   float min_depth = kDefaultMinProjectionDepth,
                                   bool check_viewport = true) const;
  __host__ __device__ float getDepth(const Vector3f& p_C) const { return p_C.norm(); }
  __host__ __device__ Vector3f vectorFromImagePlaneCoordinates(const Vector2f&) const; // unit
  __host__ __device__ Vector3f vectorFromPixelIndices(const Index2D&) const;            // +0.5
  __host__ __device__ Vector3f unprojectFromImagePlaneCoordinates(const Vector2f&, float) const;
  __host__ __device__ Vector3f unprojectFromPixelIndices(const Index2D&, float) const;
  __host__ __device__ bool isPixelUnprojectable(const Vector2f&) const;
  __host__ __device__ static bool interpolateDepthImage(...);   // nearest, as Camera
  __host__ AxisAlignedBoundingBox getViewAABB(const Transform&, float, float) const;   // D4
  static constexpr SensorModality sensor_modality() { return SensorModality::kCamera; }
  // accessors fu/fv/cu/cv/xi/alpha/width/height/rows/cols, operator==, Hash
 private:
  float fu_, fv_, cu_, cv_, xi_, alpha_, w2_;   // w2_ and the r² limit precomputed in ctor
  float max_r2_;                                // +inf if alpha <= 0.5
  int width_, height_;
};
```

- Validate in the constructor (`CHECK`): `0 ≤ alpha ≤ 1`, `fx, fy > 0`, width/height > 0. Warn
  if `|xi| > 1`.
- `operator==` compares all 6 intrinsics plus the size. `ViewpointCache` needs it.
- Use the same pixel-centre convention as `Camera` (`+0.5` in `vectorFromPixelIndices`).

### c2. Instantiation

| File | Change |
|---|---|
| `core/src/integrators/instantiations/double_sphere_camera_inst.cu` (new) | `NVBLOX_INSTANTIATE_SENSOR(DoubleSphereCamera)` |
| `core/CMakeLists.txt:112` | add the new `.cu` and `src/sensors/double_sphere_camera.cpp` |
| `core/src/integrators/projective_appearance_integrator.cu` (~line 560) | `NVBLOX_INSTANTIATE_APPEARANCE_INTEGRATE_FRAME({Color,Thermal,Feature}Layer, DoubleSphereCamera)` |
| `core/include/nvblox/nvblox.h:103–112` | include the new header |

`depthImageFromPointcloudGPU` / `depthAndAttributeImagesFromPointcloudGPU` are also in the
macro. They `CHECK` `kLidar` at runtime, so instantiating them for DS compiles but must never be
called. That is acceptable, the same as for `Camera` today.

### c3. View calculation (core)

- `DoubleSphereCamera::getViewAABB` as in D4. Start with the sensor-centred cube, then the tight
  version.
- `core/include/nvblox/integrators/internal/impl/view_calculator_impl.h:101–106`: replace the
  `z` test by `getDepth`, and use the `project()` result with `check_viewport=false`.

### c4. Sphere tracer generic over `SensorType` (core)

Needed for color/thermal from a DS camera **without** an aligned DS depth image. This is the
main use case: fisheye RGB or thermal plus depth from LiDAR or another camera.

- `core/include/nvblox/rays/sphere_tracer.h:59–163`, `core/src/rays/sphere_tracer.cu:134–330`:
  - template `renderImageOnGPU`, `renderRgbdImageOnGPU`, `getSubsampledImageSize` and the
    kernels `sphereTracingKernel*` on `SensorType`;
  - write `depth = sensor.getDepth(t · ray)` instead of `t · ray.z()` (`:232`, `:282`). This is
    identical for `Camera`;
  - skip zero rays (D5);
  - instantiate for `Camera` and `DoubleSphereCamera`.
- `core/src/integrators/projective_appearance_integrator.cu:91–163`: replace
  `kIsCamera = std::is_same_v<SensorType, Camera>` with
  `kSupportsSphereTracing = SensorType::sensor_modality() == SensorModality::kCamera`.

The appearance kernel subsamples by `u_px / depth_subsample_factor`
(`projective_integrator_impl.cuh:141`). This is valid for DS as well, because `project` is
linear in `fx, fy, cx, cy` after the normalised step.

### c5. Mapper / MultiMapper (core)

- Nothing to add for `integrateDepth`, `integrateColor` and `integrateThermal`. They are
  templates (`mapper.h:165–230`, `multi_mapper.h:150–256`), and freespace/decay use
  `PosedDepthImage<SensorType>`.
- `MultiMapper::integrateDepth(depth, mask, ..., SensorType, SensorType)`
  (`multi_mapper_impl.h:127`) calls `ImageMasker::splitImageOnGPU(const Camera&, ...)`. Leave it
  Camera-only; the ROS side rejects mask + DS (r3).

### r1. `CameraInfo` → sensor (ROS)

`nvblox_ros/include/nvblox_ros/conversions/image_conversions.hpp:42`,
`nvblox_ros/src/lib/conversions/image_conversions.cpp:29`:

```cpp
using CameraModel = std::variant<Camera, DoubleSphereCamera>;
std::optional<CameraModel> cameraModelFromMessage(
    const sensor_msgs::msg::CameraInfo&, const CameraModelOverride& override, rclcpp::Logger);
```

- Implements the D3 table. Keep `cameraFromMessage` for the fuser node and the rosbag loader,
  but make it `LOG(WARNING)` on a DS or distorted `CameraInfo`.
- `CameraCache` (`camera_cache.cpp`) stores `CameraModel` and compares with `operator==`.
  The current comparison ignores distortion.

### r2. Parameters (ROS)

`nvblox_ros/include/nvblox_ros/node_params.hpp`, `nvblox_ros/src/lib/node_params.cpp` (next to
the `lidar_<i>.` loop at `:190`):

| Parameter | Default | Meaning |
|---|---|---|
| `camera_<i>.camera_model` | `"auto"` | `auto` = from `CameraInfo.distortion_model`; `pinhole`; `double_sphere` |
| `camera_<i>.ds_xi`, `camera_<i>.ds_alpha` | `NaN` | override `D` when `camera_model == double_sphere` |
| `camera_<i>.depth_is_range` | `true` | `false`: convert z-depth → range on GPU (D2) |
| `camera_<i>.valid_radius_px` | `0` | optional circular image mask; 0 = disabled |

`<i>` is the camera index used for `camera_<i>/depth` and `camera_<i>/color` subscriptions
(`nvblox_node.cpp:253/301`). Depth and color of camera `i` share the override unless split
later into `depth_` / `color_` prefixes (open question).

### r3. Dispatch in the node (ROS)

`nvblox_ros/src/lib/nvblox_node.cpp`:

- `processDepthImage` (`:970–1087`): build the `CameraModel`, then wrap the integration
  (`:1054–1058`) and `publishBackProjectedDepth` (`:1084`) in `std::visit`. For DS with
  `depth_is_range == false`, run the conversion kernel first. With a mask
  (`mask_img_opt`) and DS: `RCLCPP_ERROR_ONCE` and integrate without the mask, or drop the
  frame (human/dynamic masks are Camera-only, see c5). `publishHumanDebugOutput` stays
  Camera-only.
- `processColorImage` (`:1182–1270`): `std::visit` around `integrateColor`. It works without a
  depth image via c4.
- `nvblox_ros/include/nvblox_ros/nvblox_node.hpp`: the member `depth_camera_` stays local.
  `std::visit` lambdas call the templated `multi_mapper_` methods.

### r4. Thermal camera input (ROS, optional, depends on `MultiModalLidar.MD` b1/b2)

There is no thermal image subscriber today. Add `camera_<i>/thermal/image` + `camera_info`
(`32FC1` in °C, or `16UC1` with the `thermal_scale`/`offset` from the LiDAR params) →
`multi_mapper_->integrateThermal(...)` with `std::visit`. Core support exists:
`Mapper::integrateThermal` (`mapper_impl.h:208/229`) and `thermal_integrator` in
`MapperIntegrators`. This is the main payoff for fisheye thermal cameras.

### Files to touch, summary

| File | Change |
|---|---|
| `core/include/nvblox/sensors/double_sphere_camera.h` + `internal/impl/double_sphere_camera_impl.h` + `core/src/sensors/double_sphere_camera.cpp` | new sensor (c1) |
| `core/src/integrators/instantiations/double_sphere_camera_inst.cu`, `core/CMakeLists.txt` | instantiation (c2) |
| `core/src/integrators/projective_appearance_integrator.cu` | instantiation, sphere-tracing trait (c2, c4) |
| `core/include/nvblox/integrators/internal/impl/view_calculator_impl.h` | generic projection fix (c3) |
| `core/include/nvblox/rays/sphere_tracer.h`, `core/src/rays/sphere_tracer.cu` | template on sensor, `getDepth` (c4) |
| `core/tests/include/nvblox/tests/sensor_fixture.h`, `core/tests/*.cpp`, `core/tests/CMakeLists.txt` | tests (section 5) |
| `nvblox_ros/{include,src/lib}/conversions/image_conversions.*` | `cameraModelFromMessage`, z→range kernel (r1, D2) |
| `nvblox_ros/{include,src/lib}/camera_cache.*` | store the variant (r1) |
| `nvblox_ros/{include,src/lib}/node_params.*` | `camera_<i>.*` params (r2) |
| `nvblox_ros/src/lib/nvblox_node.cpp`, `nvblox_node.hpp` | dispatch (r3), thermal subscriber (r4) |
| `nvblox_ros/test/unit_tests/` | `CameraInfo` conversion test |

---

## 4. Proposed implementation order

1. **c1 + c2 + unit tests** (projection round trip and reference values). Use the sensor-centred
   cube AABB. This gives DS depth integration (TSDF/occupancy/freespace) in core, which can be
   verified with synthetic scenes.
2. **c3**: tight `getViewAABB` and the generic projection fix. Compare the block counts and
   timers `view_calculator/raycast` against step 1.
3. **r1 – r3**: ROS `CameraInfo` handling and dispatch. Fisheye RGB-D works end to end.
4. **c4**: templated sphere tracer. Fisheye color without aligned depth works.
5. **r4**: thermal fisheye camera input into `ThermalLayer`.

## 5. Testing

- **`core/tests/test_double_sphere_camera.cu`** (new, pattern of `test_camera.cu`; host *and*
  device kernels):
  - **Round trip:** grid of pixels in the valid region → `vectorFromImagePlaneCoordinates` →
    `project` returns the same pixel (< 1e-3 px). Also random rays in the valid cone, including
    `z < 0` for parameters with FoV > 180° → `project` → unproject returns the same unit ray.
  - **Unit norm:** `|vectorFrom…| = 1`. `unproject(u, d).norm() == d` and `getDepth`
    consistent.
  - **Reference values:** a few `(p, u)` pairs from an independent implementation, e.g. Basalt
    `DoubleSphereCamera` or a 20-line Python/NumPy script of section 0 committed under
    `core/tests/data/`. Use published calibrations, e.g. the Basalt TUM-VI / EuRoC DS
    calibrations.
  - **Degenerate cases:**
    - `xi = 0, alpha = 0` matches `Camera::project` for `z > 0`;
    - `alpha = 0.5` boundary;
    - `alpha > 0.5`: pixel just inside or outside `r² = 1/(2α−1)` → `isPixelUnprojectable`;
    - point at `z = −w2·d1 ± ε` → `project` false/true.
  - **`getViewAABB`:** for random poses, every `T_L_C · (max_depth · ray(u))` over all valid
    pixels lies inside the AABB, and the AABB volume is ≤ the cube version.
- **Typed integration tests:**
  - add `DoubleSphereCamera` (FoV ≈ 190°) to `SensorFixture`
    (`core/tests/include/nvblox/tests/sensor_fixture.h`);
  - add it to `SensorTypes` in `core/tests/test_scene.cpp:108`, `core/tests/test_dynamics.cpp:42`
    and the trait list in `core/tests/test_tsdf_integrator.cpp:103`.

  Synthetic depth comes from `Scene::generateDepthImageFromScene<SensorType>`, which is
  generic. Then integrate and compare the TSDF with the ground-truth SDF, as for `Camera`.
  Include a test where geometry lies *behind* the image plane (`z < 0`) and must be
  reconstructed.
- **Appearance:** constant-color scene. Integrate a DS color image (a) with the DS depth image,
  (b) without depth (sphere tracing, after c4). Check that `ColorLayer` voxels in the band have
  the expected color.
- **ROS unit test** (`nvblox_ros/test/unit_tests/`): `cameraModelFromMessage` for `""`,
  `plumb_bob` zero/non-zero `D`, `double_sphere` with `D=[xi, alpha]`, unknown model, and
  parameter override.
- **ROS end to end:** a fisheye bag or Isaac Sim fisheye render with `CameraInfo` patched to
  `double_sphere`. Check `~/back_projected_depth/<frame>` aligns with the map, and that the
  mesh/color layer covers the periphery. Use `depth_is_range` according to the simulator
  output.
- **Performance:** timers `tsdf/integrate/get_blocks_in_view`, `color/integrate/sphere_trace`,
  and `ros/depth/integrate` against a pinhole camera of equal pixel count.

## 6. Open questions

- **Depth source.** Which sensor provides DS-aligned depth: a fisheye stereo matcher, a
  simulator, or none, with only color/thermal from the fisheye and depth from LiDAR? If none,
  steps 1–3 are only for testing, and c4 (sphere tracing) moves up in priority.
- **Depth convention of the actual source** (range vs z-depth). This decides the default of
  `depth_is_range`.
- **`CameraInfo` producer.** Can the driver or a relay publish `distortion_model =
  "double_sphere"`, or must the per-camera param override be the primary path?
- **Separate depth/color overrides.** Can depth and color of `camera_<i>` have different
  models? Then the parameters need `camera_<i>.depth.*` / `camera_<i>.color.*`.
- **Other fisheye models.** Kannala–Brandt (`equidistant`, OpenCV fisheye) is what most
  `CameraInfo` producers emit. With the type-per-model design it would be one more sensor class
  plus instantiation. Is it worth adding together, possibly as a shared `FisheyeCamera<Model>`
  template?
- **Human/dynamic masks with DS** (`ImageMasker` is Camera-only). Not proposed.
- **Mesh streaming / flat mesh in view** (`getFrustumFilteredIndices`, Camera frustum). Is a DS
  view needed there, or is the last pinhole/LiDAR view enough?
