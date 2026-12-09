# Sensor models and calibrations

This document describes every geometric, temporal, photometric and radiometric model and
calibration used by the multi-modal mapping and post coloring pipeline of this branch
(`feature/multiModalLidar`), how each one enters the computation, where its parameters come from,
and what was measured about its accuracy. Paths are relative to `src/isaac_ros_nvblox/`;
`core/` is `nvblox_ros/nvblox_core/nvblox/`.

Notation: `p_C` is a 3D point in the frame of sensor `C`, `T_A_B` maps points from frame `B` to
frame `A` (`p_A = T_A_B p_B`), `L` is the map (layer) frame, `u = (u, v)` are continuous image
coordinates with the origin at the outer corner of the first pixel (pixel `(i, j)` has its center
at `(i + 0.5, j + 0.5)`).

---

## 1. Camera models (intrinsic calibration)

### 1.1 Pinhole camera (`Camera`, `core/include/nvblox/sensors/camera.h`)

Used for the RGB-D cameras and the synthetic test data.

```
u = f_u x / z + c_u,     v = f_v y / z + c_v,      depth(p_C) = z
```

Parameters: `K` of `sensor_msgs/CameraInfo` (`f_u = K[0]`, `f_v = K[4]`, `c_u = K[2]`,
`c_v = K[5]`). nvblox supports Brown–Conrady distortion in the core, but the ROS conversion
(`conversions::cameraModelFromMessage`) does not pass `D` on: images must be rectified. If `D` is
non-zero (e.g. the athena RGB-D cameras, `rational_polynomial`, `k1 = 0.057`, `k2 = -0.073`), a
warning is printed once and the image is treated as undistorted.

### 1.2 Double sphere camera (`DoubleSphereCamera`, `core/include/nvblox/sensors/double_sphere_camera.h`)

Model of Usenko, Demmel and Cremers (*The Double Sphere Camera Model*, 3DV 2018), used for the
athena wide-angle (fisheye) cameras. Parameters `f_u, f_v, c_u, c_v, ξ, α`.

Projection of `p_C = (x, y, z)`:

```
d1 = |p_C|
d2 = sqrt(x² + y² + (ξ d1 + z)²)
den = α d2 + (1 − α)(ξ d1 + z)
u = f_u x / den + c_u,   v = f_v y / den + c_v
```

valid if `z > −w2 d1` with
`w1 = α/(1−α)` for `α ≤ 0.5`, else `(1−α)/α`, and `w2 = (w1 + ξ) / sqrt(2 w1 ξ + ξ² + 1)`.

Unprojection of `u`:

```
m_x = (u − c_u)/f_u,  m_y = (v − c_v)/f_v,  r² = m_x² + m_y²       (valid if α ≤ 0.5 or r² ≤ 1/(2α − 1))
m_z = (1 − α² r²) / (α sqrt(1 − (2α − 1) r²) + 1 − α)
s   = (m_z ξ + sqrt(m_z² + (1 − ξ²) r²)) / (m_z² + r²)
ray = normalize(s m_x, s m_y, s m_z − ξ)
```

Conventions that differ from the pinhole camera:

- **Depth is the range** `|p_C|`, not `z` (z is undefined beyond 90° off-axis). Rendered depth
  images (sphere tracing), occlusion tests and the TSDF/appearance integration use the sensor's
  `getDepth`, so both conventions coexist.
- Rays are unit vectors; pixels outside the valid region give a zero ray (no depth, no color).
- Unprojection additionally rejects rays with `z ≤ −w2` (unit ray). Near the border of the valid
  region (`r² → 1/(2α−1)`) the model folds over, and without this test 10 of ~19 000 sampled
  pixels of the athena calibration produced rays that do not project back (found by the
  round-trip test, `core/tests/test_double_sphere_camera.cpp`).
- View frustum: the axis aligned bounding box of the view is computed from a 33×33 grid of image
  rays plus a margin of one angular sample, which also covers fields of view beyond 180°.

Verification (`core/tests/test_double_sphere_camera.cpp`): projection/unprojection round trip
< 2·10⁻³ px including rays beyond 90° off-axis; `ξ = α = 0` equals the pinhole projection
(< 10⁻³ px); a synthetic room mapped with a 149° half field of view camera gives a median
sphere-traced range error of 1.5 cm at 5 cm voxels (41 k of 54 k compared pixels beyond 90°);
floor and wall colors 100 % correct.

**Athena parameters** (`extended_image_geometry_msgs/ExtendedCameraInfo`, `camera_model: "ds"`,
`intrinsics = [ξ, α, f_x, f_y, c_x, c_y]`, 3840×3032 px), as recorded in `tunnel_loop`:

| camera | ξ | α | f_x | f_y | c_x | c_y |
|---|---|---|---|---|---|---|
| front | 0.27220 | 0.76585 | 1066.55 | 1066.28 | 1787.0 | 1640.0 |
| back  | 0.27220 | 0.76585 | 1066.55 | 1066.28 | 1744.0 | 1527.0 |

Both cameras share ξ, α and the focal lengths and have integer principal points, which is
consistent with the statement that the calibration is only roughly fitted.

### 1.3 Intrinsics of reduced images (`fisheye_camera_relay.py`)

The relay decodes the JPEG images at `1/r` of the resolution (`r ∈ {1, 2, 4, 8}`, default 4,
i.e. 960×758 px) and may crop at the right/bottom to a multiple of `m` pixels. With the
continuous coordinate convention above, a pixel center `u_full + 0.5` maps to `(u_full + 0.5)/r`,
hence, for a calibration that uses the integer-center convention (`c` is the pixel *index* of the
principal point):

```
f' = f / r,      c' = (c + 0.5)/r − 0.5,      ξ' = ξ,  α' = α
```

ξ and α are dimensionless and invariant under scaling, because projection is linear in
`(f_u, f_v, c_u, c_v)` after the normalization by `den`. Cropping at the right/bottom does not
change the intrinsics. The relay publishes `CameraInfo` with `distortion_model: "double_sphere"`,
`D = [ξ, α]` and the scaled `K`, which `cameraModelFromMessage` turns into a
`DoubleSphereCamera` (`D` must have ≥ 2 entries, `α ∈ [0, 1]`, `f > 0`). `ExtendedCameraInfo`
itself is not a dependency of `nvblox_ros`.

### 1.4 Valid image region (masks)

- **Image circle**: the `mask` of `ExtendedCameraInfo` (full resolution, values 50–255 at the
  soft edge). The relay thresholds it at 128, downsamples it with area averaging, keeps only
  fully valid pixels and erodes it by 1 % of the image width (removes the dark rim of the lens).
  Written once as `<static_image_mask_directory>/<frame_id>.png`.
- **Robot self mask** per image (`hector_depth_self_filter`, type `wideangle`, athena config
  `athena_software_launch/configs/wideangle_self_filter_config.yaml`): the robot model (URDF from
  `robot_description`, joint transforms from TF, so moving flippers and the arm are included)
  is rendered with the double sphere model at `filter_resolution_fraction = 0.25` of the camera
  resolution, padded by 2 cm per link (flippers 1 cm extra) and dilated by 2 px. 255 = valid,
  0 = robot. It is rendered for the stamp of the relay image, so image and mask are exactly
  synchronized.
- nvblox combines both (`valid = image circle ∧ self mask`, `segmentation_mask_type: valid`),
  integrates only valid pixels and stores the combined mask with each keyframe.

---

## 2. Extrinsic calibration (spatial)

All sensor poses come from TF: `T_L_C(t) = T_map_odom(t) · T_odom_base(t) · T_base_C`, with the
static chain `T_base_C` from the robot description (e.g. `base_footprint_link → base_link →
chassis_link → back_sensor_mount_link → back_wideangle_link → back_wideangle_optical_frame`).
The pipeline does not estimate any extrinsics; they are used as recorded (`/athena/tf_static`).

Measured consistency on `tunnel_loop` (mesh from the LiDAR map rendered into keyframes with the
recorded pose and the double sphere model, compared with the image):

- **front fisheye**: image and geometry agree visibly (e.g. door frames, trees, a sign; front
  keyframes 100 and 197), within a few pixels at 960 px width;
- **back fisheye**: offsets of up to ~50 px (~10°) in some keyframes (e.g. 404, 101), visible as
  a discontinuity at the stitching region of the two cameras and as shifted window/sign colors
  in the post-colored mesh;
- an automatic estimate (rotation of each keyframe that aligns mesh depth edges with image
  Canny edges, 12 keyframes per camera) was inconclusive: per-keyframe estimates scatter by
  8–9° (inter-quartile range) around a median near zero for both cameras, because natural edges
  (pavement joints, shadows, vegetation) dominate the score.

A feature-based calibration is planned (`DoubleSphereCamera.MD`, "TODO: Feature-based fisheye
calibration").

**Update 2026-12-08: calibration from `hector_calibration_tools`.**
`hector_double_sphere_multi_cam_calibration`, results in `hector_athena_calibration/config/calibration/` (estimated on `tunnel_loop`)
provides double sphere intrinsics of both wide-angle cameras (`wideangle_intrinsics.yaml`, front
fx 1034.2 / xi 0.2465 / alpha 0.7571 at 3840 × 3032 vs. the factory 1066.6 / 0.272 / 0.766) and
`T_base_link_sensor` for both LiDARs and both cameras (`extrinsics.yaml`, variants `urdf` / `chain` /
`graph`, default `graph`; front camera 1.7° / 1.7 cm from the URDF; front LiDAR is the anchor).
Live, `launch/calibration_overwrite.launch.py` of `hector_athena_calibration` replaces `tf_static` and the camera
info of a played bag. Recorded keyframes are rewritten offline with
`nvblox_textured_mesh/prototypes/recalib_keyframes.py <kf_in> <kf_out> <calib_dir> [--extrinsics graph]`
(intrinsics scaled with the pixel-centre convention of §1.3; poses `world_T_cam · T_base_cam(urdf)⁻¹ ·
T_base_cam(graph)`, valid because the bag's `tf_static` is the URDF; images are symlinked).
Effect, measured with `prototypes/kf_edge_alignment.py` (mesh depth edges vs. image Canny edges, 97
front keyframes, quarter resolution): median distance 2.74 px (factory) → 2.32 px (intrinsics) →
1.91 px (+ extrinsics); within 1 px 32.2 → 34.4 → 36.9 %. The intrinsics alone move a pixel by 1.7 px
(centre) to 6 px (image edge) at half resolution. Object labelling (MetaObjects.MD §3.18) doubled its
mean object IoU with the calibrated keyframes (0.08 → 0.18). The back camera's calibrated extrinsics
were not applied to keyframes at first (the back keyframes showed the ~10° offsets above).

**Back wide-angle camera (2026-12-08).** `prototypes/back_keyframes.py` adds back-camera keyframes to a
calibrated front set from the bag: for each front keyframe the back image closest in time (|dt| ≤ 50 ms,
288 of 290), pose `map_T_odom · odom_T_base_footprint` (tf, interpolated) `· base_footprint_T_base_link ·
T_base_back` (`extrinsics.yaml`, `graph`), calibrated back intrinsics. Check: the same chain with the
front mount reproduces the front keyframe poses exactly (0.00 cm, ≤ 0.02°). Mask: the static mask of
`hector_athena_calibration/config/back_wideangle_mask.png` only removes the area outside the image circle,
and `fisheye_self_mask.py` over the whole bag misses the flipper plates (the flippers move at the start);
so the robot is estimated from the selected back images (pixels at the exposure-normalised median image,
absolute deviation < 0.12, holes filled, dilated 12 px): housing and both flipper plates, 16 % of the
image; 15 keyframes whose robot region differs (flippers moving) are dropped -> 273 back keyframes.
Alignment (`kf_edge_alignment.py`, back keyframes): median 2.87 px with the `graph` mount and also with the
URDF mount; per keyframe 1.0 px (structured near geometry: door frames, passages) to 6.7 px (keyframes
with noisy far mesh edges), so the metric cannot tell the two mounts apart for this camera; visually the
mesh edges fit door frames and passages. Results: `kf_coarse15_fb` (front + back keyframes),
`calib_mesh/post_fine_fb.ply` (1.02 M of 1.35 M vertices colored, front only 0.77 M),
`textured_export_fb`. The back camera's colors differ slightly from the front's (no cross-camera
photometric calibration), and pavement shows streaks.

---

## 3. Temporal calibration

- **Stamps**: images and point clouds are used with their header stamps (fisheye images
  ≈ 0.07 s, point clouds ≈ 0.10 s before their reception in the bag); the relay keeps the stamp
  of the compressed image.
- **Pose interpolation**: TF (tf2) interpolates translations linearly and rotations by slerp
  between the localization messages (~10 Hz).
- **Localization latency**: `map → odom` and `odom → base_footprint_link` are stamped 6.4 s
  before their reception, i.e. a pose for sensor time `t` is available about 6.4 s later. nvblox
  therefore buffers the sensor data (`maximum_input_queue_length: 400` for 2 lidars × 10 Hz +
  2 cameras × 5 Hz) until the pose exists. With the default queue of 10 almost all data was
  dropped.
- **LiDAR motion compensation** (deskewing): every point has a relative time `t_i` (uint32 ns,
  field `t`); the scan is integrated with the poses at the header stamp `t_0` and at
  `t_0 + max_i t_i` (scan end, ~0.1 s), interpolated per point. A point cloud whose scan-end pose
  is not available yet is now retried instead of dropped (`processPointcloudQueue`,
  requeue on failure); before, ~60 % of the scans were lost when poses lagged.
- **Measured image–pose offset**: evaluating the mesh–image edge alignment for poses at
  `t + δ`, `δ ∈ [−1, 1] s`, showed no consistent optimum (mean scores within ±3 %); the pose at
  `δ = 0` reproduces the keyframe pose stored by nvblox exactly (0.0 cm, ≤ 0.02°). A time offset
  is therefore not a dominant error source at the robot's speeds.

---

## 4. LiDAR model (`Lidar`, `core/include/nvblox/sensors/lidar.h`)

Point clouds are converted to a spherical depth image of `W × H` cells (azimuth 360°, elevation
from `−θ_below` to `+θ_above`); the TSDF is integrated projectively against this image. For a
voxel, the depth is looked up by

1. bilinear interpolation of the four neighbouring cells if all are valid and differ by at most
   `linear_interpolation_max_allowable_difference_vox` voxels, else
2. the nearest cell if the voxel is within `nearest_interpolation_max_allowable_dist_to_ray_vox`
   voxels of that cell's ray.

Athena (2× Livox Mid-360, non-repetitive scan, ~11 k valid points per 0.1 s, elevation −7°…52°):
`W × H = 360 × 32`, `θ_below = 0.14 rad`, `θ_above = 0.93 rad`, minimum range 0.5 m, thresholds
4 and 2 voxels (new parameters `lidar_[<i>.]linear_interpolation_max_allowable_difference_vox`,
`…nearest_interpolation_max_allowable_dist_to_ray_vox`; defaults 2 and 0.5 are tuned for
dense spinning lidars and integrated only a fraction of the surface voxels of the sparse Livox
pattern). The robot's own points are removed before integration by `hector_depth_self_filter`
(type `lidar`, link padding 4 cm for the flippers and 5 cm for the arm, athena
`lidar_self_filter_config.yaml`).

---

## 5. Photometric calibration (`core/include/nvblox/post_coloring/photometric_calibration.h`)

Used only by post coloring. Model for an observation `y` of mesh vertex `v` in keyframe `k` at
normalized image radius `r`:

```
y_vk = c_k + f(r) + x_v,        f(r) = a1 r² + a2 r⁴ + a3 r⁶,
r²  = ((u − c_u)² + (v − c_v)²) / (c_u² + c_v²)
```

- color: `y` is the log luminance `log((R + G + B)/3)`; `c_k` is the log exposure and `f` the log
  vignetting (multiplicative effects). Samples with luminance < 5 or any channel ≥ 250 are not
  used for the estimate.
- thermal: `y` is the temperature; `c_k` is a per-frame offset (e.g. after a flat-field
  correction), `f` the radial offset of lens and housing.

**Estimator.** A subset of at most 20 000 vertices is observed in all keyframes with the same
visibility tests as the coloring (projection, mask, view angle ≤ 75°, distance ≥ 0.2 m,
occlusion against the sphere-traced TSDF with 5 cm tolerance); observations are weighted by
`cos(view angle)/max(1 m, distance)`. Vertices with fewer than two views are dropped. The vertex
values `x_v` are eliminated per vertex (centering of the design rows and values), and the
offsets and the three vignetting coefficients are solved jointly from the dense normal
equations, with ridge regularization (10⁻⁹ on `c_k`, 10⁻⁴ on `a`, relative to the total weight).
Eight iterations of iteratively reweighted least squares with Huber weights (threshold
1.345 σ, σ = 1.4826 · MAD of the residuals) remove the influence of edges, occlusion errors and
moving objects. If the robust residual σ does not decrease, no correction is applied.

**Gauge.** The absolute level is not observable (`c_k + const`, `x_v − const`):

- color (`preserve_mean = true`): the weighted mean of `c_k + f(r)` over all observations is
  zero, so the correction redistributes brightness between the views without brightening or
  darkening the result;
- thermal (`preserve_mean = false`): the `c_k` have mean zero over the keyframes and the image
  center (`f(0) = 0`) is radiometrically correct on average.

**Validity range.** `f` is evaluated with `r² ≤ r²_99`, the 99th percentile of the observed
radii. Without this clamp the polynomial was extrapolated beyond the fisheye image circle
(`r² ≈ 0.35` at the circle edge of the athena cameras) and over-brightened the image border.

**Application.** Color samples are multiplied by `exp(−(c_k + f(r)))` (in floating point, before
averaging), temperatures are reduced by `c_k + f(r)`.

**Results.**

- synthetic data (`multimodal_test_data.py`: color vignetting ×(1 − 0.25 r²), thermal +0.4 °C
  r², no exposure changes): estimated corner vignetting −0.287 (truth log 0.75 = −0.288) and
  +0.396 °C (truth +0.4 °C), exposures ≈ 0; post-colored color MAE 12.0 → 4.8, brightness gain
  1.09 → 1.01, thermal MAE 0.20 → 0.12 °C;
- unit tests: known exposures and vignetting recovered to < 0.01 with 5 % outliers; thermal
  offsets and vignetting recovered, temperature error 0.134 → 0.003 °C;
- athena fisheye (`tunnel_loop`): the first evaluation (residual σ 0.31 → 0.23, over-bright
  results) is **invalid**: until 2026-11-25 `readKeyframes` read every keyframe that carries a
  per-keyframe mask (27 CSV columns) as a *pinhole* camera, so all fisheye post colorings and
  calibrations with self masks used the wrong projection (see section 7). The photometric
  calibration has to be re-evaluated on the fisheye data.

Not modeled: camera response curve (gamma), white balance (the athena fisheyes show a strong
pink/purple tint), spatially varying non-radial effects.

---

## 6. Radiometric calibration (thermal)

Thermal values are converted to °C with a linear scale: `T = s · raw + o`. For radiometric
cameras and point fields in centi-Kelvin: `s = 0.01`, `o = −273.15` (`thermal_image_scale/offset`
for images, `lidar_thermal_scale/offset` for point fields). Raw value 0 (images) or NaN is
invalid. The scene emissivity is not modeled; the synthetic data simulates apparent
temperatures including emissivity (`multimodal_test_data.py`).

---

## 7. Color sampling and blending in post coloring (not a calibration, but sensitive to it)

Per vertex and keyframe the sample is the bilinearly interpolated image value at the projection;
it is skipped if the pixel is masked, the vertex is occluded (rendered depth + 5 cm), the view
angle exceeds 75°, or the color is blown out (all channels ≥ 250, `skip_saturated_colors`).
The sample weight is `q^p` with `q = cos(view angle) · b / max(1 m, distance)`, `p =
weight_exponent` (default 4), and `b` falling linearly to 0 within `border_fraction` (10 %) of
the image size from the image border or, with a mask, from the nearest masked pixel (3-4 chamfer
distance transform). Optional consensus pass (`consensus_sigma`): samples are re-weighted by
`exp(−½ (d/σ)²)` with `d` the RMS distance to the first-pass mean.

With accurate calibration a large `p` gives sharp colors from the best views. With registration
errors of several pixels it puts shifted colors onto neighbouring surfaces; averaging (`p = 1`,
the online color integration) hides them at the cost of sharpness.

**Bug found 2026-11-25:** the keyframe index gained a `mask_file` column (27 columns), but the
reader only recognized the camera model with exactly 26 columns, so masked fisheye keyframes
were silently read as pinhole cameras. The shifted window/sign colors and the poor coverage of
the earlier athena post colorings came mainly from this, not from the calibration. After the
fix (test: fisheye keyframe with mask round trip) post coloring of the athena data colors
686 k instead of 454 k vertices (front keyframes) and reproduces e.g. a red van with its
lettering band at 11 m. The back camera offset (section 2) was measured with an independent
projection and remains valid.

**Long rays in lidar maps.** The sphere tracer used for the occlusion test terminated a ray when
it left observed space; lidar maps have many unobserved gaps in free space, so far surfaces
counted as occluded. Post coloring now steps through such gaps
(`SphereTracer::continue_through_unobserved`, `trace_through_unobserved`), with the step limit
scaled to the ray length (`max_ray_length_m`, default 50 m). Occluders that are not in the map
cannot occlude. Neither
the per-vertex colors (5 cm vertex spacing) nor the reduced images (¼ resolution) can represent
details below ~5 cm (e.g. lettering); a texture atlas is planned for that.

---

## 8. Verification methods used

| Method | What it checks | Script / test |
|---|---|---|
| Round trip, special cases, AABB containment | double sphere implementation | `core/tests/test_double_sphere_camera.cpp` |
| Synthetic room, sphere tracing vs. ground truth range | fisheye depth/color integration incl. > 90° | same |
| Color a mesh from one keyframe and reproject it into that keyframe | self-consistency of projection, occlusion, masks in post coloring | scratchpad `reproject_check.py` |
| Project colors from one keyframe into other keyframes | consistency between views (cannot detect errors common to similar views) | scratchpad `cross_check.py` |
| Mesh rendered from a keyframe pose over the image | extrinsic + intrinsic + pose accuracy | scratchpad `overlay_mesh.py`, `view_from_keyframe.py` |
| Rotation search of mesh depth edges vs. image edges | per-keyframe rotation error (too noisy on natural scenes) | scratchpad `align_search.py` |
| Time offset search | image–pose time offset | scratchpad `time_search.py` |
| Ground-truth evaluation and benchmark | colors and temperatures on synthetic data | `nvblox_examples_bringup/scripts/evaluate_multimodal_mesh.py`, `multimodal_benchmark.py` |
