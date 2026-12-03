# Post mesh coloring

Goal:

- **a)** record **keyframes** during mapping: image + pose + intrinsics + timestamp + modality
  (camera RGB, LiDAR thermal/color attribute images, later thermal cameras).
- **b)** **after** mapping (ROS service or offline tool), color the final mesh from those
  keyframes instead of from the voxel color layer. Visibility is decided by a depth test, and the
  best views are chosen by view angle, distance, sharpness and exposure.
- **c)** output sharp per-vertex colors first. Later output a UV texture atlas
  (OBJ+MTL+PNG, later glTF). The same pipeline handles scalar modalities (temperature from
  `ThermalLayer` / LiDAR points).

Paths below are relative to `src/isaac_ros_nvblox/`; `core/` is short for
`nvblox_ros/nvblox_core/nvblox/`. Line numbers refer to the current (partly uncommitted)
`feature/multiModalLidar` state.

## Implementation status

Step 1 of the implementation order and the exposure / vignetting compensation are done on
`feature/multiModalLidar`. They cover color **and** thermal cameras:

| Part | Status |
|---|---|
| Keyframe store | `core/include/nvblox/post_coloring/keyframe_store.h`: `KeyframeWriter`, `readKeyframes`, `loadKeyframeImage`. `keyframes.csv` holds the pose as a 3×4 matrix, the intrinsics and the image file. Color keyframes are PNG; thermal keyframes are raw float32 in °C (NaN = invalid) |
| `MeshColorizer<Color / ScalarArray>` | `core/include/nvblox/post_coloring/mesh_colorizer.h`, one thread per vertex and keyframe, O(vertices) memory. Details below the table |
| Photometric calibration | `core/include/nvblox/post_coloring/photometric_calibration.h`: per-keyframe exposure (color) / offset (thermal) and radial vignetting, estimated from the keyframes. Details below the table |
| Shared entry point | `colorizeMeshFromKeyframes()` (`post_coloring.h`), meant for the ROS service and a later offline tool |
| PLY output | `io::outputColorMeshToPly(ColorMesh)` and `io::outputThermalMeshToPly(ThermalMesh)`, for merged meshes |
| ROS recorder | `nvblox_ros/keyframe_recorder.hpp`: pose-novelty selection, a host copy, a writer thread with a bounded queue (frames are dropped with a warning when it is full), and a budget. Hooks in `processColorImage` / `processThermalImage` |
| ROS service | `~/colorize_mesh` (`FilePath`, output folder) writes `post_colored_mesh.ply` and `post_colored_thermal_mesh.ply` |
| Parameters | `keyframes.{enable, directory, min_translation_m, min_rotation_deg, max_count}`, `post_coloring.{max_view_angle_deg, weight_exponent, occlusion_tolerance_m, estimate_exposure, estimate_vignetting}` |
| Tests | `core/tests/test_mesh_colorizer.cpp`: a sub-voxel checkerboard (online error 77 vs. post-colored 0), occlusion, NaN pixels, a keyframe store round trip, the calibration estimator (known exposures and vignetting, 5 % outliers) and thermal keyframes with per-frame offsets and vignetting (error 0.134 → 0.003 °C) |
| Benchmark | `post_coloring: true` per run in `multimodal_benchmark.yaml` |

`MeshColorizer` per vertex and keyframe:

- **Visibility:**
  - occlusion via sphere tracing of the final TSDF;
  - views more oblique than `max_view_angle_deg` are rejected.
- **Sampling:** bilinear; invalid samples (NaN) are skipped.
- **Weighting:**
  - quality q = cos(view angle) · border falloff / max(1 m, distance);
  - weighted mean with weight q^`weight_exponent`.

**Photometric calibration.** An observation y of vertex v in keyframe k is modeled as
`y = c_k + f(r) + x_v` with `f(r) = a1 r² + a2 r⁴ + a3 r⁶`:

- y is the log luminance for color (c_k = log exposure, f = log vignetting, both
  multiplicative) and the temperature for thermal (c_k = per-frame offset, e.g. after a
  flat-field correction, f = radial offset of lens and housing);
- r² is the squared distance from the principal point, normalized to about 1 in the corners. The
  image center is the reference (f(0) = 0), and the c_k are fixed to mean zero;
- a first pass collects the observations of up to `max_calibration_vertices` (20000) vertices,
  with the same visibility tests as the coloring. Saturated and very dark color samples are
  skipped;
- the fit eliminates x_v per vertex and solves the offsets and the vignetting jointly, with
  Huber reweighting against edges, occlusion errors and moving objects. If it does not reduce
  the residuals, no correction is applied;
- the second pass divides the color samples by exp(c_k + f(r)) and subtracts c_k + f(r) from
  the temperatures.

The cost grows with the square of the number of keyframes per modality (dense normal
equations): fine for hundreds, slow for thousands of keyframes.

Results on the synthetic lab (5 cm voxels, 2026-11-24; online → post colored, with calibration):

| Mode | Color MAE (gain) | Color edge (gain-corr.) | Thermal MAE | Thermal edge (P95) | Color / thermal coverage |
|---|---|---|---|---|---|
| camera | 11.9 (1.083) → 4.87 (1.013) | 13.88 → 7.78 | 0.24 → 0.12 °C | 2.54 → 1.58 °C (23.9 → 9.2) | 52.3 → 56.4 % / 36.4 → 40.1 % |
| both | 7.3 (1.037) → 4.78 (1.012) | 14.81 → 7.36 | 0.18 → 0.12 °C | 2.60 → 1.53 °C (15.4 → 9.1) | 56.3 → 57.0 % / 40.1 → 41.1 % |

- **Calibration on the test data:** the estimated vignetting in the corner is −0.287 (log; the
  generator uses ×(1 − 0.25 r²), i.e. −0.288) for color and +0.396 °C (generator: +0.4 °C) for
  thermal. The exposures stay at about 0, as in the data.
- **Without calibration** (`both_uncalibrated`): the post-colored colors were 9 % too dark (MAE
  12.0, gain 1.09), the thermal MAE was 0.20 °C and the thermal edge MAE 1.65 °C.
- **Runtime:** about 1.5 s for 134 keyframes (0.9 s without calibration; the keyframes are read
  and rendered twice).

Next steps:
1. **Offline CLI** (`--map`, `--keyframes`, `--trajectory`). It also allows parameter sweeps on
   recorded keyframes without remapping.
2. **LiDAR thermal keyframes.**
3. **Subdivision, then the texture atlas.**
4. Per-channel (white balance) exposure, if real data needs it.
5. **TODO: photometric correction node** (see below).

### Coarse layer (multi-resolution, optional)

Off by default. A second TSDF mapper at a coarser voxel size (default 15 cm) runs next to the
main layer (e.g. 5 cm). It integrates the same lidar scans and, optionally, the color cameras.
Its mesh is used only where the main TSDF has no surface, so it adds surfaces the main layer
does not have: beyond the main integration range (upper floors, far walls) and where the main
layer saw a surface too sparsely (lower body of a parked van). It does not close all holes.

Enable it with the example config
`nvblox_examples_bringup/config/nvblox/specializations/nvblox_coarse_layer.yaml`, loaded after
the other params files.

| Parameter | Default | Meaning |
|---|---|---|
| `use_coarse_layer` | `false` | Create the coarse mapper (needs a TSDF `mapping_type`) |
| `coarse_voxel_size` | `0.15` | Voxel size of the coarse layer (m) |
| `coarse_integrate_color` | `true` | Integrate the color cameras into the coarse layer (online colors of the fill) |
| `coarse_mesh_publish_rate_hz` | `0.5` | Rate of `~/coarse_mesh_marker` (only computed with subscribers) |
| `coarse_fill_surface_radius` | `0.15` | Coarse triangles with a main-layer surface within this radius (m) are dropped: no overlap at the seams, no fragments next to partly observed surfaces. 0: only triangles in voxels the main layer observed |
| `coarse_fill_min_component_area` | `1.0` | Isolated coarse pieces smaller than this (m²) are dropped. 0: keep all |
| `coarse_fill_drop` | `none` | Coarse surfaces no camera can color: `none` keeps all; `back_facing` drops triangles that face away from all sensor positions (nvblox_node: lidar positions ≥ 0.5 m apart; offline `post_color_mesh`: keyframe positions); `unseen` drops, in `~/colorize_mesh` and offline, the triangles no keyframe colors (live like `back_facing`) |
| `coarse_fill_back_facing_angle_deg` | `90` | `back_facing`: a vertex faces a sensor position if the angle between its normal and the direction to it is at most this |
| `coarse_fill_unseen_color` | `""` | `"r,g,b"`: in `~/colorize_mesh` and offline, color of the remaining fill vertices no keyframe colors (e.g. `"255,0,255"`); empty: they keep the online color |
| `coarse_mapper.*` | core defaults | Mapper parameters of the coarse layer, same names as `static_mapper.*`. Unset values are the nvblox core defaults, **not** the `static_mapper` values; set at least the integration distances (the example uses 30 m) |

Outputs:
- `~/coarse_mesh_marker` (`visualization_msgs/Marker`, triangle list with vertex colors; gray
  if the coarse layer has no colors): the coarse fill only;
- `~/save_ply`: a `.ply` path gets the main mesh with the fill appended; a folder gets
  `ros2_mesh.ply` (combined) and `ros2_coarse_fill_mesh.ply`;
- `~/save_map` also writes `<name>_coarse.nvblx`;
- `~/colorize_mesh` post-colors the fill too (occlusions from the coarse TSDF) and writes
  `post_colored_coarse_fill_mesh.ply`;
- offline: `post_color_mesh --map map.nvblx --coarse_map map_coarse.nvblx --keyframes ...`
  (flags `--coarse_mesh_min_weight`, `--coarse_fill_surface_radius`,
  `--coarse_fill_min_component_area`, `--coarse_fill_drop`, `--coarse_fill_back_facing_angle`,
  `--coarse_fill_unseen_color`) writes `<output>_coarse_fill.ply` and appends the fill.

Selection of the fill (`core/include/nvblox/mesh/multi_resolution_mesh.h`): a coarse triangle
is dropped if the main-layer voxel at its centroid is observed (weight ≥ the mesh min weight)
or a main-layer surface voxel (|distance| ≤ voxel size) lies within
`coarse_fill_surface_radius`; then connected pieces below `coarse_fill_min_component_area` are
dropped.

Why parts of the fill stay uncolored (`tunnel_loop`, 2026-12-01): every uncolored fill vertex
is inside the valid image of some keyframe, but 61 % are seen only from behind or edge-on from
all camera positions. These are surfaces the lidar reached through windows, passages and
foliage (inner side of façade walls, far side of tree crowns); the lidars are on the same robot,
so they too saw them only from behind. The other 39 % face a camera but are hidden behind other
surfaces in 98 % of those views. Better coloring cannot reach them; `coarse_fill_drop` and
`coarse_fill_unseen_color` choose whether they are dropped, kept or marked. Counting all fill
vertices no keyframe colors (44 %, including those with an online color), only 16 % face away
from all keyframe positions; most are front-facing but hidden. So `back_facing` removes little
(192 k → 186 k triangles), while `unseen` keeps only colored surfaces (127 k triangles).

Limitations: no thermal fill; seams are left open (a gap of about the surface radius between
the two meshes instead of overlap); coarse surfaces no keyframe sees stay gray; the fill looks
faceted at 15 cm.

### TODO: Multi-resolution mapping (coarse layer, optional texture and fine regions)

Goal: fewer holes, longer range and readable details (signs, lettering), within the GPU budget
(RTX 3070 8 GB; stay below 7 GB). **Decision (2026-11-25): the base resolution stays 5 cm.**

Measurements on `tunnel_loop` (athena, 2026-11-25):

| Run | Voxel | Lidars / range | Data | GPU peak |
|---|---|---|---|---|
| comparison run | 5 cm | both / 15 m | full bag (253 s) | 3.2 GB |
| front HD | 3 cm | front / 12 m | full bag | 7.3 GB |
| 2 cm trial | 2 cm | both / 8 m | 45 s (bag time 135–180 s) | 4.8 GB (+~1 GB per 15 s) |

The TSDF grows with the carved free space, i.e. with (1/voxel size)³. The 2 cm trial gives
sharper color edges but many small holes: at 6 m the Livox rays are ~10 cm apart, too sparse
for 2 cm surfaces. Finer voxels alone therefore do not pay off.

Plan, in priority order:

1. **Coarse layer (next).** A second TSDF (and color) layer at 10–20 cm, integrated from the
   same lidar scans with its own (larger) truncation distance and maximum range. At 15 cm it
   costs ~1/27 of the 5 cm layer. It closes gaps between sparse lidar rays and maps farther
   surfaces. Meshing: the 5 cm mesh wherever the fine layer has a surface, the coarse mesh
   only where the fine layer has none (decided per coarse block, e.g. coarse block skipped if
   the fine blocks it covers contain surface); seams between the two are accepted at first and
   closed later (skirts or a stitching pass). Coarse-only surface is flagged as low confidence
   and colored by post coloring. Configurable (`coarse_layer.enable`, voxel size, truncation,
   max range), off by default, documented.
   **Status (2026-12-01):** implemented, see "Coarse layer" above. Full bag at 15 cm: GPU
   ~2.7 GB while mapping, peak 4.1 GB while saving, +1 ms per scan. Visual comparison: it
   does not close all holes, but adds detail (van body, upper floors above the 5 cm range,
   far walls). v1 kept scattered fragments on partly observed ground and overlapped the main
   mesh at the seams; the surface-radius test and the minimum piece area remove both
   (244 k → 192 k fill triangles on `tunnel_loop`). Open: large uncolored coarse surfaces,
   faceted look, open seams, no thermal fill.
2. **Texture atlas (optional bonus feature).** Image patches of the best keyframe per mesh
   face group instead of one color per vertex (see P4): image resolution on flat surfaces
   (~1 cm at 6 m) at 5 cm geometry. Offline, in host memory. Output a textured mesh
   (glTF/OBJ, viewable in RViz mesh markers and Foxglove). Must be configurable (off by
   default) and documented.
3. **Mesh simplification + UV texturing (size reduction).** The 5 cm `tunnel_loop` mesh has
   1.35 M vertices / 2.0 M triangles (134 MB ASCII PLY); most of it is flat walls and ground.
   - quick win first: binary PLY — **done** (`tunnel_loop`: 148 MB → 68 MB, numpy load 2.9 s → 0.2 s): `io::PlyFormat::kBinaryLittleEndian` in
     `PlyWriter` and the mesh output functions (core default stays ASCII); `nvblox_node`
     param `mesh_ply_binary` (default `true`) for the mesh files of `~/save_ply` and
     `~/colorize_mesh`, `post_color_mesh --binary_ply` (default `true`). Voxel PLY files (TSDF,
     ESDF, freespace) stay ASCII. Later, for sharing: glTF/`.glb` (optionally Draco-compressed);
   - weld the mesh across block borders (`MeshBlockLayer::getMesh` only welds per block),
     then simplify with quadric edge collapse (QEM): error bound in meters (e.g. ≤ 1–2 cm),
     keep boundaries and sharp edges, merge coplanar regions aggressively; run on the host
     after mapping, also for the coarse fill;
   - the color detail that per-vertex colors lose with fewer vertices moves into a texture:
     UV-unwrap the simplified mesh (charts as in P4) and bake the atlas from the keyframes
     (best view per chart, item 2) or, without keyframes, from the dense vertex colors of the
     unsimplified mesh;
   - target: an order of magnitude fewer triangles at the same visual detail; report size,
     triangle count and geometric error (Hausdorff distance to the full mesh) per run;
   - configurable (target error / triangle budget, texture resolution), off by default,
     documented. The ROS mesh topics stay unchanged; this is an export / offline step.
   - semantics (`MetaObjects.MD` §3.9): simplify within segments and keep segment borders as
     feature edges; the texture atlas gets a label / segment channel at image resolution.
   - **Prototype (2026-12-03, `tunnel_loop`, scripts in the session scratchpad, results in
     `~/bags/tunnel_loop/results/mesh_post/` and `texture_10pct/`):**
     - cleanup (pymeshlab: weld block borders at 1 mm, remove duplicate / degenerate faces,
       non-manifold repair, fragments < 0.25 m, holes ≤ 20 edges): 1.98 M → 1.91 M triangles;
     - simplification (quadric edge collapse, `fast_simplification`; pymeshlab's quadric
       decimation stalled at ~16 % reduction on this marching-cubes mesh): Hausdorff distance
       simplified → clean / clean → simplified (mean, RMS):

       | kept | triangles | mean / RMS (s→c) | mean / RMS (c→s) |
       |---|---|---|---|
       | 50 % | 955 k | 0.04 / 0.07 cm | 0.2 / 0.8 cm |
       | 20 % | 382 k | 0.17 / 0.26 cm | 0.5 / 1.1 cm |
       | 10 % | 191 k | 0.33 / 0.49 cm | 0.8 / 2.2 cm |
       | 5 % | 96 k | 0.58 / 0.82 cm | 1.3 / 3.0 cm |
       | 2 % | 38 k | 1.0 / 1.4 cm | 2.3 / 5.8 cm |

       The max. c→s error (≤ 2 m from 10 % down) comes from small components that collapse
       entirely: protect components / borders;
     - UV atlas (xatlas, 1 cm texels): 22,820 charts, 5564², 82 % utilization, 6 min;
     - texture bake (GPU, PyTorch): every texel projected into all 290 keyframes, occlusion
       against a depth buffer of the simplified mesh, weight (cos · border / distance)^8, views
       only from the front (face normals oriented by the nvblox vertex normals: else single-sided
       LiDAR walls get colored from behind), saturated samples skipped, consensus pass (σ = 30)
       against moving robot parts (flippers) in the images; 65 % of the texels get a view, the
       rest takes the vertex color of the 5 cm mesh; 60 s, 1.3 GB GPU;
     - result: 10 % mesh + 1 cm texture is sharper than the 5 cm vertex-colored mesh (window
       frames, paving, lettering), 13.7 MB as `.glb` (JPEG 90) instead of 148 MB (ASCII PLY).
     - v2 (smoother): two-step smoothing before a normal-preserving quadric simplification
       (MeshLab), faces oriented by the TSDF normals, smooth vertex normals in the exports: median
       dihedral angle walls/ground 14 → 7°, objects 24 → 10° (cost: 1.4 cm mean deviation, within
       the LiDAR noise of 3.8 cm RMS). Plane snapping and smoothing after simplification were
       tried and rejected (steps / broken mesh).
     - **ROS export (2026-12-03):** package `nvblox_examples/nvblox_textured_mesh`: node
       `textured_mesh_exporter` (`~/export`, `~/resync`, `~/chunks` = `nvblox_msgs/TexturedMeshChunk`,
       `~/index`, `~/status`) runs the pipeline as a separate process on nvblox's `~/save_ply`
       mesh and recorded keyframes; chunks of 8 m (godot_vr_bridge's block size) with locked
       borders, a JPEG atlas each, content-hash versions. tunnel_loop: 3.5 min, < 1 GB GPU,
       71 chunks, 234 k triangles, 4.3 MB of textures (2 cm). Viewer side:
       `~/hector/src/godot_vr_bridge/TASK_TEXTURED_MESH_LAYER.md`.
     - open: exposure / vignetting correction in the bake (from the photometric calibration),
       seam blending between charts, protecting small components, interval mode (only chunks
       whose nvblox blocks changed), KTX2 textures if the headset needs them.
4. **Fine regions (later).** A small separate fine layer (e.g. 2 cm) allocated only inside
   selected boxes (configuration, operator selection or a sign detector); memory ~ box volume
   (a 4×4×3 m box at 2 cm ≈ 100 MB). Same mesh-selection and seam handling as the coarse
   layer. Only worth it if fine *geometry* is needed; for readable signs the texture atlas is
   the better tool.
5. **Hole filling** beyond the coarse layer: TSDF extrapolation into unobserved voxels next to
   observed surface, screened Poisson on the mesh, or camera depth (stereo between the
   fisheyes, learned monocular depth). Filled surface flagged as low confidence.
6. **Dynamic obstacles / dynamic object carving.** Moving objects (people, vehicles, doors)
   must not stay in the map or in its colors:
   - geometry: carve surfaces that later scans see through (free-space evidence along the
     lidar rays), e.g. with nvblox's freespace layer / dynamic mapping
     (`mapping_type: dynamic`), which so far targets depth cameras; check what works with
     the Livox scans and how it interacts with the coarse layer (carve both layers);
   - colors: keep dynamic objects out of the keyframes (dynamic / human masks of the
     `MultiMapper` as keyframe masks, or the consensus pass), see "Dynamic objects" under
     Open questions;
   - parked objects that leave later (the van) are the hard case: they are static while
     observed, so only revisits can remove them.
7. **Full dynamic resolution — optional future investigation, high risk.** Per-region voxel
   size in one structure (multi-level block hash, supereight/OpenVDB-style tree, marching
   cubes transition cells). Changes the core data structure, all integrators and the meshing;
   not planned while 1.–4. cover the needs. Not to be confused with 6. (dynamic objects).

Tools for these tests (the scripts are still in the session scratchpad and should move to
`nvblox_examples_bringup`): `post_color_mesh` loads only the TSDF and the appearance layer of the
modality (peak 3.9 GB instead of > 7 GB for the 2 cm trial map); scratchpad scripts
`run_xhd.sh` (bag segment + GPU watchdog: stops playback at 6.2 GB, kills nvblox at 6.9 GB)
and `latch_static.py` (republishes the once-recorded static topics for mid-bag starts).

### TODO: Photometric correction node

Today the calibration lives only inside `~/colorize_mesh`. It is estimated from the keyframes of
one run, used for that run's mesh, and then discarded. A standalone node should apply a **fixed**
calibration to the live images of a camera, so that everything downstream gets corrected images.

**Decisions (2026-11-24):**

- standalone node with a fixed calibration, estimated offline on a training set;
- nvblox can also correct the images itself, optionally (config setting), for setups without the
  node;
- the mesh an operator looks at must stay persistent: its colors must not drift, flicker or
  change retroactively because the correction changes.

**Model:** the same as `photometric_calibration.h`, applied per pixel:

- color: `I_corrected = I · exp(−(c_t + f(r)))` per channel, followed by a fixed **white
  balance** (per-channel gains `g_r, g_g, g_b`, or a 3x3 color matrix) from the calibration.
  The athena fisheyes show a strong pink/purple tint (seen in `tunnel_loop`, 2026-11-24); the
  training set calibration should estimate it, e.g. from gray/white surfaces (gray world over
  the mesh, or a color chart in the training recording);
- thermal: `T_corrected = T − (c_t + f(r))`;
- `f(r) = a1 r² + a2 r⁴ + a3 r⁶`: fixed per camera and lens, from the calibration file;
- `c_t`: exposure/offset of the current frame (see below);
- optional for color: an inverse camera response (gamma / CRF), so the correction is done in
  linear radiance instead of on gamma-encoded values. Also part of the calibration file.

**1. Calibration on a training set (offline tool)**

- Input: keyframe folder(s) of one or more training recordings plus the map (or the
  `--map/--keyframes` offline CLI from step 1), run through `estimatePhotometricCalibration()`.
- More recordings → better conditioned vignetting. Report the residuals and, if the training
  data has ground truth or a gray card, the remaining error.
- Output per camera: `<frame_id>.yaml` with `a1..a3`, optional response curve, modality, image
  size and intrinsics (to detect a mismatch), date, training set and residuals.
- The calibration is versioned and does not change at runtime.

**2. `photometric_correction_node` (standalone)**

- Subscribes `image` + `camera_info`; publishes `image_corrected` + `camera_info` (same
  intrinsics), remapped in front of nvblox and other consumers. rgb8/bgr8, mono16 thermal,
  32FC1.
- Loads the calibration file at startup; refuses to start (or passes images through with a
  warning, configurable) if the image size or camera does not match.
- Frame exposure / offset `c_t`, chosen by a parameter:
  1. `none`: vignetting (and response) only, for fixed-exposure cameras. Deterministic and
     the default;
  2. `metadata`: from the driver's exposure time and gain, `c_t = log(exposure · gain /
     reference)` with the reference from the calibration file;
  3. `consecutive`: robust ratio against the previous frame on matched pixels, integrated and
     anchored to the reference.
  - All modes refer to the **fixed reference exposure of the calibration**, never to a running
    mean, so a surface gets the same corrected value whenever it is seen.
  - Thermal: offsets after a flat-field correction are handled by `metadata` (FFC flag/counter
    of the camera) or `consecutive`.
- Sets a `photometric_corrected` marker (frame-id suffix or a parameter of the downstream nodes)
  so the correction is never applied twice.
- CUDA kernel per image (one exp and one multiply per pixel), optionally NITROS; uses
  `PhotometricCorrection` from the core (already `__host__ __device__`).

**3. Optional correction in nvblox**

- Config per camera, e.g. `color_camera_<i>.photometric_calibration: <file>` and
  `thermal_camera_<i>.photometric_calibration: <file>` (empty = off, the default).
- Applied right after the image conversion (`processColorImage` / `processThermalImage`), i.e.
  before integration and before the keyframe recorder, with the same kernel as the node.
- Only fixed calibrations (modes `none` / `metadata`): no estimation inside nvblox, so the
  integrated colors are reproducible.
- Keyframes record whether they were corrected (`photometric_corrected` column in
  `keyframes.csv`). `~/colorize_mesh` then skips the calibration for them, or estimates only a
  residual exposure.

**4. Persistent mesh for the operator**

- The correction is fixed for a run: no online re-estimation of `f(r)` (it would change colors
  that are already integrated, and new parts of the mesh would no longer match old ones).
  Calibration updates happen offline and take effect at the next start.
- The online mesh only changes where new observations arrive; the correction must not cause
  global color jumps (e.g. an exposure estimate that resets).
- The post-colored mesh must be viewable too, not only as PLY: publish it on a latched
  (`transient_local`) topic, e.g. `~/post_colored_mesh` and `~/post_colored_thermal_mesh`,
  after `~/colorize_mesh`, so RViz/Foxglove show it and late subscribers get it. It stays until
  the next `~/colorize_mesh` call, which only adds or improves colors (vertices that no keyframe
  sees keep their previous value).
- Saved together with the map (`save_ply` / `save_map`) so it survives a restart.

**Testing:**

- the generator gains per-frame exposure changes (e.g. a slow sinusoid) and thermal FFC jumps;
  training set and test set are separate recordings;
- calibration from the training set: estimated vignetting vs. the generator's;
- node: corrected test images vs. vignetting-free renderings;
- benchmark: online color brightness gain ≈ 1.0 with node or nvblox correction, and a
  stability metric: the color of fixed surface points over time (no drift between the mesh at
  t = 10 s and t = 30 s for surfaces seen in both).

**Answers (2026-11-24):**

- Exposure metadata: little is available. The cameras come with an extended camera calibration
  (a roughly fitted fisheye model); its message type is in the real-world bag. The `metadata`
  mode therefore has low priority; `none` (fixed calibration) comes first.
- Calibration files: added to the robot (config) once the calibration is stable; until then
  they live with the training data.
- Camera response: test on real data whether it is needed (compare the residuals of the
  calibration with and without a gamma / response term).

---

## 1. How mesh coloring works today

```
color image ──► NvbloxNode::colorImageCallback (nvblox_node.cpp:532) ──► color_image_queue_
            ──► processColorQueue (nvblox_node.cpp:713)
            ──► processColorImage (nvblox_node.cpp:1182)
                  ├─ rate limit integrate_color_rate_hz (default 5 Hz, node_params.hpp:269)
                  ├─ TF lookup T_L_C (nvblox_node.cpp:1217)
                  ├─ cameraFromMessage (conversions/image_conversions.cpp:29)  ◄── K only, no distortion
                  └─ MultiMapper::integrateColor ──► ProjectiveAppearanceIntegrator<ColorLayer>
                        (exponential blend, measurement_weight,
                         core/src/integrators/projective_appearance_integrator.cu:223)
                              │   the image is discarded after integration
                              ▼
TSDF ──► MeshIntegrator::integrateBlocksGPU (marching cubes, welded per MeshBlock)
     ──► MeshIntegrator::updateAppearanceGPU (core/src/mesh/mesh_integrator_appearance.cu:252)
           └─ updateAppearanceBlockByClosestVoxel (…:59): vertex color = color of the
              *nearest ColorVoxel* (cast to voxel index, no interpolation)
     ──► ColorMeshLayer ──► ~/mesh topic, ~/save_ply (io::outputColorMeshLayerToPly,
                            core/src/io/mesh_io.cpp:50)
```

LiDAR attributes (this branch): `Mapper::integrateDepth(Pointcloud)` (`core/include/nvblox/mapper/internal/impl/mapper_impl.h:85`)
builds a spherical depth image plus aligned color / thermal images and validity masks
(`depthAndAttributeImagesFromPointcloudGPU`, mapper_impl.h:116). These are
`color_frame_from_pointcloud_` / `thermal_frame_from_pointcloud_` (mapper.h:976). They are
integrated into `ColorLayer` / `ThermalLayer` and then overwritten by the next scan.
`MeshIntegrator<ThermalVoxel>` and `ThermalMeshLayer = MeshBlockLayer<ScalarArray>`
(`core/include/nvblox/map/common_names.h:57`) exist in the working tree. Unobserved vertices
get NaN (`appearance_getter.h:72`).

Why mesh colors are blurry:

1. **Spatial resolution:** one color per voxel (e.g. 5 cm), and the vertex takes the *nearest*
   voxel. A texture finer than the voxel size cannot be represented.
2. **Temporal blending:** every observation is blended in with `measurement_weight`, including
   grazing views, far views, motion-blurred frames and slightly misregistered frames. So the
   result is an average of all views, not the best view.
3. **Inputs are thrown away:** after integration no image is kept, so nothing can be re-done
   later, for example with optimized poses.

### Building blocks that already exist

| What | Where | Usable for |
|---|---|---|
| `ProjectiveTextureMapper` | `core/include/nvblox/projective_texturing/projective_texture_mapper.h`, `core/src/projective_texturing/projective_texture_mapper.cu` | Per-triangle best-view UV mapping. One thread per triangle; cameras are scored by `dot(face_normal, view_dir)` (…cu:96). Occlusion is a depth test against an *aligned depth image* with `occlusion_tolerance_m` (…cu:36). |
| `TextureAtlas` | `core/src/projective_texturing/texture_atlas.cu:49` | Concatenates **full** camera images side by side into one `ColorImage` and gives per-camera UV offset and scale. |
| `CameraView` | `core/include/nvblox/projective_texturing/camera_view.h` | Camera + `T_C_W` + color view + depth view. Camera only. |
| `Mesh<T>::vertex_uvs` | `core/include/nvblox/mesh/mesh.h` | UV per vertex. Filled by the mapper and cleared by `FlatMeshIntegrator` (`core/src/mesh/flat_mesh_integrator.cu:335`). |
| `FlatMeshIntegrator` | `core/include/nvblox/mesh/flat_mesh_integrator.h` | One flat **triangle-list** mesh (unwelded, 3 vertices per triangle), as required by `mapMesh`. |
| `nvblox_renderer` mesh shader | `core/nvblox_renderer/shaders/mesh.frag:41` | Already samples the atlas when UV ≥ 0 and falls back to vertex color otherwise. |
| `SphereTracer::renderImageOnGPU` | `core/include/nvblox/rays/sphere_tracer.h:59` | Renders depth from the TSDF for a `Camera` pose. **Camera only, no `Lidar`.** |
| `MeshBlockLayer::getMesh` | `core/include/nvblox/map/layer.h:350` | Merges the welded per-block mesh into one `ColorMesh` (used by the PLY export). |
| `io::writeToPng(ColorImage/DepthImage/MonoImage)` | `core/include/nvblox/io/image_io.h:34` | Keyframe storage. |
| `PlyWriter` | `core/include/nvblox/io/ply_writer.h` | Writes vertices, normals, colors, triangles and a scalar `intensity` per vertex. No UVs. |
| `Mapper::loadMap` / `saveLayerCake` | `core/include/nvblox/mapper/mapper.h:780` | Offline tool input. `ThermalLayer` is registered in map saving (`common_types_impl.h`). |
| `RosDataLoader` / `FuserNode` | `nvblox_ros/include/nvblox_ros/rosbag_data_loader.hpp`, `fuser_node.hpp` | Offline replay from a rosbag. Could be an alternative keyframe source. |

Limitations of `ProjectiveTextureMapper` for offline use:

- At most 32 cameras (`kMaxProjectiveTextureCameras`, per-thread stack arrays).
- The atlas holds whole images, so memory grows with the number of keyframes.
- Each triangle must be visible in one view with all three vertices; there is no blending and
  no seam handling.
- It needs an aligned depth image for each view.
- Views are scored only by angle; distance, blur and exposure are ignored.
- Only camera RGB is supported (no `Lidar`, no scalar modalities).
- It is used only by its unit test (`core/tests/test_projective_texture_mapper.cu`) and the
  renderer; ROS does not call it.

**Conclusion:** the projection, occlusion and scoring logic is a good base, but offline coloring
needs:

1. a keyframe store;
2. a streaming, per-vertex accumulation over an arbitrary number of keyframes, so memory does
   not grow with the keyframe count;
3. visibility from the *final* map instead of the recorded depth;
4. support for `Lidar` and scalar modalities.

---

## 2. Proposal

### P1. Keyframe recorder (ROS + small core struct)

**Data model** (`core/include/nvblox/post_coloring/keyframe.h`, new):

```cpp
enum class KeyframeModality { kColor, kThermal };          // extendable
struct KeyframeMeta {
  uint64_t id; int64_t stamp_ns; std::string sensor_frame;
  KeyframeModality modality;
  SensorModality sensor;               // camera or lidar
  Transform T_L_S;                     // pose at record time (scan start for LiDAR)
  Camera camera; std::optional<Lidar> lidar;   // intrinsics
  float sharpness; float mean_intensity;       // selection / weighting stats
  std::string image_path, mask_path, depth_path;  // relative to the keyframe dir
};
```

**On-disk layout** (`<keyframe_dir>/`):

- `keyframes.csv`: one row per keyframe (id, stamp, frame, modality, sensor,
  tx ty tz qx qy qz qw, intrinsics, stats, paths). It is easy to read from Python or a
  spreadsheet; `core/include/nvblox/io/csv.h` exists.
- `color/<id>.png`: written with `io::writeToPng(ColorImage)`. Lossless; JPEG is optional later
  to save disk.
- `thermal/<id>.f32` (raw float32, °C, `width*height`) and `mask/<id>.png`: for LiDAR
  attribute images and thermal cameras.
- `depth/<id>.f32`: optional, only when a depth image aligned to the keyframe exists (LiDAR
  spherical depth, RGBD). It is not required for cameras (see P2).

**Selection** (in `NvbloxNode`; cheap, mostly CPU):

1. Pose novelty: record if Δt ≥ `min_translation_m` (0.15) **or** Δangle ≥
   `min_rotation_deg` (10) relative to the last *recorded* keyframe of that sensor, or
   `max_interval_s` has passed.
2. Sharpness: variance of the Laplacian on a downscaled gray image (small CUDA kernel). Reject
   if it is below `min_sharpness`, or keep only the sharpest frame in a short window
   (`sharpness_window_s`, e.g. 0.5 s). The window variant is better for motion blur.
3. Exposure: reject if more than `max_saturated_fraction` of the pixels are saturated or
   black (color only).
4. Budget: `max_keyframes` / `max_disk_mb`. When full, stop recording and warn. Spatial
   thinning can come later.

**Hooks:**

- Camera RGB: at the end of `processColorImage` (`nvblox_node.cpp:1182`). At that point
  `color_image_`, `T_L_C` and `color_camera` are available. Apply the same
  `shape_clearing_last_time_` rule.
  - Recording must not depend on `integrate_color_rate_hz`. Run the keyframe check **before**
    the rate-limit early return at line ~1203, so a keyframe can be any incoming image.
- LiDAR attributes: after `MultiMapper::integrateDepth(Pointcloud, …)` in
  `processLidarPointcloud`. Add const accessors on `Mapper`:
  `depth_frame_from_pointcloud()`, `thermal_frame_from_pointcloud()`,
  `thermal_valid_mask_from_pointcloud()`, `color_frame_from_pointcloud()` (mapper.h ~976).
  - Record the spherical images, `T_L_S` at scan start and the `Lidar` intrinsics. With motion
    compensation, the image is expressed in the scan-start frame.
- Thermal camera: once a camera-thermal input exists (`Mapper::integrateThermal` with a
  `Camera`, mapper.h:235), the same hook as RGB.

**Writing:** GPU → host copy on the node's CUDA stream, then hand off to a
`KeyframeWriter` thread (bounded queue; frames are dropped with a warning when it is full), so
PNG encoding never blocks the integration queues.

**Parameters** (`node_params.hpp/.cpp`, prefix `keyframes.`):

`enable` (false), `directory` (""), `record_color` (true), `record_lidar_thermal` (false),
`record_lidar_color` (false), `min_translation_m`, `min_rotation_deg`, `max_interval_s`,
`min_sharpness`, `sharpness_window_s`, `max_saturated_fraction`, `max_keyframes`.

**Pose refinement hook:** store `stamp_ns` and `sensor_frame` so that the offline tool can
replace `T_L_S` with poses from an optimized trajectory, e.g. a TUM file
(`--trajectory traj.tum`) after loop closure. This matters because nvblox itself does not
correct the map either; see open questions.

### P2. Post-coloring core (`core/src/post_coloring/`, new)

```cpp
class MeshColorizer {
 public:
  struct Params { /* weights, tolerances, mode (best / weighted / median), subdivision */ };
  // Accumulate one keyframe; can be called for thousands of keyframes.
  template <typename SensorType>
  void addKeyframe(const ColorImageConstView& image, const MonoImageConstView* mask,
                   const DepthImageConstView* depth /*nullable*/, const Transform& T_L_S,
                   const SensorType& sensor, const CudaStream&);
  template <typename SensorType>
  void addKeyframe(const ThermalImageConstView& image, ...);   // scalar modality
  void finalize(ColorMesh* mesh);                 // writes vertex_appearances
  void finalize(Mesh<ScalarArray>* mesh);         // temperature per vertex (NaN = unseen)
  void setMesh(const ColorMesh& mesh);            // vertices + normals (welded or flat)
};
```

**Per-vertex accumulator** (device, one entry per vertex):

- `float4 sum_wc` (or `float sum_wv` for scalars), `float sum_w`;
- `best_w` + `best_value` for best-view mode.

The memory cost is O(V), independent of the number of keyframes.

**Kernel** (one thread per vertex, per keyframe; reuses the logic of `projectVertex` in
`projective_texture_mapper.cu:36`):

1. `p_S = T_S_L * v`; `sensor.project(p_S, &u)`, which works for `Camera` and `Lidar`.
2. Visibility, with a tolerance of `max(occlusion_tolerance_m, k * voxel_size)`:
   - Camera keyframe: depth from `SphereTracer::renderImageOnGPU` against the **final TSDF**
     (sphere_tracer.h:59). This keeps it consistent with the mesh even if the recorded image had
     no depth. Render at reduced resolution (`ray_subsampling_factor`) for
     speed.
   - LiDAR keyframe: use the recorded spherical depth (`Lidar::interpolateDepthImage`,
     nearest neighbour), because the sphere tracer has no LiDAR model.
   - Later (P5): a small CUDA z-buffer rasterizer of the final mesh, generic over `SensorType`.
     It replaces both and is exactly consistent with the mesh being colored.
3. Weight:
   `w = cos(θ)^a · (1 / d²)^b · sharpness_kf^c · border_falloff(u) · valid_exposure(px)`,
   where:
   - θ is the angle between the vertex normal (`MeshBlock::vertex_normals`) and the view ray;
   - views with `cos θ < cos_min` (e.g. 75°) are rejected;
   - `border_falloff` lowers the weight near the image border (vignetting, distortion residue);
   - the pixel is rejected if it is saturated or the mask says invalid.
4. Sampling: bilinear (`interpolate2DLinear`) for camera images; nearest neighbour plus mask for
   LiDAR images. This is the same rule as a4 in `MultiModalLidar.MD`.
5. Accumulate:
   - `best` mode: `atomicMax` on a packed (weight, keyframe) key, then the value is fetched in
     `finalize`, or a second pass over the best keyframe;
   - `weighted` mode: `atomicAdd` of `w·c` and `w`. The weight is sharpened with an exponent
     (`w^p`, p≈4), so the result is a soft best view.

`best` is the sharpest result but shows seams between views. `weighted` with a high exponent is
the recommended default. A robust `median` (outlier rejection against moving objects) can come
later as two passes: a weighted mean, then a mean that discards samples more than k·σ away.

Frustum culling: skip keyframes whose frustum contains none of the mesh blocks
(`ViewCalculator`). Do not cull per vertex; a per-vertex test is cheap enough.

**Unobserved vertices:**

- Color falls back to the online `ColorLayer` value (current `updateAppearanceGPU`), so the
  output is never worse than today.
- Scalars become NaN, matching `AppearanceGetter<ThermalVoxel>`.

**Which mesh:**

- Per-vertex mode: the welded `MeshBlockLayer` merged via `getMesh()` (layer.h:350). This keeps
  the same topology as `~/save_ply`.
- Atlas mode (P4): the flat triangle-list mesh, which `ProjectiveTextureMapper` already
  expects.

**Optional subdivision** (P3): per-vertex colors are limited by vertex density (about one vertex
per voxel edge). Midpoint subdivision of each triangle (1–2 levels, 4× / 16× vertices) before
coloring raises the color resolution without changing the geometry. This is a cheap
intermediate step before texturing.

### P3. Exposing it

1. **ROS service `~/colorize_mesh`** in `NvbloxNode`. Reuse `nvblox_msgs/srv/FilePath`; the path
   is the output file, `.ply`. A dedicated `ColorizeMesh.srv` (output path, keyframe dir,
   modality, mode) can come later.
   - It is registered next to `save_ply` (`nvblox_node.cpp:436`) and runs as a
     `ServiceRequestTask` on `file_path_service_queue_`, exactly like `savePly`
     (`nvblox_node.cpp:1617`).
   - Steps:
     1. flush the keyframe writer;
     2. `static_mapper_->updateColorMesh(UpdateFullLayer::kYes)`;
     3. merge the mesh;
     4. stream the keyframes from disk through `MeshColorizer`;
     5. write the PLY.
   - The same for thermal, writing a PLY with a scalar `temperature` property (extend
     `PlyWriter` with a named scalar, or reuse `intensity`) plus a colormapped RGB.
   - Mapping is blocked while it runs. That is acceptable, because the service is meant to be
     called at the end of a run.
2. **Offline CLI `nvblox_colorize_mesh`** (`core/executables/` or `nvblox_ros/src/`):
   `--map map.nvblx --keyframes dir --out mesh.ply [--trajectory traj.tum] [--mode weighted]
   [--modality thermal] [--subdivide 1] [--atlas]`.
   - It loads with `Mapper::loadMap`, meshes, and colors.
   - Re-running with other parameters or optimized poses needs no robot or bag.
   - **This is the main tool.** The ROS service is a convenience wrapper around the same
     library call.
3. **nvblox_torch (later, optional):** bind `MeshColorizer` so that Python can feed keyframes,
   e.g. images that were undistorted or exposure-corrected in Python.
   `nvblox_torch/nvblox_torch/mesh.py` / `rendering.py` already wrap the mesh and sphere tracing.
4. **Alternative keyframe source:** a `RosDataLoader`-based reader that takes frames straight
   from a rosbag (`rosbag_data_loader.hpp`), so recording is not needed when the bag exists.
   It shares the selection code from P1.

### P4. Texture atlas (later)

This extends `ProjectiveTextureMapper` instead of writing a new mapper:

1. **View selection per triangle over N keyframes:**
   - run the P2 scoring per triangle (the weight is the minimum over its three vertices, and
     all three must be visible);
   - keep the best keyframe id per triangle (`atomicMax` packed key);
   - this removes the 32-camera stack array (`projectTrianglesKernel`, …cu:127).
2. **Label smoothing:** a few iterations of majority voting over triangle neighbours (or graph
   cut, later). This reduces the number of view switches, i.e. seams.
3. **Charts:** connected triangle groups with the same keyframe. Compute each chart's 2D
   bounding box in its keyframe image and crop it out with padding.
4. **Packing:** shelf or skyline bin packing of the crops into one or more atlas pages, e.g.
   4096². This replaces the full-image concatenation in `TextureAtlas::buildAtlasAsync`, so
   memory scales with surface area, not with the number of keyframes.
5. **UVs:** write `vertex_uvs` per triangle corner into the flat mesh (uv = crop offset + pixel ·
   scale).
6. **Seam blending (optional):** blend colors along chart borders, or apply per-chart gain
   compensation (simple global color adjustment: solve per-keyframe gains from vertices seen in
   several keyframes).
7. **Export:** `io::outputTexturedMeshToObj(mesh, atlas_pages, path)`, writing OBJ + MTL + PNG
   with `vt`/`f v/vt`. glTF (`.glb`) can come later. PLY is a poor fit, because texture
   coordinates there are non-standard.

   The textured flat mesh plus atlas can be shown directly in `nvblox_renderer`.

Thermal atlas: same charts, but the atlas pixels hold float temperatures. Export a float TIFF or
EXR, or a colormapped PNG plus a 16-bit centi-Kelvin PNG. LiDAR thermal images are sparse and
low resolution, so an atlas brings little there. Per-vertex coloring is the main path for LiDAR
thermal; the atlas is mainly for camera RGB and thermal cameras.

### P5. Generic mesh depth rasterizer (later)

`core/src/rays/mesh_rasterizer.cu`: a CUDA z-buffer rasterizer, templated on `SensorType`, with
one thread per triangle and `atomicMin` on the depth as in the LiDAR projection kernel.

- It gives occlusion against exactly the mesh that is being colored, for both `Camera` and
  `Lidar`.
- It removes the dependency on the sphere tracer and on recorded LiDAR depth, which is noisy.

---

## 3. Files to touch

| File | Change |
|---|---|
| `core/include/nvblox/post_coloring/keyframe.h`, `keyframe_io.h`, `core/src/post_coloring/keyframe_io.cpp` (new) | `KeyframeMeta`, CSV + image read/write |
| `core/include/nvblox/post_coloring/mesh_colorizer.h`, `core/src/post_coloring/mesh_colorizer.cu` (new) | accumulator, projection/visibility/weight kernel, finalize; instantiate for `Camera`, `Lidar` (`instantiate_sensor.cuh`) |
| `core/src/post_coloring/image_quality.cu` (new) | Laplacian variance, saturation fraction |
| `core/include/nvblox/projective_texturing/*`, `core/src/projective_texturing/*` | P4: N-keyframe selection, chart cropping/packing, `Lidar` support |
| `core/include/nvblox/io/mesh_io.h`, `core/src/io/mesh_io.cpp`, `ply_writer.h/.cpp` | write `ColorMesh` / scalar mesh directly (not only `ColorMeshLayer`), named scalar property; P4: OBJ+MTL writer |
| `core/include/nvblox/mapper/mapper.h` | const accessors for the LiDAR depth/attribute images and masks (~line 976) |
| `core/CMakeLists.txt` | new sources (next to `src/projective_texturing/*`, line ~143), executable `nvblox_colorize_mesh` |
| `core/tests/test_mesh_colorizer.cu` (new) | see section 5 |
| `nvblox_ros/include/nvblox_ros/keyframe_recorder.hpp`, `nvblox_ros/src/lib/keyframe_recorder.cpp` (new) | selection, writer thread |
| `nvblox_ros/src/lib/nvblox_node.cpp`, `nvblox_ros/include/nvblox_ros/nvblox_node.hpp` | recorder hooks in `processColorImage` / `processLidarPointcloud`, `~/colorize_mesh` service |
| `nvblox_ros/include/nvblox_ros/node_params.hpp`, `node_params.cpp` | `keyframes.*` and `post_coloring.*` params |
| `nvblox_msgs/srv/ColorizeMesh.srv` (optional) | richer request than `FilePath` |
| `nvblox_core/nvblox_torch` (optional) | bindings |

---

## 4. Proposed implementation order

1. **Minimal first step: per-vertex re-coloring of the existing mesh, camera RGB.**
   - P1 for RGB only, and P2 with `weighted` mode.
   - Visibility via `SphereTracer`.
   - Exposed as `~/colorize_mesh` and writing a PLY.
   - Already noticeably sharper than today: best views instead of the blend of all views,
     and no nearest-voxel lookup. It uses the same topology as `~/save_ply`, so it is easy to
     compare.
2. **Offline CLI** with `--map` / `--keyframes` / `--trajectory`.
3. **Thermal:** LiDAR thermal keyframes (Mapper accessors), scalar accumulation, PLY with a
   `temperature` property plus colormapped RGB. A thermal camera follows when that input exists.
4. **Midpoint subdivision** (more color samples per area).
5. **Texture atlas** (P4) + OBJ export, then seam/gain compensation.
6. **Mesh rasterizer** (P5), median mode, nvblox_torch bindings, rosbag keyframe source.

## 5. Testing

- **Core unit tests** (`core/tests/test_mesh_colorizer.cu`, pattern of
  `test_projective_texture_mapper.cu`):
  1. A plane with a high-frequency checkerboard and synthetic keyframes rendered from known
     poses. Assert that the post-colored vertex error is clearly lower than the error of the
     online `ColorLayer` path at the same voxel size.
  2. Occlusion: a front plane hides part of a back plane. Back-plane vertices get no color from
     the occluded keyframe.
  3. Grazing angle: two views, one at 80°; the weight goes to the frontal view.
  4. Scalar: constant temperature per plane via a `Lidar` keyframe. NaN where unseen and
     masked-out pixels ignored.
  5. Keyframe I/O round trip (CSV + images).
- **Selection test:** a sequence with one blurred frame (box blur) in the window; the
  sharp frame is chosen.
- **ROS:** a bag with RGB (+ LiDAR thermal). Record keyframes, call `~/colorize_mesh`, and
  compare with `~/save_ply` in MeshLab or Blender. Check disk usage and the writer-drop
  warning at a high frame rate.
- **Performance:** timers `post_coloring/render`, `post_coloring/accumulate`. Rough target:
  1 M vertices × 1000 keyframes in under a minute on a desktop GPU. The rendering at reduced
  resolution should dominate.

## 6. Open questions

- **Pose accuracy:** post-coloring is only sharp if poses are better than about one pixel at
  the working distance. Without loop closure, drift between revisits causes ghosting.
  - Mitigations:
    - the optimized trajectory input (`--trajectory`);
    - preferring temporally close keyframes per region;
    - later, photometric pose refinement per keyframe.
- **Lens distortion:** `cameraFromMessage` ignores `D` (`image_conversions.cpp:29`), so
  keyframes must come from rectified topics (`image_rect`). Should distortion be supported
  instead?
- **Exposure / white balance:** per-keyframe exposure and vignetting are estimated (see
  Implementation status). White balance changes (per-channel gains) are not modeled yet.
- **Dynamic objects:** people in keyframes paint onto the static mesh. Possible fixes: median
  mode, or reusing the `MultiMapper` dynamic/human masks as keyframe masks.
- **Thermal source:** is LiDAR-registered thermal the long-term source, or a thermal camera?
  That decides whether the thermal atlas is worth doing.
- **Storage budget:** PNG at 5 Hz is several GB per hour for HD RGB. Options: JPEG quality, or
  stricter pose novelty limits.
- **Coordinate frame:** keyframes store `T_L_S` in the global frame at record time. If the map
  is later loaded with a different frame or a ground-plane alignment (`outputColorMeshLayerToPly`
  with `Plane`), apply the same transform to the keyframes.
