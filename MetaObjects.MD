# Meta objects: persistent 3D instances from image + LiDAR segmentation

Goal:

- **a)** fuse **2D instance masks** from pluggable image segmentation models (SAM / SAM2,
  Grounded-SAM / other open-vocabulary models, Mask R-CNN / YOLO-seg, ...) with **geometric
  segmentation of LiDAR data** (range-image clustering, plane removal, map-level connected
  components) into persistent 3D object instances in the nvblox map.
- **b)** turn each instance into a **meta object**: a map entity (voxels / block set / bounding
  volume) that carries
  - a **state vector** of user- or model-defined attributes (class, open/closed, temperature,
    embedding, ...), and
  - an **observation history**: one entry per sighting, with sensor pose, image reference or crop,
    modality (RGB, thermal, LiDAR, ...), timestamp and mask.
- **c)** expose the store over ROS: query, label (set state), fetch observations, visualize, and
  save/load it together with the map.

Branch: to be created off `feature/multiModalLidar` in `isaac_ros_nvblox` and in the
`nvblox_core` submodule, because it builds on the LiDAR attribute projection from that branch.

Paths below are relative to `src/isaac_ros_nvblox/`; `core/` is short for
`nvblox_ros/nvblox_core/nvblox/`.

---

## 1. What nvblox has today

### 1.1 Masks and segmentation: binary only, used for human/dynamic splitting

```
segmentation Image (mono8) + CameraInfo ──► NvbloxNode (use_segmentation=true)
        (nvblox_node.cpp:247-330, ApproximateTime sync with depth / color)
    ──► processDepthImage: monoImageFromImageBufferAsync → mask_image_   (nvblox_node.cpp:1040)
    ──► MultiMapper::integrateDepth(depth, mask, T_L_CD, T_CM_CD, ...)    (nvblox_node.cpp:1054)
          (core/include/nvblox/mapper/multi_mapper.h:209,
           impl: core/include/nvblox/mapper/internal/impl/multi_mapper_impl.h:128)
          ├─ MaskPreprocessor: remove small connected components (core/src/sensors/mask_preprocessor.cpp)
          ├─ ImageMasker::splitImageOnGPU → foreground/background depth (core/include/nvblox/semantics/image_masker.h:63)
          └─ background → static TSDF, foreground → human occupancy mapper
```

Key facts:

1. The mask is a **`MonoImage` interpreted as 0 / >0** (multi_mapper.h:201). There is no notion of
   instance IDs, classes or scores. It is only valid for `kHumanWith*` mapping types
   (multi_mapper_impl.h:134), and it is only wired for depth cameras, not LiDAR.
2. `ImageMasker` already handles the **depth-to-mask-camera reprojection** (`T_CM_CD`, separate
   intrinsics). The same transform/intrinsics plumbing in `processDepthImage`
   (nvblox_node.cpp:1014-1030) is reusable for instance masks.
3. `maskFromDetections` (`core/include/nvblox/semantics/mask_from_detections.h:36`) rasterises
   `ImageBoundingBox` (`core/include/nvblox/core/types.h:153`) detections into a mask.
4. `nvblox_msgs/msg/SemanticLabelsStamped.msg` is just `header + string labels` and is used only
   by the `nvblox_examples/semantic_label_conversion` Python helpers.

### 1.2 Per-voxel appearance / semantics: the projective appearance integrator

- `FeatureVoxel` (`core/include/nvblox/map/voxels.h:85`) stores a `FeatureArray`
  (`Array<__half, 128>`, `core/include/nvblox/core/feature_array.h:28`) plus a weight. That is
  **256 B per voxel**, fused with an exponential filter. It is meant for dense embeddings
  (e.g. CLIP / RADIO features). It is **not** suitable for discrete IDs: blending two IDs is
  meaningless.
- `Mapper::integrateFeatures` (`core/include/nvblox/mapper/mapper.h:251`, impl
  `mapper_impl.h:251`) integrates a `MaskedFeatureImageConstView` without a depth image, so the
  surface is found by sphere tracing the TSDF.
- All appearance layers (`ColorLayer`, `FeatureLayer`, `ThermalLayer`) go through
  `integrateBlocksKernel<UpdateFunctor, VoxelType, SensorType>`
  (`core/include/nvblox/integrators/internal/cuda/impl/projective_integrator_impl.cuh:117`):
  1. project the voxel;
  2. get the surface depth (depth image or sphere-traced);
  3. check the truncation band (occlusion test);
  4. sample the image: **linear for cameras, `interpolate2DClosest` for LiDAR**
     (`core/include/nvblox/interpolation/interpolation_2d.h:76`);
  5. apply the voxel functor with `is_active` from the `MaskedImageView` mask.

  There is one `integrateBlocks` specialisation per voxel type (impl.cuh:334/368/401). The fusion
  rule lives in `UpdateAppearanceVoxelFunctor`
  (`core/src/integrators/projective_appearance_integrator.cu:352`).
- `SphereTracer::renderImageOnGPU` (`core/include/nvblox/rays/sphere_tracer.h:59/84`) renders a
  dense depth image for any camera pose from the TSDF. This gives an **RGB-only camera** an
  occlusion-correct depth in a LiDAR-only geometry setup.

### 1.3 LiDAR attribute projection on this branch: per-pixel closest-point index

`depthAndAttributeImagesFromPointcloudGPU`
(`core/include/nvblox/sensors/internal/cuda/impl/pointcloud_to_depth_conversion_impl.cuh:312`)
works as follows:

- `closestPointImageFromPointcloudKernel` (impl.cuh:223) does
  `atomicMin(pixel, packDepthAndPointIndex(depth, idx))` (impl.cuh:247).
- So `closest_point_buffer_` (`device_vector<unsigned long long>`, `multi_mapper.h:394`,
  `mapper.h:978`) holds, **per LiDAR pixel, the index of the closest point**.
- `imagesFromClosestPointImageKernel` (`core/src/sensors/pointcloud_to_depth_conversion.cu:73`)
  gathers color / temperature of that point into images aligned with the spherical depth image,
  with per-attribute validity masks.
- The ROS side already reads extra `PointCloud2` fields into `nvblox::Pointcloud` channels
  (`nvblox_ros/src/lib/conversions/pointcloud_conversions.cu:220-446`, params `lidar_*_field` in
  `node_params.hpp:164+`).

**Consequence:** a per-point `uint32` instance/cluster label is "just another attribute". It gets
the same occlusion-correct gather for free and becomes a LiDAR-aligned **instance image** that the
projective integrator can consume with the `Lidar` sensor and nearest-neighbour sampling. The
reverse direction also works: the buffer maps every pixel back to a point index, so labels
decided per pixel can be written back to points (labelled cloud for debugging/export).

The entry check at impl.cuh:323 (`CHECK(... == SensorModality::kLidar)`) is the only thing that
stops this function from also projecting LiDAR points into a **pinhole camera** (sparse camera
depth + point-index image). Section 3.3 uses that.

### 1.4 Storage, publishing, messages

- **Layers:** `Mapper` creates the `LayerCake` with `TsdfLayer, ColorLayer, FeatureLayer, ...`
  (`core/src/mapper/mapper.cpp:36/41`). Derived layers are cleared in `clearBlocksInLayers`
  (mapper.cpp:375). `LayerCake` is keyed by `typeid`, so each layer needs its own voxel struct.
- **Map saving:** `~/save_map` / `~/load_map` (`nvblox_ros/src/lib/nvblox_node.cpp:440/444`,
  handlers at :1673/:1708) call `Mapper::saveLayerCake` (`mapper.h:780`). That writes an SQLite file
  through `map_saving::Serializer` (`core/include/nvblox/map_saving/internal/serializer.h:52`).
  Layer types are registered by name in
  `core/include/nvblox/map_saving/internal/impl/common_types_impl.h:74-87`. `SqliteDatabase`
  (`.../sqlite_database.h:46-63`) exposes plain statements and blob I/O, so extra non-layer tables
  are easy to add.
- **Publishing:** `LayerPublisher` (`nvblox_ros/src/lib/layer_publishing.cpp`) has generic
  `publishVoxelLayerUsingMarker/Plugin` templates driven by a `voxel → ColorRGBA` functor
  (:312/:445; see `ThermalVoxelToRgb` :111). Publishing is gated by subscriber bitmask
  (:693-722). `AppearanceGetter<VoxelType>` (`core/include/nvblox/mesh/internal/appearance_getter.h:31`)
  colours meshes per voxel type.
- **Messages:** `nvblox_msgs` has `Mesh`, `VoxelBlockLayer`, `DistanceMapSlice`,
  `SemanticLabelsStamped` and the services `FilePath` and `EsdfAndGradients`. There is **nothing
  object-level**.
- **No 3D clustering** exists in core. The only connected-components code is 2D mask cleanup
  (`mask_preprocessor.cpp:66`).

**Conclusion:** the integration machinery (projection, occlusion, LiDAR alignment, per-voxel
fusion, serialization, publishing) is all there. What is missing:

1. a discrete **instance voxel type** with a voting update instead of blending;
2. a **data-association step** between per-frame mask IDs and persistent object IDs;
3. an **object-level store** (state vector, observations) next to the voxel layer;
4. ROS **messages/services** and an input path for instance masks / labelled clouds.

---

## 2. Representation: instance-ID voxel layer vs. object list

| | **A. Instance voxel layer** | **B. Object list only** (ConceptGraphs-style: per-object point cloud / bbox) | **C. Hybrid (recommended)** |
|---|---|---|---|
| Occlusion-aware fusion | yes, via the TSDF band (existing kernel) | no, needs its own visibility logic | yes |
| Consistency with the map (clearing, decay, LiDAR deintegration) | automatic: same blocks, same `clearBlocksInLayers` | duplicated geometry drifts from the TSDF | automatic |
| Per-voxel queries ("which object is at p?", ESDF per object) | O(1) | point-cloud kNN | O(1) |
| Object-level attributes / history | awkward | natural | natural |
| Memory | ~12 B/voxel (see 3.1) | small | ~12 B/voxel + small store |
| Open-vocabulary embeddings | per voxel = 256 B (`FeatureLayer`), expensive | one per object, cheap | one per object in the store; `FeatureLayer` optional |

**Recommendation: C.**

- **Geometry and identity per voxel** go in a new `InstanceLayer` (GPU, part of the `LayerCake`,
  saved with the map).
- **Semantics, state and history per object** go in a `MetaObjectStore` (CPU), keyed by the same
  global 32-bit ID.
- The store holds derived geometry (block set, AABB/OBB, voxel count) that is refreshed from the
  layer. The layer is the single source of truth for "which voxels belong to object *k*".

---

## 3. Proposal

### 3.1 `InstanceVoxel` / `InstanceLayer` (core)

```cpp
/// Discrete instance label near the surface, fused by voting (no blending).
struct InstanceVoxel {
  static constexpr int kNumCandidates = 2;
  using ArrayType = InstanceIdArray;             // Array<uint32_t, 1>: label image element
  __host__ __device__ InstanceVoxel() : ids{kNoInstance, kNoInstance}, weights{0.f, 0.f} {}
  uint32_t ids[kNumCandidates];                  // 0 = background / no instance
  __half   weights[kNumCandidates];              // vote mass per candidate
  __host__ __device__ uint32_t id() const;       // argmax, kNoInstance if below min weight
};
```

- That is 12 B per voxel (≈6 KB per 8³ block). Two candidates with a "space-saving" update
  (matching slot += w; else decay the weakest slot and replace it if it reaches ≤ 0) are enough
  to absorb label flicker at boundaries without a full histogram.
- `id = 0` is an explicit background vote. Mask pixels that are valid but belong to no instance
  vote for background, which erodes wrong labels.
- Files: mirror the `ThermalVoxel` checklist from `MultiModalLidar.MD` §b2:
  - `voxels.h`, `common_names.h` (`InstanceLayer`, `InstanceImage = Image<InstanceIdArray>`);
  - `layer.cu` / `blox.cu` instantiations;
  - `core/src/gpu_hash/instance_layer_specialization.cu`;
  - `types.h` `LayerType::kInstance`;
  - serializer + streamer traits;
  - `common_types_impl.h` `registerType("instance_layer", ...)`;
  - `mapper.cpp:36/41` `LayerCake::create`;
  - `clearBlocksInLayers` (mapper.cpp:375).
- **Integrator:** `ProjectiveInstanceIntegrator`. It reuses `integrateBlocksKernel` with a new
  `UpdateInstanceVoxelFunctor` and an `integrateBlocks` specialisation (pattern at
  impl.cuh:388-401). It needs one kernel change: **labels must always use
  `interpolate2DClosest`**, also for cameras. Add an `if constexpr` on `VoxelType` next to the
  LiDAR branch at impl.cuh:~165.
- Only voxels inside the truncation band are labelled, so only surface voxels are labelled.
  `InstanceVoxel::id()` is valid only where the TSDF voxel has weight > 0. That keeps the layer
  consistent with decay/clearing without extra bookkeeping.

### 3.2 Input interfaces (pluggable segmentation)

Segmentation runs **outside nvblox** in a new Python package `nvblox_segmentation` with an
abstract backend:

```python
class InstanceSegmenter(ABC):
    def segment(self, image: np.ndarray, prompts: list[str] | None) -> list[Instance]: ...
# Instance: mask (bool HxW), score, class_name, track_id (optional), embedding (optional)
```

- Backends: SAM2 (automatic masks, or the video predictor for temporally stable `track_id`s),
  Grounded-SAM / Grounding-DINO + SAM (text prompts as a parameter), YOLO-seg / Mask2Former.
- The node publishes a new message:

```
# nvblox_msgs/InstanceMask.msg
std_msgs/Header header            # stamp + frame_id of the source image
sensor_msgs/Image labels          # mono16 / 32SC1, 0 = no instance, k = index into instances
sensor_msgs/CameraInfo camera_info
uint8 modality                    # RGB=0, THERMAL=1, DEPTH=2, LIDAR=3, ...
InstanceInfo[] instances          # local_id, track_id, class_name, score, float32[] embedding, bbox
string source_image_topic         # for observation storage (see 3.7)
```

- **Geometric LiDAR segmentation** is pluggable the same way. An external node (ground/plane
  removal + range-image or Euclidean clustering, e.g. Bogoslavskyi–Stachniss, `patchwork++`)
  republishes the scan with a `uint32 cluster` field (0 = ground/background).
  - nvblox reads it like `lidar_thermal_field`: a new `lidar_instance_field` param in
    `node_params.hpp`, a `Pointcloud::instances()` channel, and one more output of
    `imagesFromClosestPointImageKernel`.
  - A built-in GPU range-image clustering on `depth_frame_from_pointcloud_` can follow later. The
    interface stays the same.

Labelled images and labelled clouds then take **one code path**: per-frame label image + sensor
model + depth image → association → integration.

### 3.3 2D → 3D: depth for the mask frame

For a mask from camera *C* at time *t*, the integrator needs a depth image in *C*. Options:

| Option | How | Pro | Con |
|---|---|---|---|
| D1 depth camera | existing depth image + `T_CM_CD` (as `ImageMasker`) | dense, measured | only with RGB-D |
| **D2 sphere-traced TSDF depth** | `SphereTracer::renderImageOnGPU(camera, T_L_C, ...)`; the same fallback `integrateFeatures` uses today | dense, occlusion-consistent with the map, works for LiDAR-only geometry | object must already be in the TSDF (lags by ~1 scan); costs one render per mask |
| D3 LiDAR projected into camera | lift the `kLidar` check at impl.cuh:323, call `depthAndAttributeImagesFromPointcloudGPU<Camera>` with the scan nearest in time | gives a **per-point label** (point index per camera pixel) for free | sparse; time sync and parallax between scan and image |

**Recommendation:**

- Use **D1 if a depth image is present, else D2** for voxel integration.
- Use **D3 only to label LiDAR points** (debug/export, and as evidence for the cluster merge in
  3.5). It is not needed for the map.

### 3.4 Data association across frames (GPU voting + CPU matching)

Per incoming label image (local IDs `l`, persistent IDs `g`):

1. **Overlap pass** (new kernel, same voxel iteration and occlusion test as
   `integrateBlocksKernel`, run on the blocks from `ViewCalculator`). For every in-band voxel with
   label pixel `l > 0`:
   - emit the pair `(l, voxel.id())`;
   - also emit `(0, g)` for in-band voxels of `g` that fall outside every mask, so visible-but-
     unmasked object area is counted.

   `thrust::sort` + `reduce_by_key` on the device then gives:
   - `inter(l, g)`;
   - `|l|`, the number of voxels the mask hits;
   - `|g_vis|`, the number of voxels of `g` that are visible in this frame.
2. **Score:**
   - `IoU = inter / (|l| + |g_vis| − inter)`, plus the containment
     `inter / min(|l|, |g_vis|)`, to cope with partial views and over-segmentation (SAM parts).
   - Optional gates:
     - class compatibility;
     - embedding cosine similarity (open-vocabulary);
     - `track_id` prior: if `track_id` was mapped to `g` last frame, boost that pair.
3. **Matching:** greedy by score (Hungarian is unnecessary at < 100 masks).
   - Matched `l` → `g`.
   - Unmatched `l` with `|l| ≥ min_object_voxels` → new `g` from the store.
   - Smaller masks are dropped.
   - `l` with strong containment in **two** `g`s → merge candidate, recorded in the store. Merge
     after `n_merge_evidence` frames with a union-find in the store, plus a remap LUT applied on
     read and lazily rewritten in the layer by a relabel kernel.
4. **Relabel** the label image `l → g` (LUT kernel) and run `ProjectiveInstanceIntegrator`.
   Then the store updates per-object stats from the updated blocks: block set, voxel count, AABB
   via a per-block reduction over `InstanceVoxel::id()`.

Cost: one extra pass over in-view blocks per mask frame, roughly the cost of colour integration.
Mask rates (1–5 Hz for SAM-class models) are far below LiDAR rates, so this is not on the hot
path.

### 3.5 Merging image instances with LiDAR geometric clusters

Both sources go through 3.4, but with different **authority**:

| Source | Identity (split/merge) | Class / semantics | Geometry extent | Creates objects |
|---|---|---|---|---|
| Camera masks | authoritative | yes | inside camera FOV | yes |
| LiDAR clusters | evidence only | no | full 360°, beyond camera FOV | only "unclassified" objects |

Rules for a LiDAR cluster `c`:

- `c` matches exactly one `g` (containment ≥ τ): integrate with weight `w_lidar < w_cam`. This
  extends the object outside the camera FOV and fills thin structure SAM misses.
- `c` overlaps ≥ 2 objects: do not integrate it. This is typical under-segmentation (touching
  objects). It only counts as weak merge evidence, and never merges two camera-confirmed objects
  of different classes.
- `c` is unmatched and its size is in `[min, max]`: create a `g` with `class = unknown`,
  `source = lidar`. A later camera mask claims it via normal association.
- Plane/ground points (`cluster = 0`) vote background. That removes floor bleed-through at
  object bases, a common SAM failure.

**Map-level refinement** (later, CPU, at low rate, e.g. with the ESDF update):

- per-object 26-connected components over the object's surface voxels;
- split disconnected fragments, or drop fragments below a size;
- optional RANSAC plane removal on the mesh.

This catches errors per-scan clustering cannot.

### 3.6 `MetaObjectStore` (core, CPU)

`core/include/nvblox/semantics/meta_object_store.h` (new), owned by `MultiMapper` next to the
background mapper. Instance integration always goes into the **static/background** mapper, the
same as colour today (multi_mapper_impl.h:230).

```cpp
struct StateAttribute {           // one entry of the state vector
  std::string key;                // "class", "open", "temperature_c", "clip", ...
  std::vector<float> value;       // scalar, vector or embedding
  std::string text;               // categorical / free text
  float confidence; Time stamp; std::string source;   // "user", "grounded_sam", "thermal_layer"
};
struct Observation {
  uint64_t id; uint32_t object_id; Time stamp; Modality modality;
  std::string sensor_frame; Transform T_L_S; SensorIntrinsics intrinsics;  // Camera or Lidar
  ImageBoundingBox bbox; std::vector<uint32_t> mask_rle;  // mask cropped to bbox, RLE
  float score; float visible_fraction; float view_distance_m;
  std::string frame_key;          // reference into the keyframe store (3.7), may be empty
};
struct MetaObject {
  uint32_t id; std::map<std::string, StateAttribute> state;
  std::unordered_set<Index3D> blocks; AxisAlignedBoundingBox aabb; int num_voxels;
  std::map<std::string, float> class_histogram;  // fused over observations
  std::vector<uint64_t> observation_ids; Time first_seen, last_seen;
};
```

- **State vector:** a typed key→value map instead of a fixed-size vector. The schema is
  user/model-defined and changes per application.
  - Model-derived keys (class histogram argmax, mean embedding) are updated automatically.
  - User keys are only written via a service.
  - Derived physical attributes can be pulled from other layers on demand, e.g. the mean
    `ThermalLayer` temperature over the object's voxels.
- **Garbage collection:** an object whose voxel count stays 0 for `t_gc` (cleared or decayed) is
  marked `stale`, not deleted, so its history survives.

### 3.7 Observation storage

| Option | RAM / disk | Pro | Con |
|---|---|---|---|
| Full images in RAM | 1080p RGB ≈ 6 MB/frame, unbounded | trivial | does not scale beyond minutes |
| Per-object crops on disk | small | simple query | loses context, duplicates pixels across objects |
| **Keyframes on disk, shared by observations** | one file per accepted frame | crops on demand, full context, no duplication | needs a keyframe policy + async writer |

**Recommendation:** keep observation metadata (incl. RLE mask) in memory, and store **frames on
disk as keyframes** under `<session_dir>/frames/<modality>/<stamp>.{jpg,png,tiff}`:

- RGB is stored as JPEG; raw thermal as 16-bit PNG/TIFF, to keep centi-Kelvin.
- A frame is written only if at least one observation is accepted by the **view-diversity
  policy**: for that object and modality, the new view differs by > Δangle / Δdistance from the
  kept ones, or has a better score. The number of kept views per object and modality is capped
  (`max_observations_per_object`). Rejected observations keep only their metadata (pose, stamp),
  and can be dropped entirely with a param.
- Writing happens on a background thread. The node keeps a ring buffer of recent source images
  keyed by stamp, filled from `source_image_topic`, extending `CameraCache`
  (`nvblox_ros/include/nvblox_ros/camera_cache.hpp`).
- LiDAR observations store pose, stamp and the object's point indices, or optionally the
  cropped points as `.npz`, instead of an image.
- **Map saving:** a `MetaObjectSerializer` writes the tables `meta_objects`, `state_attributes`
  and `observations` into the **same SQLite file** as the layers via `SqliteDatabase`
  (blob for RLE/embeddings). The frame directory is saved next to it. `~/save_map` /
  `~/load_map` need no API change.

### 3.8 ROS interface (`nvblox_msgs`, `nvblox_ros`)

New messages and services:

| Type | Content |
|---|---|
| `msg/InstanceMask`, `msg/InstanceInfo` | input, see 3.2 |
| `msg/StateAttribute` | `key, float32[] value, text, confidence, stamp, source` |
| `msg/MetaObject` | `id, StateAttribute[] state, class_name, confidence, geometry_msgs/Point centroid, aabb min/max (or vision_msgs/BoundingBox3D), num_voxels, num_observations, first/last_seen, stale` |
| `msg/MetaObjectArray` | `header, MetaObject[] objects` |
| `msg/Observation` | `id, object_id, stamp, modality, frame_id, geometry_msgs/Pose sensor_pose, CameraInfo, bbox, sensor_msgs/Image mask, sensor_msgs/Image crop (optional), string image_uri` |
| `srv/QueryMetaObjects` | filter: ids, class / text (embedding match if available), AABB or point+radius, `include_stale` → `MetaObject[]` |
| `srv/SetMetaObjectState` | `id, StateAttribute[] attributes, mode {MERGE, REPLACE, DELETE_KEYS}` → `success` |
| `srv/GetObservations` | `object_id, modality filter, max_n, include_images` → `Observation[]` (crops cut on demand from the keyframe) |
| `srv/EditMetaObjects` (later) | merge / split / delete by id (human-in-the-loop correction) |

`nvblox_ros` changes:

- **`nvblox_node.cpp`:**
  - `InstanceMask` subscriptions per camera, with a new `use_instance_segmentation` param. This is
    separate from `use_segmentation`, which keeps its human/dynamic meaning.
  - Queue + `processInstanceMask()`, modelled on `processColorImage` (:1182): TF lookup at the
    mask stamp, depth source selection (3.3), then `multi_mapper_->integrateInstances(...)`.
  - The LiDAR path in `processLidarPointcloud` (:1273) passes the `lidar_instance_field` channel.
  - Services registered in `advertiseServices` (:432).
- **New `nvblox_ros/src/lib/meta_object_ros.cpp`:** msg ↔ store conversions, service handlers,
  keyframe writer thread.
- **`layer_publishing.cpp`:** `~/instance_layer` / `~/instance_layer_marker` with an
  `InstanceVoxelToRgb` functor (golden-ratio hash of the ID → colour), and `LayerType::kInstance`
  in the bitmask (:693).
- **Visualization:**
  - `~/meta_objects` (`MetaObjectArray`, on change);
  - `~/meta_object_markers` (`MarkerArray`: AABB line list + `TEXT_VIEW_FACING` with
    `id: class` and selected state keys);
  - optional `~/instance_mesh` via `AppearanceGetter<InstanceVoxel>` into a separate
    `InstanceMeshLayer` (`MeshBlockLayer<Color>`, same pattern as `ThermalMeshLayer`), so the RViz
    plugin needs no change;
  - debug `~/instance_lidar_image` / labelled `PointCloud2`, like `~/lidar_image` (:1408).

---

## 3.9 Offline prototype on `tunnel_loop` and revised direction (2026-12-02)

Prototype (scripts still in the session scratchpad, results in
`~/bags/tunnel_loop/results/sam_coarse15/`): SAM2.1-small on the 290 recorded fisheye keyframes,
projected onto the vertices of the 5 cm post-colored mesh (fisheye z-buffer of the mesh for
occlusion, robot mask, view angle ≤ 85°, range ≤ 25 m), associated frame by frame (IoU) with
2-candidate voting as planned for `InstanceVoxel`.

| Variant | Objects | Labelled | Finding |
|---|---|---|---|
| automatic masks | 185 | 47 % | real objects found (van, trees, windows, benches); mask edges smear labels 30–50 cm onto neighbouring surfaces; large surfaces split at turns |
| + no votes within 3 px of a mask edge, occlusion tolerance 5 cm + 1 % of range | 210 | 36 % | smear removed (e.g. tree onto wall); new baseline |
| + "no instance" votes (weight 0.2 / 0.5) | 158 / 104 | 29 / 19 % | SAM coverage is inconsistent across views: deletes real objects; dropped |
| + snapping to geometric superpoints (Felzenszwalb on normals) | 191–208 | 34–44 % | fewer ragged edges, but flat LiDAR façades have no geometric edges at windows: blocky |
| box projection (3D object → visible vertices → box + points → prompted SAM2, mask accepted if it matches the projected footprint) | 175–185 | 32–36 % | clean, stable masks for compact objects (windows, planters, trees), 2–4 min per round; patches of large surfaces drift (ambiguous prompt) |

Conclusions:

- **Pre-segment, then fuse modalities per segment.** Low-resolution modalities (RADIO 16 px
  patches, thermal, LiDAR intensity) gain most from sharp segment boundaries; per-segment storage
  makes 128-d features affordable (per-voxel `FeatureLayer` is far above the 7 GB budget on this
  map).
- **Over-segment, merge later, keep it revisable.** Base segments: planes / superpoints from the
  mesh for large surfaces ("stuff": walls, ground) + box-prompted SAM for compact objects
  ("things"). A segment graph with multi-modal affinities (SAM co-membership, RADIO feature
  distance, color, thermal, geometric continuity) is merged into a hierarchy (window → façade →
  building). Labeling (SAM 3 text concepts, RADIO CLIP/SigLIP adaptor, manual) works on the level
  the task needs.
- **RADIO in nvblox** (`nvblox_torch`, `docs/pages/torch_examples_deep_features.rst`): RADIO
  features → random projection to 128-d → `FeatureLayer` (weighted average per voxel) →
  `FeatureMesh` → PCA colors. Fusion and visualization only, no segmentation or query, not in
  `nvblox_ros`, > 10 GB GPU in the example. Use it per segment / per vertex offline.
- **SAM 3** (text concepts, exemplar boxes) replaces SAM2 in the box-projection loop once the
  gated weights are available (Hugging Face login + license).
- **Mesh resolution reduction + UV texturing** (`PostMeshColoring.MD`, plan item 3) belong to this
  pipeline: segments and labels must survive simplification (simplify within segments, keep
  segment borders as feature edges), and a texture atlas can carry labels / segment masks at
  image resolution where the 5 cm vertices are too coarse (flat façades, windows).

Next steps:

1. Plane segmentation of the mesh (walls, ground) as "stuff" segments.
2. Box-projection SAM restricted to compact objects off the planes ("things").
3. RADIO features per segment (offline, per vertex from the keyframes); segment graph and merging.
4. Mesh simplification within segments + UV texture atlas with label channel.
5. Then the online path (sections 3.1–3.8) with what the prototype settled.

### 3.10 Texel labels and real time (2026-12-04)

`nvblox_examples/nvblox_textured_mesh/prototypes/sam/label_bake.py`: the SAM masks voted onto the
2 cm texels of the textured export instead of the 5 cm vertices. The association and the
two-candidate voting are the same as before, but on the GPU, one keyframe at a time as an online
node would run them. Visibility comes from the texture bake (splatted texel depth, view angle,
robot mask, 3 px mask-edge erosion).

- **Quality:** object borders follow the image (straight window frames instead of 5 cm steps);
  some thin speckle fringes remain at object edges. 155 objects, 49 % of the texels labelled
  (vertex labels: 210 objects, 36 % labelled).
- **Cost of the label side:** 36 ms per keyframe (load the label image 17, visibility 14,
  association and voting 5), 0.6 GB GPU memory for 4.3 M texels. This fits real time.
- **Cost of SAM2.1-small** (RTX 3070 Laptop, half resolution), against ~1.2 keyframes/s recorded
  on tunnel_loop:

| Variant | s per keyframe | Objects | Labelled | Finding |
|---|---|---|---|---|
| automatic, 32×32 points, all keyframes | 2.5 | 155 | 49 % | reference; too slow |
| automatic, 16×16 points, all keyframes | 0.8 | 115 | 44 % | loses medium-sized objects (a window, a door), splits the façade base |
| automatic, 32×32 points, every 2nd keyframe | 1.25 | 134 | 37 % | loses the door |
| automatic, 16×16 points, every 2nd keyframe | 0.4 | 98 | 34 % | loses the door |
| image encoding + 40 box prompts | 0.08 + 0.16 | | | cheap; the old box prototype (1.4 s) was slow because of its CPU projection |

  Automatic masks with fewer points or fewer keyframes miss objects, because SAM's automatic
  coverage varies between views.

**Proposed online design:** per keyframe, encode the image once (80 ms). Prompt SAM with the
projected boxes of the known objects that are visible, taken from the texel projection the label
side already computes (~4 ms per box). Use the automatic grid only to discover new objects: on
every n-th keyframe, or with points only in image regions no known object covers. Estimate:
~0.3 s per keyframe and ~2 GB of GPU memory next to nvblox's ~3.3 GB. The texture export's bake
(~3 GB) must not run at the same time, or must pause SAM. Still to test: discovery on uncovered
regions only, and GPU contention with nvblox.

### 3.11 Online prototype: box prompts + discovery on uncovered areas (2026-12-06)

`prototypes/sam/online_labels.py` implements the design above, streaming over the 290 keyframes
with all state on the GPU. Per keyframe: encode once; box + interior point prompt for every object
with votes and >= 200 visible texels (2/98 % quantiles of its projected texels), mask accepted if
SAM's score >= 0.6, >= 50 % of the object's texels inside and <= 30 % of the mask on other
objects; discovery with the 32×32 grid restricted to pixels no accepted mask covers, filtered like
SAM2's automatic generator (predicted IoU 0.8, stability 0.9, NMS 0.7) but on the GPU without RLE
encoding or hole filling; prompt masks vote for their object directly, discovered masks are
associated by IoU.

| Variant | ms per keyframe (without image loading) | Objects | Labelled | GPU (torch peak) |
|---|---|---|---|---|
| automatic 32×32 (reference, §3.10) | 2500 | 155 | 49 % | |
| online, discovery every keyframe | 258 (encode 72, visibility 14, prompts 34, discovery 134, vote 4) | 143 | 48 % | 2.5 GB |
| online, discovery every 2nd keyframe | 168 | 124 | 46 % | 2.5 GB |
| online, discovery every 4th keyframe | 134 | 107 | 44 % | 2.5 GB |

About 20 accepted prompts per keyframe (52 % of the prompts). Close-ups: windows, trees, ground
and façade base as in the automatic reference. Differences: walls are labelled in patches (the
prompt for a wall patch grows into the wall) and a door frame merged with the wall in the
every-4th variant; a large doorway region fragments. Discovery every keyframe keeps the reference
quality at ~4 keyframes/s; this fits the ~1.2 keyframes/s of tunnel_loop with margin.

Still open: GPU contention with nvblox running (not measured; nvblox ~3.3 GB + 2.5 GB stays
below 7 GB, but not together with the export bake), large surfaces ("stuff") better taken from
plane segmentation than from SAM prompts, TensorRT for the encoder.

### 3.12 RADIO classes per object (2026-12-06)

C-RADIOv3-B with the SigLIP2 adaptor (repo `NVlabs/RADIO`, SigLIP2-so400m text tower from Hugging
Face, text embeddings computed once on the CPU and cached), 32 class names × 4 prompt templates,
on the 143 objects of §3.11. Note: RADIO itself gives features only; nvblox's integration
(`nvblox_torch` `FeatureLayer`) averages them per voxel, without objects or classes.

| Variant | Cost | Result (24 largest objects, ~18 judgeable by eye) |
|---|---|---|
| per-patch zero-shot on whole keyframes | 25–46 ms per image (768–1024 px), 0.7 GB | noisy per patch; person, façades, signs right, trees / robot wrong |
| patch tokens averaged per object over all keyframes (`radio_classes.py`) | 49 ms RADIO + 19 ms projection per keyframe | unusable: similarities 0.02–0.03, a few hub classes (roof, gate, car) win; centering does not help |
| summary token of the 3 best crops per object, with context (`radio_crops.py`) | 8.6 ms per 384 px crop | ~12/18 right (ceilings, floors, glass doors, door, façades); wrong where the crop is dominated by something else (ground → whole fisheye image, façade behind a bicycle) |
| same, crop masked to the object | 8.6 ms per crop | ~10/18; trees and occluded façade right, floor / ceiling confused without context |

Follow-up (`radio_crops.py`, same objects): undistorted crops (a virtual pinhole camera aimed at the
object, resampled from the double-sphere image), context and masked features combined, and the
class set restricted by geometry (area-weighted texel normals of the whole object: planar and
facing up -> ground classes, facing down -> ceiling / roof, vertical -> wall, façade, window,
door, …, otherwise the remaining classes). Accuracy on the 18 judgeable objects of the first set
(picked after seeing the first results, so optimistic):

| Variant | text only | + geometry |
|---|---|---|
| fisheye crop with context | 12/18 | 15/18 |
| perspective crop with context | 10/18 | 13/18 |
| perspective crop, masked | 13/18 | 17/18 |
| perspective, context + masked | 11/18 | 15/18 |

On the next 24 objects by size (not used for any choice), context + masked + geometry: ~21/24
plausible (trees 4/5, windows 4/4, walls, plinths, ceilings, ground); misses: two louvred doors
(wall, window), branches against the sky (sky).

Conclusions: geometry decides the "stuff" classes (ground, wall, ceiling) almost for free; text
then only has to separate the classes within a group (window / door / wall, tree / bush), which
works for windows and trees, less for doors. Undistortion alone does not raise accuracy but makes
the masked crop usable. Cost: 22 ms per keyframe for view selection, ~8 ms per 384 px crop (three
crops per view here), ~1 GB GPU. Good enough as a class per object with a confidence; open: a
larger model, the margin as confidence, re-classifying when an object's views improve.

### 3.13 Combined online loop: SAM objects + RADIO classes (2026-12-06)

`online_labels.py --classify`: after the votes of a keyframe, every object with confirmed texels in
view gets a view score (visible texels, less near the fisheye border); if it beats the object's
worst kept view (top 3), a perspective crop and a masked crop are cut from the same image (at
most 8 objects per keyframe, largest improvement first) and encoded by C-RADIOv3-B in one batch.
The class is the geometry-restricted best match of the summed view features (§3.12), available
at any time.

| | ms per keyframe | GPU (device, whole process) |
|---|---|---|
| SAM objects (encode 47, visibility 13, prompts 33, discovery 130, vote 3) | 226 | |
| RADIO views and classes | 79 (~10 crops per keyframe) | |
| total, without image loading | **305** (~3.3 keyframes/s) | 3.9 GB with discovery batches of 64, **2.8 GB** with 32 (same speed) |

Same 143 objects as §3.11, all classified; 15/18 on the judged objects (= the offline result).
Class map: windows, walls, façade base, trees and ground as expected; a glazed door as window.
Budget with nvblox (~3.3 GB): 2.8 + 3.3 ≈ 6.1 GB, below 7 GB, but not together with the textured
export's bake (~3 GB): the label loop has to pause during an export.

### 3.14 Why texels stay unlabelled; refinement: merge, delete, fill, snap (2026-12-07)

Breakdown of the 52 % unlabelled texels after the online loop (`state.npz`: votes, keyframes in
which a texel was visible / inside a mask):

| | share of all texels |
|---|---|
| never visible in a keyframe (range 25 m, angle 85°, occlusion, robot mask) | 18.1 % |
| visible only 1–2 times | 6.1 % |
| visible >= 3 times, never inside an accepted mask (mostly plain walls, ground) | 16.2 % |
| inside masks, but the votes split over several IDs (fragmentation) | 11.4 % |
| contested / object below 300 texels | 0.4 % |

Blur at object borders: SAM includes door, frame and recess in one mask (the automatic masks do the
same), and objects crept onto unlabelled neighbouring wall through the prompt loop (the box comes
from the object's own texels; the acceptance test only saw overlap with *labelled* objects).
`online_labels.py` now rejects prompt masks with > 25 % outside the object's footprint (+8 px)
and clips the rest to it (1165 of ~6000 prompt masks rejected; visually small effect).

`refine_objects.py` (GPU, 2 cm cells with mean color, normal and majority label, 26-neighbourhood):

1. merge adjacent objects without a color edge at the contact (mean color difference < 0.06),
   with surface continuity across the contact (local cell normals, |dot| > 0.9; whole-object mean
   normals were useless: walls wrap around corners) and the same class family (wall / façade,
   ground classes, ceiling / roof) or contested texels (second vote candidate);
2. delete unstable objects (mean votes for the leader / keyframes in a mask < 0.35) and sky;
3. fill unlabelled cells from neighbours with matching color and normal, 25 iterations (50 cm)
   for surfaces (wall, ground, ceiling), 2 for things (window, door, tree, …), which otherwise
   spread over plain walls;
4. merge again (filled patches now touch), then snap boundary cells to the neighbouring object
   whose color they match better.

Result: 153 → 88 objects (wall pieces 76 → 30), 46 % → 75 % of the texels labelled, 10 s for the
whole map (4.7 M texels, 3.9 M cells; 3.7 GB GPU, to be reduced for the online budget, e.g. run
per region or with int32 neighbour tables). Walls become few large objects, windows / door / tree
stay separate, the ground is one surface. Open: the door object still contains the recess next
to it; fragments along some edges.

### 3.15 Undistorted views, parts inside objects, safer merges (2026-12-07)

SAM2 had been run on the whole half-resolution fisheye (SAM resizes every input to 1024 px, so a
facade a few metres away is 100–200 px, windows ~20 px, boxes are axis-aligned in a curved image).
Projecting the labels back into the keyframes showed the 3D side is fine (objects sit on the image
windows); the bleed comes from box prompts spanning two windows plus the wall between, and from
RADIO classifying whole-facade crops.

`online_labels.py --persp name:yaw:pitch:every[:disc_every],...` resamples each keyframe into
undistorted 1024 px pinhole views (90°) and runs prompts, discovery and votes per view; each view
has its own cadence. The wide-angle camera looks ~55° upward, so the views used are front
horizontal (pitch 55°, every keyframe), left / right (±60°, pitch 40°, every 2nd), up (pitch 0°,
upper facades, every 3rd); 2.3 views per keyframe. Fisheye mode is unchanged (bit-identical).

At 1024 px SAM returns whole facades as one mask, which then outvoted its windows, and the
refinement collapsed most of the scene into one object (co-vote merges without any color or class
check). Fixes:

- `--parts` (online): an object mostly (80 %) inside a prompt mask and at most half its size is a
  part: it does not count as "other", is not cut by the leak footprint and is removed from the
  larger object's mask; discovery may seed inside masks larger than 8 % of the image, and a
  discovered mask much smaller than such a mask replaces it there.
- refine: no co-vote merges between a thing (window, door, tree, …) and a surface or between two
  different surfaces; a strong co-vote without color check needs surface continuity; objects whose
  up- / down-facing share differs by > 0.5 never merge; fill only into objects of matching
  orientation, and cells of a surface object with the wrong orientation are released first (the
  smoothed mesh bends continuously at wall / ground corners, so local normals did not stop it).

| | fisheye, old refine | fisheye, new refine | views + parts, new refine |
|---|---|---|---|
| labelled texels | 75 % | 67 % | 71 % |
| objects | 88 | 89 | 71 |
| up-facing texels labelled wall | 6.9 % | 1.1 % | 5.8 % |
| vertical texels labelled ground | 2.8 % | 0.5 % | 0.6 % |
| online ms per keyframe | 356 | 356 | 1270 (discovery 830) |

Views + parts: windows near the path are tight separate objects with the right class, signs and
bushes separate, walls no longer bleed into windows; the door is mostly unlabelled; windows on
distant facades stay part of the facade; the wall objects still hold some ground from raw objects
that already span both. Discovery every 2nd use of each view: 1160 ms, 56 % → 77 % labelled.
Next: cheaper discovery (fewer seeds inside large masks), classes after refinement.

### 3.16 Fast discovery in the views, surface classes by orientation (2026-12-07)

Profile (views + parts, 50 keyframes): discovery ~970 ms per keyframe, of which ~790 ms in SAM's mask
decoder (one decoder pass per seed point, the image embedding repeated per point); filtering the masks
at SAM's 256 px before upsampling (`--disc_lowres`) saves ~3 %. The lever is the number of seeds:
most land on plain wall / ground that already yielded nothing. `--seed_tries 3`: a per-texel counter
of discovery runs in which the texel was in the free area; seeds on texels searched 3 times are
skipped (texel per pixel from the 5 x 5 neighbourhood: up close one texel covers several view
pixels). Seeds 133 k → 15 k over the sequence, discovery 862 → 111 ms, total ~1.28 s → ~0.64 s per
keyframe (load / encode inflated by other load on the machine; ~0.55 s without).

With fewer discovered masks, SAM returned facade + street at grazing angles as one mask more often,
and RADIO called two large street objects "sky" (deleted by the refinement) or, with sky no longer
allowed (`radio_crops.class_groups`: never a mesh surface), "wall". Refinement now
- corrects surface classes by orientation (wall / ceiling with >= 60 % up-facing texels → the map's
  most common ground class, ground with >= 60 % vertical → wall, >= 60 % down-facing → ceiling),
- splits surface objects with >= 20 % horizontal and >= 20 % vertical texels by orientation
  (`--split_mixed`).

| | views + parts, all seeds | views + parts, `--seed_tries 3` |
|---|---|---|
| online ms per keyframe (discovery) | ~1280 (862) | ~640 (111) |
| objects after refinement | 72 | 50 |
| labelled texels | 71 % | 73 % |
| up-facing texels labelled wall | 1.7 % | 1.2 % |
| up-facing texels labelled ground | 81 % | 79 % |

Visually equivalent on the four close-ups (window near the path tight and classified, sign separate,
walls one surface, street ground separate); the tree next to the white wall ends up in the wall in
both.

### 3.17 View layout: coverage of the side facades; size prior for classes (2026-12-07)

The door stayed unlabelled in the views because the views hardly saw it: median 4 views per door
texel (fisheye: 20), and 26.9 % of the map was never seen in any view (fisheye: 18.1 %). Projecting
the texels that the fisheye sees but no view does into the fisheye image (`coverage.py` in the
scratchpad, not kept) showed the gap: the upper left / right edge of the image next to the robot body
(the facades beside the robot), while the side views at pitch 40° mostly looked at the robot's masked
side plates. Missed texel sightings per layout (every 5th keyframe, all views every keyframe):

| layout (name:yaw:pitch) | missed sightings | texels never in a view |
|---|---|---|
| f:0:55, l/r:±60:40, u:0:0 (§3.15) | 21.1 % | 7.4 % |
| f:0:55, l/r:±70:-10, u:0:0 | 5.5 % | 0.4 % |
| f:0:55, l/r:±75:5, u:0:0 | 9.3 % | 0.9 % |
| f:0:55, l/r:±60:40, u:0:0, ul/ur:±75:-15 | 3.5 % | 0.1 % |

With `f:0:55:1:1,l:-70:-10:2:2,r:70:-10:2:2,u:0:0:3:2 --persp_min_valid 0.1` (the side views are
partly outside the image circle; at 0.25 the right view was always skipped) the never-seen share is
13.8 % (better than the fisheye), the door is seen in 14 views (median) and labelled. New problems:
the door is one object with its frame and the wall beside it, classified "window" (glazed door);
a facade with many windows became a 38 m² "window" (RADIO describes the whole crop). Refinement now
turns vertical window / door / sign objects above `--max_thing_m2` 15 into wall (8 m² was too small:
the big window next to the tree is 8.1 m² with its frame). Open: a sign object grows over the wall
beside it; distant windows stay in the facade; classes still come from fisheye crops of whole objects.

Classes after refinement (`radio_crops.py` on the refined labels: 3 best views per final object,
undistorted crops, combined + geometry; 29 ms per keyframe for the view selection, 558 crops at
12 ms; then `final_classes.py` with the refinement's orientation / size rules): 61 of 62 objects
classified from crops, plausible for ~38 of the 48 largest on the contact sheet (tunnel ceilings,
pavement, windows, glass doors, trees as "bush", the sign; wrong: a pavement patch as "pole", a window
as "door", a dark floor strip as "wall"). The map looks almost the same as with the online classes:
the remaining visible errors are segments, not classes (the door object includes its frame and the
wall beside it, 463 + 622 = 11.7 m²; the sign object covers wall next to it).

### 3.18 Calibrated camera, SAM3 instances, 3D ground-truth benchmark (2026-12-08)

**Calibration.** Keyframes rewritten with the double sphere intrinsics and the `graph` extrinsics of
`hector_double_sphere_multi_cam_calibration` (results in `hector_athena_calibration/config/calibration`, `tunnel_loop`): mesh depth
edges vs image edges in 97 keyframes, median 2.74 -> 2.32 px (intrinsics) -> 1.91 px (+ extrinsics,
1.7° / 1.7 cm from the URDF). Results in `~/bags/tunnel_loop/results/{kf_coarse15_calib*,calib_mesh,
textured_export_calib*}`.

**SAM3** (`facebook/sam3` via transformers, `sam3_views.py`; gated checkpoint): 13 text prompts
(door, window, sign, tree, ...) on the undistorted views, image encoded once, 0.31 s encode + 0.52 s
prompts per 1024 px view, 2.5 GB. In 2D far better than SAM2 for things: single windows on distant
facades, doors, signs, cars, persons. `online_labels.py --sam3 default`: instances go into the view's
masks before SAM2 discovery and over the prompt masks; they continue only objects of their own SAM3
class (a tree mask holds the wall seen through the foliage), SAM2 prompt masks may not grow SAM3
objects (`--sam3_grow_px 2`), discovered SAM2 masks do not continue them; class = SAM3 class if its
votes reach 50 % of the object's visible texel-views in SAM3 views. 2.1 s per keyframe more (all views
every use), device peak 4.9 GB.

**Benchmark** (`gt_bench.py`, scores the masks = the 3D objects, classes only on the side): polygons
drawn on 7 renders of the textured export; GT texels = visible in the render, inside the polygon,
for things within ±0.75 m of their median depth (glass panes are holes in the mesh). 9 things (3
doors, window, 2 signs, tree, car, bollard) and 13 stuff regions (walls, pavement, tunnel), all
within 12 m (farther facades are not in the 15 m map). The whole predicted object counts, so growth
onto the wall lowers precision.

| run | online: found / mean IoU | refined: found / mean IoU | refined: precision / recall |
|---|---|---|---|
| SAM2, factory calibration | – | 1 / 0.08 | 0.09 / 0.65 |
| SAM2, calibrated | 3 / 0.26 | 2 / 0.18 | 0.19 / 0.86 |
| SAM3 v1 (no growth limits) | 3 / 0.26 | 2 / 0.22 | 0.23 / 0.76 |
| SAM3 v4 (all rules above) | 3 / 0.28 | 2 / 0.20 | 0.21 / 0.75 |

Per object (online -> refined): car 0.94 everywhere; window 0.52 everywhere online, refinement keeps
it for SAM2 but shrinks it to 0.14-0.29 with SAM3; red sign 0.60-0.65 online, refinement merges it
into the wall with SAM2 (0.00) but not with SAM3 (0.63); doors <= 0.04 in every run. Findings:
- the calibration matters more than the segmenter (0.08 -> 0.18);
- with this fusion SAM3's better 2D masks barely change the 3D objects; refinement loses more than
  the segmenter gains (merges: SAM2 sign, SAM3 window);
- the doors fail on visibility, not on the masks: they are beside the path, the side views look up
  (camera tilt 55°) and the robot's side plates block the horizontal view to the sides, so a door is
  seen only obliquely in the front view from afar (SAM3 finds it there, as a sliver). The back
  wide-angle camera (not in the keyframes yet) would see them after passing.
Open: the votes per object should keep the evidence (distance, angle, view, modality) for a later
voting on the refined objects; refinement merges need a per-object check against the GT.

### 3.19 Next: evidence-based voting on the refined objects (design notes, 2026-12-08)

Goal: a second label voting that weighs each observation by how good it is (distance, viewing angle,
position in the image, mask source, modality) and runs on the **refined objects** ("hyper objects":
`refine_objects.py` output), to test whether it beats the current count-based votes. Masks come first:
the vote can only choose among the segments it is given, and the benchmark (§3.18) shows that the
segments, not the classes, limit the result today.

**Inputs that exist today** (all per texel of a textured export; baseline runs and GT kept in
`~/bags/tunnel_loop/results/labels_2026-12-08/`, see its README):
- online objects: `online_labels.py` → `texel_label.npy`, `state.npz` (`id1/w1/id2/w2` = the two
  vote candidates per texel and their weights, `seen` / `masked` = number of views that saw / masked
  the texel), `classes.json` (RADIO class, `sam3` votes per prompt, `sam3_share`, `radio_cls`),
  `view_features.npz` (RADIO feature of the best views per object);
- refined objects: `refine_objects.py` → `texel_label.npy` (refined ID per texel), `refined.json`
  (class, texels, merge / split / delete statistics);
- final classes: `final_classes.py` → `classes.json` (`source` radio / sam3 / rule).

**Missing, to be recorded by `online_labels.py` (the votes are only counts today)** — both done,
see §3.20 for the format:
- an observation log: one row per (keyframe, view, mask, object) with keyframe ID, view name
  (f / l / r / u or fisheye), camera / modality, mask source (SAM2 box prompt, SAM2 discovery, SAM3
  instance + prompt + score), SAM score / stability, mask area and how many of the object's visible
  texels it covers, the object's median distance and incidence angle (texel normal vs ray) in this
  view, radial image position of its centroid (fisheye edge = blur and stretch), whether it touched
  the robot mask or the view border, the RADIO / SAM3 class scores; per texel only aggregates
  (e.g. best incidence angle, closest distance, number of views) to keep it small;
- the mapping online ID → refined ID: `refine_objects.py` keeps the ID of one online object per
  merged group and drops the rest; it must write the full remap (both merge passes, splits, deleted
  objects), otherwise the observations of merged objects cannot be attributed.

**Voting variants to compare** (on the refined objects, same masks):
1. today: majority of class votes (texel-views);
2. weighted by observation quality: w = f(distance) · g(incidence angle) · h(image radius) · mask score;
3. per modality: front / back wide-angle (back camera calibrated, see `Calibration.MD` §2), RGB-D
   cameras, thermal, LiDAR intensity, combined late (per-modality class distributions) vs early;
4. view-level: only the k best views per object (as `radio_crops.py`) vs all views.

**Evaluation:** `gt_bench.py eval` with `gt_tunnel_loop.json` (masks: found / IoU / precision /
recall / fragments; classes: `thing_class_correct`, `stuff_class_acc`). The GT is drawn on renders,
so it is independent of the export's texel layout and can score any export of the same map. Class
GT is in the same file; it needs more objects (9 things today) before class accuracy means much.
Baseline (calibrated keyframes, refined): SAM2 2 / 9 found, mean IoU 0.18; SAM3 v4 2 / 9, 0.20;
online (before refinement) 3 / 9, 0.26 / 0.28.

**Known pitfalls for the next steps:**
- use the calibrated keyframes (`kf_coarse15_calib_ext`, `textured_export_calib_ext`); the factory
  calibration halves the mean IoU;
- doors are hardly visible to the front camera (side plates, tilt); add the back wide-angle camera
  to the keyframes before judging door labels;
- distant facades (> 15 m) are not in the map, so SAM3's best 2D results (window grids) cannot be
  scored there;
- glass panes are holes in the mesh: renders and projections see the surfaces behind them;
- refinement merges lose objects (SAM2: sign into wall; SAM3: window shrinks) — check every merge
  rule against the GT before building the voting on top of it;
- SAM3 costs 2.1 s per keyframe with all views on every use (encode 0.31 s + 13 prompts 0.52 s per
  view); fewer prompts, batched prompts or SAM3 only every n-th use of a view are untested;
- GPU: SAM2 + RADIO + SAM3 peak 4.9 GB device-wide; another process on the card (an Ollama server
  loaded 3.8–6 GB during these runs) pushes it over the 7 GB limit, so check the device first.

### 3.20 Back camera, observation log, ID map, merge trace (2026-12-09)

**Back wide-angle camera.** `prototypes/back_keyframes.py` adds back keyframes to a front keyframe
set:
- pose: `map_T_odom(t) · odom_T_base_footprint(t) · base_footprint_T_base_link · T_base_back`, with
  the calibrated extrinsics from `hector_athena_calibration` (`Calibration.MD` §2);
- the same chain reproduces the recorded front keyframes exactly;
- edge alignment of the back keyframes: median 2.9 px.

The robot mask is built from the back keyframes themselves, because the static mask only covers the
image circle and the self-mask tool misses the flippers:
- robot = pixels whose exposure-normalised brightness stays close to the median image;
- keyframes where the flippers moved (15 / 288) are dropped;
- result: 273 back keyframes.

`kf_coarse15_fb` → `textured_export_fb`: texels colored 0.87 vs 0.78 with the front camera alone.
The labelling handles several cameras: one view-grid cache per intrinsics, one view schedule per
`frame_id`.

**Benchmark with the back camera** (mean IoU of things, 9 GT objects): it barely changes.

| Run | Online | Refined |
|---|---|---|
| front, SAM2 | 0.26 | 0.18 |
| front + back, SAM2 | 0.26 | 0.20 |
| front + back, SAM3 | 0.26 | 0.19 |

Doors stay ≤ 0.09 IoU online even with the back camera, which sees them better.

**Observation log** (`online_labels.py`, always on). It writes `observations.npz` with one row per
(keyframe, view, mask slot, object) and these columns:
- `kf`, `view`, `cam`, `obj`;
- `src`: 0 SAM2 box prompt, 1 SAM2 discovery, 2 SAM3 instance;
- `sam3_cls`: index into `sam3_prompts`, or −1;
- `score`: SAM score;
- `mask_px`, `votes` (texels voted), `obj_visible` (visible texels of the object in this view; 0 = new
  object);
- `dist`, `cos`, `off_axis`: mean distance, incidence cosine (normal vs ray) and angle to the view
  axis of the voted texels;
- `touches_border`: the mask touches the view border or the invalid region.

RADIO crop rows (`crop_*`) record the object, keyframe, view score, class index and similarity.
`observations.json` holds the name tables (views, cameras, sources, prompts, RADIO classes) and
the column notes. `state.npz` gains per-texel `min_dist` and `best_cos`. The log adds no measurable
time (vote 41–45 ms per keyframe), and the benchmark of the run with the log is identical.

The SAM3 front + back run logs 12 952 mask observations (SAM2 prompt 5 868, discovery 1 610, SAM3
5 474; front camera 5 720, back 7 232) and 3 582 crops:
- median distance 8.9 m, incidence cosine 0.52;
- 44 % of the masks touch the view border or the robot mask;
- 34 % start a new object.

**Doors:** none of the SAM3 door masks reaches a GT door. The five objects with a SAM3 "door"
majority have no texels inside the GT doors. The GT doors are covered by floor, stairs, wall and
person objects that never got a door mask, so the doors are lost in the 2D masks or the projection,
not in the vote. Also, `sam3_share` can exceed 1 (8.1 for one object): votes count the object a mask
votes for, while the denominator counts the current winner per texel.

**ID map** (`refine_objects.py` → `id_map.json`):
- `online_to_refined`: per online ID, the composed result of both merge passes;
- `overlap`, `merge_root`, `split`, `deleted`, `online_max`;
- `merges`: one entry per merge with step, the two IDs, root / child, classes, sizes, the rule
  (`same_class` / `covote` / `strong_covote`) and its values (`dcol`, `ndot`, `covote`, `contact`).

With the ID map, the observations of merged objects can be attributed to the refined objects.

**Merge trace** (`gt_bench.py trace <export> <gt.json> <online_dir> <refined_dir>`). Per GT object it
shows the best online and refined object and replays the merges that grew the refined object.
Findings:
- SAM2, front: refinement only loses `sign_red`. RADIO calls it "wall", so a `same_class` merge with
  the wall follows (boundary color difference 0.055 < 0.06). The street sign: the same.
- SAM3: the window first merges with the neighbouring window (`same_class`), then with the tree in
  front of it (co-vote 0.29).
- SAM2 front + back: three windows merge.
- Doors, bollard, street sign and tree already fail online: they are part of the facade, and the
  tree object is 5× too large.

**Thing rules** (`refine_objects.py --thing_rules 1`, the new default):
- co-votes never merge two things of different classes (occlusion: a tree in front of a window);
- two things of the same class need a co-vote above `--covote` (neighbouring windows stay separate
  instances);
- stuff merges are unchanged.

Mean IoU of things, refined:

| Run | Old rules | Thing rules |
|---|---|---|
| front, SAM2 | 0.18 | 0.18 |
| front, SAM3 | 0.20 | 0.25 (window 0.14 → 0.51) |
| front + back, SAM2 | 0.20 | 0.23 (window 0.26 → 0.52) |
| front + back, SAM3 | 0.19 | 0.24 (window 0.14 → 0.54) |

No GT object gets worse and stuff purity is unchanged. Refine runs are not bit-exact: 139 of
4.6 M texels differ between identical runs (GPU float order).

**Open:**
- a thing whose class is wrong (sign → "wall") still merges into stuff of that class; merging
  needs class evidence (e.g. the RADIO similarity margin, or SAM3 votes) or a color / chroma check,
  but object-mean color does not separate the sign cleanly (chroma rank 3 of 86);
- doors, bollard and tree are wrong in the online masks; refinement cannot fix that;
- next: the voting variants of §3.19 on the observation log + ID map.

### 3.21 SAM3 instances lost in the second vote slot (2026-12-09)

**Cause** (found with the observation log, `gt_bench.py obs`):
- SAM3 produced 711 door masks, 196 of them in keyframes that see `door_B`, but none reached a GT door;
- a SAM3 instance only continued an object of its own SAM3 class (the rule against a tree mask taking
  over the wall behind the foliage), and only the texels' first vote candidate counted;
- on a door the first candidate is the wall, so every door mask started a new object; that object
  entered the texels' second slot, the next door mask did not see it there and started yet another
  object, which pushed the previous one out of the second slot;
- result: 3 248 objects started by SAM3 masks, 2.7 % survived; 3 993 of 4 350 logged objects were seen
  only once.

**Fix** (`online_labels.py --sam3_second 1`, new default): a SAM3 instance may also continue an object of
its class that is the second vote candidate of its texels. Repeated door masks then collect votes in
one object until it overtakes the wall.

Front + back, SAM3 (mean IoU of things, 9 GT objects):

| | Online | Refined |
|---|---|---|
| before | 0.26 (2 found) | 0.23 (2 found) |
| `--sam3_second` | 0.39 (4 found) | 0.38 (4 found) |

Per object (refined): `door_A` 0.01 → 0.33, `door_C` 0.00 → 0.20, `sign_street` 0.00 → 0.73,
`sign_red` 0.44 → 0.54. `door_B` stays ~0: its masks now survive but the door is split into several
objects (seen close up, mostly by the back camera). Window, tree, car and bollard are unchanged.
Costs: stuff purity 0.92 → 0.87 refined, and SAM3 objects 29 → 107 of 373 (more small person / pole
objects). Images: `~/bags/tunnel_loop/results/labels_2026-12-09/labels_fb_s3_sec.jpg` (before:
`labels_2026-12-08/doors_fb_s3_obs.jpg`).

**Other changes:**
- `sam3_share` could exceed 1: the votes counted the object a mask voted for, the denominator only the
  texels where the object was the first candidate. The denominator now also counts the texels voted
  for the object in the view (applies to runs after 2026-12-09; the runs above use the old share).
- The sign merging into the wall happens only in SAM2-only runs. Their RADIO margins are as small for
  the sign as for the wall (0.0004–0.03), so there is no class evidence for a merge rule; with SAM3 the
  sign keeps its own object. No separate rule.
- `gt_bench.py labels` (objects over the GT views) and `gt_bench.py obs` (observation log per GT
  object).

**Open:**
- SAM3 masks as purely geometric segments: associate by overlap regardless of the prompt, keep the
  prompt only as evidence for the later voting; risk: the tree / wall takeover that the class rule
  prevents;
- `door_B` fragments;
- the voting variants of §3.19 on this run (observation log + `id_map.json` of `fb_s3_sec_ref`).

## 4. Implementation order

1. **`InstanceLayer` + integrator, no association** (3.1). Feed ground-truth instance images with
   fixed global IDs (simulation or replica-style dataset) through the camera path. Check meshing,
   publishing and map saving.
2. **LiDAR label channel** (3.2, 3.1). Add the `lidar_instance_field` → closest-point gather →
   LiDAR instance image path. It is almost mechanical on this branch.
3. **Data association** (3.4) + minimal `MetaObjectStore` (IDs, block set, AABB, class
   histogram). From here per-frame IDs become persistent.
4. **`nvblox_segmentation` Python node** with a SAM2 and a Grounded-SAM backend, plus a dummy
   backend for CI. Add the `InstanceMask` msg.
5. **ROS store interface** (3.8): `MetaObjectArray`, markers, `QueryMetaObjects`,
   `SetMetaObjectState`.
6. **Observations** (3.7): metadata, keyframe writer, `GetObservations`, SQLite persistence.
7. **LiDAR cluster fusion rules** (3.5) with an external clustering node; then map-level
   connected-component refinement.
8. **Prototype track (`tunnel_loop`, §3.18–3.19), before porting to the node:**
   - done (§3.20): observation log in `online_labels.py`, the full online → refined ID map in
     `refine_objects.py`, back wide-angle camera in the keyframes, merge trace per GT object
     (`gt_bench.py trace`) and the thing-merge rules;
   - open: class evidence before same-class merges (signs labelled "wall"), doors / tree already
     wrong online;
   - evidence-based voting variants on the refined objects, scored with `gt_bench.py`;
   - more GT objects (classes), and a second bag once the method is fixed.
9. **Later:**
   - per-object embeddings for open-vocabulary query;
   - thermal-camera observations;
   - built-in GPU range-image clustering;
   - per-object ESDF/collision queries.

## 5. Testing

- **Core unit tests** (`core/tests/`):
  - `InstanceVoxel` voting: flicker between two IDs converges to the majority, background votes
    erode, labels are never interpolated (boundary pixels keep integer IDs).
  - Association: synthetic scene with two boxes, the camera moves around them, and the
    per-frame local IDs are randomly permuted. Expect exactly two persistent IDs with ≥ 95 %
    voxel purity. An over-segmented mask (half a box) must match, not spawn a new ID.
  - LiDAR label gather: two points per pixel → the closer point's label wins, as in
    `test_lidar_attribute_integration.cpp`.
  - Store serialization round trip (objects, state, observations) through the SQLite map file.
- **ROS:**
  - Bag with RGB + LiDAR, `nvblox_segmentation` with the dummy backend (colour-threshold masks)
    for deterministic CI. A SAM2 backend for manual runs.
  - Check `~/meta_objects` ID stability over a loop, the `SetMetaObjectState` →
    `QueryMetaObjects` round trip, and `GetObservations` crops against the source frames.
- **Prototype benchmark on real data:** `gt_bench.py eval <export> gt_tunnel_loop.json
  <refined labels>:<final classes>=<name> ...` scores object masks against the 3D GT of §3.18; run
  it for every change of the labelling, the refinement or the voting, with the calibrated keyframes.
  Calibration regressions: `kf_edge_alignment.py` (median depth-edge distance 1.91 px on
  `tunnel_loop` with the calibrated keyframes).
- **Metrics:** ID switches per object per minute, voxel purity / coverage against ground truth
  in simulation, plus the `ros/instance/*` timers. Association + integration should stay
  < 10 ms per mask frame at 5 cm voxels.

## 6. Open questions

- **Where does the store live long-term?** C++ in `nvblox_node` is proposed because it must stay
  consistent with the GPU layer and map saving. A Python "reasoning" node (LLM / VLM state updates)
  would then talk to it only via services. Is a Python-side store needed for fast iteration?
- **Global ID space across sessions / multi-robot:** `uint32` per map. Loading two maps needs an
  ID remap.
- **Dynamic objects:** meta objects are static-map entities. Should instances in the dynamic
  foreground mapper (people) become transient meta objects, or stay excluded?
- **State attribute schema:** free-form keys are proposed. Should there be an optional JSON
  schema per class (e.g. `door: {open: bool}`) that the service validates?
- **Relabel on merge:** a lazy remap LUT vs. an eager GPU relabel of the layer. Eager is simpler
  for consumers of `~/instance_layer`; lazy is cheaper.
- **Object state over time:** should "open/closed" changes trigger geometry re-association, e.g. a
  door swinging should not create a new object?
- **Segmenter:** SAM3 is better in 2D but not yet in 3D (§3.18), and 3–4× slower. Keep SAM2 +
  RADIO online and use SAM3 offline / on fewer views, or make SAM3 the only segmenter for things?
  Decide after the evidence-based voting (§3.19).
- **Which observation qualities matter** (distance, incidence angle, image radius, modality), and
  should the vote weights be hand-set or learned from the GT?
