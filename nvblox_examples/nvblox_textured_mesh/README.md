# nvblox_textured_mesh

Exports the nvblox map as a **simplified mesh with a photo texture**, cut into chunks, on request,
for external viewers (e.g. godot_vr_bridge, Blender).

```
nvblox_node ──~/save_ply──► textured_mesh_exporter ──► pipeline.py (separate process, own Python env)
   └─ keyframes (keyframes.enable)          │              cleanup → two-step smoothing → chunks →
                                            │              simplify (locked borders) → UV atlas per chunk →
                                            │              texture from the keyframes (GPU) → JPEG per chunk
                                            ▼
     ~/chunks (TexturedMeshChunk), ~/index (TexturedMeshIndex), ~/status ; services ~/export, ~/resync
```

## Interfaces

| Name | Type | |
|---|---|---|
| `~/export` | `std_srvs/Trigger` | start an export (returns at once, progress on `~/status`) |
| `~/export_full` | `std_srvs/Trigger` | like `~/export`, but rebuild everything (no incremental export) |
| `~/resync` | `std_srvs/Trigger` | republish all current chunks and the index |
| `~/chunks` | `nvblox_msgs/TexturedMeshChunk` | new / changed / removed chunks; reliable, transient_local (depth `chunks_qos_depth`) |
| `~/index` | `nvblox_msgs/TexturedMeshIndex` | latched; all chunk keys + versions, published after the chunks of a round |
| `~/status` | `std_msgs/String` | latched JSON: `state` (idle / running / failed), `step`, `seconds`, counts |

Chunk semantics (see `nvblox_msgs/msg/TexturedMeshChunk.msg`): chunk `(x, y, z)` holds the triangles
whose centroid lies in `[x, x+1) * chunk_size`; border vertices of neighbouring chunks are identical
and have identical normals (no cracks, no shading seams); one JPEG atlas per chunk; UVs in glTF /
Godot convention (origin top-left of the image, v down); triangles counter-clockwise seen from the
observed side. `version` is a content hash: chunks that did not change keep their version and are
not sent again; a chunk that disappears is sent once with `removed = true`.

## Usage

```bash
# Python environment of the pipeline (once): python3 -m venv ~/ISAAC_ROS_WS/venvs/sam, then
#   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
#   pip install pymeshlab xatlas fast-simplification trimesh opencv-python-headless scipy
# (put an empty COLCON_IGNORE into ~/ISAAC_ROS_WS/venvs so colcon does not scan it)

# nvblox must record keyframes: keyframes.enable true, keyframes.directory <dir>
ros2 launch nvblox_textured_mesh textured_mesh_exporter.launch.py
ros2 service call /textured_mesh_exporter/export std_srvs/srv/Trigger
ros2 topic echo /textured_mesh_exporter/status

# Test source without nvblox: publish an existing export
ros2 launch nvblox_textured_mesh textured_mesh_exporter.launch.py \
  export_dir:=$HOME/bags/tunnel_loop/results/textured_export

# The pipeline alone (offline, e.g. on a saved mesh + keyframes)
PYTHONPATH=<this package> ~/ISAAC_ROS_WS/venvs/sam/bin/python -m nvblox_textured_mesh.pipeline \
  --mesh ros2_mesh.ply --keyframes <dir> --out <dir> --glb
```

Frame: the export is in nvblox's `global_frame` (Athena / tunnel_loop: `map`), written into
`index.json` and `header.frame_id`; receivers transform with tf (the transform to their world frame
must exist). With `export_dir` the frame comes from `index.json` (parameter `frame_id` overrides).

Parameters: `config/textured_mesh_exporter.yaml` (chunk size, kept fraction, texel size, smoothing,
GPU cap, ...).

## Triggering and prerequisites

- **On request:** `~/export`. **Interval mode:** `export_interval` (s, 0 = off): the next
  automatic export is due `export_interval` s after the **end** of the last export (automatic,
  requested or failed; at first after node start); with `export_on_new_keyframes` (default) only
  when new keyframes arrived since the last export. While idle, `~/status` carries
  `next_export_in` (s) and, when due but blocked, `waiting_for` ("new keyframes"). Unchanged
  chunks keep their version, so receivers only get what changed.
- **Nothing is queued:** while an export runs, `~/export` returns `success=false` ("an export is
  already running") and the interval check skips; neither is remembered for later.
- **nvblox must record keyframes:** `keyframes.enable: true`. For longer missions set
  `keyframes.directory` to a disk path: the default `/tmp/nvblox_keyframes/<date>` is RAM where
  `/tmp` is a tmpfs, keyframes grow for the whole mission (~3.2 MB per fisheye keyframe, ~3 GB/h
  while driving, `keyframes.max_count` 5000 = 16 GB) and are lost on a reboot, although they are
  the only source for re-texturing later. RAM is fine for short runs with enough memory. tunnel_loop: 290 keyframes (0.9 GB) in 4 min with
  the defaults 0.2 m / 10 deg.

## Live keyframes and masks

`keyframe_source: live` records keyframes from the camera topics (`cameras`, per camera
`image_topic`, `info_topic`, `compressed`, `frame_id`, `mask_topic`). Images wait up to `tf_wait` s
(as JPEG, at most `max_pending_images`) for their pose. With `mask_topic` (mono8, > 0 = valid, e.g.
a robot self filter as nvblox uses it) each image is paired with its mask by stamp (within 5 ms),
waiting like for the tf; the mask is combined with the static mask from `mask_directory` and stored
with the keyframe (`masks/kf_<id>.png`). Images whose mask does not arrive within `tf_wait` are
dropped (`images_no_mask` in `~/status`), so robot parts do not end up in the texture.

## Measurements (`tunnel_loop`, 5 cm mesh, 290 fisheye keyframes, 2026-12-03)

| Step | Time |
|---|---|
| load PLY (ASCII; binary is faster) | 3 s |
| cleanup: weld, duplicates, non-manifold, small fragments, small holes (`mode: global`: whole mesh, one core / `chunked`: per chunk + 0.5 m margin, 6 processes) | 7 s / 6 s |
| two-step smoothing on the GPU (`smoothing: gpu`; MeshLab on the CPU: 25 s) | 1.5 s |
| per chunk in 6 processes: simplification to 10 % with locked borders, UV atlas, texels | 11 s |
| texture bake on the GPU (290 keyframes, consensus pass) | 15 s |
| **total** | **40–45 s**, GPU peak ~3 GB |

Before the speed-up: 3.5 min. Measured on a 16-core machine with other load; the timings grow
with CPU load (the bake is GPU-bound, the chunk steps CPU-bound) and the bake with the number of
keyframes (~0.035 s per keyframe and pass): a live run of the same bag with 759 keyframes took
~100 s (bake 53 s).
`--depth cpu` keeps the older rasterized depth buffers (slower, slightly fewer texels colored).

The GPU smoothing is the same algorithm as MeshLab's "two step smoothing" (normal smoothing, then
vertex fitting; vcg `VertexCoordPasoDoble`) and smooths more evenly: median angle between
neighbouring faces 7.9 deg unsmoothed, 3.6 deg MeshLab, 1.3 deg GPU (90th percentile 40 / 55 / 16
deg). Note: until 2026-12-04 the MeshLab smoothing in this pipeline did nothing (`close_holes` left its
new faces selected, and the filter then only touched those).

The pipeline is deterministic (a re-run changes 0 chunk versions), so unchanged chunks are never
re-sent. Both modes give the same mesh (1,910,104 triangles after cleanup), seams are exact
(border vertices bit-identical, normals identical).

Result: 244 k triangles, 2 cm texels, 3.6 MB of JPEG textures, 71 % of the texels seen by a
camera (the rest takes the vertex color of the nvblox mesh). Seams: 16,720 border edges
are matched exactly by the neighbouring chunk (unmatched open edges are holes of the original mesh
or the map boundary), normals identical across chunks.

## Incremental export

From the second export on (`incremental: true`, default), the pipeline starts from the previous
export (`--previous`; its `cache/` holds the welded input mesh, the parameters, the keyframe list and
the border vertices of every chunk):

- **rebuilt:** chunks whose part of the nvblox mesh moved by more than `change_tolerance` (at least
  `change_min_vertices` clustered vertices within `change_margin`), and new chunks. Cleanup and
  smoothing run on them plus their neighbours; vertices on the border to a kept chunk are pinned to
  the stored positions and normals, so there are no cracks or shading seams against kept chunks;
- **re-textured:** kept chunks within `update_distance` of an added or removed keyframe (stored
  geometry, new texture);
- **reused:** everything else, hard-linked, same version, not re-sent.

A full export runs when there is no previous export, the parameters changed, or on `~/export_full`.
Re-textured and rebuilt chunks use all keyframes, so they match a full export; reused chunks keep
the texture they had (a full export would also give them views of keyframes further than
`update_distance` away).

Measured on tunnel_loop (72 chunks, 290 keyframes; full export 46-48 s):

| Change since the last export | rebuilt / re-textured / reused | Time |
|---|---|---|
| nothing, same mesh file (byte-identical, e.g. nvblox idle) | 0 / 0 / 72 | < 1 s |
| nothing (mesh saved again, compared vertex by vertex) | 0 / 0 / 72 | 6-8 s |
| 1.5 m of mesh removed, same keyframes | 2 / 0 / 70 | 23-25 s |
| 3 m removed, 1 m box added, all vertices moved 0.5 mm, 90 new keyframes | 10 / 32 / 30 | 43 s |

Borders between kept and rebuilt chunks match exactly (same open edges as a full export, normals
identical). Rebuilt chunks differ from a full export by ~1 grey level in the texture. Kept chunks
are not re-textured when nearby geometry is only removed (occlusion changes slightly, ~1 grey
level). Most of the remaining time is loading the mesh and the per-keyframe image decoding of the
bake. The first bake pass keeps its samples on the GPU (up to a fifth of the memory left after the
per-texel arrays) so the consensus pass does not decode the images again. In incremental exports
all of them fit, in a full export of tunnel_loop about an eighth.

GPU memory: `gpu_gb` caps torch's allocations of the smoothing and the bake (the CUDA context,
~0.3–0.4 GB, comes on top). The smoothing builds its face neighbourhoods in chunks; the bake checks
first that its per-texel arrays (~60 bytes per texel) leave room, then sizes its working chunk and
caches (depth maps, border maps, first-pass samples) from the rest, so the texture does not depend
on `gpu_gb` (bit-identical exports at 0.75 and 3 GB on tunnel_loop: 4.4 M texels, 1.9 M faces after
cleanup; a smaller budget only costs time: 0.75 GB +15 %). Exceeding the cap ends the pipeline with
"GPU memory budget exceeded (--gpu_gb ...)" instead of torch's out-of-memory message (which fails
with an NVML assert when the NVIDIA driver was updated without a reboot).

Background and the comparison of smoothing / simplification variants: `PostMeshColoring.MD`
(plan item 3) in the repository root.

## Limits / next steps

- Incremental exports compare against the previous export's mesh; areas nvblox changes slowly
  (a few mm per export) are only rebuilt once the change exceeds `change_tolerance`.
- Texture: JPEG only (`texture_format`); KTX2 (GPU-compressed, mipmapped) once an encoder is
  installed, if the viewer needs it.
- No exposure / vignetting correction in the bake yet (the post coloring's photometric calibration
  can be reused).
- Small isolated parts can disappear in the simplification; large surfaces no camera saw keep the
  nvblox vertex color.
