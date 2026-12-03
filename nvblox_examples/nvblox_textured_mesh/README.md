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
| load, cleanup, two-step smoothing (1.98 M triangles) | 40 s |
| 71 chunks of 8 m, simplification to 10 % with locked borders | 10 s |
| UV atlases (per chunk; whole map at once: 2–6 min) | 24 s |
| depth buffers + texture bake with consensus pass | 135 s |
| **total** | **3.5 min**, GPU < 1 GB |

Result: 234 k triangles, 2 cm texels, 4.3 MB of JPEG textures, 65 % of the texels seen by a
camera (the rest takes the vertex color of the nvblox mesh). Seams: 16,968 of 17,088 border edges
are matched by the neighbouring chunk (the remaining 117 are probably holes of the original mesh
ending at a chunk corner), normals identical across chunks.

Background and the comparison of smoothing / simplification variants: `PostMeshColoring.MD`
(plan item 3) in the repository root.

## Limits / next steps

- The interval mode re-runs the whole pipeline (3–5 min for this map) and sends only changed
  chunks; an incremental mode would re-process only chunks whose nvblox blocks changed.
- Texture: JPEG only (`texture_format`); KTX2 (GPU-compressed, mipmapped) once an encoder is
  installed, if the viewer needs it.
- No exposure / vignetting correction in the bake yet (the post coloring's photometric calibration
  can be reused).
- Small isolated parts can disappear in the simplification; large surfaces no camera saw keep the
  nvblox vertex color.
