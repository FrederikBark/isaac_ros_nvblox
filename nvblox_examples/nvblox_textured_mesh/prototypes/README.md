# Prototypes (offline, not part of the ROS package)

Research scripts behind the textured export and the semantic (SAM) prototype, kept for
reproducing the measurements in `PostMeshColoring.MD` and `MetaObjects.MD` (repository root).
Not installed, not maintained like the package. Most expect the `sam` venv
(`~/ISAAC_ROS_WS/venvs/sam`, torch, pymeshlab, xatlas, SAM2 with weights in `venvs/sam/weights/`)
and the tunnel_loop results (`~/bags/tunnel_loop/results`: `kf_coarse15/` keyframes,
`coarse15_mesh/post_fine.ply`, `sam_coarse15/` SAM outputs); paths are arguments or `~`-relative.

## Calibration (Calibration.MD §2, update 2026-12-08)

| Script | |
|---|---|
| `recalib_keyframes.py` | rewrite a `keyframes.csv` with the double sphere intrinsics (and `--extrinsics graph`) of `hector_athena_calibration/config/calibration` (hector_calibration_tools); images symlinked |
| `back_keyframes.py` | add back wide-angle keyframes (calibrated intrinsics / mount, robot mask from the images, frames with moving flippers dropped) to a calibrated front set, from the bag (ROS python) |
| `kf_edge_alignment.py` | calibration check: mesh depth edges vs. image edges per keyframe set (median px; `tunnel_loop`: 2.74 factory, 1.91 calibrated) |

Use the calibrated keyframes for everything downstream: `~/bags/tunnel_loop/results/kf_coarse15_calib_ext`
with `textured_export_calib_ext`, or front + back `kf_coarse15_fb` with `textured_export_fb` (see the results README). The SAM3 checkpoint (`facebook/sam3`) is
gated on Hugging Face: request access, then `hf auth login`.

## `sam/`: SAM masks -> mesh objects (MetaObjects.MD §3.9)

| Script | |
|---|---|
| `sam_try.py`, `sam_keyframes.py`, `run_sam_all.sh` | SAM2.1-small automatic masks per keyframe -> 16-bit label images (~2.5 s per keyframe) |
| `label_mesh.py` | visibility per keyframe (fisheye z-buffer), mask votes -> persistent object IDs per vertex (IoU association, 2-candidate voting) |
| `superpoints.py`, `planes.py`, `things.py` | geometric superpoints, planar "stuff" segments, thing proposals / base segments |
| `label_bake.py`, `compare_texel_vertex.py` | SAM label images -> object IDs per texel of a textured export (GPU, streaming); close-ups vs vertex labels (§3.10) |
| `final_classes.py` | classes of the refined objects from `radio_crops.py` crops + orientation / size rules (§3.17) |
| `sam3_views.py` | SAM3 text-prompt instances (door, window, sign, ...) on the undistorted keyframe views (also the `Sam3` class used by `online_labels.py --sam3`); needs the gated `facebook/sam3` (`--model random`: same architecture with random weights, for time / memory: encode ~320 ms per 1008 px view, ~42 ms per prompt, 2.6 GB) |
| `gt_bench.py` | 3D ground truth from polygons on renders of a textured export (`render`, `show`), scores of object masks per run (`eval`: IoU / precision / recall / fragments of things, purity of wall / ground regions, classes on the side) (§3.18), and `trace`: per GT object, where refinement wins or loses it (origin of the refined object's texels, merges with their rules; needs `id_map.json`) (§3.20); `labels`: a run's objects drawn over the GT views; `obs`: observation log summary and the observations of the objects on each GT thing (§3.21) |
| `refine_objects.py` | post-processing of the online objects on 2 cm cells: merge, delete, fill, snap edges (§3.14), orientation-aware merges and fill (§3.15); `--thing_rules`: no co-vote merges between things of different classes, same-class things need co-votes (§3.20); writes `id_map.json` (online -> refined objects, every merge with its rule) |
| `radio_classes.py`, `radio_crops.py` | open-vocabulary class per object with C-RADIOv3-B + SigLIP2: averaged patch tokens vs. summary token of the best crops (§3.12; RADIO repo in `~/ISAAC_ROS_WS/venvs/radio_src/RADIO`) |
| `online_labels.py` | online variant: one encoding per keyframe, box prompts for known objects, point-grid discovery only on uncovered areas (~0.26 s per keyframe, §3.11); `--classify`: RADIO class per object from its best views in the same loop (+80 ms, §3.13); `--persp`: undistorted pinhole views instead of the fisheye, `--parts`: windows etc. inside large objects (§3.15), `--seed_tries`: skip discovery where nothing was found (§3.16); `--sam3`: SAM3 instances (§3.18); several cameras (views per camera); writes the observation log `observations.npz` / `.json` for the evidence voting (§3.19, §3.20); `--sam3_second 1` (default): SAM3 instances also continue an object of their class that is the second vote candidate (§3.21) |
| `box_prompt.py`, `box_aggregate.py`, `run_box_all.sh` | box projection: 3D objects -> box + point prompts per keyframe -> SAM2 -> votes (~1.4 s per keyframe) |
| `compare_variants.py`, `render_progress.py` | boundary metrics, close-ups, accumulation renderings |
| `raster_meshes.py` | software z-buffer renderer used by the scripts above |
| `mesh_post.py`, `mesh_denoise.py`, `mesh_smooth_cmp.py`, `mesh_simplify_cmp.py` | cleanup / denoising / simplification comparisons (PostMeshColoring.MD) |
| `texture_bake.py`, `bake_fn.py`, `export_glb.py`, `render_textured.py`, `render_shaded.py`, `render_gray.py`, `render_chunks.py` | first texture bake prototype (`bake_fn.py` is a fragment of it), exports, renderings |

## `export/`: textured export pipeline tests

| Script | |
|---|---|
| `run_pipeline.sh` | run `pipeline.py` with a GPU watchdog (kills above 6600 MiB), output into `$OUT` |
| `eval_incremental.py`, `seams_incremental.py` | incremental export: chunk categories, seams between kept and rebuilt chunks, texture vs full export |
| `seam_check.py` | border edges / normals across chunks of one export |
| `gpu_smooth.py`, `cmp_smooth.py` | first GPU two-step smoothing and the comparison with MeshLab |
| `profile_bake.py` | bake timing on an existing export |
