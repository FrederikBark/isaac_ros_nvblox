"""Compare local, feature-preserving denoising before simplification.

mesh_smooth_cmp.py <clean.ply> <original.ply> <planes.npz> <out_dir> [frac=0.1]
Roughness: median angle between adjacent face normals inside the plane regions (walls, ground;
ideally ~0) and outside them (objects; should keep its edges). Accuracy: Hausdorff distances of the
simplified mesh to the cleaned (unsmoothed) mesh.
"""
import os, sys, time
import numpy as np
import pymeshlab as ml
import fast_simplification as fs
from scipy.spatial import cKDTree

clean_p, orig_p, planes_p, out = sys.argv[1:5]
frac = float(sys.argv[5]) if len(sys.argv) > 5 else 0.1
base = ml.MeshSet(); base.load_new_mesh(clean_p)
V0, F0, C0 = (base.current_mesh().vertex_matrix(), base.current_mesh().face_matrix(),
              base.current_mesh().vertex_color_matrix())
om = ml.MeshSet(); om.load_new_mesh(orig_p)
d, nn = cKDTree(om.current_mesh().vertex_matrix()).query(V0)
plane_lab = np.where(d < 1e-4, np.load(planes_p)["label"][nn], 0)
plane_tree = cKDTree(V0[plane_lab > 0])


def roughness(V, F):
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    fid = np.tile(np.arange(len(F)), 3)
    key = np.sort(e, axis=1)
    order = np.lexsort((key[:, 1], key[:, 0]))
    key, fid = key[order], fid[order]
    same = (key[1:] == key[:-1]).all(1)
    a, b = fid[:-1][same], fid[1:][same]
    ang = np.degrees(np.arccos(np.clip(np.abs((fn[a] * fn[b]).sum(1)), 0, 1)))
    cen = V[F[a]].mean(1)
    on_plane = plane_tree.query(cen, distance_upper_bound=0.04)[0] < 0.04
    return np.median(ang[on_plane]), np.median(ang[~on_plane])


variants = {
    "none": lambda ms: None,
    "taubin x10": lambda ms: ms.apply_coord_taubin_smoothing(lambda_=0.5, mu=-0.53, stepsmoothnum=10),
    "taubin x50": lambda ms: ms.apply_coord_taubin_smoothing(lambda_=0.5, mu=-0.53, stepsmoothnum=50),
    "two-step": lambda ms: ms.apply_coord_two_steps_smoothing(stepsmoothnum=3, normalthr=60, stepnormalnum=20, stepfitnum=20),
    "two-step x10": lambda ms: ms.apply_coord_two_steps_smoothing(stepsmoothnum=10, normalthr=60, stepnormalnum=20, stepfitnum=20),
    "surface-preserving lap": lambda ms: ms.apply_coord_laplacian_smoothing_surface_preserving(angledeg=20, iterations=10),
}
only = os.environ.get("ONLY")
for name, fn_ in variants.items():
    if only and name not in only.split(","):
        continue
    ms = ml.MeshSet()
    ms.add_mesh(ml.Mesh(vertex_matrix=V0, face_matrix=F0, v_color_matrix=C0), "clean")
    clean_id = ms.current_mesh_id()
    ms.add_mesh(ml.Mesh(vertex_matrix=V0, face_matrix=F0, v_color_matrix=C0), "smoothed")
    t = time.time()
    fn_(ms)
    V1 = ms.current_mesh().vertex_matrix().copy()
    ts = time.time() - t
    r_s = roughness(V1, F0)
    V2, F2 = fs.simplify(V1.astype(np.float32), F0.astype(np.int32), target_reduction=1.0 - frac, agg=7,
                         preserve_border=True)
    _, nn2 = cKDTree(V1).query(V2)
    ms.add_mesh(ml.Mesh(vertex_matrix=V2.astype(np.float64), face_matrix=F2.astype(np.int32),
                        v_color_matrix=C0[nn2]), "simplified")
    sid = ms.current_mesh_id()
    ms.compute_normal_per_vertex()
    tag = name.replace(" ", "_").replace("-", "")
    ms.save_current_mesh(f"{out}/smooth_{tag}_{frac:g}.ply", binary=True, save_vertex_color=True)
    h1 = ms.get_hausdorff_distance(sampledmesh=sid, targetmesh=clean_id, samplenum=300000)
    h2 = ms.get_hausdorff_distance(sampledmesh=clean_id, targetmesh=sid, samplenum=300000)
    r_f = roughness(V2.astype(np.float64), F2)
    print(f"{name:24s} {ts:4.0f} s | dihedral median planes/objects: smoothed {r_s[0]:4.1f}/{r_s[1]:4.1f} deg, "
          f"simplified {r_f[0]:4.1f}/{r_f[1]:4.1f} deg | {len(F2)} tris, simplified->clean "
          f"{h1['mean'] * 100:.2f}/{h1['RMS'] * 100:.2f} cm, clean->simplified {h2['mean'] * 100:.2f}/"
          f"{h2['RMS'] * 100:.2f} cm (mean/RMS)", flush=True)
