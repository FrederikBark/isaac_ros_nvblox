"""Compare simplification pipelines: fold-overs, roughness, accuracy.

mesh_simplify_cmp.py <clean.ply> <original.ply> <planes.npz> <out_dir> [frac=0.1]
"""
import os, sys, time
import numpy as np
import pymeshlab as ml
import fast_simplification as fs
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import label_mesh as lm  # noqa: E402

clean_p, orig_p, planes_p, out = sys.argv[1:5]
frac = float(sys.argv[5]) if len(sys.argv) > 5 else 0.1
ov, _, _, on = lm.load_mesh(orig_p)
otree = cKDTree(ov)
base = ml.MeshSet(); base.load_new_mesh(clean_p)
V0, F0, C0 = (base.current_mesh().vertex_matrix(), base.current_mesh().face_matrix(),
              base.current_mesh().vertex_color_matrix())
d, nn = otree.query(V0)
plane_lab = np.where(d < 1e-4, np.load(planes_p)["label"][nn], 0)
plane_tree = cKDTree(V0[plane_lab > 0])
target = int(len(F0) * frac)


def metrics(V, F):
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    area = np.linalg.norm(fn, axis=1)
    fn = fn / (area[:, None] + 1e-12)
    _, k = otree.query(V[F].mean(1))
    flipped = np.sum(area[(fn * on[k]).sum(1) < 0]) / area.sum()
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    fid = np.tile(np.arange(len(F)), 3)
    key = np.sort(e, axis=1)
    o = np.lexsort((key[:, 1], key[:, 0])); key, fid = key[o], fid[o]
    same = (key[1:] == key[:-1]).all(1)
    a, b = fid[:-1][same], fid[1:][same]
    ang = np.degrees(np.arccos(np.clip(np.abs((fn[a] * fn[b]).sum(1)), 0, 1)))
    onp = plane_tree.query(V[F[a]].mean(1), distance_upper_bound=0.04)[0] < 0.04
    # triangle quality: 2*inradius/circumradius (1 = equilateral)
    la = np.linalg.norm(V[F[:, 1]] - V[F[:, 2]], axis=1); lb = np.linalg.norm(V[F[:, 0]] - V[F[:, 2]], axis=1)
    lc = np.linalg.norm(V[F[:, 0]] - V[F[:, 1]], axis=1)
    q = 4 * np.sqrt(3) * (area / 2) / (la ** 2 + lb ** 2 + lc ** 2 + 1e-12)
    return flipped, np.median(ang[onp]), np.median(ang[~onp]), np.median(q)


def meshlab_qem(ms):
    ms.meshing_decimation_quadric_edge_collapse(
        targetfacenum=target, qualitythr=0.3, preserveboundary=True, boundaryweight=1.0, preservenormal=True,
        preservetopology=False, optimalplacement=True, planarquadric=True, planarweight=0.001, autoclean=True)


def fast_qem(ms):
    m = ms.current_mesh()
    V2, F2 = fs.simplify(m.vertex_matrix().astype(np.float32), m.face_matrix().astype(np.int32),
                         target_count=target, agg=7, preserve_border=True)
    ms.add_mesh(ml.Mesh(vertex_matrix=V2.astype(np.float64), face_matrix=F2.astype(np.int32)), "fq")


def two_step(ms):
    ms.apply_coord_two_steps_smoothing(stepsmoothnum=3, normalthr=60, stepnormalnum=20, stepfitnum=20)


def taubin(n):
    return lambda ms: ms.apply_coord_taubin_smoothing(lambda_=0.5, mu=-0.53, stepsmoothnum=n)


pipelines = {
    "fast QEM": [fast_qem],
    "MeshLab QEM": [meshlab_qem],
    "two-step + MeshLab QEM": [two_step, meshlab_qem],
    "two-step + MeshLab QEM + Taubin x5": [two_step, meshlab_qem, taubin(5)],
    "MeshLab QEM + two-step": [meshlab_qem, two_step],
}
only = os.environ.get("ONLY")
for name, steps in pipelines.items():
    if only and name not in only.split(";"):
        continue
    ms = ml.MeshSet()
    ms.add_mesh(ml.Mesh(vertex_matrix=V0, face_matrix=F0, v_color_matrix=C0), "clean")
    clean_id = ms.current_mesh_id()
    ms.add_mesh(ml.Mesh(vertex_matrix=V0, face_matrix=F0, v_color_matrix=C0), "work")
    t = time.time()
    for s in steps:
        s(ms)
    dt = time.time() - t
    sid = ms.current_mesh_id()
    m = ms.current_mesh()
    V, F = m.vertex_matrix(), m.face_matrix()
    _, nnc = cKDTree(V0).query(V)
    ms.add_mesh(ml.Mesh(vertex_matrix=V, face_matrix=F, v_color_matrix=C0[nnc]), "out")
    sid = ms.current_mesh_id()
    ms.compute_normal_per_vertex()
    tag = name.replace(" + ", "_").replace(" ", "").replace("-", "")
    ms.save_current_mesh(f"{out}/simp_{tag}_{frac:g}.ply", binary=True, save_vertex_color=True)
    h1 = ms.get_hausdorff_distance(sampledmesh=sid, targetmesh=clean_id, samplenum=300000)
    h2 = ms.get_hausdorff_distance(sampledmesh=clean_id, targetmesh=sid, samplenum=300000)
    fl, rp, ro, q = metrics(V, F)
    print(f"{name:36s} {dt:4.0f} s | {len(F):7d} tris | folded {fl * 100:4.1f} % of the area | dihedral "
          f"planes {rp:4.1f} objects {ro:4.1f} deg | quality {q:.2f} | s->c {h1['mean'] * 100:.2f}/"
          f"{h1['RMS'] * 100:.2f} cm, c->s {h2['mean'] * 100:.2f}/{h2['RMS'] * 100:.2f} cm", flush=True)
