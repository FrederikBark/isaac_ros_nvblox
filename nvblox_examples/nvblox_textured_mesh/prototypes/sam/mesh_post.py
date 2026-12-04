"""Mesh post-processing prototype: cleanup + quadric simplification, with accuracy metrics.

mesh_post.py <in.ply> <out_dir> [target fractions, e.g. 0.5 0.2 0.1 0.05]
Writes <out_dir>/clean.ply and <out_dir>/simplified_<frac>.ply (binary PLY, vertex colors) and
prints triangles, file size and Hausdorff distances (simplified -> clean and clean -> simplified).
"""
import os, sys, time
import numpy as np
import pymeshlab as ml

inp, out = sys.argv[1], sys.argv[2]
fracs = [float(a) for a in sys.argv[3:]] or [0.5, 0.2, 0.1, 0.05]
os.makedirs(out, exist_ok=True)


def stats(ms, name):
    m = ms.current_mesh()
    return f"{name}: {m.vertex_number()} vertices, {m.face_number()} triangles"


def save(ms, path):
    ms.save_current_mesh(path, binary=True, save_vertex_color=True, save_vertex_normal=True)
    return os.path.getsize(path) / 1e6


t0 = time.time()
ms = ml.MeshSet()
ms.load_new_mesh(inp)
print(stats(ms, "input"))
# --- cleanup ---
ms.meshing_merge_close_vertices(threshold=ml.PureValue(0.001))       # weld block borders (1 mm)
ms.meshing_remove_duplicate_faces()
ms.meshing_remove_null_faces()
ms.meshing_remove_unreferenced_vertices()
ms.meshing_repair_non_manifold_edges(method=0)
ms.meshing_repair_non_manifold_vertices()
n_before = ms.current_mesh().face_number()
ms.meshing_remove_connected_component_by_diameter(mincomponentdiag=ml.PureValue(0.25))
print(f"removed {n_before - ms.current_mesh().face_number()} triangles in fragments < 0.25 m")
try:
    ms.meshing_close_holes(maxholesize=20, selfintersection=False)
except Exception as e:  # noqa: BLE001
    print("close holes skipped:", e)
ms.meshing_remove_unreferenced_vertices()
ms.compute_normal_per_vertex()
print(stats(ms, "clean"), f"({time.time() - t0:.0f} s)")
size = save(ms, f"{out}/clean.ply")
print(f"clean.ply {size:.1f} MB")
clean_id = ms.current_mesh_id()
diag = ms.current_mesh().bounding_box().diagonal()

import fast_simplification as fs
from scipy.spatial import cKDTree
cm = ms.current_mesh()
V0, F0 = cm.vertex_matrix(), cm.face_matrix()
C0 = cm.vertex_color_matrix()
tree = cKDTree(V0)
for frac in fracs:
    t1 = time.time()
    V1, F1 = fs.simplify(V0.astype(np.float32), F0.astype(np.int32), target_reduction=1.0 - frac, agg=7)
    # vertex colors from the nearest vertex of the clean mesh (a texture replaces them later)
    _, nn = tree.query(V1)
    m = ml.Mesh(vertex_matrix=V1.astype(np.float64), face_matrix=F1.astype(np.int32),
                v_color_matrix=C0[nn])
    ms.add_mesh(m, f"simplified_{frac:g}")
    simp_id = ms.current_mesh_id()
    ms.compute_normal_per_vertex()
    path = f"{out}/simplified_{frac:g}.ply"
    size = save(ms, path)
    dt = time.time() - t1
    h1 = ms.get_hausdorff_distance(sampledmesh=simp_id, targetmesh=clean_id, samplenum=300000)
    h2 = ms.get_hausdorff_distance(sampledmesh=clean_id, targetmesh=simp_id, samplenum=300000)
    print(f"{frac:>5g}: {len(F1):8d} triangles, {size:6.1f} MB, {dt:4.1f} s; "
          f"simplified->clean mean {h1['mean'] * 100:.2f} cm RMS {h1['RMS'] * 100:.2f} cm "
          f"max {h1['max'] * 100:.1f} cm; clean->simplified mean {h2['mean'] * 100:.2f} cm "
          f"RMS {h2['RMS'] * 100:.2f} cm max {h2['max'] * 100:.1f} cm", flush=True)
print(f"done ({time.time() - t0:.0f} s), bbox diagonal {diag:.1f} m")
