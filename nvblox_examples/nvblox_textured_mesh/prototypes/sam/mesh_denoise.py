"""Denoise the cleaned mesh before simplification: plane snapping + Taubin smoothing.

mesh_denoise.py <clean.ply> <original.ply> <planes.npz> <out_dir> [taubin_steps=10] [frac=0.1]
- planes.npz labels the vertices of <original.ply> (nvblox mesh); they are mapped to the cleaned
  mesh by position (the cleanup only welds / removes vertices).
- Taubin smoothing (lambda 0.5, mu -0.53) on all vertices, then plane vertices within 10 cm of
  their plane are projected onto it (vertices of two planes: the first).
- Simplified with the same quadric edge collapse as mesh_post.py; writes denoised.ply and
  denoised_simplified_<frac>.ply and prints Hausdorff distances to the cleaned mesh and the
  roughness on the planes (RMS distance of plane vertices to their plane).
"""
import os, sys, time
import numpy as np
import pymeshlab as ml
import fast_simplification as fs
from scipy.spatial import cKDTree

clean_p, orig_p, planes_p, out = sys.argv[1:5]
steps = int(sys.argv[5]) if len(sys.argv) > 5 else 10
frac = float(sys.argv[6]) if len(sys.argv) > 6 else 0.1
SNAP = float(os.environ.get("SNAP_M", 0.10))           # 0: no plane snapping
BORDER = os.environ.get("PRESERVE_BORDER", "1") == "1"
TAG = os.environ.get("TAG", "")
os.makedirs(out, exist_ok=True)

ms = ml.MeshSet()
ms.load_new_mesh(clean_p)
clean_id = ms.current_mesh_id()
cm = ms.current_mesh()
V0, F0, C0 = cm.vertex_matrix(), cm.face_matrix(), cm.vertex_color_matrix()

# plane labels -> cleaned mesh vertices (exact position match)
om = ml.MeshSet(); om.load_new_mesh(orig_p)
Vo = om.current_mesh().vertex_matrix()
pl = np.load(planes_p)
d, nn = cKDTree(Vo).query(V0)
label = np.where(d < 1e-4, pl["label"][nn], 0)
normals, offsets = pl["normal"], pl["offset"]
print(f"plane vertices in the cleaned mesh: {np.mean(label > 0):.2f}")


def plane_rms(V, lab):
    m = lab > 0
    dist = (V[m] * normals[lab[m] - 1]).sum(1) + offsets[lab[m] - 1]
    near = np.abs(dist) < 0.10
    return np.sqrt(np.mean(dist[near] ** 2))


print(f"roughness on planes before: RMS {plane_rms(V0, label) * 100:.2f} cm")
t = time.time()
ms.add_mesh(ml.Mesh(vertex_matrix=V0, face_matrix=F0, v_color_matrix=C0), "denoised")
if steps > 0:
    ms.apply_coord_taubin_smoothing(lambda_=0.5, mu=-0.53, stepsmoothnum=steps)
V1 = ms.current_mesh().vertex_matrix().copy()
m = label > 0
dist = (V1[m] * normals[label[m] - 1]).sum(1) + offsets[label[m] - 1]
snap = np.abs(dist) < SNAP
idx = np.nonzero(m)[0][snap]
V1[idx] -= dist[snap][:, None] * normals[label[idx] - 1]
print(f"Taubin ({steps} steps) + snapped {len(idx)} vertices onto planes, {time.time() - t:.0f} s; "
      f"roughness on planes after: RMS {plane_rms(V1, label) * 100:.2f} cm")
ms.add_mesh(ml.Mesh(vertex_matrix=V1, face_matrix=F0, v_color_matrix=C0), "denoised_snapped")
den_id = ms.current_mesh_id()
ms.compute_normal_per_vertex()
ms.save_current_mesh(f"{out}/denoised{TAG}.ply", binary=True, save_vertex_color=True)
h = ms.get_hausdorff_distance(sampledmesh=den_id, targetmesh=clean_id, samplenum=300000)
print(f"denoised -> clean: mean {h['mean'] * 100:.2f} cm RMS {h['RMS'] * 100:.2f} cm max {h['max'] * 100:.1f} cm")

V2, F2 = fs.simplify(V1.astype(np.float32), F0.astype(np.int32), target_reduction=1.0 - frac, agg=7,
                     preserve_border=BORDER)
_, nn2 = cKDTree(V1).query(V2)
ms.add_mesh(ml.Mesh(vertex_matrix=V2.astype(np.float64), face_matrix=F2.astype(np.int32),
                    v_color_matrix=C0[nn2]), "simplified")
simp_id = ms.current_mesh_id()
ms.compute_normal_per_vertex()
path = f"{out}/denoised{TAG}_simplified_{frac:g}.ply"
ms.save_current_mesh(path, binary=True, save_vertex_color=True)
h1 = ms.get_hausdorff_distance(sampledmesh=simp_id, targetmesh=clean_id, samplenum=300000)
h2 = ms.get_hausdorff_distance(sampledmesh=clean_id, targetmesh=simp_id, samplenum=300000)
print(f"simplified {frac:g}: {len(F2)} triangles; ->clean mean {h1['mean'] * 100:.2f} cm RMS "
      f"{h1['RMS'] * 100:.2f} cm; clean-> mean {h2['mean'] * 100:.2f} cm RMS {h2['RMS'] * 100:.2f} cm")
lab2 = label[nn2] * (np.linalg.norm(V2 - V1[nn2], axis=1) < 0.05)
print(f"roughness on planes after simplification: RMS {plane_rms(V2, lab2) * 100:.2f} cm")
