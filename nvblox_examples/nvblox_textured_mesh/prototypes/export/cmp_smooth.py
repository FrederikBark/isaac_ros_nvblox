import os
import sys, time, numpy as np, pymeshlab as ml, torch
sys.path.insert(0, sys.argv[1])
from gpu_smooth import two_step_smooth_gpu
from nvblox_textured_mesh import pipeline as P
v0,c0,n0,f0=P.read_ply(os.path.expanduser('~/bags/tunnel_loop/results/coarse15_mesh/post_fine.ply'))
ms=ml.MeshSet(); ms.add_mesh(ml.Mesh(vertex_matrix=v0,face_matrix=f0.astype(np.int32)))
ms.meshing_merge_close_vertices(threshold=ml.PureValue(0.001)); ms.meshing_remove_duplicate_faces(); ms.meshing_remove_null_faces(); ms.meshing_remove_unreferenced_vertices()
ms.meshing_repair_non_manifold_edges(method=0); ms.meshing_repair_non_manifold_vertices()
ms.meshing_remove_connected_component_by_diameter(mincomponentdiag=ml.PureValue(0.25))
try: ms.meshing_close_holes(maxholesize=20, selfintersection=False)
except Exception: pass
ms.meshing_remove_unreferenced_vertices()
m=ms.current_mesh(); v,f=m.vertex_matrix().copy(), m.face_matrix().astype(np.int64).copy()
print('mesh', len(v), len(f))
ms.set_selection_none(); t=time.time(); ms.apply_coord_two_steps_smoothing(stepsmoothnum=3, normalthr=60, stepnormalnum=20, stepfitnum=20); print('meshlab %.1f s'%(time.time()-t))
vm=ms.current_mesh().vertex_matrix()
torch.cuda.reset_peak_memory_stats()
for i in range(2):
    torch.cuda.synchronize(); t=time.time(); vg=two_step_smooth_gpu(v,f); torch.cuda.synchronize(); print('gpu %.1f s, peak %d MiB'%(time.time()-t, torch.cuda.max_memory_allocated()/2**20))
    if i==0: vg0=vg
print('deterministic:', np.array_equal(vg0, vg))
d=np.linalg.norm(vg-vm,axis=1); mv=np.linalg.norm(vm-v,axis=1)
print('meshlab moved: median %.2f mm p99 %.2f mm; gpu vs meshlab: median %.4f mm, p99 %.3f mm, max %.2f mm' % (np.median(mv)*1e3, np.percentile(mv,99)*1e3, np.median(d)*1e3, np.percentile(d,99)*1e3, d.max()*1e3))
np.savez(sys.argv[2], v=v, f=f, vm=vm, vg=vg)
