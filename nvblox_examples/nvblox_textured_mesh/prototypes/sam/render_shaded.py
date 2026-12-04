"""render_shaded.py <out.png> <view> title=[flat|smooth]:mesh.ply ...
Gray rendering; smooth = interpolated vertex normals (area-weighted, oriented by the nvblox normals)."""
import sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
import render_textured as rt, label_mesh as lm
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import raster_meshes as rm
ov, _, _, on = lm.load_mesh(os.path.expanduser("~/bags/tunnel_loop/results/coarse15_mesh/post_fine.ply"))
tree = cKDTree(ov)
out, view, panels = sys.argv[1], sys.argv[2], sys.argv[3:]
rm.W, rm.H = rt.W, rt.H
light = np.array([0.3, 0.2, 1.0]); light /= np.linalg.norm(light)
fig, axes = plt.subplots(1, len(panels), figsize=(6.2 * len(panels), 4.8))
for ax, p in zip(axes, panels):
    title, spec = p.split("=", 1); mode, path = spec.split(":", 1)
    v, c, f = rm.load_ply(path); v = v.astype(np.float64)
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    _, k = tree.query(v[f].mean(1))
    fn *= np.where((fn * on[k]).sum(1) < 0, -1, 1)[:, None]        # orient like the TSDF normals
    vn = np.zeros_like(v)
    for j in range(3): np.add.at(vn, f[:, j], fn)
    vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12
    fnn = fn / (np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12)
    proj, _ = rm.camera(view)
    fbuf, bbuf = rt.raster_bary(v, f, proj)
    img = np.ones(rt.W * rt.H, np.float32); m = fbuf >= 0
    nrm = (bbuf[m, :, None] * vn[f[fbuf[m]]]).sum(1) if mode == "smooth" else fnn[fbuf[m]]
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    img[m] = 0.25 + 0.75 * np.clip(nrm @ light, 0, 1)
    ax.imshow(img.reshape(rt.H, rt.W), cmap="gray", vmin=0, vmax=1); ax.set_title(f"{title} ({len(f) // 1000}k)", fontsize=12); ax.axis("off")
plt.tight_layout(); plt.savefig(out, dpi=90); print("wrote", out)
