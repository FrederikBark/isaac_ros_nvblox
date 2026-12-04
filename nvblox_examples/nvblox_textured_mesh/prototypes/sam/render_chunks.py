"""render_chunks.py <export_dir> <out.png> <view> [<view> ...]: renders a chunked export with each
chunk's own texture (top-left UV convention), chunk borders optionally outlined."""
import json, sys, numpy as np, cv2, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import render_textured as rt
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import raster_meshes as rm
d, out, views = sys.argv[1], sys.argv[2], sys.argv[3:]
idx = json.load(open(f"{d}/index.json"))
V, F, UV, CID, texs = [], [], [], [], []
o = 0
for i, c in enumerate(idx["chunks"]):
    z = np.load(f"{d}/chunks/{c['name']}.npz")
    V.append(z["positions"]); F.append(z["triangles"].astype(np.int64) + o); UV.append(z["uvs"]); o += len(z["positions"])
    CID.append(np.full(len(z["triangles"]), i)); texs.append(cv2.cvtColor(cv2.imread(f"{d}/chunks/{c['name']}.jpg"), cv2.COLOR_BGR2RGB).astype(np.float32) / 255)
V, F, UV, CID = np.concatenate(V).astype(np.float64), np.concatenate(F), np.concatenate(UV), np.concatenate(CID)
rm.W, rm.H = rt.W, rt.H
fig, axes = plt.subplots(1, len(views), figsize=(7 * len(views), 5.2)); axes = np.atleast_1d(axes)
for ax, view in zip(axes, views):
    proj, _ = rm.camera(view); fbuf, bbuf = rt.raster_bary(V, F, proj)
    img = np.ones((rt.W * rt.H, 3), np.float32); m = np.nonzero(fbuf >= 0)[0]
    fa = fbuf[m]; uvp = (bbuf[m, :, None] * UV[F[fa]]).sum(1); cid = CID[fa]
    for i in np.unique(cid):
        s = cid == i; t = texs[i]; H, W = t.shape[:2]
        x = np.clip((uvp[s, 0] * W).astype(int), 0, W - 1); y = np.clip((uvp[s, 1] * H).astype(int), 0, H - 1)
        img[m[s]] = t[y, x]
    ax.imshow(img.reshape(rt.H, rt.W, 3)); ax.set_title(view); ax.axis("off")
plt.tight_layout(); plt.savefig(out, dpi=90); print("wrote", out)
