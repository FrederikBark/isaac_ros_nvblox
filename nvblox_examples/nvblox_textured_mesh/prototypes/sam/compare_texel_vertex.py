"""Close-ups: vertex labels (label_mesh.py) vs texel labels (label_bake.py) on the same views.

compare_texel_vertex.py <mesh.ply> <objects_vertex.npz> <export_dir> <label_dir>[=title],... <out.png> [n_views]
Views: the largest window-sized vertical objects of the vertex labels (as compare_variants.py),
plus whatever extra views are given in the VIEWS environment variable (';'-separated cam:...).
Columns: textured export, vertex labels on the 5 cm mesh, then the texel labels of each label_dir.
"""
import colorsys, json, os, sys
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import raster_meshes as rm   # noqa: E402
import render_textured as rt  # noqa: E402
import label_mesh as lm       # noqa: E402

mesh, obj, export, lab_dir, out = sys.argv[1:6]
n_views = int(sys.argv[6]) if len(sys.argv) > 6 else 4
v, c, f, n = lm.load_mesh(mesh)
lab = np.load(obj)["label"]
ids, cnt = np.unique(lab[lab > 0], return_counts=True)
cands = sorted(((k, g) for g, k in zip(ids, cnt) if 300 <= k <= 4000 and np.abs(n[lab == g, 2]).mean() < 0.3),
               reverse=True)[:n_views]
views = []
for _, g in cands:
    sel = lab == g
    center, normal = v[sel].mean(0), n[sel].mean(0)
    views.append("cam:%g,%g,%g,%g,%g,%g,%g" % (*center, 6.0, 10.0, np.degrees(np.arctan2(normal[1], normal[0])), 60.0))
views += [x for x in os.environ.get("VIEWS", "").split(";") if x]
pal = (np.array([colorsys.hsv_to_rgb((i * 0.618034) % 1.0, 0.75, 0.95) for i in range(int(lab.max()) + 1)]) * 255)
cv_ = (0.35 * c + 0.65 * 205).astype(np.uint8)
cv_[lab > 0] = (0.4 * c[lab > 0] + 0.6 * pal[lab[lab > 0]]).astype(np.uint8)


def load_export(d, suffix=""):
    idx = json.load(open(f"{d}/index.json"))
    V, F, UV, CID, T = [], [], [], [], []
    o = 0
    for i, ch in enumerate(idx["chunks"]):
        z = np.load(f"{d}/chunks/{ch['name']}.npz")
        V.append(z["positions"]); F.append(z["triangles"].astype(np.int64) + o); UV.append(z["uvs"]); o += len(z["positions"])
        CID.append(np.full(len(z["triangles"]), i))
        T.append(cv2.cvtColor(cv2.imread(f"{d}/chunks/{ch['name']}.jpg"), cv2.COLOR_BGR2RGB).astype(np.float32) / 255)
    return np.concatenate(V).astype(np.float64), np.concatenate(F), np.concatenate(UV), np.concatenate(CID), T


def render_export(E, view):
    V, F, UV, CID, T = E
    proj, _ = rm.camera(view)
    fbuf, bbuf = rt.raster_bary(V, F, proj)
    img = np.ones((rt.W * rt.H, 3), np.float32)
    m = np.nonzero(fbuf >= 0)[0]
    fa = fbuf[m]
    uvp = (bbuf[m, :, None] * UV[F[fa]]).sum(1)
    cid = CID[fa]
    for i in np.unique(cid):
        s = cid == i
        t = T[i]; H, W = t.shape[:2]
        x = np.clip((uvp[s, 0] * W).astype(int), 0, W - 1); y = np.clip((uvp[s, 1] * H).astype(int), 0, H - 1)
        img[m[s]] = t[y, x]
    return img.reshape(rt.H, rt.W, 3)


tex = load_export(export)
lbls = [(d.split("=")[1] if "=" in d else "texel labels (2 cm)", load_export(d.split("=")[0])) for d in lab_dir.split(",")]
rm.W, rm.H = rt.W, rt.H
fig, axes = plt.subplots(len(views), 2 + len(lbls), figsize=(5 * (2 + len(lbls)), 4.2 * len(views)))
axes = np.atleast_2d(axes)
for row, view in enumerate(views):
    axes[row, 0].imshow(render_export(tex, view)); axes[row, 0].set_title("textured export")
    axes[row, 1].imshow(rm.render([((v, cv_, f), False)], view)); axes[row, 1].set_title("vertex labels (5 cm)")
    for col, (title, lbl) in enumerate(lbls, 2):
        axes[row, col].imshow(render_export(lbl, view)); axes[row, col].set_title(title)
    for ax in axes[row]:
        ax.axis("off")
plt.tight_layout()
plt.savefig(out, dpi=80)
print("wrote", out, views)
