"""Compare label variants: boundary metrics and close-ups of window objects.

compare_variants.py <mesh.ply> <sam_dir> <out.png> <variant> [<variant> ...]   (variant = vis dir name)
"""
import colorsys, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import raster_meshes as rm  # noqa: E402
import label_mesh as lm     # noqa: E402

mesh, sam, out = sys.argv[1:4]
variants = sys.argv[4:]
v, c, f, n = lm.load_mesh(mesh)
edges = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1), axis=0)
# The nvblox mesh is welded per block only: join duplicate vertices (same position) for
# connectivity (they share an edge of length 0).
_, canon = np.unique(np.round(v * 1e4).astype(np.int64), axis=0, return_inverse=True)
canon = canon.ravel()
order = np.argsort(canon, kind="stable")
first = np.empty(canon.max() + 1, np.int64)
first[canon[order[::-1]]] = order[::-1]
dup = np.stack([np.arange(len(v)), first[canon]], 1)
dup = dup[dup[:, 0] != dup[:, 1]]
edges = np.concatenate([edges, np.sort(dup, axis=1)])
labels = {k: np.load(f"{sam}/objects_{k}.npz")["label"] for k in variants}


def metrics(label):
    a, b = label[edges[:, 0]], label[edges[:, 1]]
    both = (a > 0) & (b > 0)
    any_ = (a > 0) | (b > 0)
    ids, cnt = np.unique(label[label > 0], return_counts=True)
    # fragments: per object, vertices outside its largest connected component (edges within the object)
    same = both & (a == b)
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    e = edges[same]
    g_ = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(v), len(v)))
    _, comp = connected_components(g_, directed=False)
    lv = label > 0
    # per (object, component) vertex counts; fragment = vertices not in the largest component
    key = label[lv].astype(np.int64) * (comp.max() + 1) + comp[lv]
    uk, kc = np.unique(key, return_counts=True)
    obj = uk // (comp.max() + 1)
    largest = np.zeros(obj.max() + 1, np.int64)
    np.maximum.at(largest, obj, kc)
    frag = kc.sum() - largest.sum()
    return dict(objects=len(ids), labelled=np.mean(label > 0),
                label_change_edges=np.sum(any_ & (a != b)) / max(np.sum(any_), 1),
                fragment_vertices=frag / max(np.sum(label > 0), 1))


for k in variants:
    m = metrics(labels[k])
    print(f"{k:10s} objects {m['objects']:4d}  labelled {m['labelled']:.3f}  "
          f"label-change edges {m['label_change_edges']:.3f}  vertices outside the main part of "
          f"their object {m['fragment_vertices']:.3f}")

# Close-ups: the three largest window-sized vertical objects of the first variant.
lab0 = labels[variants[0]]
ids, cnt = np.unique(lab0[lab0 > 0], return_counts=True)
cands = []
for g, k in zip(ids, cnt):
    if not 300 <= k <= 4000:
        continue
    sel = lab0 == g
    nz = np.abs(n[sel, 2]).mean()
    if nz < 0.3:
        cands.append((k, g))
cands = [g for _, g in sorted(cands, reverse=True)[:3]]
pal_size = max(int(lab.max()) for lab in labels.values()) + 1
pal = (np.array([colorsys.hsv_to_rgb((i * 0.618034) % 1.0, 0.75, 0.95) for i in range(pal_size)]) * 255)
fig, axes = plt.subplots(len(cands), len(variants) + 1, figsize=(5 * (len(variants) + 1), 4.2 * len(cands)))
for row, g in enumerate(cands):
    sel = lab0 == g
    center = v[sel].mean(0)
    normal = n[sel].mean(0)
    az = np.degrees(np.arctan2(normal[1], normal[0]))
    view = "cam:%g,%g,%g,%g,%g,%g,%g" % (*center, 5.0, 10.0, az, 60.0)
    axes[row, 0].imshow(rm.render([((v, c, f), False)], view))
    axes[row, 0].set_title("post-colored")
    for col, k in enumerate(variants, 1):
        lab = labels[k]
        cc = (0.35 * c + 0.65 * 205).astype(np.uint8)
        cc[lab > 0] = pal[lab[lab > 0]].astype(np.uint8)
        axes[row, col].imshow(rm.render([((v, cc, f), False)], view))
        axes[row, col].set_title(k)
for ax in axes.ravel():
    ax.axis("off")
plt.tight_layout()
plt.savefig(out, dpi=80)
print("wrote", out)
