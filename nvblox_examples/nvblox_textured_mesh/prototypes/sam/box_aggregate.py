"""Aggregate box-prompt votes into per-vertex object labels.

box_aggregate.py <mesh.ply> <sam_dir> <box_dir_name> [min_pos=2] [min_ratio=0.6]
A vertex takes the object with the most positive votes among those with >= min_pos positive votes
and pos / (pos + neg) >= min_ratio. Writes <sam_dir>/objects_<box_dir_name>.npz/.ply.
"""
import glob, sys
import numpy as np
import label_mesh as lm

mesh, sam, name = sys.argv[1:4]
min_pos = int(sys.argv[4]) if len(sys.argv) > 4 else 2
min_ratio = float(sys.argv[5]) if len(sys.argv) > 5 else 0.6
v, c, f, _ = lm.load_mesh(mesh)
recs = [np.load(p)["rec"] for p in sorted(glob.glob(f"{sam}/{name}/*.npz"))]
rec = np.concatenate([r for r in recs if len(r)]).astype(np.int64)
M = int(rec[:, 1].max()) + 1
key = rec[:, 0] * M + rec[:, 1]
uk, inv = np.unique(key, return_inverse=True)
pos = np.bincount(inv, weights=(rec[:, 2] > 0).astype(float))
neg = np.bincount(inv, weights=(rec[:, 2] < 0).astype(float))
vert, obj = uk // M, uk % M
ok = (pos >= min_pos) & (pos / (pos + neg) >= min_ratio)
vert, obj, score = vert[ok], obj[ok], pos[ok]
order = np.lexsort((-score, vert))           # per vertex, highest positive count first
vert, obj = vert[order], obj[order]
first = np.r_[True, vert[1:] != vert[:-1]]
label = np.zeros(len(v), np.int32)
label[vert[first]] = obj[first]
ids, cnt = np.unique(label[label > 0], return_counts=True)
label[~np.isin(label, ids[cnt >= lm.MIN_OBJECT_VERTICES])] = 0
print(f"{len(recs)} keyframes, {len(rec)} votes; objects {len(np.unique(label[label > 0]))}, "
      f"labelled vertices {np.mean(label > 0):.3f}")
np.savez_compressed(f"{sam}/objects_{name}.npz", label=label)
import colorsys
pal = np.array([colorsys.hsv_to_rgb((i * 0.618034) % 1.0, 0.75, 0.95) for i in range(label.max() + 1)])
col = (pal[label] * 255).astype(np.uint8)
col[label == 0] = (0.35 * c[label == 0] + 0.65 * 200).astype(np.uint8)
lm.write_ply(f"{sam}/objects_{name}.ply", v, col, f)
