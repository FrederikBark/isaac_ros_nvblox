"""Thing proposals and base segments.

things.py proposals <mesh.ply> <objects.npz> <planes.npz> <out.npz> [min_vertices=50]
    Object labels without plane vertices, split into connected parts (one proposal per part).
things.py combine <mesh.ply> <things.npz> <planes.npz> <out_prefix>
    Base segments: thing label where present, else plane label (planes get ids after the things).
"""
import colorsys, sys
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

import label_mesh as lm
from superpoints import mesh_edges


def proposals(mesh, objects, planes, out, min_vertices=50):
    v, c, f, n = lm.load_mesh(mesh)
    obj = np.load(objects)["label"].copy()
    plane = np.load(planes)["label"]
    obj[plane > 0] = 0
    e, dup = mesh_edges(v, f)
    e = np.concatenate([e, dup])
    same = (obj[e[:, 0]] > 0) & (obj[e[:, 0]] == obj[e[:, 1]])
    g = coo_matrix((np.ones(same.sum()), (e[same, 0], e[same, 1])), shape=(len(v), len(v)))
    _, comp = connected_components(g, directed=False)
    lab = np.zeros(len(v), np.int32)
    sel = obj > 0
    _, part = np.unique(comp[sel], return_inverse=True)
    sizes = np.bincount(part)
    part_id = np.where(sizes[part] >= min_vertices, part + 1, 0)
    lab[sel] = part_id
    _, lab_c = np.unique(lab, return_inverse=True)   # compact ids, 0 stays 0
    lab = lab_c.ravel().astype(np.int32)
    np.savez_compressed(out, label=lab)
    print(f"{len(np.unique(obj[obj > 0]))} objects off the planes -> {lab.max()} connected proposals "
          f"(>= {min_vertices} vertices), {np.mean(lab > 0):.3f} of the vertices")


def combine(mesh, things, planes, prefix):
    v, c, f, n = lm.load_mesh(mesh)
    t = np.load(things)["label"]
    p = np.load(planes)["label"]
    seg = np.where(t > 0, t, np.where(p > 0, p + t.max(), 0)).astype(np.int32)
    kind = np.where(t > 0, 1, np.where(p > 0, 2, 0))
    np.savez_compressed(prefix + ".npz", label=seg, kind=kind, n_things=t.max())
    rng = np.random.default_rng(3)
    pal = np.array([colorsys.hsv_to_rgb((i * 0.618034) % 1.0, 0.8, 0.95) for i in range(seg.max() + 1)])
    col = (pal[seg] * 255).astype(np.uint8)
    # stuff (planes) in muted colors, things saturated
    col[kind == 2] = (0.5 * col[kind == 2] + 0.5 * 170).astype(np.uint8)
    col[kind == 0] = (0.35 * c[kind == 0] + 0.65 * 205).astype(np.uint8)
    lm.write_ply(prefix + ".ply", v, col, f)
    print(f"base segments: {len(np.unique(t[t > 0]))} things ({np.mean(kind == 1):.3f} of vertices), "
          f"{len(np.unique(p[p > 0]))} planes ({np.mean(kind == 2):.3f}), unassigned {np.mean(kind == 0):.3f}")


if __name__ == "__main__":
    if sys.argv[1] == "proposals":
        proposals(*sys.argv[2:6], *(int(a) for a in sys.argv[6:7]))
    else:
        combine(*sys.argv[2:6])
