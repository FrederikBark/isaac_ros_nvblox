"""Geometric superpoints on the mesh (Felzenszwalb graph segmentation on vertex normals, as the
ScanNet segmentator) and snapping of SAM object labels to them.

superpoints.py segment <mesh.ply> <out.npy> [k=0.01] [min_vertices=20]
superpoints.py snap <mesh.ply> <superpoints.npy> <objects.npz> <out_prefix> [min_share=0.5]
"""
import sys
import numpy as np

import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import label_mesh as lm  # noqa: E402


def mesh_edges(v, f):
    e = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1), axis=0)
    # join duplicate vertices at block borders (welded per block only)
    _, canon = np.unique(np.round(v * 1e4).astype(np.int64), axis=0, return_inverse=True)
    canon = canon.ravel()
    order = np.argsort(canon, kind="stable")
    first = np.empty(canon.max() + 1, np.int64)
    first[canon[order[::-1]]] = order[::-1]
    dup = np.stack([np.arange(len(v)), first[canon]], 1)
    dup = dup[dup[:, 0] != dup[:, 1]]
    return e, np.sort(dup, axis=1)


def segment(v, f, n, k=0.01, min_vertices=20):
    edges, dup = mesh_edges(v, f)
    # weight: 1 - cos(normal angle); concave creases count double (ScanNet segmentator style)
    d = v[edges[:, 1]] - v[edges[:, 0]]
    w = 1.0 - np.abs((n[edges[:, 0]] * n[edges[:, 1]]).sum(1))
    concave = ((n[edges[:, 1]] - n[edges[:, 0]]) * d).sum(1) < 0
    w = np.where(concave, 2 * w, w)
    edges = np.concatenate([dup, edges])
    w = np.concatenate([np.zeros(len(dup)), w])
    order = np.argsort(w, kind="stable")
    parent = np.arange(len(v))
    size = np.ones(len(v), np.int64)
    thresh = np.full(len(v), k)

    def find(x):
        r = x
        while parent[r] != r:
            r = parent[r]
        while parent[x] != r:
            parent[x], x = r, parent[x]
        return r
    for i in order:
        a, b = find(edges[i, 0]), find(edges[i, 1])
        if a == b:
            continue
        if w[i] <= thresh[a] and w[i] <= thresh[b]:
            if size[a] < size[b]:
                a, b = b, a
            parent[b] = a
            size[a] += size[b]
            thresh[a] = w[i] + k / size[a]
    for i in order:  # merge small segments
        a, b = find(edges[i, 0]), find(edges[i, 1])
        if a != b and (size[a] < min_vertices or size[b] < min_vertices):
            if size[a] < size[b]:
                a, b = b, a
            parent[b] = a
            size[a] += size[b]
    roots = np.array([find(i) for i in range(len(v))])
    _, sp = np.unique(roots, return_inverse=True)
    return sp.ravel()


def snap(sp, label, min_share=0.5):
    """Each superpoint takes the object label most of its vertices carry, if that is at least
    min_share of the superpoint; otherwise it stays unlabelled."""
    out = np.zeros_like(label)
    key = sp.astype(np.int64) * (label.max() + 1) + label
    uk, cnt = np.unique(key, return_counts=True)
    s_of, l_of = uk // (label.max() + 1), uk % (label.max() + 1)
    sp_size = np.bincount(sp)
    best = {}
    for s, l, c in zip(s_of, l_of, cnt):
        if l == 0:
            continue
        if c > best.get(s, (0, 0))[0]:
            best[s] = (c, l)
    lut = np.zeros(sp.max() + 1, label.dtype)
    for s, (c, l) in best.items():
        if c >= min_share * sp_size[s]:
            lut[s] = l
    out = lut[sp]
    return out


if __name__ == "__main__":
    cmd = sys.argv[1]
    v, c, f, n = lm.load_mesh(sys.argv[2])
    if cmd == "segment":
        k = float(sys.argv[4]) if len(sys.argv) > 4 else 0.01
        mv = int(sys.argv[5]) if len(sys.argv) > 5 else 20
        sp = segment(v, f, n, k, mv)
        np.save(sys.argv[3], sp.astype(np.int32))
        sizes = np.bincount(sp)
        print(f"{sp.max() + 1} superpoints, vertices per superpoint median {np.median(sizes):.0f}, "
              f"p90 {np.percentile(sizes, 90):.0f}, max {sizes.max()}")
    else:
        sp = np.load(sys.argv[3])
        label = np.load(sys.argv[4])["label"]
        share = float(sys.argv[6]) if len(sys.argv) > 6 else 0.5
        out = snap(sp, label, share)
        np.savez_compressed(sys.argv[5] + ".npz", label=out)
        print(f"labelled before {np.mean(label > 0):.3f}, after snapping {np.mean(out > 0):.3f}, "
              f"objects {len(np.unique(out[out > 0]))}")
