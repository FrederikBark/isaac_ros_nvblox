# SPDX-FileCopyrightText: Copyright 2026 TU Darmstadt
# SPDX-License-Identifier: Apache-2.0
"""Simplified, textured, chunked mesh from an nvblox mesh and recorded camera keyframes.

Runs as a separate process with its own Python environment (pymeshlab, fast_simplification, xatlas,
torch, opencv, scipy, trimesh), started by the exporter node or by hand:

  python -m nvblox_textured_mesh.pipeline --mesh map.ply --keyframes <dir> --out <dir>

Steps (1-3 whole map, 4-6 per chunk in --workers processes, 7 on the GPU):
  1. cleanup: weld vertices at nvblox block borders (1 mm), remove duplicate / degenerate faces,
     repair non-manifold edges, drop fragments < min_component m, close holes <= 20 edges
     (--mode global: whole mesh at once; chunked: per chunk with --margin m of overlap, in parallel);
  2. two-step smoothing (normal smoothing, then vertex fitting) on the GPU: removes LiDAR noise;
     on tunnel_loop the median angle between neighbouring faces drops from 7.9 to 1.3 deg;
  3. faces oriented like the TSDF normals of the input mesh (front = observed side);
  4. chunks: a triangle belongs to the chunk of its centroid, chunk = floor(p / chunk_size);
  5. simplification per chunk (quadric edge collapse) with locked chunk borders: neighbouring chunks
     keep bit-identical border vertices (no cracks); border normals come from the whole mesh, so
     shading is continuous across borders;
  6. UV atlas per chunk (xatlas, texel_size);
  7. texture: every texel projected into every color keyframe on the GPU (torch), occlusion against
     a depth buffer of the simplified mesh, weight (cos(view angle) * border falloff / distance)^8,
     front views only, saturated samples skipped, consensus pass against outliers (moving robot
     parts); texels without a view get the input mesh's vertex color;
  8. output: <out>/chunks/<x>_<y>_<z>.npz (positions, normals, uvs, triangles) + .jpg, <out>/index.json,
     optionally <out>/mesh.glb (whole map, Y-up, for Blender).

Incremental (--previous <last export>): the welded input mesh is compared with the one cached in
<previous>/cache; chunks whose part moved by more than --change_tolerance (clusters of at least
--change_min_vertices vertices, within --change_margin) are rebuilt together with chunks that are new,
cleanup and smoothing run on them plus their neighbours, and border vertices shared with kept chunks
are pinned to the stored positions and normals (no cracks against kept chunks). Kept chunks seen by
added or removed keyframes (within --update_distance) are re-textured on their stored geometry; all
others are hard-linked from the previous export (same version, not re-sent). Falls back to a full
export when the previous export has no cache or was made with other parameters.

UV convention of the output: glTF / Godot (origin at the top-left of the texture image, v down).
Progress: one JSON object per line on stdout ({"step": ..., ...}).
"""

import argparse
import csv
import hashlib
import json
import os
import sys
import time

import numpy as np

T0 = time.time()


def progress(step, **kw):
    print(json.dumps({"step": step, "seconds": round(time.time() - T0, 1), **kw}), flush=True)


# ---------------------------------------------------------------------------------------- PLY I/O
_PLY_TYPES = {"float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8", "uchar": "u1",
              "uint8": "u1", "char": "i1", "int8": "i1", "short": "<i2", "ushort": "<u2",
              "int": "<i4", "int32": "<i4", "uint": "<u4", "uint32": "<u4"}


def read_ply(path):
    """Vertices (n, 3), colors (n, 3) uint8 or None, normals (n, 3) or None, faces (m, 3) of a
    triangle PLY (ASCII or binary little endian, as written by nvblox or MeshLab)."""
    data = open(path, "rb").read()
    head, body = data.split(b"end_header\n", 1)
    props, binary, element, nv, nf, face_types = [], False, None, 0, 0, ("u1", "<i4")
    for line in head.decode("ascii", "replace").splitlines():
        p = line.split()
        if not p:
            continue
        if p[:2] == ["format", "binary_little_endian"]:
            binary = True
        elif p[0] == "element":
            element = p[1]
            if element == "vertex":
                nv = int(p[2])
            elif element == "face":
                nf = int(p[2])
        elif p[0] == "property" and element == "vertex":
            props.append((p[2], _PLY_TYPES[p[1]]))
        elif p[0] == "property" and element == "face" and p[1] == "list":
            face_types = (_PLY_TYPES[p[2]], _PLY_TYPES[p[3]])
    names = [n for n, _ in props]
    if binary:
        vdt = np.dtype(props)
        rec = np.frombuffer(body, vdt, nv)
        col = lambda n: rec[n].astype(np.float64)  # noqa: E731
        fdt = np.dtype([("n", face_types[0]), ("i", face_types[1], 3)])
        frec = np.frombuffer(body, fdt, nf, offset=nv * vdt.itemsize)
        assert np.all(frec["n"] == 3), "only triangle meshes are supported"
        faces = frec["i"].astype(np.int64)
    else:
        lines = body.split(b"\n", nv)
        vert = np.array(b" ".join(lines[:nv]).split(), np.float64).reshape(nv, len(props))
        col = lambda n: vert[:, names.index(n)]  # noqa: E731
        faces = np.array(lines[nv].split(), np.int64).reshape(nf, 4)[:, 1:]
    v = np.stack([col("x"), col("y"), col("z")], 1)
    c = np.stack([col("red"), col("green"), col("blue")], 1).astype(np.uint8) if "red" in names else None
    n = np.stack([col("nx"), col("ny"), col("nz")], 1) if "nx" in names else None
    return v, c, n, faces


def face_normals(v, f):
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    return fn  # length = 2 * area


def vertex_normals(v, f, fn=None):
    fn = face_normals(v, f) if fn is None else fn
    idx = f.ravel()
    w = np.repeat(fn, 3, axis=0)
    vn = np.stack([np.bincount(idx, w[:, d], minlength=len(v)) for d in range(3)], 1)
    return vn / (np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12)


# ------------------------------------------------------------------------------- 1 cleanup
def _meshlab_cleanup(ms, min_component):
    """Topology cleanup of the current mesh of a pymeshlab MeshSet (no vertex moves)."""
    import pymeshlab as ml
    ms.meshing_remove_duplicate_faces()
    ms.meshing_remove_null_faces()
    ms.meshing_remove_unreferenced_vertices()
    ms.meshing_repair_non_manifold_edges(method=0)
    ms.meshing_repair_non_manifold_vertices()
    if min_component > 0:
        ms.meshing_remove_connected_component_by_diameter(mincomponentdiag=ml.PureValue(min_component))
    try:
        ms.meshing_close_holes(maxholesize=20, selfintersection=False)
    except Exception:  # noqa: BLE001  (fails on some non-manifold configurations; optional)
        pass
    ms.meshing_remove_unreferenced_vertices()
    # close_holes leaves its new faces selected; filters with a "selected" option (the two-step
    # smoothing) would then only touch those
    ms.set_selection_none()


def weld(v, f, tol=1e-3, tree=None):
    """Merge vertices closer than tol (nvblox duplicates vertices at block borders), like MeshLab's
    merge_close_vertices: connected components of all pairs within tol; drops degenerate faces."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    pairs = (tree or cKDTree(v)).query_pairs(tol, output_type="ndarray")
    g = coo_matrix((np.ones(len(pairs), np.int8), (pairs[:, 0], pairs[:, 1])), shape=(len(v), len(v)))
    _, label = connected_components(g, directed=False)
    _, first, inv = np.unique(label, return_index=True, return_inverse=True)
    f = inv.ravel()[f]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    return v[first], f, first


def cleanup_global(v, f, min_component):
    """Whole (welded) mesh at once (pymeshlab, one core)."""
    import pymeshlab as ml
    ms = ml.MeshSet()
    ms.add_mesh(ml.Mesh(vertex_matrix=v, face_matrix=f.astype(np.int32)))
    _meshlab_cleanup(ms, min_component)
    m = ms.current_mesh()
    return m.vertex_matrix().copy(), m.face_matrix().astype(np.int64).copy(), ms


_G = {}     # inputs of the worker processes (inherited through fork, not pickled)


def _cleanup_chunk(key):
    """Cleanup of one chunk with `margin` m of its neighbourhood (the decisions near the border
    see the same mesh as in the whole-mesh run); returns the chunk's own faces as global vertex
    ids. A face belongs to the chunk of its input centroid, new faces (closed holes) to the chunk
    of the input centroid of their vertices, so every face ends up in exactly one chunk."""
    import pymeshlab as ml
    g = _G
    cs, m, k = g["chunk_size"], g["margin"], np.array(key)
    cent = g["cent"]
    sel = np.nonzero(((cent >= k * cs - m) & (cent < (k + 1) * cs + m)).all(1))[0]
    used, loc = np.unique(g["f"][sel], return_inverse=True)
    ms = ml.MeshSet()
    ms.add_mesh(ml.Mesh(vertex_matrix=g["v"][used], face_matrix=loc.reshape(-1, 3).astype(np.int32),
                        v_scalar_array=used.astype(np.float64), f_scalar_array=(sel + 1).astype(np.float64)))
    _meshlab_cleanup(ms, g["min_component"])
    cm = ms.current_mesh()
    f = cm.face_matrix().astype(np.int64)
    gid = cm.vertex_scalar_array().round().astype(np.int64)
    fid = cm.face_scalar_array().round().astype(np.int64) - 1      # -1: new face
    gf = gid[f]
    own = np.zeros(len(f), bool)
    old = fid >= 0
    own[old] = (g["fkey"][fid[old]] == k).all(1)
    if (~old).any():
        own[~old] = (np.floor(g["v"][gf[~old]].mean(1) / cs).astype(np.int64) == k).all(1)
    return gf[own]


def cleanup_chunked(v, f, chunk_size, margin, min_component, workers, keys=None):
    """The same cleanup per chunk in parallel processes on the welded mesh (v, f); returns the
    merged mesh of all chunks, or of the chunks `keys` only."""
    import multiprocessing as mp
    cent = v[f].mean(1)
    fkey = np.floor(cent / chunk_size).astype(np.int64)
    ukeys, counts = np.unique(fkey, axis=0, return_counts=True)
    keys_all = [tuple(int(x) for x in k) for k in ukeys[np.argsort(-counts)]]  # largest first
    keys = keys_all if keys is None else [k for k in keys_all if k in keys]
    _G.update(v=v, f=f, cent=cent, fkey=fkey, chunk_size=chunk_size, margin=margin,
              min_component=min_component)
    with mp.get_context("fork").Pool(max(1, min(workers, len(keys)))) as pool:
        parts = pool.map(_cleanup_chunk, keys, chunksize=1)
    for k_ in ("cent", "fkey", "f"):
        _G.pop(k_)
    f = np.concatenate(parts)
    f = f[np.lexsort(f.T[::-1])]              # independent of the order the workers finished in
    used, loc = np.unique(f, return_inverse=True)
    return v[used], loc.reshape(-1, 3)


# --------------------------------------------------------------------------------- 2 smoothing
def gpu_budget(gpu_gb):
    """Caps torch's allocator at gpu_gb; returns the cap in bytes."""
    import torch
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, gpu_gb * 2**30 / total))
    return int(min(gpu_gb * 2**30, total))


def gpu_step(name, budget_gb, fn, *args, **kw):
    """Runs a GPU step; an allocation beyond the --gpu_gb cap becomes a readable error (torch's own OOM
    message queries NVML, which fails with an INTERNAL ASSERT when driver and library versions differ)."""
    import torch
    try:
        return fn(*args, **kw)
    except (torch.OutOfMemoryError, RuntimeError) as e:
        msg = str(e)
        if "out of memory" not in msg.lower() and "NVML" not in msg and "CUDACachingAllocator" not in msg:
            raise
        peak = torch.cuda.max_memory_allocated() / 2**30
        try:
            free = torch.cuda.mem_get_info()[0] / 2**30
        except RuntimeError:
            free = float("nan")
        if free < budget_gb - torch.cuda.memory_reserved() / 2**30:
            # less free on the device than left under the cap: the device (other processes) was the limit
            raise RuntimeError(f"{name}: GPU device out of memory ({free:.2f} GB free on the device, this process "
                               f"{peak:.2f} GB of its --gpu_gb {budget_gb}); other processes use the GPU") from None
        raise RuntimeError(f"{name}: GPU memory budget exceeded (--gpu_gb {budget_gb}, peak allocated {peak:.2f} GB "
                           f"before the failing allocation); raise --gpu_gb or free GPU memory") from None


def smooth_two_step_gpu(v, f, steps, normal_thr_deg=60.0, normal_iters=20, fit_iters=20, gpu_gb=3.0):
    """Two-step smoothing (Belyaev / Ohtake, as vcg Smooth::VertexCoordPasoDoble, MeshLab's
    "two step smoothing") on the GPU: per step, `normal_iters` x average every face normal with
    the normals of the faces sharing a vertex, weighted (cos - cos(thr))^2 within thr; then
    `fit_iters` x move every vertex towards the planes of its faces (barycenter, smoothed normal).
    Deterministic (segment sums, no atomics). The face neighbourhoods are built and processed in
    chunks sized from gpu_gb (tunnel_loop, 1.9 M faces: ~2.5 s; persistent ~25 bytes per face-face
    pair + ~150 bytes per face)."""
    import torch
    dev = "cuda"
    budget = gpu_budget(gpu_gb)
    sigma = max(0.0, float(np.cos(np.radians(normal_thr_deg))))
    V = torch.from_numpy(np.ascontiguousarray(v, np.float64)).to(dev)
    F = torch.from_numpy(np.ascontiguousarray(f, np.int64)).to(dev)
    nf, nv = len(F), len(V)
    # vertex -> incident faces, grouped by vertex
    cv = F.reshape(-1)
    order = torch.argsort(cv, stable=True)
    vf_v = cv[order]
    vf_f = torch.div(order, 3, rounding_mode="floor")          # = arange(nf).repeat_interleave(3)[order]
    del order
    deg = torch.bincount(cv, minlength=nv)
    start = torch.cumsum(deg, 0) - deg

    def pairs_per_chunk(bytes_per_pair):
        free = budget - torch.cuda.memory_allocated()
        return max(1 << 18, int(0.35 * free / bytes_per_pair))

    # face -> faces sharing a vertex with it (unique, itself included), grouped by face, in face chunks
    raw = torch.cumsum(deg[F].sum(1), 0)                       # pairs before deduplication, cumulative
    E = pairs_per_chunk(56)
    ff_len = torch.zeros(nf, dtype=torch.long, device=dev)
    pg_parts = []
    a_ = 0
    while a_ < nf:
        base = int(raw[a_ - 1]) if a_ else 0
        b_ = min(nf, max(a_ + 1, int(torch.searchsorted(raw, base + E, right=True))))
        Fc = F[a_:b_].reshape(-1)
        c_deg = deg[Fc]
        rep_f = torch.arange(a_, b_, device=dev).repeat_interleave(3).repeat_interleave(c_deg)
        pos_in = torch.arange(int(c_deg.sum()), device=dev) - torch.repeat_interleave(torch.cumsum(c_deg, 0) - c_deg, c_deg)
        rep_g = vf_f[start[Fc].repeat_interleave(c_deg) + pos_in]
        key = torch.unique(rep_f * nf + rep_g)
        del rep_f, rep_g, pos_in, c_deg, Fc
        ff_len[a_:b_] = torch.bincount(torch.div(key, nf, rounding_mode="floor") - a_, minlength=b_ - a_)
        pg_parts.append((key % nf).int())
        del key
        a_ = b_
    pg = torch.cat(pg_parts)
    del pg_parts, raw
    ff_end = torch.cumsum(ff_len, 0)
    vf_len = deg[deg > 0]
    used_v = torch.nonzero(deg > 0).squeeze(1)
    vf_end = torch.cumsum(vf_len, 0)

    def chunks(ends, per):
        """[a, b) item ranges with at most `per` pairs each (ends: cumulative pair counts)."""
        out, a0, n_ = [], 0, len(ends)
        while a0 < n_:
            base = int(ends[a0 - 1]) if a0 else 0
            b0 = min(n_, max(a0 + 1, int(torch.searchsorted(ends, base + per, right=True))))
            out.append((a0, b0, base, int(ends[b0 - 1])))
            a0 = b0
        return out
    face_chunks = chunks(ff_end, pairs_per_chunk(64))
    vert_chunks = chunks(vf_end, pairs_per_chunk(120))
    for _ in range(steps):
        N = torch.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]], dim=1).float()
        N = N / N.norm(dim=1, keepdim=True).clamp(min=1e-30)
        for _ in range(normal_iters):
            Nn = torch.empty_like(N)
            for a0, b0, s0, e0 in face_chunks:
                Ng = N[pg[s0:e0]]
                pf = torch.arange(a0, b0, device=dev).repeat_interleave(ff_len[a0:b0])
                cosang = (N[pf] * Ng).sum(1).clamp(1e-4, 1.0)
                w = torch.where(cosang >= sigma, (cosang - sigma) ** 2, 0.0)
                S = torch.segment_reduce(Ng * w[:, None], "sum", lengths=ff_len[a0:b0], axis=0)
                Nn[a0:b0] = S / S.norm(dim=1, keepdim=True).clamp(min=1e-30)
                del Ng, pf, cosang, w, S
            N = Nn
        Nd = N.double()
        for _ in range(fit_iters):
            bc = V[F].mean(1)
            S = torch.empty((len(used_v), 3), dtype=torch.float64, device=dev)
            for a0, b0, s0, e0 in vert_chunks:
                fi = vf_f[s0:e0]
                Nf = Nd[fi]
                d = (Nf * (bc[fi] - V[vf_v[s0:e0]])).sum(1, keepdim=True)
                S[a0:b0] = torch.segment_reduce(Nf * d, "sum", lengths=vf_len[a0:b0], axis=0)
                del fi, Nf, d
            V = V.index_copy(0, used_v, V[used_v] + S / vf_len[:, None].double())
            del bc, S
    out = V.cpu().numpy()
    del V, F, pg, vf_v, vf_f
    torch.cuda.empty_cache()
    return out


def orient_faces(v, f, ref_tree, ref_normals):
    """Flip faces whose normal points against the reference (TSDF) normal at their centroid."""
    fn = face_normals(v, f)
    _, k = ref_tree.query(v[f].mean(1), workers=-1)
    flip = (fn * ref_normals[k]).sum(1) < 0
    f = f.copy()
    f[flip] = f[flip][:, [0, 2, 1]]
    return f, flip.mean()


# ------------------------------------------------------------------- 3-6 chunks (in parallel)
def raw_key(p):
    """Identity of an input vertex across exports: its welded input position (0.01 mm)."""
    return np.round(np.asarray(p, np.float64) * 1e5).astype(np.int64)


def split_chunks(v, f, chunk_size, v_raw, pinned=None):
    """Chunk jobs: a triangle belongs to the chunk of its centroid in the input mesh (v_raw, before
    smoothing: stable where the input did not change). Vertices on chunk borders are marked and
    carry the whole-mesh normal, so both sides of a border shade alike.
    pinned (incremental export): {chunk key: border table of the previous export} of neighbouring
    chunks that are kept; border vertices shared with them take the stored position and normal,
    so the new chunks fit the kept ones exactly. Returns jobs and the number of border vertices
    that had no stored counterpart (input changed right at the border)."""
    vn_global = vertex_normals(v, f)
    keys = np.floor(v_raw[f].mean(1) / chunk_size).astype(np.int64)
    ukeys, inv = np.unique(keys, axis=0, return_inverse=True)
    inv = inv.ravel()
    K = len(ukeys)
    pairs = np.unique(f.ravel() * K + np.repeat(inv, 3))       # (vertex, chunk)
    pv, pc = pairs // K, pairs % K
    shared = np.bincount(pv, minlength=len(v)) > 1
    unmatched = 0
    if pinned:
        from scipy.spatial import cKDTree
        kept = np.array([tuple(int(x) for x in k) in pinned for k in ukeys])
        verts = np.unique(pv[kept[pc]])
        verts = verts[shared[verts]]
        if len(verts):
            tables = [pinned[k] for k in pinned]
            t_raw = np.concatenate([t["raw"] for t in tables])
            t_pos = np.concatenate([t["pos"] for t in tables])
            t_nrm = np.concatenate([t["normal"] for t in tables])
            lut = {tuple(k): i for i, k in enumerate(raw_key(t_raw))}
            idx = np.array([lut.get(tuple(k), -1) for k in raw_key(v_raw[verts])])
            miss = idx < 0
            if miss.any():   # input moved slightly at the border: nearest stored vertex within 2 cm
                d, nn = cKDTree(t_raw).query(v_raw[verts[miss]])
                idx[miss] = np.where(d < 0.02, nn, -1)
                unmatched = int((idx < 0).sum())
            ok = idx >= 0
            v = v.copy()
            v[verts[ok]] = t_pos[idx[ok]]
            vn_global[verts[ok]] = t_nrm[idx[ok]]
    order = np.argsort(inv, kind="stable")
    bounds = np.searchsorted(inv[order], np.arange(K + 1))
    _G.update(v=v, f=f, vraw=v_raw, shared=shared, vn=vn_global.astype(np.float32))  # for the workers
    return [dict(key=tuple(int(k) for k in key), faces=order[bounds[ci]:bounds[ci + 1]])
            for ci, key in enumerate(ukeys)], unmatched


def _chunk_one(job):
    """Simplification with locked borders (border vertices keep their exact positions, so
    neighbouring chunks stay crack-free), normals, UV atlas, texels."""
    import fast_simplification as fs
    from scipy.spatial import cKDTree
    t0 = time.time()
    used, local = np.unique(_G["f"][job["faces"]], return_inverse=True)
    v, f, shared, n_border = _G["v"][used], local.reshape(-1, 3), _G["shared"][used], _G["vn"][used]
    # border vertices keep their positions through the locked simplification: stored so a later
    # incremental export can attach new neighbours exactly
    border = dict(raw=_G["vraw"][used][shared], pos=v[shared], normal=n_border[shared])
    keep, texel_size, min_faces = _G["keep"], _G["texel_size"], _G["min_faces"]
    if len(f) >= min_faces and keep < 1.0:
        v2, f2 = fs.simplify(v.astype(np.float64), f.astype(np.int32), target_reduction=1.0 - keep,
                             agg=7, preserve_border=True)
        v2, f2 = np.asarray(v2, np.float64), np.asarray(f2, np.int64)
    else:
        v2, f2 = v, f
    if len(f2) == 0:
        return None
    used2, local2 = np.unique(f2, return_inverse=True)
    v2, f2 = v2[used2], local2.reshape(-1, 3)
    f2, _ = orient_faces(v2, f2, _G["ref_tree"], _G["ref_normals"])
    vn = vertex_normals(v2, f2)
    d, nn = cKDTree(v).query(v2)
    b = (d < 1e-9) & shared[nn]
    vn[b] = n_border[nn[b]]
    ch = dict(key=job["key"], v=v2, f=f2, n=vn.astype(np.float32), border=border)
    t1 = time.time()
    vmap, idx, uvs, W, H = _unwrap_one((v2, f2, texel_size))
    t2 = time.time()
    ch.update(v=v2[vmap], n=ch["n"][vmap], f=idx, uv=uvs, W=W, H=H)  # uv: xatlas (x / W, y / H)
    ch["texels"] = rasterize_uv(ch)
    ch["cpu"] = (t1 - t0, t2 - t1, time.time() - t2)   # simplify, UV atlas, texels (s)
    return ch


def process_chunks(jobs, keep, texel_size, ref_tree, ref_normals, workers, min_faces=200):
    import multiprocessing as mp
    _G.update(keep=keep, texel_size=texel_size, min_faces=min_faces, ref_tree=ref_tree,
              ref_normals=ref_normals)
    jobs = sorted(jobs, key=lambda j: -len(j["faces"]))  # largest first, so the pool stays busy
    if workers > 1 and len(jobs) > 1:
        with mp.get_context("fork").Pool(min(workers, len(jobs))) as pool:
            chunks = pool.map(_chunk_one, jobs, chunksize=1)
    else:
        chunks = [_chunk_one(j) for j in jobs]
    return sorted((c for c in chunks if c is not None), key=lambda c: c["key"])


# ------------------------------------------------------------------------------------- 6 UV atlas
def _unwrap_one(args):
    import xatlas
    v, f, texel_size = args
    atlas = xatlas.Atlas()
    atlas.add_mesh(v.astype(np.float32), f.astype(np.uint32))
    po = xatlas.PackOptions()
    po.texels_per_unit = 1.0 / texel_size
    po.padding = 2
    po.bilinear = True
    po.blockAlign = True
    atlas.generate(xatlas.ChartOptions(), po)
    vmap, idx, uvs = atlas[0]
    return vmap, idx.astype(np.int64), uvs.astype(np.float32), int(atlas.width), int(atlas.height)


def rasterize_uv(ch):
    """Texels of a chunk: atlas pixel index, face, 3D position, oriented face normal."""
    v, f, W, H = ch["v"], ch["f"], ch["W"], ch["H"]
    P = ch["uv"][f] * np.array([W, H])
    lo = np.floor(P.min(1)).astype(int)
    size = (np.ceil(P.max(1)).astype(int) - lo).max(1)
    fn = face_normals(v, f)
    fn = fn / (np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12)
    pix_l, face_l, bary_l = [], [], []
    bucket = np.minimum(2 ** np.ceil(np.log2(np.maximum(size, 1))).astype(int), 8192)
    for b in np.unique(bucket):
        sel = np.nonzero(bucket == b)[0]
        step = max(1, 2_000_000 // (b + 1) ** 2)
        ox, oy = np.meshgrid(np.arange(b + 1), np.arange(b + 1))
        for s0 in range(0, len(sel), step):
            t = sel[s0:s0 + step]
            px = lo[t, 0][:, None] + ox.ravel()[None] + 0.5
            py = lo[t, 1][:, None] + oy.ravel()[None] + 0.5
            A, B, C = P[t, 0], P[t, 1], P[t, 2]
            den = (B[:, 1:2] - C[:, 1:2]) * (A[:, 0:1] - C[:, 0:1]) + (C[:, 0:1] - B[:, 0:1]) * (A[:, 1:2] - C[:, 1:2])
            den = np.where(np.abs(den) < 1e-12, 1e-12, den)
            l1 = ((B[:, 1:2] - C[:, 1:2]) * (px - C[:, 0:1]) + (C[:, 0:1] - B[:, 0:1]) * (py - C[:, 1:2])) / den
            l2 = ((C[:, 1:2] - A[:, 1:2]) * (px - C[:, 0:1]) + (A[:, 0:1] - C[:, 0:1]) * (py - C[:, 1:2])) / den
            l3 = 1 - l1 - l2
            ins = (l1 >= -1e-4) & (l2 >= -1e-4) & (l3 >= -1e-4)
            ti, pi = np.nonzero(ins)
            x, y = px[ti, pi].astype(int), py[ti, pi].astype(int)
            ok = (x >= 0) & (x < W) & (y >= 0) & (y < H)
            pix_l.append(y[ok] * W + x[ok])
            face_l.append(t[ti[ok]])
            bary_l.append(np.stack([l1[ti, pi][ok], l2[ti, pi][ok], l3[ti, pi][ok]], 1))
    pix, face, bary = np.concatenate(pix_l), np.concatenate(face_l), np.concatenate(bary_l)
    pix, first = np.unique(pix, return_index=True)
    face, bary = face[first], bary[first]
    pos = (bary[:, :1] * v[f[face, 0]] + bary[:, 1:2] * v[f[face, 1]] + bary[:, 2:] * v[f[face, 2]])
    return pix, pos.astype(np.float32), fn[face].astype(np.float32)


# ---------------------------------------------------------------------------- cameras, keyframes
class KeyframeSource:
    """Color keyframes from a directory (nvblox keyframe format) or from a stream ("-": stdin, as
    written by KeyframeRecorder.stream: no file system involved)."""

    def __init__(self, spec):
        self.directory = None if spec == "-" else spec
        self.blobs, self.masks = {}, {}
        if self.directory:
            rows = list(csv.DictReader(open(os.path.join(spec, "keyframes.csv"))))
        else:
            stream = sys.stdin.buffer
            head = json.loads(stream.readline())
            rows = [dict(zip(head["header"], r)) for r in head["rows"]]
            for r, size in zip(rows, head["sizes"]):
                self.blobs[r["image_file"]] = stream.read(size)
            for name, size in head["masks"].items():
                self.masks[name] = stream.read(size)
        self.rows = [r for r in rows if r.get("modality", "color") == "color"]

    def _decode(self, data, flags):
        import cv2
        return None if data is None else cv2.imdecode(np.frombuffer(data, np.uint8), flags)

    def image(self, r):
        import cv2
        if self.directory:
            return cv2.imread(os.path.join(self.directory, r["image_file"]))
        return self._decode(self.blobs.get(r["image_file"]), cv2.IMREAD_COLOR)

    def mask(self, r):
        import cv2
        name = r.get("mask_file") or ""
        if not name:
            return None
        if self.directory:
            return cv2.imread(os.path.join(self.directory, name), cv2.IMREAD_GRAYSCALE)
        return self._decode(self.masks.get(name), cv2.IMREAD_GRAYSCALE)


def kf_pose(r):
    R = np.array([[float(r[f"r{i}{j}"]) for j in range(3)] for i in range(3)])
    t = np.array([float(r[k]) for k in ("tx", "ty", "tz")])
    return R, t


def kf_camera(r, scale=1.0):
    model = (r.get("model") or "pinhole").strip() or "pinhole"
    p = dict(model=model, fx=float(r["fu"]) * scale, fy=float(r["fv"]) * scale,
             cx=(float(r["cu"]) + 0.5) * scale - 0.5, cy=(float(r["cv"]) + 0.5) * scale - 0.5,
             W=int(round(int(r["width"]) * scale)), H=int(round(int(r["height"]) * scale)))
    if model == "double_sphere":
        p.update(xi=float(r["xi"]), alpha=float(r["alpha"]))
    return p


def project(cam, pc, xp=np):
    """Camera-frame points -> pixel u, v, valid, range (works with numpy and torch)."""
    x, y, z = pc[:, 0], pc[:, 1], pc[:, 2]
    d1 = xp.sqrt(x * x + y * y + z * z)
    if cam["model"] == "double_sphere":
        xi, a = cam["xi"], cam["alpha"]
        k = xi * d1 + z
        d2 = xp.sqrt(x * x + y * y + k * k)
        w1 = a / (1 - a) if a <= 0.5 else (1 - a) / a
        w2 = (w1 + xi) / np.sqrt(2 * w1 * xi + xi * xi + 1)
        den = a * d2 + (1 - a) * k
        valid = z > -w2 * d1
    else:
        den = z
        valid = z > 1e-3
    den = xp.where(valid, den, xp.ones_like(den))
    return cam["fx"] * x / den + cam["cx"], cam["fy"] * y / den + cam["cy"], valid, d1


# ------------------------------------------------------------------------------- depth buffers
def _depth_worker_init(mesh_npz):
    global _DV, _DF
    d = np.load(mesh_npz)
    _DV, _DF = d["v"], d["f"]


def _depth_one(args):
    r, out_path, max_dist = args
    R, t = kf_pose(r)
    cam = kf_camera(r, 0.5)
    W, H = cam["W"], cam["H"]
    near = np.linalg.norm(_DV - t, axis=1) < max_dist + 10
    f = _DF[near[_DF].all(1)]
    u, w, ok, rng = project(cam, (_DV - t) @ R)
    P = np.stack([u, w], 1)[f]
    z = rng[f].mean(1)
    good = ok[f].all(1)
    lo = np.floor(P.min(1)).astype(int)
    hi = np.ceil(P.max(1)).astype(int)
    size = (hi - lo).max(1)
    good &= (hi[:, 0] >= 0) & (lo[:, 0] < W) & (hi[:, 1] >= 0) & (lo[:, 1] < H) & (size < 256)
    zbuf = np.full(W * H, np.inf, np.float32)
    idx = np.nonzero(good)[0]
    bucket = np.minimum(2 ** np.ceil(np.log2(np.maximum(size[idx], 1))).astype(int), 256)
    for b in np.unique(bucket):
        sel = idx[bucket == b]
        ox, oy = np.meshgrid(np.arange(b + 1), np.arange(b + 1))
        step = max(1, 3_000_000 // (b + 1) ** 2)
        for s0 in range(0, len(sel), step):
            t_ = sel[s0:s0 + step]
            px = lo[t_, 0][:, None] + ox.ravel()[None] + 0.5
            py = lo[t_, 1][:, None] + oy.ravel()[None] + 0.5
            A, B, C = P[t_, 0], P[t_, 1], P[t_, 2]

            def edge(p0, p1):
                return (p1[:, 0:1] - p0[:, 0:1]) * (py - p0[:, 1:2]) - (p1[:, 1:2] - p0[:, 1:2]) * (px - p0[:, 0:1])
            e0, e1, e2 = edge(B, C), edge(C, A), edge(A, B)
            ins = ((e0 >= 0) & (e1 >= 0) & (e2 >= 0)) | ((e0 <= 0) & (e1 <= 0) & (e2 <= 0))
            ti, pi = np.nonzero(ins)
            xs, ys = px[ti, pi].astype(int), py[ti, pi].astype(int)
            m = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
            np.minimum.at(zbuf, ys[m] * W + xs[m], z[t_[ti[m]]].astype(np.float32))
    np.save(out_path, zbuf.reshape(H, W).astype(np.float16))
    return r["id"]


def depth_buffers(chunks, keyframes, work, workers, max_dist):
    from multiprocessing import Pool
    os.makedirs(f"{work}/depth", exist_ok=True)
    offs = np.cumsum([0] + [len(c["v"]) for c in chunks])
    V = np.concatenate([c["v"] for c in chunks])
    F = np.concatenate([c["f"] + o for c, o in zip(chunks, offs[:-1])])
    np.savez(f"{work}/depth_mesh.npz", v=V, f=F)
    jobs = [(r, f"{work}/depth/{r['id']}.npy", max_dist) for r in keyframes]
    with Pool(workers, initializer=_depth_worker_init, initargs=(f"{work}/depth_mesh.npz",)) as pool:
        for i, _ in enumerate(pool.imap_unordered(_depth_one, jobs)):
            if i % 50 == 0:
                progress("depth", done=i + 1, of=len(jobs))


# ------------------------------------------------------------------------------------- 7 bake
def bake(pos, nrm, keyframes, source, work, gpu_gb, max_angle=75.0, max_dist=30.0, exponent=8.0,
         consensus_sigma=30.0, depth_mode="gpu", load_threads=4, groups=None, n_color=None):
    """depth_mode gpu: the occlusion depth of every keyframe is splatted from the texels on the GPU
    (half resolution, nearest texel per pixel, holes filled from the 5x5 neighbourhood); cpu: depth
    buffers rasterized from the mesh beforehand (depth_buffers, slower).
    groups: texel counts of consecutive groups (the chunks); a keyframe only processes the groups
    whose bounding box is within max_dist of the camera.
    n_color: only the first n_color texels are colored, the rest only occlude (unchanged chunks
    in an incremental export); groups must not straddle n_color."""
    import cv2
    import torch
    dev = "cuda"
    budget = gpu_budget(gpu_gb)
    n = len(pos)
    n_color = n if n_color is None else n_color
    # memory: per texel position + normal (24 bytes), per colored texel accumulator, weight and the
    # consensus reference (28 bytes), per keyframe the candidate texel indices (8 bytes per texel) and the
    # image (float) + border map + depth (~20 bytes per pixel); of the rest 30 % for the working chunk
    # (~160 bytes per texel of a chunk), 45 % for the caches (depth maps, border maps, first-pass
    # samples), 25 % headroom
    px = max((int(r["width"]) * int(r["height"]) for r in keyframes), default=0)
    fixed = 24 * n + 28 * n_color + 8 * n + 20 * px + torch.cuda.memory_allocated()
    spare = budget - fixed
    if spare < 0.3 * budget:
        raise RuntimeError(f"bake: {n} texels need ~{fixed / 2**30:.2f} GB of fixed GPU memory, too much for "
                           f"--gpu_gb {gpu_gb} (at least {fixed / 0.7 / 2**30:.1f} GB); raise --gpu_gb or --texel_size")
    pos_t = torch.from_numpy(pos).to(dev)
    nrm_t = torch.from_numpy(nrm).to(dev)
    cos_max = float(np.cos(np.radians(max_angle)))
    CH = int(min(4_000_000, max(250_000, 0.3 * spare / 160)))
    if groups is None:
        groups = [n]
    offs = np.cumsum([0] + list(groups))
    gbox = np.array([[pos[a:b].min(0), pos[a:b].max(0)] if b > a else [[np.inf] * 3, [np.inf] * 3]
                     for a, b in zip(offs[:-1], offs[1:])])        # (groups, 2, 3)
    stats = dict(texels=0)

    corners = np.stack([np.where(np.array([(i >> b) & 1 for b in range(3)], bool), gbox[:, 1], gbox[:, 0])
                        for i in range(8)], 1)                       # (groups, 8, 3)

    def spans(r, R, t):
        """Texel index ranges [s, e) of the groups that keyframe r can see: within max_dist and
        not entirely behind the camera (the invisible region of a pinhole / double sphere camera
        is a convex cone, so a box whose 8 corners are in it is invisible); merged, at most CH."""
        d = np.linalg.norm(np.maximum(np.maximum(gbox[:, 0] - t, t - gbox[:, 1]), 0), axis=1)
        pc = (corners - t) @ R
        cam = kf_camera(r)
        _, _, valid, _ = project(cam, pc.reshape(-1, 3))
        seen = (d < max_dist) & valid.reshape(-1, 8).any(1)
        color = seen & (offs[:-1] < n_color)
        if n_color < n and color.any():
            # occluder-only groups matter only between the camera and the colored groups: keep
            # those overlapping the box around the camera and the visible colored groups (+1 m)
            lo = np.minimum(gbox[color, 0].min(0), t) - 1.0
            hi = np.maximum(gbox[color, 1].max(0), t) + 1.0
            seen = color | (seen & (gbox[:, 0] <= hi).all(1) & (gbox[:, 1] >= lo).all(1))
        out = []
        for g in np.nonzero(seen)[0]:
            a, b = int(offs[g]), int(offs[g + 1])
            if out and out[-1][1] == a and b - out[-1][0] <= CH:
                out[-1][1] = b
            else:
                out.append([a, b])
        res = []
        for a, b in out:
            res += [(x, min(x + CH, b)) for x in range(a, b, CH)]
        return res

    depth_cache = {}        # keyframe id -> splatted depth (float16, GPU), reused by the consensus pass
    border_cache = {}       # mask file -> distance to the masked region (static masks repeat)
    depth_bytes = [0]
    depth_budget = min(0.6e9, 0.15 * spare)    # bytes of cached depth maps on the GPU
    border_budget = min(0.75e9, 0.1 * spare)   # bytes of cached border distance maps
    border_bytes = [0]

    def splat_depth(cam, Rt, tt, sp):
        Wf, Hf = cam["W"], cam["H"]
        Hd, Wd = (Hf + 1) // 2, (Wf + 1) // 2
        zb = torch.full((Hd * Wd + 1,), float("inf"), device=dev)   # last: dummy for invalid texels
        for s0, e0 in sp:
            u, w, ok, rng = project(cam, (pos_t[s0:e0] - tt) @ Rt, xp=torch)
            ok &= (u >= 0) & (u < Wf) & (w >= 0) & (w < Hf) & (rng > 0.1)
            idx = (w * Hd / Hf).long().clamp(0, Hd - 1) * Wd + (u * Wd / Wf).long().clamp(0, Wd - 1)
            zb.scatter_reduce_(0, torch.where(ok, idx, Hd * Wd), rng, reduce="amin")
        zb = zb[:-1].view(1, 1, Hd, Wd)
        # holes between sparse texels (close to the camera): the nearest neighbour depth
        filled = -torch.nn.functional.max_pool2d(-zb, 5, stride=1, padding=2)
        zb = torch.where(torch.isinf(zb), filled, zb)
        return zb[0, 0]

    def load(r):
        """Decoded image + mask of a keyframe (runs in a thread: cv2 releases the GIL)."""
        cam = kf_camera(r)
        Wf, Hf = cam["W"], cam["H"]
        img = source.image(r)
        if img is None:
            return None
        if img.shape[0] != Hf or img.shape[1] != Wf:
            img = cv2.resize(img, (Wf, Hf), interpolation=cv2.INTER_AREA)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mask = source.mask(r)
        if mask is not None and (mask.shape[0] != Hf or mask.shape[1] != Wf):
            mask = cv2.resize(mask, (Wf, Hf), interpolation=cv2.INTER_NEAREST)
        # distance to the masked region, cached by mask content (static masks repeat, also
        # when nvblox stores a file per keyframe)
        mkey = (hashlib.sha1(mask.tobytes()).hexdigest() if mask is not None else "", Hf, Wf)
        return torch.from_numpy(img).pin_memory(), mask, mkey

    def loaded(ks):
        """(k, keyframe, decoded data) for the keyframe indices ks, decoded ahead in threads."""
        from collections import deque
        from concurrent.futures import ThreadPoolExecutor
        ahead = 8
        with ThreadPoolExecutor(load_threads) as ex:
            q = deque((k, ex.submit(load, keyframes[k])) for k in ks[:ahead])
            nxt = ahead
            while q:
                k, fut = q.popleft()
                if nxt < len(ks):
                    q.append((ks[nxt], ex.submit(load, keyframes[ks[nxt]])))
                    nxt += 1
                yield k, keyframes[k], fut.result()

    poses = [kf_pose(r) for r in keyframes]
    # keyframes that see none of the colored groups contribute nothing: skip them before decoding
    # (incremental exports color a few chunks, the rest only occludes)
    sp_kf = [spans(r, R, t) for r, (R, t) in zip(keyframes, poses)]
    use = [i for i, sp in enumerate(sp_kf) if any(s_ < n_color for s_, _ in sp)]
    if len(use) < len(keyframes):
        progress("bake_keyframes", keyframes_used=len(use), keyframes_total=len(keyframes))
        keyframes, poses, sp_kf = ([x[i] for i in use] for x in (keyframes, poses, sp_kf))
    if not keyframes:
        return np.full((n_color, 3), -1.0, np.float32)
    pt = torch.tensor(np.array([np.concatenate([R.ravel(), t]) for R, t in poses]), dtype=torch.float32, device=dev)
    poses_t = [(row[:9].view(3, 3), row[9:]) for row in pt]

    # samples of the first pass (texel index, color, weight per keyframe) are kept on the GPU up to
    # sample_budget, so the consensus pass reweights them without decoding the images again
    # (bit-identical to recomputing them); keyframes beyond the budget are decoded again
    samples = {}
    sample_bytes = [0]
    sample_budget = min(0.25 * gpu_gb * 2**30, 0.2 * spare) if consensus_sigma > 0 else 0

    def add(acc, wsum, gi, col, wgt, ref):
        if ref is not None:
            dist = ((col - ref[gi]) ** 2).mean(1).sqrt()
            cons = torch.exp(-0.5 * (dist / consensus_sigma) ** 2).clamp(min=1e-4)
            wgt = torch.where(torch.isnan(dist), wgt, wgt * cons)
        # every texel occurs once per keyframe: index_put is a plain (deterministic) add
        acc[gi] += col * wgt[:, None]
        wsum[gi] += wgt

    def accumulate(ref):
        acc = torch.zeros((n_color, 3), device=dev)
        wsum = torch.zeros(n_color, device=dev)
        ks = list(range(len(keyframes)))
        if ref is not None:
            for k in ks:
                for gi, col, wgt in samples.get(k, ()):
                    add(acc, wsum, gi, col, wgt, ref)
            ks = [k for k in ks if k not in samples]
            stats["cached_keyframes"] = len(samples)
            samples.clear()
            if ks:
                progress("bake", pass_="consensus", done=0, of=len(keyframes), decoding=len(ks))
        for k, r, data in loaded(ks):
            if ref is None:
                samples[k] = []          # nothing to add in the consensus pass unless filled below
            if data is None:
                continue
            img, mask, mkey = data
            R, t = poses[k]
            Rt, tt = poses_t[k]
            cam = kf_camera(r)
            Wf, Hf = cam["W"], cam["H"]
            sp = sp_kf[k]
            if not sp:
                continue
            stats["texels"] += sum(e - s_ for s_, e in sp)
            img_t = img.to(dev, non_blocking=True).permute(2, 0, 1)[None].float()
            bd_t = border_cache.get(mkey)
            if bd_t is None:
                valid = (mask > 0) if mask is not None else np.ones((Hf, Wf), bool)
                bd_t = torch.from_numpy(cv2.distanceTransform(valid.astype(np.uint8), cv2.DIST_L2, 5)).to(dev)
                if border_bytes[0] + bd_t.numel() * 4 <= border_budget:
                    border_cache[mkey] = bd_t
                    border_bytes[0] += bd_t.numel() * 4
            if depth_mode == "gpu":
                # depth is always rounded to float16 (as cached; 1.6 cm at 30 m, far below the occlusion
                # tolerance), so the result does not depend on which keyframes fit into the cache (--gpu_gb)
                zb = depth_cache.get(r["id"])
                if zb is None:
                    zb = splat_depth(cam, Rt, tt, sp).half()
                    if depth_bytes[0] + zb.numel() * 2 <= depth_budget:
                        depth_cache[r["id"]] = zb
                        depth_bytes[0] += zb.numel() * 2
                zb = zb.float()
            else:
                zb = torch.from_numpy(np.load(f"{work}/depth/{r['id']}.npy").astype(np.float32)).to(dev)
            Hd, Wd = zb.shape
            border_w = 0.1 * min(Wf, Hf)
            pixel_angle = (Wf / Wd) / cam["fx"]
            # 1. cheap test on all texels of the visible chunks; 2. one compaction (one GPU sync
            # per keyframe); 3. the rest on the candidates only
            cand = []
            for s0, e0 in [(s_, min(e, n_color)) for s_, e in sp if s_ < n_color]:
                p = pos_t[s0:e0]
                u, w, ok, rng = project(cam, (p - tt) @ Rt, xp=torch)
                ok &= (u >= 0) & (u < Wf - 1) & (w >= 0) & (w < Hf - 1) & (rng < max_dist) & (rng > 0.2)
                ok &= (nrm_t[s0:e0] * (tt - p)).sum(1) >= cos_max * rng
                cand.append(torch.nonzero(ok).squeeze(1) + s0)
            if not cand:
                continue
            idx = torch.cat(cand) if len(cand) > 1 else cand[0]
            if len(idx) == 0:
                continue
            keep = ref is None and sample_bytes[0] + len(idx) * 20 <= sample_budget
            if keep:
                sample_bytes[0] += len(idx) * 20
            elif ref is None:
                del samples[k]           # decoded again in the consensus pass
            for c0 in range(0, len(idx), CH):
                gi = idx[c0:c0 + CH]
                p = pos_t[gi]
                u, w, _, rng = project(cam, (p - tt) @ Rt, xp=torch)
                cosang = (nrm_t[gi] * (tt - p)).sum(1) / rng
                zd = zb[(w * Hd / Hf).long().clamp(0, Hd - 1), (u * Wd / Wf).long().clamp(0, Wd - 1)]
                bdist = bd_t[w.long(), u.long()]
                tol = 0.05 + 0.01 * rng
                if depth_mode == "gpu":
                    # a splatted pixel holds the nearest texel of its footprint: on surfaces seen at
                    # a grazing angle the depth varies by about r * pixel angle / cos within one
                    # pixel, which must not count as occlusion
                    tol = tol + 1.5 * rng * pixel_angle / cosang.clamp(min=0.25)
                ok = (rng <= zd + tol) & (bdist > 0)
                border = torch.minimum(torch.minimum(torch.minimum(u, Wf - u), torch.minimum(w, Hf - w)), bdist)
                q = cosang * (border / border_w).clamp(max=1.0) / rng.clamp(min=1.0)
                grid = torch.stack([u / (Wf - 1) * 2 - 1, w / (Hf - 1) * 2 - 1], 1)[None, None]
                col = torch.nn.functional.grid_sample(img_t, grid, mode="bilinear", align_corners=True)[0, :, 0].T
                ok &= ~(col >= 250).all(1)
                wgt = torch.where(ok, q ** exponent, 0.0)
                add(acc, wsum, gi, col, wgt, ref)
                if keep:
                    samples[k].append((gi, col, wgt))
            if k % 50 == 0:
                progress("bake", pass_="consensus" if ref is not None else "first", done=k + 1,
                         of=len(keyframes), gpu_mib=int(torch.cuda.max_memory_allocated() / 2**20))
        return acc, wsum

    acc, wsum = accumulate(None)
    if consensus_sigma > 0:
        ref = torch.where((wsum > 0)[:, None], acc / wsum.clamp(min=1e-30)[:, None],
                          torch.full_like(acc, float("nan")))
        del acc, wsum
        acc, wsum = accumulate(ref)
    progress("bake_stats", texel_views=stats["texels"], texel_views_max=n * len(keyframes) * (2 if consensus_sigma > 0 else 1),
             colored_texels=n_color, occluder_texels=n - n_color,
             consensus_from_cache=stats.get("cached_keyframes", 0))
    rgb = torch.where((wsum > 0)[:, None], acc / wsum.clamp(min=1e-30)[:, None], torch.full_like(acc, -1.0))
    out = rgb.cpu().numpy()
    del pos_t, nrm_t, acc, wsum, rgb
    torch.cuda.empty_cache()
    return out


# ------------------------------------------------------------------------ incremental export
# An export can start from the previous one (--previous): only chunks whose input mesh changed
# are rebuilt (with their neighbours as context, borders pinned to the kept neighbours), chunks
# seen by new / removed keyframes are re-textured on their stored geometry, all others are taken
# over unchanged (same files, same version). Every export stores what the next one needs in
# <out>/cache: the welded input mesh, the keyframe list, the parameters, and per chunk its border
# vertices (input position -> output position, normal).
CACHE_VERSION = 1
PARAM_KEYS = ("chunk_size", "keep", "texel_size", "smoothing_steps", "smoothing", "min_component",
              "margin", "jpeg_quality", "depth", "frame_id")


def load_previous(directory, params):
    try:
        state = json.load(open(f"{directory}/cache/state.json"))
        index = json.load(open(f"{directory}/index.json"))
        raw = np.load(f"{directory}/cache/raw.npz")
    except (OSError, ValueError) as e:
        return None, f"no usable previous export ({type(e).__name__})"
    if state.get("version") != CACHE_VERSION:
        return None, "previous export has an older cache format"
    diff = [k for k in params if state["params"].get(k) != params[k]]
    if diff:
        return None, "parameters changed: " + ", ".join(diff)
    return dict(dir=directory, state=state, v=raw["v"].astype(np.float64), f=raw["f"].astype(np.int64),
                chunks={tuple(c["key"]): c for c in index["chunks"]}), ""


def geometry_changes(v, f, pv, pf, chunk_size, margin, tol, min_vertices):
    """Chunks whose input mesh changed: vertices further than tol from every vertex of the other
    mesh (new, moved or removed surface), counted for every chunk whose cell, grown by margin,
    contains them. nvblox keeps re-integrating, so surfaces in sensor range move by small amounts
    all the time; tol, the density filter and min_vertices keep that from marking everything."""
    from scipy.spatial import cKDTree
    a, b = v[np.unique(f)], pv[np.unique(pf)]
    da, _ = cKDTree(b).query(a, distance_upper_bound=2 * tol, workers=-1)
    db, _ = cKDTree(a).query(b, distance_upper_bound=2 * tol, workers=-1)
    pts = np.concatenate([a[da > tol], b[db > tol]])
    # real changes are dense surface patches; single vertices that jump (a weld cluster of
    # near-duplicate vertices that splits or joins moves its representative by a few cm) are not
    if len(pts):
        pts = pts[cKDTree(pts).query_ball_point(pts, r=0.1, return_length=True, workers=-1) > 3]
    if len(pts) == 0:
        return set(), 0
    lo = np.floor((pts - margin) / chunk_size).astype(np.int64)
    hi = np.floor((pts + margin) / chunk_size).astype(np.int64)
    pairs = []
    for c in range(8):
        k = np.where(np.array([(c >> i) & 1 for i in range(3)], bool), hi, lo)
        pairs.append(np.concatenate([np.arange(len(pts))[:, None], k], 1))
    pairs = np.unique(np.concatenate(pairs), axis=0)          # (point, chunk) once
    keys, counts = np.unique(pairs[:, 1:], axis=0, return_counts=True)
    return {tuple(int(x) for x in k) for k, n in zip(keys, counts) if n > min_vertices}, len(pts)


def kf_identity(r):
    return "|".join(str(r.get(k, "")) for k in ("frame_id", "stamp_ns", "image_file", "tx", "ty", "tz",
                                                  "r00", "r01", "r02", "r10", "r11", "r12", "r20", "r21", "r22"))


def texture_changes(rows, boxes, max_dist):
    """Chunks (boxes: key -> [min, max]) that one of the keyframes `rows` can see within max_dist
    (not entirely behind the camera)."""
    if not rows or not boxes:
        return set()
    keys = list(boxes)
    B = np.array([boxes[k] for k in keys], np.float64)            # (n, 2, 3)
    corners = np.stack([np.where(np.array([(i >> b) & 1 for b in range(3)], bool), B[:, 1], B[:, 0])
                        for i in range(8)], 1)
    hit = np.zeros(len(keys), bool)
    for r in rows:
        R, t = kf_pose(r)
        d = np.linalg.norm(np.maximum(np.maximum(B[:, 0] - t, t - B[:, 1]), 0), axis=1)
        _, _, valid, _ = project(kf_camera(r), ((corners - t) @ R).reshape(-1, 3))
        hit |= (d < max_dist) & valid.reshape(-1, 8).any(1)
    return {keys[i] for i in np.nonzero(hit)[0]}


def _raster_stored(args):
    path, W, H = args
    z = np.load(path)
    return rasterize_uv(dict(v=z["positions"].astype(np.float64), f=z["triangles"].astype(np.int64),
                             uv=z["uvs"], W=W, H=H))


def unchanged_input(a, params, mesh_sha, keyframes):
    """Same mesh file (byte-identical, e.g. nvblox idle after the mission) and the same keyframes
    as the previous export: take the previous export over as it is (no weld, no comparison)."""
    try:
        state = json.load(open(f"{a.previous}/cache/state.json"))
        index = json.load(open(f"{a.previous}/index.json"))
    except (OSError, ValueError):
        return False
    if (state.get("version") != CACHE_VERSION or state.get("mesh_sha") != mesh_sha
            or any(state["params"].get(k) != params[k] for k in params)
            or sorted(map(kf_identity, keyframes)) != sorted(map(kf_identity, state["keyframes"]))):
        return False
    progress("plan", export="incremental", reason="input unchanged", rebuild=0, retexture=0,
             reuse=len(index["chunks"]), removed=0, changed_vertices=0, keyframes_changed=0)
    os.makedirs(f"{a.out}/cache", exist_ok=True)
    for sub in ("chunks", "cache"):
        for name in os.listdir(f"{a.previous}/{sub}"):
            link_or_copy(f"{a.previous}/{sub}/{name}", f"{a.out}/{sub}/{name}")
    if os.path.exists(f"{a.previous}/mesh.glb") and a.glb:
        link_or_copy(f"{a.previous}/mesh.glb", f"{a.out}/mesh.glb")
    link_or_copy(f"{a.previous}/index.json", f"{a.out}/index.json")
    progress("written", chunks=len(index["chunks"]),
             megabytes=round(sum(c["jpeg_bytes"] for c in index["chunks"]) / 1e6, 1))
    return True


def link_or_copy(src, dst):
    import shutil
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


# ------------------------------------------------------------------------------------ 8 output
def assemble_texture(ch, pix, rgb, fallback):
    import cv2
    W, H = ch["W"], ch["H"]
    tex = np.zeros((H * W, 3), np.float32)
    have = np.zeros(H * W, np.uint8)
    colored = rgb[:, 0] >= 0
    tex[pix] = np.where(colored[:, None], rgb, fallback.astype(np.float32))
    have[pix] = 1
    tex, have = tex.reshape(H, W, 3), have.reshape(H, W)
    k = np.ones((3, 3), np.uint8)
    for _ in range(4):  # grow the charts into the padding (bilinear filtering, mipmaps)
        dil = cv2.dilate(tex, k)
        hd = cv2.dilate(have, k)
        grow = (have == 0) & (hd > 0)
        tex[grow] = dil[grow]
        have = np.maximum(have, hd)
    return np.clip(tex, 0, 255).round().astype(np.uint8)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mesh", required=True, help="nvblox mesh PLY (ros2_mesh.ply / save_ply)")
    ap.add_argument("--keyframes", required=True,
                    help="keyframe directory (keyframes.csv), or - to read them from stdin")
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunk_size", type=float, default=8.0)
    ap.add_argument("--keep", type=float, default=0.1, help="fraction of the triangles to keep")
    ap.add_argument("--texel_size", type=float, default=0.02, help="m per texel")
    ap.add_argument("--smoothing_steps", type=int, default=3)
    ap.add_argument("--smoothing", choices=["gpu", "meshlab"], default="gpu",
                    help="two-step smoothing on the GPU (torch, ~10x faster, smoother) or with MeshLab")
    ap.add_argument("--min_component", type=float, default=0.25, help="m; smaller fragments are dropped")
    ap.add_argument("--jpeg_quality", type=int, default=85)
    ap.add_argument("--gpu_gb", type=float, default=3.0, help="GPU memory cap (torch) of the smoothing and the bake")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--depth", choices=["gpu", "cpu"], default="gpu",
                    help="occlusion depth: splatted from the texels on the GPU (fast) or rasterized "
                         "from the mesh on the CPU")
    ap.add_argument("--mode", choices=["global", "chunked"], default="global",
                    help="cleanup of the whole mesh at once (one core) or per chunk with --margin m "
                         "of overlap in --workers processes (faster, same result)")
    ap.add_argument("--margin", type=float, default=0.5, help="m of neighbouring mesh in chunked mode")
    ap.add_argument("--previous", default="",
                    help="previous export directory: rebuild only what changed since (incremental)")
    ap.add_argument("--change_tolerance", type=float, default=0.02,
                    help="incremental: m an input vertex may move before it counts as changed")
    ap.add_argument("--change_min_vertices", type=int, default=20,
                    help="incremental: a chunk is rebuilt when more changed vertices are in or near it")
    ap.add_argument("--change_margin", type=float, default=1.0,
                    help="incremental: changes up to this far outside a chunk count for it (m)")
    ap.add_argument("--update_distance", type=float, default=15.0,
                    help="incremental: kept chunks are re-textured when a new / removed keyframe sees "
                         "them within this distance (m)")
    ap.add_argument("--glb", action="store_true", help="also write mesh.glb of the whole map")
    ap.add_argument("--frame_id", default="", help="frame of the mesh (nvblox global_frame), stored in index.json")
    a = ap.parse_args(argv)

    import cv2
    from scipy.spatial import cKDTree
    os.makedirs(f"{a.out}/chunks", exist_ok=True)
    work = f"{a.out}/work"
    os.makedirs(work, exist_ok=True)

    source = KeyframeSource(a.keyframes)
    keyframes = source.rows
    progress("keyframes", count=len(keyframes), source="stdin" if a.keyframes == "-" else a.keyframes,
             with_mask=sum(1 for r in keyframes if r.get("mask_file")),
             own_masks=sum(1 for r in keyframes if (r.get("mask_file") or "").startswith("masks/kf_")))
    if not keyframes:
        raise SystemExit("no color keyframes")
    params = {k: getattr(a, k) for k in PARAM_KEYS}
    h = hashlib.sha1()
    with open(a.mesh, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 24), b""):
            h.update(block)
    mesh_sha = h.hexdigest()
    if a.previous and a.depth != "cpu" and unchanged_input(a, params, mesh_sha, keyframes):
        progress("done")
        return
    v0, c0, n0, f0 = read_ply(a.mesh)
    progress("loaded", vertices=len(v0), triangles=len(f0))
    if n0 is None:
        n0 = vertex_normals(v0, f0)
    n0 = n0 / (np.linalg.norm(n0, axis=1, keepdims=True) + 1e-12)
    ref_tree = cKDTree(v0)
    c0 = c0 if c0 is not None else np.full((len(v0), 3), 180, np.uint8)
    vw, fw, _ = weld(v0, f0, tree=ref_tree)
    all_keys = {tuple(int(x) for x in k)
                for k in np.unique(np.floor(vw[fw].mean(1) / a.chunk_size).astype(np.int64), axis=0)}

    # ---- what to (re)build
    prev, why = load_previous(a.previous, params) if a.previous else (None, "no previous export")
    if prev and a.depth == "cpu":
        prev, why = None, "--depth cpu has no occluders of kept chunks"
    if prev:
        geo, n_changed = geometry_changes(vw, fw, prev["v"], prev["f"], a.chunk_size, a.change_margin,
                                          a.change_tolerance, a.change_min_vertices)
        known = set(prev["chunks"]) | {tuple(k) for k in prev["state"].get("empty", [])}
        build = (geo | (all_keys - known)) & all_keys
        kept = (all_keys & set(prev["chunks"])) - build
        cur = {kf_identity(r): r for r in keyframes}
        old = {kf_identity(r): r for r in prev["state"]["keyframes"]}
        kf_changed = [cur[k] for k in cur.keys() - old.keys()] + [old[k] for k in old.keys() - cur.keys()]
        retex = texture_changes(kf_changed, {k: prev["chunks"][k]["bbox"] for k in kept}, a.update_distance)
        progress("plan", export="incremental", rebuild=len(build), retexture=len(retex),
                 reuse=len(kept - retex), removed=len(set(prev["chunks"]) - all_keys),
                 changed_vertices=n_changed, keyframes_changed=len(kf_changed))
    else:
        build, kept, retex = all_keys, set(), set()
        progress("plan", export="full", reason=why, rebuild=len(build))
    reuse = kept - retex

    # ---- geometry of the chunks to build (with their neighbours as context when incremental)
    new_chunks, unmatched = [], 0
    if build:
        ctx = None
        if prev:
            ctx = {(k[0] + dx, k[1] + dy, k[2] + dz) for k in build
                   for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)} & all_keys
        if prev or a.mode == "chunked":
            v, f = cleanup_chunked(vw, fw, a.chunk_size, a.margin, a.min_component, a.workers, keys=ctx)
        else:
            v, f, ms = cleanup_global(vw, fw, a.min_component)
        progress("cleaned", vertices=len(v), triangles=len(f), chunks=len(ctx) if ctx else len(all_keys))
        v_raw = v
        if a.smoothing_steps > 0:
            if a.smoothing == "gpu":
                v = gpu_step("smoothing", a.gpu_gb, smooth_two_step_gpu, v, f, a.smoothing_steps, gpu_gb=a.gpu_gb)
            else:
                if prev or a.mode == "chunked":
                    import pymeshlab as ml
                    ms = ml.MeshSet()
                    ms.add_mesh(ml.Mesh(vertex_matrix=v, face_matrix=f.astype(np.int32)))
                ms.apply_coord_two_steps_smoothing(stepsmoothnum=a.smoothing_steps, normalthr=60,
                                                   stepnormalnum=20, stepfitnum=20)
                v = ms.current_mesh().vertex_matrix().copy()
            progress("smoothed", method=a.smoothing)
        f, flipped = orient_faces(v, f, ref_tree, n0)
        pinned = {}
        for k in (ctx or set()) - build:
            try:
                z = np.load(f"{prev['dir']}/cache/border_{'%d_%d_%d' % k}.npz")
                pinned[k] = dict(raw=z["raw"], pos=z["pos"], normal=z["normal"])
            except OSError:
                pass
        jobs, unmatched = split_chunks(v, f, a.chunk_size, v_raw, pinned)
        new_chunks = process_chunks([j for j in jobs if j["key"] in build], a.keep, a.texel_size,
                                    ref_tree, n0, a.workers)
        cpu = np.array([c.pop("cpu") for c in new_chunks]) if new_chunks else np.zeros((1, 3))
        progress("simplified", chunks=len(new_chunks), triangles=int(sum(len(c["f"]) for c in new_chunks)),
                 flipped=round(float(flipped), 3), border_unmatched=unmatched,
                 cpu_simplify=round(float(cpu[:, 0].sum()), 1), cpu_uv=round(float(cpu[:, 1].sum()), 1),
                 cpu_texels=round(float(cpu[:, 2].sum()), 1))

    # ---- texels: new chunks, re-textured chunks (stored geometry), kept chunks (occluders only)
    def stored(k):
        e = prev["chunks"][k]
        return (f"{prev['dir']}/chunks/{e['name']}.npz", e["texture"][0], e["texture"][1])
    retex_l = sorted(retex)
    occ_l = sorted(reuse) if (new_chunks or retex) else []
    jobs = [stored(k) for k in retex_l + occ_l]
    if jobs:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(max(1, min(a.workers, len(jobs)))) as pool:
            rast = pool.map(_raster_stored, jobs, chunksize=1)
    else:
        rast = []
    color = [(c, c.pop("texels")) for c in new_chunks]
    for k, (path, W, H), tx in zip(retex_l, jobs, rast):
        z = np.load(path)
        color.append((dict(key=k, v=z["positions"], n=z["normals"], uv=z["uvs"], f=z["triangles"], W=W, H=H,
                           stored=path), tx))
    occ = rast[len(retex_l):]
    counts = [len(t[0]) for _, t in color]
    rgb = np.zeros((0, 3), np.float32)
    if color:
        progress("texels", texels=int(sum(counts)), occluder_texels=int(sum(len(t[0]) for t in occ)))
        if a.depth == "cpu":
            depth_buffers([c for c, _ in color], keyframes, work, a.workers, 30.0)   # (full export only)
            progress("depth", done=len(keyframes), of=len(keyframes))
        pos = np.concatenate([t[1] for _, t in color] + [t[1] for t in occ])
        nrm = np.concatenate([t[2] for _, t in color] + [t[2] for t in occ])
        rgb = gpu_step("bake", a.gpu_gb, bake, pos, nrm, keyframes, source, work, a.gpu_gb, depth_mode=a.depth,
                   groups=counts + [len(t[0]) for t in occ], n_color=int(sum(counts)))
        progress("baked", keyframes=len(keyframes), colored=round(float(np.mean(rgb[:, 0] >= 0)), 3))

    # ---- output
    os.makedirs(f"{a.out}/cache", exist_ok=True)
    index = dict(frame_id=a.frame_id, chunk_size=a.chunk_size, texel_size=a.texel_size, keep=a.keep, uv_convention="top-left",
                 source_mesh=os.path.abspath(a.mesh),
                 keyframes="stdin" if a.keyframes == "-" else os.path.abspath(a.keyframes), chunks=[])
    o = 0
    for (ch, (pix, tpos, _)), cnt in zip(color, counts):
        part = rgb[o:o + cnt]
        o += cnt
        miss = part[:, 0] < 0
        fallback = np.zeros((cnt, 3), np.uint8)
        if miss.any():
            _, nn = ref_tree.query(tpos[miss], workers=-1)
            fallback[miss] = c0[nn]
        img = assemble_texture(ch, pix, part, fallback)
        ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
                               [cv2.IMWRITE_JPEG_QUALITY, a.jpeg_quality])
        name = "%d_%d_%d" % ch["key"]
        arrays = dict(positions=ch["v"].astype(np.float32), normals=ch["n"].astype(np.float32),
                      uvs=ch["uv"].astype(np.float32), triangles=ch["f"].astype(np.uint32))
        if "stored" in ch:          # re-textured: geometry and border table as before
            link_or_copy(ch["stored"], f"{a.out}/chunks/{name}.npz")
            link_or_copy(f"{prev['dir']}/cache/border_{name}.npz", f"{a.out}/cache/border_{name}.npz")
        else:
            np.savez(f"{a.out}/chunks/{name}.npz", **arrays)
            np.savez(f"{a.out}/cache/border_{name}.npz", **ch["border"])
        jpg = jpg.tobytes()
        open(f"{a.out}/chunks/{name}.jpg", "wb").write(jpg)
        h = hashlib.sha1()
        for k_ in ("positions", "normals", "uvs", "triangles"):
            h.update(arrays[k_].tobytes())
        h.update(jpg)
        version = int.from_bytes(h.digest()[:4], "little") or 1
        p32 = arrays["positions"]
        index["chunks"].append(dict(key=list(ch["key"]), name=name, version=version,
                                    vertices=len(ch["v"]), triangles=len(ch["f"]),
                                    texture=[ch["W"], ch["H"]], jpeg_bytes=len(jpg),
                                    colored=round(float(1 - miss.mean()), 3) if cnt else 0.0,
                                    bbox=[p32.min(0).tolist(), p32.max(0).tolist()]))
    for k in sorted(reuse):        # taken over unchanged
        e = prev["chunks"][k]
        for src, dst in ((f"chunks/{e['name']}.npz",) * 2, (f"chunks/{e['name']}.jpg",) * 2,
                         (f"cache/border_{e['name']}.npz",) * 2):
            link_or_copy(f"{prev['dir']}/{src}", f"{a.out}/{dst}")
        index["chunks"].append(e)
    index["chunks"].sort(key=lambda c: c["key"])
    np.savez(f"{a.out}/cache/raw.npz", v=vw.astype(np.float32), f=fw.astype(np.int32))
    with open(f"{a.out}/cache/state.json", "w") as fh:
        # chunks with input faces but no output (tiny fragments): not "new" next time
        empty = sorted(all_keys - {tuple(c["key"]) for c in index["chunks"]})
        json.dump(dict(version=CACHE_VERSION, params=params, keyframes=keyframes, empty=empty,
                       mesh_sha=mesh_sha), fh)
    with open(f"{a.out}/index.json.tmp", "w") as fh:
        json.dump(index, fh, indent=1)
    os.replace(f"{a.out}/index.json.tmp", f"{a.out}/index.json")
    progress("written", chunks=len(index["chunks"]),
             megabytes=round(sum(c["jpeg_bytes"] for c in index["chunks"]) / 1e6, 1))

    if a.glb:
        write_glb(a.out, index)
        progress("glb", path=f"{a.out}/mesh.glb")
    progress("done")


def write_glb(out, index):
    """Whole map as one glTF scene (one node per chunk), Y-up for Blender (x, z, -y)."""
    import trimesh
    from PIL import Image
    scene = trimesh.Scene()
    to_y = lambda a: np.stack([a[:, 0], a[:, 2], -a[:, 1]], 1)  # noqa: E731
    for c in index["chunks"]:
        d = np.load(f"{out}/chunks/{c['name']}.npz")
        uv = d["uvs"].copy()
        uv[:, 1] = 1.0 - uv[:, 1]  # trimesh takes OpenGL UVs (origin bottom-left) and flips on export
        mat = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.open(f"{out}/chunks/{c['name']}.jpg"),
                                                  metallicFactor=0.0, roughnessFactor=1.0)
        m = trimesh.Trimesh(vertices=to_y(d["positions"]), faces=d["triangles"].astype(np.int64),
                            vertex_normals=to_y(d["normals"]),
                            visual=trimesh.visual.TextureVisuals(uv=uv, material=mat), process=False)
        scene.add_geometry(m, node_name=c["name"], geom_name=c["name"])
    scene.export(f"{out}/mesh.glb")


if __name__ == "__main__":
    sys.exit(main())
