# SPDX-FileCopyrightText: Copyright 2026 TU Darmstadt
# SPDX-License-Identifier: Apache-2.0
"""Simplified, textured, chunked mesh from an nvblox mesh and recorded camera keyframes.

Runs as a separate process with its own Python environment (pymeshlab, fast_simplification, xatlas,
torch, opencv, scipy, trimesh), started by the exporter node or by hand:

  python -m nvblox_textured_mesh.pipeline --mesh map.ply --keyframes <dir> --out <dir>

Steps (whole map, then per chunk):
  1. cleanup: weld vertices at nvblox block borders (1 mm), remove duplicate / degenerate faces,
     repair non-manifold edges, drop fragments < min_component m, close holes <= 20 edges;
  2. two-step smoothing (normal smoothing, then vertex fitting): removes LiDAR noise; on tunnel_loop
     the median dihedral angle on walls / ground after simplification drops from 14 to 7 deg;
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
    vn = np.zeros_like(v)
    for k in range(3):
        np.add.at(vn, f[:, k], fn)
    return vn / (np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12)


# --------------------------------------------------------------------------- 1-3 whole-mesh steps
def cleanup_and_smooth(v, f, c, min_component, smoothing_steps):
    import pymeshlab as ml
    rgba = np.concatenate([(c if c is not None else np.full((len(v), 3), 180, np.uint8)) / 255.0,
                           np.ones((len(v), 1))], 1)
    ms = ml.MeshSet()
    ms.add_mesh(ml.Mesh(vertex_matrix=v, face_matrix=f.astype(np.int32), v_color_matrix=rgba))
    ms.meshing_merge_close_vertices(threshold=ml.PureValue(0.001))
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
    if smoothing_steps > 0:
        ms.apply_coord_two_steps_smoothing(stepsmoothnum=smoothing_steps, normalthr=60,
                                           stepnormalnum=20, stepfitnum=20)
    m = ms.current_mesh()
    return (m.vertex_matrix().copy(), m.face_matrix().astype(np.int64).copy(),
            (m.vertex_color_matrix()[:, :3] * 255).round().astype(np.uint8))


def orient_faces(v, f, ref_tree, ref_normals):
    """Flip faces whose normal points against the reference (TSDF) normal at their centroid."""
    fn = face_normals(v, f)
    _, k = ref_tree.query(v[f].mean(1))
    flip = (fn * ref_normals[k]).sum(1) < 0
    f = f.copy()
    f[flip] = f[flip][:, [0, 2, 1]]
    return f, flip.mean()


# ----------------------------------------------------------------------------------- 4-5 chunks
def split_and_simplify(v, f, chunk_size, keep, ref_tree, ref_normals, min_faces=200):
    import fast_simplification as fs
    from scipy.spatial import cKDTree
    vn_global = vertex_normals(v, f)
    keys = np.floor(v[f].mean(1) / chunk_size).astype(np.int64)
    ukeys, inv = np.unique(keys, axis=0, return_inverse=True)
    inv = inv.ravel()
    # vertices used by faces of more than one chunk (the chunk borders)
    pairs = np.unique(np.stack([f.ravel(), np.repeat(inv, 3)], 1), axis=0)
    shared = np.bincount(pairs[:, 0], minlength=len(v)) > 1
    tree = cKDTree(v)
    chunks = []
    for ci, key in enumerate(ukeys):
        fi = f[inv == ci]
        used, local = np.unique(fi, return_inverse=True)
        fl = local.reshape(-1, 3)
        vl = v[used]
        if len(fl) >= min_faces and keep < 1.0:
            v2, f2 = fs.simplify(vl.astype(np.float64), fl.astype(np.int32), target_reduction=1.0 - keep,
                                 agg=7, preserve_border=True)
            v2, f2 = np.asarray(v2, np.float64), np.asarray(f2, np.int64)
        else:
            v2, f2 = vl, fl
        if len(f2) == 0:
            continue
        # drop unreferenced vertices, orient, normals; border vertices (unchanged positions) take
        # the whole-mesh normal so both chunks of a border agree
        used2, local2 = np.unique(f2, return_inverse=True)
        v2, f2 = v2[used2], local2.reshape(-1, 3)
        f2, _ = orient_faces(v2, f2, ref_tree, ref_normals)
        vn = vertex_normals(v2, f2)
        # border vertices (positions unchanged by the locked simplification, shared with another
        # chunk) take the whole-mesh normal, so both chunks of a border agree
        d, nn = tree.query(v2)
        b = (d < 1e-9) & shared[nn]
        vn[b] = vn_global[nn[b]]
        chunks.append(dict(key=tuple(int(k) for k in key), v=v2, f=f2, n=vn.astype(np.float32)))
    return chunks


# ------------------------------------------------------------------------------------- 6 UV atlas
def unwrap(chunks, texel_size):
    import xatlas
    for ch in chunks:
        atlas = xatlas.Atlas()
        atlas.add_mesh(ch["v"].astype(np.float32), ch["f"].astype(np.uint32))
        po = xatlas.PackOptions()
        po.texels_per_unit = 1.0 / texel_size
        po.padding = 2
        po.bilinear = True
        po.blockAlign = True
        atlas.generate(xatlas.ChartOptions(), po)
        vmap, idx, uvs = atlas[0]
        ch["v"], ch["n"], ch["f"] = ch["v"][vmap], ch["n"][vmap], idx.astype(np.int64)
        ch["uv"] = uvs.astype(np.float32)          # xatlas: (x / width, y / height), y = image row
        ch["W"], ch["H"] = int(atlas.width), int(atlas.height)
    return chunks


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
         consensus_sigma=30.0):
    import cv2
    import torch
    dev = "cuda"
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, gpu_gb * 2**30 / total))
    pos_t = torch.from_numpy(pos).to(dev)
    nrm_t = torch.from_numpy(nrm).to(dev)
    n = len(pos)
    cos_max = float(np.cos(np.radians(max_angle)))
    CH = 4_000_000

    def accumulate(ref):
        acc = torch.zeros((n, 3), device=dev)
        wsum = torch.zeros(n, device=dev)
        for k, r in enumerate(keyframes):
            R, t = kf_pose(r)
            Rt = torch.tensor(R, dtype=torch.float32, device=dev)
            tt = torch.tensor(t, dtype=torch.float32, device=dev)
            cam = kf_camera(r)
            Wf, Hf = cam["W"], cam["H"]
            img = source.image(r)
            if img is None:
                continue
            if img.shape[0] != Hf or img.shape[1] != Wf:
                img = cv2.resize(img, (Wf, Hf), interpolation=cv2.INTER_AREA)
            img_t = torch.from_numpy(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).to(dev).permute(2, 0, 1)[None].float()
            mask = source.mask(r)
            if mask is not None and (mask.shape[0] != Hf or mask.shape[1] != Wf):
                mask = cv2.resize(mask, (Wf, Hf), interpolation=cv2.INTER_NEAREST)
            valid = (mask > 0) if mask is not None else np.ones((Hf, Wf), bool)
            bd_t = torch.from_numpy(cv2.distanceTransform(valid.astype(np.uint8), cv2.DIST_L2, 5)).to(dev)
            zb = torch.from_numpy(np.load(f"{work}/depth/{r['id']}.npy").astype(np.float32)).to(dev)
            Hd, Wd = zb.shape
            border_w = 0.1 * min(Wf, Hf)
            for s0 in range(0, n, CH):
                p = pos_t[s0:s0 + CH]
                u, w, ok, rng = project(cam, (p - tt) @ Rt, xp=torch)
                ok &= (u >= 0) & (u < Wf - 1) & (w >= 0) & (w < Hf - 1) & (rng < max_dist) & (rng > 0.2)
                cosang = (nrm_t[s0:s0 + CH] * (tt - p)).sum(1) / rng
                ok &= cosang >= cos_max
                idx = torch.nonzero(ok).squeeze(1)
                if len(idx) == 0:
                    continue
                ui, wi = u[idx], w[idx]
                zd = zb[(wi * Hd / Hf).long().clamp(0, Hd - 1), (ui * Wd / Wf).long().clamp(0, Wd - 1)]
                bdist = bd_t[wi.long(), ui.long()]
                vis = (rng[idx] <= zd + 0.05 + 0.01 * rng[idx]) & (bdist > 0)
                idx, ui, wi, bdist = idx[vis], ui[vis], wi[vis], bdist[vis]
                if len(idx) == 0:
                    continue
                border = torch.minimum(torch.minimum(torch.minimum(ui, Wf - ui), torch.minimum(wi, Hf - wi)), bdist)
                q = cosang[idx] * (border / border_w).clamp(max=1.0) / rng[idx].clamp(min=1.0)
                wgt = q ** exponent
                grid = torch.stack([ui / (Wf - 1) * 2 - 1, wi / (Hf - 1) * 2 - 1], 1)[None, None]
                col = torch.nn.functional.grid_sample(img_t, grid, mode="bilinear", align_corners=True)[0, :, 0].T
                wgt = torch.where((col >= 250).all(1), torch.zeros_like(wgt), wgt)
                gi = idx + s0
                if ref is not None:
                    dist = ((col - ref[gi]) ** 2).mean(1).sqrt()
                    cons = torch.exp(-0.5 * (dist / consensus_sigma) ** 2).clamp(min=1e-4)
                    wgt = torch.where(torch.isnan(dist), wgt, wgt * cons)
                acc.index_add_(0, gi, col * wgt[:, None])
                wsum.index_add_(0, gi, wgt)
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
    rgb = torch.where((wsum > 0)[:, None], acc / wsum.clamp(min=1e-30)[:, None], torch.full_like(acc, -1.0))
    out = rgb.cpu().numpy()
    del pos_t, nrm_t, acc, wsum, rgb
    torch.cuda.empty_cache()
    return out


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
    ap.add_argument("--min_component", type=float, default=0.25, help="m; smaller fragments are dropped")
    ap.add_argument("--jpeg_quality", type=int, default=85)
    ap.add_argument("--gpu_gb", type=float, default=3.0, help="GPU memory cap of the bake (torch)")
    ap.add_argument("--workers", type=int, default=6)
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
    v0, c0, n0, f0 = read_ply(a.mesh)
    progress("loaded", vertices=len(v0), triangles=len(f0))
    if n0 is None:
        n0 = vertex_normals(v0, f0)
    n0 = n0 / (np.linalg.norm(n0, axis=1, keepdims=True) + 1e-12)
    ref_tree = cKDTree(v0)
    c0 = c0 if c0 is not None else np.full((len(v0), 3), 180, np.uint8)

    v, f, _ = cleanup_and_smooth(v0, f0, c0, a.min_component, a.smoothing_steps)
    f, flipped = orient_faces(v, f, ref_tree, n0)
    progress("cleaned", vertices=len(v), triangles=len(f), flipped=round(float(flipped), 3))

    chunks = split_and_simplify(v, f, a.chunk_size, a.keep, ref_tree, n0)
    progress("simplified", chunks=len(chunks), triangles=int(sum(len(c["f"]) for c in chunks)))

    chunks = unwrap(chunks, a.texel_size)
    progress("unwrapped", texels=int(sum(c["W"] * c["H"] for c in chunks)))

    tex_pix, tex_pos, tex_nrm = [], [], []
    for ch in chunks:
        pix, pos, nrm = rasterize_uv(ch)
        tex_pix.append(pix); tex_pos.append(pos); tex_nrm.append(nrm)
    counts = [len(p) for p in tex_pix]
    progress("texels", texels=int(sum(counts)))

    depth_buffers(chunks, keyframes, work, a.workers, 30.0)
    rgb = bake(np.concatenate(tex_pos), np.concatenate(tex_nrm), keyframes, source, work, a.gpu_gb)
    colored = float(np.mean(rgb[:, 0] >= 0))
    progress("baked", keyframes=len(keyframes), colored=round(colored, 3))

    index = dict(frame_id=a.frame_id, chunk_size=a.chunk_size, texel_size=a.texel_size, keep=a.keep, uv_convention="top-left",
                 source_mesh=os.path.abspath(a.mesh),
                 keyframes="stdin" if a.keyframes == "-" else os.path.abspath(a.keyframes), chunks=[])
    o = 0
    for ch, pix, cnt in zip(chunks, tex_pix, counts):
        part = rgb[o:o + cnt]
        pos = tex_pos[len(index["chunks"])]
        o += cnt
        miss = part[:, 0] < 0
        fallback = np.zeros((cnt, 3), np.uint8)
        if miss.any():
            _, nn = ref_tree.query(pos[miss])
            fallback[miss] = c0[nn]
        img = assemble_texture(ch, pix, part, fallback)
        ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
                               [cv2.IMWRITE_JPEG_QUALITY, a.jpeg_quality])
        name = "%d_%d_%d" % ch["key"]
        arrays = dict(positions=ch["v"].astype(np.float32), normals=ch["n"].astype(np.float32),
                      uvs=ch["uv"].astype(np.float32), triangles=ch["f"].astype(np.uint32))
        np.savez(f"{a.out}/chunks/{name}.npz", **arrays)
        jpg = jpg.tobytes()
        open(f"{a.out}/chunks/{name}.jpg", "wb").write(jpg)
        h = hashlib.sha1()
        for k_ in ("positions", "normals", "uvs", "triangles"):
            h.update(arrays[k_].tobytes())
        h.update(jpg)
        version = int.from_bytes(h.digest()[:4], "little") or 1
        index["chunks"].append(dict(key=list(ch["key"]), name=name, version=version,
                                    vertices=len(ch["v"]), triangles=len(ch["f"]),
                                    texture=[ch["W"], ch["H"]], jpeg_bytes=len(jpg),
                                    colored=round(float(1 - miss.mean()), 3)))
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
