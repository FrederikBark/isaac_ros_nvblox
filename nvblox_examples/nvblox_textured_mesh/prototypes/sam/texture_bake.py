"""Texture baking prototype: simplified mesh -> UV atlas (xatlas) -> texel colors from keyframes.

texture_bake.py uv      <mesh.ply> <out_dir> [texels_per_m=100]
texture_bake.py texels  <out_dir>
texture_bake.py depth   <out_dir> <keyframe_dir> [workers=6]
texture_bake.py bake    <out_dir> <keyframe_dir>            (GPU, torch)
texture_bake.py export  <out_dir>                           (OBJ + MTL + PNG)

Color per texel: weighted mean over keyframes of the bilinear image sample, weight = q^EXP with
q = cos(view angle) * border falloff / max(1 m, distance) (as MeshColorizer), only where the texel
is not occluded (range <= depth buffer of the mesh + 5 cm + 1 % of range), inside the robot mask
and at most 75 deg off its normal.
"""
import csv, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import raster_meshes as rm  # noqa: E402

EXP = 8.0
MAX_ANGLE = 75.0
MAX_DIST = 30.0


def keyframes(kf_dir):
    return [r for r in csv.DictReader(open(f"{kf_dir}/keyframes.csv")) if r["modality"] == "color"]


def pose(r):
    R = np.array([[float(r[f"r{i}{j}"]) for j in range(3)] for i in range(3)])
    t = np.array([float(r[k]) for k in ("tx", "ty", "tz")])
    return R, t


def ds_params(r, s=1.0):
    return [float(r["fu"]) * s, float(r["fv"]) * s, (float(r["cu"]) + 0.5) * s - 0.5,
            (float(r["cv"]) + 0.5) * s - 0.5, float(r["xi"]), float(r["alpha"])]


def project_ds(p, fx, fy, cx, cy, xi, alpha, xp=np):
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    d1 = xp.sqrt(x * x + y * y + z * z)
    k = xi * d1 + z
    d2 = xp.sqrt(x * x + y * y + k * k)
    w1 = alpha / (1 - alpha) if alpha <= 0.5 else (1 - alpha) / alpha
    w2 = (w1 + xi) / np.sqrt(2 * w1 * xi + xi * xi + 1)
    den = alpha * d2 + (1 - alpha) * k
    return fx * x / den + cx, fy * y / den + cy, z > -w2 * d1, d1


# ---------------------------------------------------------------------------------------------
def uv(mesh, out, texels_per_m=100.0):
    import xatlas
    os.makedirs(out, exist_ok=True)
    v, c, f = rm.load_ply(mesh)
    t = time.time()
    atlas = xatlas.Atlas()
    atlas.add_mesh(v.astype(np.float32), f.astype(np.uint32))
    po = xatlas.PackOptions()
    po.texels_per_unit = texels_per_m
    po.padding = 2
    po.bilinear = True
    po.blockAlign = True
    atlas.generate(xatlas.ChartOptions(), po)
    vmap, idx, uvs = atlas[0]
    np.savez_compressed(f"{out}/uv.npz", v=v[vmap], f=idx.astype(np.int32), uv=uvs.astype(np.float32),
                        vmap=vmap, width=atlas.width, height=atlas.height)
    print(f"{atlas.chart_count} charts, atlas {atlas.width} x {atlas.height}, utilization "
          f"{atlas.utilization:.2f}, {len(vmap)} UV vertices, {time.time() - t:.0f} s")


def texels(out):
    """Rasterize the triangles in UV space: texel -> face, 3D position, face normal."""
    d = np.load(f"{out}/uv.npz")
    v, f, uvn, W, H = d["v"], d["f"], d["uv"], int(d["width"]), int(d["height"])
    P = uvn[f] * np.array([W, H])          # (n,3,2) texel coordinates
    lo = np.floor(P.min(1)).astype(int); hi = np.ceil(P.max(1)).astype(int)
    size = (hi - lo).max(1)
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
    pix_l, face_l, bary_l = [], [], []
    for b in np.unique(np.minimum(2 ** np.ceil(np.log2(np.maximum(size, 1))).astype(int), 4096)):
        sel = np.nonzero(np.minimum(2 ** np.ceil(np.log2(np.maximum(size, 1))).astype(int), 4096) == b)[0]
        step = max(1, 2_000_000 // (b + 1) ** 2)
        for s0 in range(0, len(sel), step):
            t_ = sel[s0:s0 + step]
            ox, oy = np.meshgrid(np.arange(b + 1), np.arange(b + 1))
            px = lo[t_, 0][:, None] + ox.ravel()[None] + 0.5
            py = lo[t_, 1][:, None] + oy.ravel()[None] + 0.5
            A, B, C = P[t_, 0], P[t_, 1], P[t_, 2]
            den = (B[:, 1:2] - C[:, 1:2]) * (A[:, 0:1] - C[:, 0:1]) + (C[:, 0:1] - B[:, 0:1]) * (A[:, 1:2] - C[:, 1:2])
            den = np.where(np.abs(den) < 1e-12, 1e-12, den)
            l1 = ((B[:, 1:2] - C[:, 1:2]) * (px - C[:, 0:1]) + (C[:, 0:1] - B[:, 0:1]) * (py - C[:, 1:2])) / den
            l2 = ((C[:, 1:2] - A[:, 1:2]) * (px - C[:, 0:1]) + (A[:, 0:1] - C[:, 0:1]) * (py - C[:, 1:2])) / den
            l3 = 1 - l1 - l2
            eps = -1e-4
            inside = (l1 >= eps) & (l2 >= eps) & (l3 >= eps)
            ti, pi = np.nonzero(inside)
            x = px[ti, pi].astype(int); y = py[ti, pi].astype(int)
            ok = (x >= 0) & (x < W) & (y >= 0) & (y < H)
            pix_l.append((y[ok] * W + x[ok]).astype(np.int64))
            face_l.append(t_[ti[ok]].astype(np.int32))
            bary_l.append(np.stack([l1[ti, pi][ok], l2[ti, pi][ok], l3[ti, pi][ok]], 1).astype(np.float32))
    pix = np.concatenate(pix_l); face = np.concatenate(face_l); bary = np.concatenate(bary_l)
    pix, first = np.unique(pix, return_index=True)   # one face per texel
    face, bary = face[first], bary[first]
    pos = (bary[:, :1] * v[f[face, 0]] + bary[:, 1:2] * v[f[face, 1]] + bary[:, 2:] * v[f[face, 2]]).astype(np.float32)
    # Orient the face normals like the nvblox normals of the original mesh (TSDF gradient, towards
    # the observed free space): views from behind are then rejected.
    ref = os.environ.get("REF_MESH")
    if ref:
        from scipy.spatial import cKDTree
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import label_mesh as lm
        rv, _, _, rn = lm.load_mesh(ref)
        _, nn = cKDTree(rv).query(v)
        ref_face = rn[nn][f].sum(1)
        sign = np.sign((fn * ref_face).sum(1))
        fn = fn * np.where(sign == 0, 1, sign)[:, None]
        print(f"oriented face normals: {np.mean(sign < 0):.2f} flipped")
    np.savez(f"{out}/texels.npz", pix=pix, face=face, pos=pos, normal=fn[face].astype(np.float32))
    print(f"{len(pix)} texels ({len(pix) / (W * H):.2f} of the atlas)")


# ---------------------------------------------------------------------------------------------
def _depth_one(args):
    out, kf_dir, r = args
    d = np.load(f"{out}/uv.npz")
    v, f = d["v"], d["f"]
    R, t = pose(r)
    s = 0.5
    W, H = int(int(r["width"]) * s), int(int(r["height"]) * s)
    prm = ds_params(r, s)

    def proj(p):
        u, w, ok, rng = project_ds((p - t) @ R, *prm)
        uv_ = np.stack([u, w], 1)
        uv_[~ok] = np.nan
        return uv_, rng
    rm.W, rm.H = W, H
    near = np.linalg.norm(v - t, axis=1) < MAX_DIST + 10
    _, zb = rm.render([((v, np.zeros((len(v), 3), np.uint8), f[near[f].all(1)]), False)], proj, return_depth=True)
    np.save(f"{out}/depth/{r['id']}.npy", zb.astype(np.float16))
    return r["id"]


def depth(out, kf_dir, workers=6):
    from multiprocessing import Pool
    os.makedirs(f"{out}/depth", exist_ok=True)
    rows = [r for r in keyframes(kf_dir) if not os.path.exists(f"{out}/depth/{r['id']}.npy")]
    t = time.time()
    with Pool(workers) as pool:
        for n, k in enumerate(pool.imap_unordered(_depth_one, [(out, kf_dir, r) for r in rows])):
            if n % 50 == 0:
                print(f"{n + 1}/{len(rows)} depth buffers, {time.time() - t:.0f} s", flush=True)


# ---------------------------------------------------------------------------------------------
def bake(out, kf_dir):
    import torch, cv2
    torch.cuda.set_per_process_memory_fraction(3.0 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    dev = "cuda"
    tx = np.load(f"{out}/texels.npz")
    pos = torch.from_numpy(tx["pos"]).to(dev)
    nrm = torch.from_numpy(tx["normal"]).to(dev)
    n = len(pos)
    cos_max = float(np.cos(np.radians(MAX_ANGLE)))
    rows = keyframes(kf_dir)
    CH = 4_000_000
    sigma = float(os.environ.get("CONSENSUS_SIGMA", 30.0))
    t0 = time.time()

    def accumulate(ref):
        acc = torch.zeros((n, 3), device=dev)
        wsum = torch.zeros(n, device=dev)
        for k, r in enumerate(rows):
            R, t = pose(r)
            Rt = torch.tensor(R, dtype=torch.float32, device=dev)
            tt = torch.tensor(t, dtype=torch.float32, device=dev)
            Wf, Hf = int(r["width"]), int(r["height"])
            prm = ds_params(r, 1.0)
            img = cv2.cvtColor(cv2.imread(f"{kf_dir}/{r['image_file']}"), cv2.COLOR_BGR2RGB)
            img_t = torch.from_numpy(img).to(dev).permute(2, 0, 1)[None].float()
            mask = cv2.imread(f"{kf_dir}/{r['mask_file']}", cv2.IMREAD_GRAYSCALE) if r.get("mask_file") else None
            valid = (mask > 0) if mask is not None else np.ones((Hf, Wf), bool)
            bd_t = torch.from_numpy(cv2.distanceTransform(valid.astype(np.uint8), cv2.DIST_L2, 5)).to(dev)
            zb = torch.from_numpy(np.load(f"{out}/depth/{r['id']}.npy").astype(np.float32)).to(dev)
            Hd, Wd = zb.shape
            border_w = 0.1 * min(Wf, Hf)
            for s0 in range(0, n, CH):
                p = pos[s0:s0 + CH]
                u, w, ok, rng = project_ds((p - tt) @ Rt, *prm, xp=torch)
                ok &= (u >= 0) & (u < Wf - 1) & (w >= 0) & (w < Hf - 1) & (rng < MAX_DIST) & (rng > 0.2)
                cosang = (nrm[s0:s0 + CH] * (tt - p)).sum(1) / rng
                ok &= cosang >= cos_max          # normals oriented towards the observed free space
                idx = torch.nonzero(ok).squeeze(1)
                if len(idx) == 0:
                    continue
                ui, wi = u[idx], w[idx]
                zd = zb[(wi * 0.5).long().clamp(0, Hd - 1), (ui * 0.5).long().clamp(0, Wd - 1)]
                bdist = bd_t[wi.long(), ui.long()]
                vis = (rng[idx] <= zd + 0.05 + 0.01 * rng[idx]) & (bdist > 0)
                idx, ui, wi, bdist = idx[vis], ui[vis], wi[vis], bdist[vis]
                if len(idx) == 0:
                    continue
                border = torch.minimum(torch.minimum(torch.minimum(ui, Wf - ui), torch.minimum(wi, Hf - wi)), bdist)
                q = cosang[idx] * (border / border_w).clamp(max=1.0) / rng[idx].clamp(min=1.0)
                wgt = q ** EXP
                grid = torch.stack([ui / (Wf - 1) * 2 - 1, wi / (Hf - 1) * 2 - 1], 1)[None, None]
                col = torch.nn.functional.grid_sample(img_t, grid, mode="bilinear", align_corners=True)[0, :, 0].T
                wgt = torch.where((col >= 250).all(1), torch.zeros_like(wgt), wgt)
                gi = idx + s0
                if ref is not None:
                    dist = ((col - ref[gi]) ** 2).mean(1).sqrt()
                    cons = torch.exp(-0.5 * (dist / sigma) ** 2).clamp(min=1e-4)
                    wgt = torch.where(torch.isnan(dist), wgt, wgt * cons)
                acc.index_add_(0, gi, col * wgt[:, None])
                wsum.index_add_(0, gi, wgt)
            if k % 100 == 0:
                print(f"{'consensus' if ref is not None else 'first'} pass: {k + 1}/{len(rows)} keyframes, "
                      f"{time.time() - t0:.0f} s, GPU {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB", flush=True)
        return acc, wsum

    acc, wsum = accumulate(None)
    if sigma > 0:
        ref = torch.where((wsum > 0)[:, None], acc / wsum.clamp(min=1e-30)[:, None], torch.full_like(acc, float("nan")))
        del acc, wsum
        acc, wsum = accumulate(ref)
    colored = wsum > 0
    rgb = torch.where(colored[:, None], acc / wsum.clamp(min=1e-30)[:, None], torch.full_like(acc, -1.0))
    np.savez(f"{out}/texel_colors.npz", rgb=rgb.cpu().numpy().astype(np.float32))
    print(f"colored texels {colored.float().mean().item():.3f}, {time.time() - t0:.0f} s")


def export(out):
    import cv2
    d = np.load(f"{out}/uv.npz")
    v, f, uvn, W, H = d["v"], d["f"], d["uv"], int(d["width"]), int(d["height"])
    tx = np.load(f"{out}/texels.npz")
    col = np.load(f"{out}/texel_colors.npz")["rgb"]
    tex = np.zeros((H * W, 3), np.float32)
    have = np.zeros(H * W, np.uint8)
    ok = col[:, 0] >= 0
    tex[tx["pix"][ok]] = col[ok]
    have[tx["pix"][ok]] = 1
    tex = tex.reshape(H, W, 3); have = have.reshape(H, W)
    # uncolored texels of the charts: gray; padding: grow the chart colors outwards (bilinear seams)
    inchart = np.zeros(H * W, np.uint8); inchart[tx["pix"]] = 1; inchart = inchart.reshape(H, W)
    miss = (inchart.ravel() > 0) & (have.ravel() == 0)
    ref = os.environ.get("REF_MESH")
    if ref and miss.any():
        from scipy.spatial import cKDTree
        rv, rc, _ = rm.load_ply(ref)
        texel_of_pix = np.full(H * W, -1, np.int64); texel_of_pix[tx["pix"]] = np.arange(len(tx["pix"]))
        mp = np.nonzero(miss)[0]
        _, nn = cKDTree(rv).query(tx["pos"][texel_of_pix[mp]], workers=-1)
        tex.reshape(-1, 3)[mp] = rc[nn]
        print(f"{len(mp)} texels without a view: vertex colors of {os.path.basename(ref)}")
    else:
        tex[(inchart > 0) & (have == 0)] = 128
    have = np.maximum(have, inchart)
    for _ in range(4):
        dil = cv2.dilate(tex, np.ones((3, 3), np.uint8))
        hd = cv2.dilate(have, np.ones((3, 3), np.uint8))
        grow = (have == 0) & (hd > 0)
        tex[grow] = dil[grow]
        have = np.maximum(have, hd)
    img = np.clip(tex, 0, 255).astype(np.uint8)
    # UV origin: xatlas v down from the top row -> OBJ v up
    cv2.imwrite(f"{out}/texture.png", cv2.cvtColor(img[::-1], cv2.COLOR_RGB2BGR))
    with open(f"{out}/mesh.mtl", "w") as fh:
        fh.write("newmtl atlas\nKa 1 1 1\nKd 1 1 1\nmap_Kd texture.png\n")
    with open(f"{out}/mesh.obj", "w") as fh:
        fh.write("mtllib mesh.mtl\nusemtl atlas\n")
        fh.write("".join(f"v {a:.4f} {b:.4f} {c_:.4f}\n" for a, b, c_ in v))
        fh.write("".join(f"vt {a:.6f} {b:.6f}\n" for a, b in uvn))  # image stored bottom-up
        fh.write("".join(f"f {a + 1}/{a + 1} {b + 1}/{b + 1} {c_ + 1}/{c_ + 1}\n" for a, b, c_ in f))
    sizes = {p: os.path.getsize(f"{out}/{p}") / 1e6 for p in ("mesh.obj", "texture.png")}
    print(f"texture {W} x {H}, colored {ok.mean():.3f} of the texels; files {sizes}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "uv":
        uv(sys.argv[2], sys.argv[3], float(sys.argv[4]) if len(sys.argv) > 4 else 100.0)
    elif cmd == "texels":
        texels(sys.argv[2])
    elif cmd == "depth":
        depth(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 6)
    elif cmd == "bake":
        bake(sys.argv[2], sys.argv[3])
    else:
        export(sys.argv[2])
