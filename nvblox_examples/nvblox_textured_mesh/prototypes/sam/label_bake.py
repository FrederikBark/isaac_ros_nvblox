"""SAM keyframe masks -> persistent object IDs per texel of a textured export (GPU, per keyframe).

label_bake.py <export_dir> <keyframe_dir> <sam_dir> <out_dir> [--erode 3] [--iou 0.3]

Same association and voting as label_mesh.py (sequential IoU matching of the masks of a keyframe
against the current objects, two candidates per element), but on the 2 cm texels of the export
instead of the 5 cm vertices of the nvblox mesh, and streaming: every keyframe is processed once,
in recording order, with the state on the GPU, as an online node would do it. Visibility as in the
texture bake (splatted texel depth, view angle, robot mask). Timings per keyframe are reported
separately for loading the label image, projection / visibility, and association / voting.

out_dir/chunks/<name>_label.png   uint16 object ID per texel (0 = none), atlas layout of the chunk
out_dir/chunks/<name>.jpg         texture blended with the object colors (for render_chunks.py)
out_dir/index.json, *.npz         copied / linked from the export
"""
import argparse, colorsys, json, os, shutil, sys, time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from nvblox_textured_mesh import pipeline as P  # noqa: E402

IGNORE = 65535


def texels(export):
    idx = json.load(open(f"{export}/index.json"))
    pos, nrm, chunks = [], [], []
    for c in idx["chunks"]:
        z = np.load(f"{export}/chunks/{c['name']}.npz")
        ch = dict(v=z["positions"].astype(np.float64), f=z["triangles"].astype(np.int64), uv=z["uvs"],
                  W=c["texture"][0], H=c["texture"][1])
        pix, p, n = P.rasterize_uv(ch)
        pos.append(p); nrm.append(n); chunks.append((c, pix))
    return idx, np.concatenate(pos), np.concatenate(nrm), chunks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("export"); ap.add_argument("keyframes"); ap.add_argument("sam"); ap.add_argument("out")
    ap.add_argument("--erode", type=int, default=3, help="px; mask pixels this close to a label edge do not vote")
    ap.add_argument("--iou", type=float, default=0.3)
    ap.add_argument("--max_dist", type=float, default=25.0)
    ap.add_argument("--max_angle", type=float, default=85.0)
    ap.add_argument("--min_texels", type=int, default=300, help="a mask must hit this many texels to create an object")
    ap.add_argument("--min_object", type=int, default=300, help="texels of a final object")
    ap.add_argument("--gpu_gb", type=float, default=2.0)
    ap.add_argument("--stride", type=int, default=1, help="use every n-th keyframe (fewer SAM runs)")
    a = ap.parse_args()
    import cv2, torch
    dev = "cuda"
    torch.cuda.set_per_process_memory_fraction(min(1.0, a.gpu_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    t0 = time.time()
    idx, pos, nrm, chunks = texels(a.export)
    print(f"{len(pos)} texels in {len(chunks)} chunks ({time.time() - t0:.1f} s)", flush=True)
    pos_t = torch.from_numpy(pos).to(dev); nrm_t = torch.from_numpy(nrm).to(dev)
    n = len(pos)
    id1 = torch.zeros(n, dtype=torch.int32, device=dev); w1 = torch.zeros(n, device=dev)
    id2 = torch.zeros(n, dtype=torch.int32, device=dev); w2 = torch.zeros(n, device=dev)
    next_id = 1
    cos_max = float(np.cos(np.radians(a.max_angle)))
    src = P.KeyframeSource(a.keyframes)
    kern = np.ones((2 * a.erode + 1,) * 2, np.uint8)
    T = dict(load=0.0, visibility=0.0, associate=0.0)
    stats = dict(keyframes=0, matched=0, created=0, dropped=0)
    mask_cache = {}

    def sync():
        torch.cuda.synchronize()
        return time.time()

    for r in src.rows[::a.stride]:
        f = f"{a.sam}/labels/{r['id']}.png"
        if not os.path.exists(f):
            continue
        t = time.time()
        lab = cv2.imread(f, cv2.IMREAD_UNCHANGED)
        if a.erode > 0:
            edge = cv2.dilate(lab, kern) != cv2.erode(lab, kern)
            lab = lab.copy(); lab[edge] = IGNORE
        H, W = lab.shape
        cam = P.kf_camera(r, W / int(r["width"]))
        mname = r.get("mask_file") or ""
        valid = mask_cache.get(mname)
        if valid is None:
            m = src.mask(r)
            valid = None if m is None else torch.from_numpy(
                cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST) > 0).to(dev)
            if len(mask_cache) < 32:        # static masks repeat; per-image masks are not kept
                mask_cache[mname] = valid
        lab_t = torch.from_numpy(lab.astype(np.int32)).to(dev)
        t1 = sync(); T["load"] += t1 - t
        # visibility: in view, range, angle, robot mask, splatted depth of all texels
        R, tr = P.kf_pose(r)
        Rt = torch.from_numpy(R.astype(np.float32)).to(dev); tt = torch.from_numpy(tr.astype(np.float32)).to(dev)
        u, v, ok, rng = P.project(cam, (pos_t - tt) @ Rt, xp=torch)
        ok &= (u >= 0) & (u < W - 1) & (v >= 0) & (v < H - 1) & (rng > 0.2)
        zb = torch.full((H * W + 1,), float("inf"), device=dev)
        pix = (v.long().clamp(0, H - 1) * W + u.long().clamp(0, W - 1))
        zb.scatter_reduce_(0, torch.where(ok, pix, H * W), rng, reduce="amin")
        zb = zb[:-1].view(1, 1, H, W)
        filled = -torch.nn.functional.max_pool2d(-zb, 5, stride=1, padding=2)
        zb = torch.where(torch.isinf(zb), filled, zb).view(-1)
        cosang = (nrm_t * (tt - pos_t)).sum(1) / rng.clamp(min=1e-6)
        ok &= (rng < a.max_dist) & (cosang >= cos_max)
        tol = 0.05 + 0.01 * rng + 1.5 * rng / cam["fx"] / cosang.clamp(min=0.25)
        ok &= rng <= zb[pix] + tol
        if valid is not None:
            ok &= valid.view(-1)[pix]
        vis = torch.nonzero(ok).squeeze(1)
        l = lab_t.view(-1)[pix[vis]]
        keep = l != IGNORE
        vis, l = vis[keep], l[keep].long()
        t2 = sync(); T["visibility"] += t2 - t1
        # association: IoU of every mask with the current objects on the visible texels
        cur = torch.where((w1[vis] >= 1.0), id1[vis], 0).long()
        sel = l > 0
        if sel.any():
            g_vis = torch.bincount(cur, minlength=next_id)
            l_size = torch.bincount(l[sel])
            key = l[sel] * (next_id + 1) + cur[sel]
            uk, cnt = torch.unique(key, return_counts=True)
            ls, gs = uk // (next_id + 1), uk % (next_id + 1)
            m = gs > 0
            ls, gs, cnt = ls[m], gs[m], cnt[m]
            iou = cnt.float() / (l_size[ls] + g_vis[gs] - cnt).float()
            order = torch.argsort(iou, descending=True)
            iou_c, ls_c, gs_c = iou[order].cpu().numpy(), ls[order].cpu().numpy(), gs[order].cpu().numpy()
            l_size_c = l_size.cpu().numpy()
            l2g, used = {}, set()
            for i_, l_, g_ in zip(iou_c, ls_c, gs_c):
                if i_ < a.iou:
                    break
                if l_ in l2g or g_ in used:
                    continue
                l2g[l_] = g_; used.add(g_); stats["matched"] += 1
            for l_ in np.nonzero(l_size_c)[0]:
                if l_ in l2g:
                    continue
                if l_size_c[l_] >= a.min_texels:
                    l2g[l_] = next_id; next_id += 1; stats["created"] += 1
                else:
                    stats["dropped"] += 1
            lut = np.zeros(len(l_size_c), np.int32)
            for l_, g_ in l2g.items():
                lut[l_] = g_
            g_of = torch.from_numpy(lut).to(dev)[l[sel]]
            vv = vis[sel]
            mm = g_of != 0
            vv, gg = vv[mm], g_of[mm]
            # two-candidate voting (each texel occurs once per keyframe)
            A = id1[vv] == gg
            w1[vv[A]] += 1
            B = ~A & (id2[vv] == gg)
            w2[vv[B]] += 1
            O = ~A & ~B
            w2[vv[O]] -= 1
            rep = O & (w2[vv] <= 0)
            id2[vv[rep]] = gg[rep]; w2[vv[rep]] = 1
            sw = w2[vv] > w1[vv]
            s_v = vv[sw]
            i1, i2, a1, a2 = id1[s_v].clone(), id2[s_v].clone(), w1[s_v].clone(), w2[s_v].clone()
            id1[s_v], id2[s_v], w1[s_v], w2[s_v] = i2, i1, a2, a1
        t3 = sync(); T["associate"] += t3 - t2
        stats["keyframes"] += 1
        if stats["keyframes"] % 50 == 0:
            k = stats["keyframes"]
            print(f"{k} keyframes, {next_id - 1} objects, ms per keyframe: " +
                  ", ".join(f"{q} {1000 * s / k:.1f}" for q, s in T.items()) +
                  f", GPU {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB", flush=True)
    label = torch.where((w1 >= 2) & (w1 > w2), id1, 0)
    ids, counts = torch.unique(label[label > 0], return_counts=True)
    small = ids[counts < a.min_object]
    label[torch.isin(label, small)] = 0
    label = label.cpu().numpy()
    k = max(stats["keyframes"], 1)
    final = np.unique(label[label > 0])
    print(f"done: {stats}; {len(final)} objects with >= {a.min_object} texels; labelled texels "
          f"{np.mean(label > 0):.2f}; ms per keyframe: " + ", ".join(f"{q} {1000 * s / k:.1f}" for q, s in T.items()), flush=True)
    # output: label images + blended textures in the atlas layout
    os.makedirs(f"{a.out}/chunks", exist_ok=True)
    shutil.copy(f"{a.export}/index.json", f"{a.out}/index.json")
    pal = (np.array([colorsys.hsv_to_rgb((i * 0.618034) % 1.0, 0.75, 0.95) for i in range(int(label.max()) + 1)]) * 255)[:, ::-1]
    o = 0
    for c, pix in chunks:
        W, H = c["texture"]
        li = np.zeros(W * H, np.uint16)
        li[pix] = label[o:o + len(pix)]; o += len(pix)
        cv2.imwrite(f"{a.out}/chunks/{c['name']}_label.png", li.reshape(H, W))
        tex = cv2.imread(f"{a.export}/chunks/{c['name']}.jpg").astype(np.float32).reshape(-1, 3)
        gray = tex.mean(1, keepdims=True)
        lab_px = li > 0
        tex[lab_px] = 0.45 * gray[lab_px] + 0.55 * pal[li[lab_px]]
        tex[~lab_px] = 0.5 * gray[~lab_px] + 0.5 * 200
        cv2.imwrite(f"{a.out}/chunks/{c['name']}.jpg", tex.reshape(H, W, 3).astype(np.uint8))
        dst = f"{a.out}/chunks/{c['name']}.npz"
        if not os.path.exists(dst):
            P.link_or_copy(f"{a.export}/chunks/{c['name']}.npz", dst)
    np.save(f"{a.out}/texel_label.npy", label)


if __name__ == "__main__":
    main()
