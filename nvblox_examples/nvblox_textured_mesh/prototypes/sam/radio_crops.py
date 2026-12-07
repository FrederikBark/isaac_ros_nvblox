"""Open-vocabulary classes per object from crops: the K best views of each object (most visible texels,
near the image center), cropped around the object's projected texels, encoded by C-RADIOv3-B; the
SigLIP2 adaptor's summary token (the part RADIO aligns with SigLIP2's image embedding) is compared
with the class text embeddings.

radio_crops.py <export_dir> <keyframe_dir> <label_dir> <out_dir> [--views 3] [--classes ...]

Pass 1 (no network): visibility per keyframe, per object its bbox and visible texel count; the K best
views per object are kept (online: a fixed-size top-K per object, updated per keyframe).
Pass 2: per view, crops of 384 px, batched:
  fisheye   bbox + 30 % cut from the fisheye image (context)
  persp     undistorted: a virtual pinhole camera looking at the object's centroid, field of view from
            the angular extent of its visible texels (+ 30 %), resampled from the fisheye (context)
  masked    the persp crop with the pixels outside the object's projected texels greyed
  combined  persp + masked features
Features are averaged over views and normalized. Each variant is also scored with the class set
restricted by geometry (area-weighted texel normals of the whole object: planar and facing up ->
ground classes, facing down -> ceiling, vertical -> wall-like classes, else the rest).
--gt <json>: {object: [acceptable classes]} -> accuracy per variant.

out_dir/objects.json   per object and variant: class, top-3 with similarities; geometry group
out_dir/features.npz   per variant: object ids, features (for offline re-scoring)
out_dir/sheet.jpg      contact sheet of the largest objects: best crop + predicted classes
"""
import argparse, json, os, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import label_bake as LB                               # noqa: E402
import radio_classes as RC                            # noqa: E402
from nvblox_textured_mesh import pipeline as P       # noqa: E402


def persp_crop(img_t, cam, Rt, tt, pts, S, pad):
    """Undistorted crop of S x S px: a virtual pinhole camera at the keyframe pose looking at the centroid
    direction of the world points pts, field of view from their angular extent (98 % quantile, + pad),
    resampled from img_t (1 x 3 x H x W, 0..1). Returns (crop, crop with the pixels outside the
    projected points greyed), both 3 x S x S."""
    import torch
    dev = img_t.device
    Hf, Wf = img_t.shape[-2:]
    pc = (pts - tt) @ Rt
    pn = torch.nn.functional.normalize(pc, dim=1)
    z = torch.nn.functional.normalize(pn.mean(0), dim=0)
    a = torch.acos((pn @ z).clamp(-1, 1))
    ang = torch.quantile(a, 0.98) if len(a) < 2**24 else a.max()
    half = min(max(float(ang) * (1 + pad) + np.radians(2), np.radians(8)), np.radians(65))
    f = (S / 2) / np.tan(half)
    x = torch.nn.functional.normalize(torch.linalg.cross(torch.tensor([0.0, 1.0, 0.0], device=dev), z), dim=0)
    y = torch.linalg.cross(z, x)
    g = torch.arange(S, device=dev).float() + 0.5 - S / 2
    gy, gx = torch.meshgrid(g / f, g / f, indexing="ij")
    rays = gx[..., None] * x + gy[..., None] * y + z
    u, v, _, _ = P.project(cam, rays.view(-1, 3), xp=torch)
    grid = torch.stack([(u + 0.5) / Wf * 2 - 1, (v + 0.5) / Hf * 2 - 1], -1).view(1, S, S, 2)
    cp = torch.nn.functional.grid_sample(img_t, grid, mode="bilinear", align_corners=False)[0]
    pv = pc @ torch.stack([x, y, z]).T
    uu = (f * pv[:, 0] / pv[:, 2] + S / 2).long().clamp(0, S - 1)
    vv = (f * pv[:, 1] / pv[:, 2] + S / 2).long().clamp(0, S - 1)
    fm = torch.zeros(S * S, device=dev); fm[vv * S + uu] = 1
    dil = max(3, int(S / 48) * 2 + 1)
    fm = torch.nn.functional.max_pool2d(fm.view(1, 1, S, S), dil, 1, dil // 2)[0] > 0
    return cp, torch.where(fm, cp, torch.full_like(cp, 0.5))


GROUND = ["floor", "pavement", "road", "grass", "cobblestone ground", "curb", "stairs", "flower bed"]
CEIL = ["ceiling", "roof"]
VERT = ["wall", "building facade", "window", "door", "glass door", "gate", "fence", "sign", "railing"]


def class_groups(classes):
    """Allowed classes per geometry group (up / down / vertical / other)."""
    groups = {"up": GROUND, "down": CEIL, "vertical": VERT,
              "other": [c for c in classes if c not in GROUND + CEIL + ["sky"]] + ["stairs", "flower bed"]}
    # sky is never a mesh surface: kept in the class list (its text embedding attracts sky-like crops
    # away from the real classes) but never assigned
    return {k: [c for c in dict.fromkeys(v) if c in classes] for k, v in groups.items()}


def geometry_group(normals):
    """Area-weighted (texel) normals of an object (world z up) -> (group, planarity, normal z)."""
    mn = normals.mean(0)
    Rl, nz = float(mn.norm()), float(mn[2] / mn.norm().clamp(min=1e-6))
    grp = ("up" if nz > 0.8 else "down" if nz < -0.8 else "vertical" if abs(nz) < 0.35 else "other") if Rl > 0.75 else "other"
    return grp, round(Rl, 3), round(nz, 3)


def gated_class(sim, classes, groups, group):
    """Best class within the geometry group; returns (class, similarity, margin to the 2nd in the group)."""
    import torch
    allowed = torch.tensor([classes.index(c) for c in groups[group]], device=sim.device)
    sv, si = torch.topk(sim[allowed], min(2, len(allowed)))
    margin = float(sv[0] - sv[1]) if len(sv) > 1 else 1.0
    return classes[int(allowed[si[0]])], round(float(sv[0]), 4), round(margin, 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("export"); ap.add_argument("keyframes"); ap.add_argument("labels"); ap.add_argument("out")
    ap.add_argument("--classes", default=RC.CLASSES)
    ap.add_argument("--views", type=int, default=3)
    ap.add_argument("--crop", type=int, default=384)
    ap.add_argument("--pad", type=float, default=0.3)
    ap.add_argument("--min_texels", type=int, default=150, help="visible texels for a usable view")
    ap.add_argument("--sheet", type=int, default=48, help="objects on the contact sheet")
    ap.add_argument("--gpu_gb", type=float, default=2.0)
    ap.add_argument("--gt", default="")
    ap.add_argument("--sheet_offset", type=int, default=0)
    a = ap.parse_args()
    import cv2, torch
    classes = [c.strip() for c in a.classes.split(",") if c.strip()]
    os.makedirs(a.out, exist_ok=True)
    temb = torch.from_numpy(RC.text_embeddings(classes, os.path.dirname(os.path.abspath(a.out)))).cuda()
    dev = "cuda"
    torch.cuda.set_per_process_memory_fraction(min(1.0, a.gpu_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    idx, pos, nrm, chunks = LB.texels(a.export)
    label = np.load(f"{a.labels}/texel_label.npy")
    pos_t = torch.from_numpy(pos).to(dev); nrm_t = torch.from_numpy(nrm).to(dev)
    lab_t = torch.from_numpy(label.astype(np.int64)).to(dev)
    del pos, nrm
    cos_max = float(np.cos(np.radians(85.0)))
    src = P.KeyframeSource(a.keyframes)
    mask_cache = {}
    best = {}            # object -> list of (score, keyframe row index, bbox full res, visible texel indices)
    t0 = time.time()
    for ri, r in enumerate(src.rows):
        Wf, Hf = int(r["width"]), int(r["height"])
        W, H = Wf // 2, Hf // 2
        cam = P.kf_camera(r, 0.5)
        mname = r.get("mask_file") or ""
        valid = mask_cache.get(mname)
        if valid is None:
            mk = src.mask(r)
            valid = None if mk is None else torch.from_numpy(cv2.resize(mk, (W, H), interpolation=cv2.INTER_NEAREST) > 0).to(dev)
            if len(mask_cache) < 32:
                mask_cache[mname] = valid
        vis, pix = LB.visible(pos_t, nrm_t, r, cam, W, H, valid, 25.0, cos_max)
        o = lab_t[vis]
        s = o > 0
        if not s.any():
            continue
        o, pv = o[s], pix[vis[s]]
        ids, inv, cnt = torch.unique(o, return_inverse=True, return_counts=True)
        u, v = (pv % W).float(), (pv // W).float()
        big = 1e9
        x0 = torch.full((len(ids),), big, device=dev).scatter_reduce(0, inv, u, "amin")
        x1 = torch.full((len(ids),), -big, device=dev).scatter_reduce(0, inv, u, "amax")
        y0 = torch.full((len(ids),), big, device=dev).scatter_reduce(0, inv, v, "amin")
        y1 = torch.full((len(ids),), -big, device=dev).scatter_reduce(0, inv, v, "amax")
        cx = torch.zeros(len(ids), device=dev).index_add_(0, inv, u) / cnt
        cy = torch.zeros(len(ids), device=dev).index_add_(0, inv, v) / cnt
        # score: visible texels, less near the fisheye border (strong distortion)
        rad = torch.sqrt((cx / W - 0.5) ** 2 + (cy / H - 0.5) ** 2) / 0.5
        score = cnt.float() * (1.0 - 0.6 * rad.clamp(max=1.0))
        keep = cnt >= a.min_texels
        for j in torch.nonzero(keep).squeeze(1).tolist():
            g = int(ids[j]); sc = float(score[j])
            lst = best.setdefault(g, [])
            if len(lst) < a.views or sc > lst[-1][0]:
                fp = vis[s][inv == j]
                lst.append((sc, ri, (2 * float(x0[j]), 2 * float(y0[j]), 2 * float(x1[j]) + 2, 2 * float(y1[j]) + 2), fp))
                lst.sort(key=lambda x: -x[0]); del lst[a.views:]
    t1 = time.time()
    print(f"pass 1: {len(best)} objects with views, {(t1 - t0) / len(src.rows) * 1000:.0f} ms per keyframe", flush=True)
    m = torch.hub.load(RC.RADIO, "radio_model", source="local", version="c-radio_v3-b", progress=False,
                       skip_validation=True, adaptor_names=["siglip2"])
    m.adaptors["siglip2"].text_model = None
    m = m.eval().to(dev)
    # pass 2: crops grouped by keyframe
    by_kf = {}
    for g, lst in best.items():
        for sc, ri, bb, fp in lst:
            by_kf.setdefault(ri, []).append((g, bb, fp))
    variants = ("fisheye", "persp", "masked", "combined")
    feats = {k: {} for k in variants}
    sheet_crop = {}
    n_crops = 0
    t_net = 0.0
    S_ = a.crop
    for ri, items in sorted(by_kf.items()):
        r = src.rows[ri]
        img = cv2.cvtColor(cv2.imread(f"{a.keyframes}/{r['image_file']}"), cv2.COLOR_BGR2RGB)
        Hf, Wf = img.shape[:2]
        img_t = torch.from_numpy(img).to(dev).permute(2, 0, 1)[None].float() / 255
        cam = P.kf_camera(r, 1.0)
        R, tr = P.kf_pose(r)
        Rt = torch.from_numpy(R.astype(np.float32)).to(dev); tt = torch.from_numpy(tr.astype(np.float32)).to(dev)
        fish, persp, masked = [], [], []
        for g, (x0, y0, x1, y1), tid in items:
            side = max(x1 - x0, y1 - y0) * (1 + a.pad)
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            X0, Y0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
            X1, Y1 = int(min(Wf, cx + side / 2)), int(min(Hf, cy + side / 2))
            fish.append(torch.nn.functional.interpolate(img_t[:, :, Y0:Y1, X0:X1], size=(S_, S_), mode="bilinear", antialias=True)[0])
            cp, cm = persp_crop(img_t, cam, Rt, tt, pos_t[tid], S_, a.pad)
            persp.append(cp); masked.append(cm)
            if g not in sheet_crop:
                sheet_crop[g] = [(c.permute(1, 2, 0).clamp(0, 1) * 255).byte().cpu().numpy() for c in (fish[-1], persp[-1], masked[-1])]
        t = time.time()
        out = {}
        for name, batch in (("fisheye", fish), ("persp", persp), ("masked", masked)):
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                sm, _ = m(torch.stack(batch))["siglip2"]
            out[name] = torch.nn.functional.normalize(sm.float(), dim=-1)
        out["combined"] = torch.nn.functional.normalize(out["persp"] + out["masked"], dim=-1)
        for name in variants:
            for (g, _, _), f_ in zip(items, out[name]):
                feats[name][g] = feats[name].get(g, 0) + f_
        torch.cuda.synchronize(); t_net += time.time() - t
        n_crops += 3 * len(items)
    print(f"pass 2: {n_crops} crops, {1000 * t_net / n_crops:.1f} ms per crop, GPU {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB", flush=True)
    # geometry group per object from the texel normals (world z up)
    groups = class_groups(classes)
    geo = {g: geometry_group(nrm_t[lab_t == g]) for g in best}
    ids, counts = np.unique(label[label > 0], return_counts=True)
    tex = dict(zip(ids.tolist(), counts.tolist()))
    res = {}
    np.savez(f"{a.out}/features.npz", **{f"{n}_ids": np.array(list(feats[n])) for n in variants},
             **{n: torch.stack([torch.nn.functional.normalize(v, dim=0) for v in feats[n].values()]).cpu().numpy() for n in variants})
    for name, fd in feats.items():
        for g, f_ in fd.items():
            s_ = torch.nn.functional.normalize(f_, dim=0) @ temb.T
            tv, ti = torch.topk(s_, 3)
            d = res.setdefault(g, dict(texels=tex.get(g, 0), geometry=geo[g]))
            d[name] = [[classes[i], round(v, 4)] for i, v in zip(ti.tolist(), tv.tolist())]
            d[name + "+geo"] = list(gated_class(s_, classes, groups, geo[g][0]))
    json.dump(dict(classes=classes, groups=groups, objects=res), open(f"{a.out}/objects.json", "w"), indent=1)
    import collections
    for name in variants:
        print(name, dict(collections.Counter(d[name][0][0] for d in res.values()).most_common(12)))
    if a.gt:
        gt = {int(k): v for k, v in json.load(open(a.gt)).items()}
        for name in variants:
            for suf, pick in (("", lambda d: d[name][0][0]), ("+geo", lambda d: d[name + "+geo"][0])):
                ok = [g for g in gt if g in res and pick(res[g]) in gt[g]]
                print(f"accuracy {name + suf:14s} {len(ok)}/{len(gt)}")
    # contact sheet
    order = sorted(res, key=lambda g: -res[g]["texels"])[a.sheet_offset:a.sheet_offset + a.sheet]
    tiles = []
    for g in order:
        tile = np.hstack(sheet_crop[g])
        bar = np.full((70, tile.shape[1], 3), 255, np.uint8)
        d = res[g]
        cv2.putText(bar, f"#{g} [{d['geometry'][0]}] fisheye: {d['fisheye'][0][0]}  persp: {d['persp'][0][0]}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        cv2.putText(bar, f"masked: {d['masked'][0][0]}  combined: {d['combined'][0][0]}", (6, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 120), 2)
        cv2.putText(bar, f"combined+geo: {d['combined+geo'][0]}", (6, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (120, 0, 0), 2)
        tiles.append(np.vstack([tile, bar]))
    cols = 3
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 255))
    sheet = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    cv2.imwrite(f"{a.out}/sheet.jpg", cv2.cvtColor(cv2.resize(sheet, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    main()
