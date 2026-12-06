"""Open-vocabulary classes per object from crops: the K best views of each object (most visible texels,
near the image center), cropped around the object's projected texels, encoded by C-RADIOv3-B; the
SigLIP2 adaptor's summary token (the part RADIO aligns with SigLIP2's image embedding) is compared
with the class text embeddings.

radio_crops.py <export_dir> <keyframe_dir> <label_dir> <out_dir> [--views 3] [--classes ...]

Pass 1 (no network): visibility per keyframe, per object its bbox and visible texel count; the K best
views per object are kept (online: a fixed-size top-K per object, updated per keyframe).
Pass 2: per view two crops, with context (bbox + 30 %) and masked (pixels outside the object's
projected texels greyed); 384 px, batched. Features averaged over views and normalized.

out_dir/objects.json   per object and variant: class, top-3 with similarities
out_dir/sheet.jpg      contact sheet of the largest objects: best crop + predicted classes
"""
import argparse, json, os, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import label_bake as LB                               # noqa: E402
import radio_classes as RC                            # noqa: E402
from nvblox_textured_mesh import pipeline as P       # noqa: E402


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
    best = {}            # object -> list of (score, keyframe row index, bbox full res, pixel footprint (half res))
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
                fp = pv[inv == j].cpu().numpy()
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
    feats = {k: {} for k in ("context", "masked", "patch")}
    sheet_crop = {}
    n_crops = 0
    t_net = 0.0
    for ri, items in sorted(by_kf.items()):
        r = src.rows[ri]
        img = cv2.cvtColor(cv2.imread(f"{a.keyframes}/{r['image_file']}"), cv2.COLOR_BGR2RGB)
        Hf, Wf = img.shape[:2]
        W, H = Wf // 2, Hf // 2
        ctx, msk = [], []
        for g, (x0, y0, x1, y1), fp in items:
            w_, h_ = x1 - x0, y1 - y0
            side = max(w_, h_) * (1 + a.pad)
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            X0, Y0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
            X1, Y1 = int(min(Wf, cx + side / 2)), int(min(Hf, cy + side / 2))
            crop = img[Y0:Y1, X0:X1]
            fm = np.zeros((H, W), np.uint8); fm[fp // W, fp % W] = 1
            fm = cv2.dilate(cv2.resize(fm, (Wf, Hf), interpolation=cv2.INTER_NEAREST), np.ones((9, 9), np.uint8))[Y0:Y1, X0:X1] > 0
            mc = crop.copy(); mc[~fm] = 128
            ctx.append(cv2.resize(crop, (a.crop, a.crop), interpolation=cv2.INTER_AREA))
            msk.append(cv2.resize(mc, (a.crop, a.crop), interpolation=cv2.INTER_AREA))
            if g not in sheet_crop:
                sheet_crop[g] = (ctx[-1], msk[-1])
        t = time.time()
        for name, batch in (("context", ctx), ("masked", msk)):
            x = torch.from_numpy(np.stack(batch)).to(dev).permute(0, 3, 1, 2).float() / 255
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                sm, pf = m(x)["siglip2"]
            sm = torch.nn.functional.normalize(sm.float(), dim=-1)
            for (g, _, _), f_ in zip(items, sm):
                feats[name][g] = feats[name].get(g, 0) + f_
            if name == "masked":      # patch tokens inside the object footprint of the masked crop
                pf = torch.nn.functional.normalize(pf.float().mean(1), dim=-1)
                for (g, _, _), f_ in zip(items, pf):
                    feats["patch"][g] = feats["patch"].get(g, 0) + f_
        torch.cuda.synchronize(); t_net += time.time() - t
        n_crops += 2 * len(items)
    print(f"pass 2: {n_crops} crops, {1000 * t_net / n_crops:.1f} ms per crop, GPU {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB", flush=True)
    ids, counts = np.unique(label[label > 0], return_counts=True)
    tex = dict(zip(ids.tolist(), counts.tolist()))
    res = {}
    for name, fd in feats.items():
        for g, f_ in fd.items():
            s = torch.nn.functional.normalize(f_, dim=0) @ temb.T
            tv, ti = torch.topk(s, 3)
            res.setdefault(g, dict(texels=tex.get(g, 0)))[name] = [[classes[i], round(v, 4)] for i, v in zip(ti.tolist(), tv.tolist())]
    json.dump(dict(classes=classes, objects=res), open(f"{a.out}/objects.json", "w"), indent=1)
    for name in feats:
        import collections
        print(name, dict(collections.Counter(d[name][0][0] for d in res.values() if name in d).most_common(14)))
    # contact sheet
    order = sorted(res, key=lambda g: -res[g]["texels"])[:a.sheet]
    tiles = []
    for g in order:
        c, mc = sheet_crop[g]
        tile = np.hstack([c, mc])
        bar = np.full((70, tile.shape[1], 3), 255, np.uint8)
        d = res[g]
        cv2.putText(bar, f"#{g} ctx: {d['context'][0][0]} / {d['context'][1][0]}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        cv2.putText(bar, f"masked: {d['masked'][0][0]} / {d['masked'][1][0]}", (6, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 120), 2)
        cv2.putText(bar, f"patch: {d['patch'][0][0]}", (6, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (120, 0, 0), 2)
        tiles.append(np.vstack([tile, bar]))
    cols = 4
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 255))
    sheet = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    cv2.imwrite(f"{a.out}/sheet.jpg", cv2.cvtColor(cv2.resize(sheet, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    main()
