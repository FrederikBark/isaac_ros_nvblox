"""Open-vocabulary classes per object: C-RADIOv3 + SigLIP2 adaptor features averaged over each object's
texels in every keyframe, compared with text embeddings of class names.

radio_classes.py <export_dir> <keyframe_dir> <label_dir> <out_dir> [--classes a,b,...] [--res 1024]

label_dir: output of label_bake.py / online_labels.py (texel_label.npy, same texel order as
label_bake.texels(export)). Per keyframe (streaming, GPU): one RADIO forward pass, the visible
texels (label_bake.visible) -> their feature patch; per (object, patch) pair the texel count is the
weight, so each object accumulates a weighted sum of patch features (1152-d, ~5 KB per object).
At the end: cosine similarity to the class text embeddings (prompt ensemble), softmax with
SigLIP's logit scale. Text embeddings are cached in <out_dir>/../radio_text_<hash>.npz
(the SigLIP2 text tower is 0.7 B parameters and only loaded on the CPU when a class list is new).

out_dir/objects.json  per object: class, score, margin to the 2nd class, top-3, texels
out_dir/chunks/...    texels colored by class (render with compare_texel_vertex.py)
out_dir/legend.png
"""
import argparse, colorsys, hashlib, json, os, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import label_bake as LB                               # noqa: E402
from nvblox_textured_mesh import pipeline as P       # noqa: E402

RADIO = os.path.expanduser("~/ISAAC_ROS_WS/venvs/radio_src/RADIO")
CLASSES = ("window,door,glass door,tree,bush,hedge,grass,flower bed,planter,car,bicycle,person,road,"
           "pavement,cobblestone ground,curb,building facade,wall,ceiling,floor,stairs,railing,fence,"
           "pole,street lamp,sign,trash can,bench,pipe,gate,roof,sky")
TEMPLATES = ("a photo of a {}.", "a {} in a city.", "a close-up photo of a {}.", "a fisheye photo of a {}.")


def text_embeddings(classes, cache_dir):
    import torch
    key = hashlib.sha1(("|".join(classes) + "#" + "|".join(TEMPLATES)).encode()).hexdigest()[:12]
    f = f"{cache_dir}/radio_text_{key}.npz"
    if os.path.exists(f):
        return np.load(f)["emb"]
    m = torch.hub.load(RADIO, "radio_model", source="local", version="c-radio_v3-b", progress=False,
                       skip_validation=True, adaptor_names=["siglip2"])
    ad = m.adaptors["siglip2"]
    emb = []
    with torch.no_grad():
        for c in classes:
            e = ad.encode_text(ad.tokenizer([t.format(c) for t in TEMPLATES]), normalize=True).float().mean(0)
            emb.append(torch.nn.functional.normalize(e, dim=0).numpy())
    emb = np.stack(emb)
    np.savez(f, emb=emb, classes=np.array(classes))
    return emb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("export"); ap.add_argument("keyframes"); ap.add_argument("labels"); ap.add_argument("out")
    ap.add_argument("--classes", default=CLASSES)
    ap.add_argument("--res", type=int, default=1024, help="RADIO input width")
    ap.add_argument("--label_scale", type=float, default=0.5, help="visibility resolution (as the labels)")
    ap.add_argument("--max_dist", type=float, default=25.0)
    ap.add_argument("--max_angle", type=float, default=85.0)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--gpu_gb", type=float, default=2.0)
    a = ap.parse_args()
    import cv2, torch
    classes = [c.strip() for c in a.classes.split(",") if c.strip()]
    os.makedirs(a.out, exist_ok=True)
    temb = torch.from_numpy(text_embeddings(classes, os.path.dirname(os.path.abspath(a.out)))).cuda()
    dev = "cuda"
    torch.cuda.set_per_process_memory_fraction(min(1.0, a.gpu_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    m = torch.hub.load(RADIO, "radio_model", source="local", version="c-radio_v3-b", progress=False,
                       skip_validation=True, adaptor_names=["siglip2"])
    m.adaptors["siglip2"].text_model = None
    m = m.eval().to(dev)
    idx, pos, nrm, chunks = LB.texels(a.export)
    label = np.load(f"{a.labels}/texel_label.npy")
    assert len(label) == len(pos), (len(label), len(pos))
    pos_t = torch.from_numpy(pos).to(dev); nrm_t = torch.from_numpy(nrm).to(dev)
    lab_t = torch.from_numpy(label.astype(np.int64)).to(dev)
    n_obj = int(label.max()) + 1
    acc = torch.zeros((n_obj, temb.shape[1]), device=dev)
    wsum = torch.zeros(n_obj, device=dev)
    cos_max = float(np.cos(np.radians(a.max_angle)))
    src = P.KeyframeSource(a.keyframes)
    mask_cache = {}
    T = dict(radio=0.0, project=0.0)
    k = 0
    for r in src.rows[::a.stride]:
        img = cv2.cvtColor(cv2.imread(f"{a.keyframes}/{r['image_file']}"), cv2.COLOR_BGR2RGB)
        Wf, Hf = int(r["width"]), int(r["height"])
        t0 = time.time()
        x = torch.from_numpy(img).to(dev).permute(2, 0, 1)[None].float() / 255
        rh, rw = m.get_nearest_supported_resolution(int(round(a.res * Hf / Wf)), a.res)
        x = torch.nn.functional.interpolate(x, size=(rh, rw), mode="bilinear", antialias=True)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            _, f = m(x)["siglip2"]
        ph, pw = rh // m.patch_size, rw // m.patch_size
        f = f[0].float()                                          # (ph * pw) x 1152
        torch.cuda.synchronize(); t1 = time.time(); T["radio"] += t1 - t0
        W, H = int(Wf * a.label_scale), int(Hf * a.label_scale)
        cam = P.kf_camera(r, a.label_scale)
        mname = r.get("mask_file") or ""
        valid = mask_cache.get(mname)
        if valid is None:
            mk = src.mask(r)
            valid = None if mk is None else torch.from_numpy(cv2.resize(mk, (W, H), interpolation=cv2.INTER_NEAREST) > 0).to(dev)
            if len(mask_cache) < 32:
                mask_cache[mname] = valid
        vis, pix = LB.visible(pos_t, nrm_t, r, cam, W, H, valid, a.max_dist, cos_max)
        o = lab_t[vis]
        s = o > 0
        if s.any():
            pv = pix[vis[s]]
            patch = ((pv // W) * ph // H) * pw + (pv % W) * pw // W
            key = o[s] * (ph * pw) + patch
            uk, cnt = torch.unique(key, return_counts=True)
            acc.index_add_(0, uk // (ph * pw), f[uk % (ph * pw)] * cnt[:, None].float())
            wsum.index_add_(0, uk // (ph * pw), cnt.float())
        torch.cuda.synchronize(); T["project"] += time.time() - t1
        k += 1
        if k % 50 == 0:
            print(f"{k} keyframes, ms per keyframe: " + ", ".join(f"{q} {1000 * v / k:.0f}" for q, v in T.items()) +
                  f", GPU {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB", flush=True)
    feat = torch.nn.functional.normalize(acc, dim=1)
    sim = feat @ temb.T                                           # objects x classes
    prob = torch.softmax(sim * 100.0, dim=1)
    top = torch.topk(sim, 3, dim=1)
    ids, counts = np.unique(label[label > 0], return_counts=True)
    objs = {}
    for g, c in zip(ids.tolist(), counts.tolist()):
        if wsum[g] <= 0:
            continue
        ti, tv = top.indices[g].tolist(), top.values[g].tolist()
        objs[g] = dict(cls=classes[ti[0]], sim=round(tv[0], 4), margin=round(tv[0] - tv[1], 4),
                       prob=round(float(prob[g, ti[0]]), 3), top3=[[classes[i], round(v, 4)] for i, v in zip(ti, tv)],
                       texels=c, weight=float(wsum[g]))
    json.dump(dict(classes=classes, objects=objs, ms_per_keyframe={q: 1000 * v / max(k, 1) for q, v in T.items()}),
              open(f"{a.out}/objects.json", "w"), indent=1)
    np.save(f"{a.out}/object_features.npy", feat.cpu().numpy())
    # texels colored by class: write_labels colors by ID, so map object -> class index + 1
    lut = np.zeros(n_obj, np.int64)
    for g, d in objs.items():
        lut[g] = classes.index(d["cls"]) + 1
    LB.write_labels(lut[label], chunks, a.export, a.out)
    pal = (np.array([colorsys.hsv_to_rgb((i * 0.618034) % 1.0, 0.75, 0.95) for i in range(len(classes) + 1)]) * 255)
    used = sorted({d["cls"] for d in objs.values()}, key=classes.index)
    leg = np.full((34 * ((len(used) + 3) // 4) + 10, 1400, 3), 255, np.uint8)
    for i, c in enumerate(used):
        x0, y0 = (i % 4) * 350 + 10, (i // 4) * 34 + 8
        n_c = sum(1 for d in objs.values() if d["cls"] == c)
        cv2.rectangle(leg, (x0, y0), (x0 + 26, y0 + 24), tuple(int(v) for v in pal[classes.index(c) + 1][::-1]), -1)
        cv2.putText(leg, f"{c} ({n_c})", (x0 + 34, y0 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    cv2.imwrite(f"{a.out}/legend.png", leg)
    print(f"done: {len(objs)} objects, {k} keyframes; ms per keyframe: " +
          ", ".join(f"{q} {1000 * v / max(k, 1):.0f}" for q, v in T.items()) +
          f"; GPU peak {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB", flush=True)
    for c in used:
        print(f"  {c}: {sum(1 for d in objs.values() if d['cls'] == c)} objects, "
              f"{sum(d['texels'] for d in objs.values() if d['cls'] == c)} texels")


if __name__ == "__main__":
    main()
