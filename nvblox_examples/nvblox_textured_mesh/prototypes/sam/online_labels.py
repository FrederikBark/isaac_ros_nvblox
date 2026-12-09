"""Online SAM labelling of the texels of a textured export: one image encoding per keyframe, box prompts
for the known objects, automatic point prompts only where no known object covers the image.

online_labels.py <export_dir> <keyframe_dir> <out_dir> [--discover_every 1] [--grid 32] ...

Per keyframe, in recording order, with all state on the GPU (as a live node would run it):
 1. encode the image once (SAM2.1-small, half resolution)
 2. visible texels (label_bake.visible)
 3. prompts: every object that already has votes and >= --min_prompt texels visible gets a box
    (2 / 98 % quantiles of its projected texels) and one interior point; SAM's mask is accepted if
    it is confident and agrees with the object's footprint (recall, little overlap with other objects)
 4. discovery (every --discover_every keyframes): a point grid restricted to image areas that no
    accepted mask covers and where texels are visible; multimask output filtered as SAM2's automatic
    generator does (predicted IoU, stability, NMS), but entirely on the GPU without RLE / hole filling
 5. voting: prompt masks vote for their object directly, discovered masks are associated by IoU
    (label_bake.associate); same two-candidate voting and final labels as label_bake.py

Output as label_bake.py (chunks/<name>_label.png, blended JPGs, texel_label.npy) plus timings, and the
evidence for a later voting on the refined objects (MetaObjects.MD §3.19):
 - observations.npz: one row per (view, mask, object) that voted: keyframe, view, camera, mask source
   (SAM2 prompt / SAM2 discovery / SAM3 + prompt), SAM score, mask area, votes (texels), the object's
   visible texels in this view before the vote (0: new object), mean distance, mean |cos| incidence, mean
   angle of the texels' rays to the camera's optical axis (fisheye: image radius), whether the mask touches
   the robot / image border; with --classify also one row per RADIO crop (crop_*: object, keyframe, view
   score, top class and similarity). Columns and code tables in observations.json.
 - state.npz additionally: min_dist (closest distance) and best_cos (best incidence) per texel.
"""
import argparse, faulthandler, os, signal, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import label_bake as LB                               # noqa: E402
from nvblox_textured_mesh import pipeline as P       # noqa: E402

IGNORE = LB.IGNORE


def group_quantiles(o, x, n_groups, starts, cnt, qs):
    """Per group quantiles of x (o = group index 0..n_groups-1)."""
    import torch
    key = o * (int(x.max()) + 1) + x
    sx = x[torch.argsort(key)]
    return [sx[starts + (q * (cnt - 1)).long()] for q in qs]


def decode_lowres(pred, coords, labels):
    """SAM2ImagePredictor._predict for point prompts without upsampling: low-res mask logits
    (B x 3 x 256 x 256) and predicted IoUs, so discovery filters before paying for full resolution."""
    sparse, dense = pred.model.sam_prompt_encoder(points=(coords, labels), boxes=None, masks=None)
    hr = [lv[-1].unsqueeze(0) for lv in pred._features["high_res_feats"]]
    low, ious, _, _ = pred.model.sam_mask_decoder(
        image_embeddings=pred._features["image_embed"][-1].unsqueeze(0), image_pe=pred.model.sam_prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense, multimask_output=True,
        repeat_image=coords.shape[0] > 1, high_res_features=hr)
    return low, ious


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("export"); ap.add_argument("keyframes"); ap.add_argument("out")
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--discover_every", type=int, default=1, help="discovery on every n-th keyframe (0 = only while no objects)")
    ap.add_argument("--grid", type=int, default=32, help="discovery point grid per side (full image)")
    ap.add_argument("--min_uncovered", type=float, default=0.02, help="skip discovery below this share of uncovered pixels")
    ap.add_argument("--min_prompt", type=int, default=200, help="visible texels of an object for a box prompt")
    ap.add_argument("--max_prompts", type=int, default=64)
    ap.add_argument("--prompt_score", type=float, default=0.6)
    ap.add_argument("--prompt_recall", type=float, default=0.5)
    ap.add_argument("--prompt_other", type=float, default=0.3, help="max share of the mask on other objects")
    ap.add_argument("--grow_px", type=int, default=8, help="prompt masks are clipped to the object's footprint dilated by this (-1: off)")
    ap.add_argument("--max_outside", type=float, default=0.25, help="reject prompt masks with more than this share outside the dilated footprint")
    ap.add_argument("--max_overlap", type=float, default=0.2, help="discovered masks: max share on prompt masks")
    ap.add_argument("--erode", type=int, default=3)
    ap.add_argument("--iou", type=float, default=0.3)
    ap.add_argument("--max_dist", type=float, default=25.0)
    ap.add_argument("--max_angle", type=float, default=85.0)
    ap.add_argument("--min_texels", type=int, default=300)
    ap.add_argument("--min_object", type=int, default=300)
    ap.add_argument("--gpu_gb", type=float, default=3.0)
    ap.add_argument("--limit", type=int, default=0, help="stop after this many keyframes (timing)")
    ap.add_argument("--debug_every", type=int, default=0, help="write an overlay image every n keyframes")
    ap.add_argument("--disc_batch", type=int, default=64, help="discovery points per SAM call (GPU peak)")
    ap.add_argument("--classify", action="store_true", help="RADIO class per object from its best views (radio_crops.py)")
    ap.add_argument("--views", type=int, default=3, help="views kept per object for the class")
    ap.add_argument("--max_crops", type=int, default=8, help="crops per keyframe (objects whose view improves most)")
    ap.add_argument("--min_view", type=int, default=150, help="visible texels of an object for a view")
    ap.add_argument("--persp", default="", help="virtual pinhole views name:yaw:pitch:every,... instead of the fisheye "
                    "(e.g. f:0:55:1,l:-60:40:2:2); every = on every n-th keyframe, optional 5th field: discovery on every n-th use of the view")
    ap.add_argument("--persp_size", type=int, default=1024, help="view size in px (SAM2 works at 1024)")
    ap.add_argument("--persp_fov", type=float, default=90.0)
    ap.add_argument("--persp_min_valid", type=float, default=0.3, help="skip a view with less image / non-robot area")
    ap.add_argument("--parts", action="store_true", help="parts inside large objects (windows in a facade): discovery "
                    "inside large masks, smaller masks win, parts do not count against or inside the large object's prompt mask")
    ap.add_argument("--part_share", type=float, default=0.8, help="share of an object inside a prompt mask to be its part")
    ap.add_argument("--part_size", type=float, default=0.5, help="a part has at most this share of the larger object's size")
    ap.add_argument("--big_mask", type=float, default=0.08, help="masks above this share of the valid image are large (--parts)")
    ap.add_argument("--seed_tries", type=int, default=0, help="skip discovery seeds on texels already searched in this "
                    "many discovery runs (0: off)")
    ap.add_argument("--disc_lowres", action="store_true", help="discovery: filter the masks (IoU, stability) at "
                    "SAM's 256 px before upsampling only the kept ones")
    ap.add_argument("--profile", action="store_true", help="extra timings (GPU syncs)")
    ap.add_argument("--sam3", default="", help="SAM3 text prompts (comma separated, 'default': sam3_views.DEFAULT_PROMPTS) on "
                    "the virtual views: instances go before SAM2's discovery, become / extend objects by IoU and vote "
                    "for their object's class (overrides RADIO)")
    ap.add_argument("--sam3_views", default="", help="views with SAM3 (names of --persp, default: all)")
    ap.add_argument("--sam3_every", type=int, default=1, help="SAM3 on every n-th use of a view")
    ap.add_argument("--sam3_second", type=int, default=1,
                    help="SAM3 instances also continue an object of their class that is the second vote candidate "
                         "of the texels (a door inside a wall object: otherwise every door mask starts a new object)")
    ap.add_argument("--sam3_threshold", type=float, default=0.6)
    ap.add_argument("--sam3_grow_px", type=int, default=2, help="SAM2 prompt masks of objects with SAM3 votes are "
                    "clipped to their footprint dilated by this (instead of --grow_px): only SAM3 instances extend them")
    ap.add_argument("--sam3_share", type=float, default=0.5, help="SAM3 class if its votes reach this share of the "
                    "object's visible texel-views in views with SAM3")
    ap.add_argument("--gt", default="", help="{object: [classes]} json -> accuracy (object IDs of the same run)")
    a = ap.parse_args()
    faulthandler.register(signal.SIGUSR1, all_threads=True)   # kill -USR1 <pid> dumps the stacks to stderr
    import cv2, torch
    from torchvision.ops.boxes import batched_nms
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    from sam2.utils.amg import calculate_stability_score, batched_mask_to_box
    dev = "cuda"
    torch.cuda.set_per_process_memory_fraction(min(1.0, a.gpu_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    pred = SAM2ImagePredictor(build_sam2(
        "configs/sam2.1/sam2.1_hiera_s.yaml",
        os.path.expanduser("~/ISAAC_ROS_WS/venvs/sam/weights/sam2.1_hiera_small.pt"), device=dev))
    s3 = None
    if a.sam3:
        import sam3_views as S3V
        s3_prompts = [q.strip() for q in (S3V.DEFAULT_PROMPTS if a.sam3 == "default" else a.sam3).split(",") if q.strip()]
        s3 = S3V.Sam3(s3_prompts, threshold=a.sam3_threshold)
        s3_votes = {}        # object -> {prompt index: texel-views}
        s3_seen = {}         # object -> its visible texel-views in views with SAM3
        s3_names = set(v for v in a.sam3_views.split(",") if v)
    if a.classify:
        import radio_crops as RCR
        import radio_classes as RC
        classes = [c.strip() for c in RC.CLASSES.split(",")]
        os.makedirs(a.out, exist_ok=True)
        temb = torch.from_numpy(RC.text_embeddings(classes, os.path.dirname(os.path.abspath(a.out)))).to(dev)
        radio = torch.hub.load(RC.RADIO, "radio_model", source="local", version="c-radio_v3-b", progress=False,
                               skip_validation=True, adaptor_names=["siglip2"])
        radio.adaptors["siglip2"].text_model = None
        radio = radio.eval().to(dev)
        views = {}           # object -> list of (score, feature), best first
    t0 = time.time()
    idx, pos, nrm, chunks = LB.texels(a.export)
    print(f"{len(pos)} texels in {len(chunks)} chunks ({time.time() - t0:.1f} s)", flush=True)
    pos_t = torch.from_numpy(pos).to(dev); nrm_t = torch.from_numpy(nrm).to(dev)
    del pos, nrm
    n = len(pos_t)
    id1 = torch.zeros(n, dtype=torch.int32, device=dev); w1 = torch.zeros(n, device=dev)
    seen_n = torch.zeros(n, dtype=torch.int16, device=dev)    # keyframes in which a texel is visible
    masked_n = torch.zeros(n, dtype=torch.int16, device=dev)  # ... and inside a mask (not at an edge)
    tried_n = torch.zeros(n, dtype=torch.int16, device=dev)   # discovery runs in which a texel was in the free area
    id2 = torch.zeros(n, dtype=torch.int32, device=dev); w2 = torch.zeros(n, device=dev)
    min_dist = torch.full((n,), float("inf"), device=dev)      # closest distance of a visible texel
    best_cos = torch.zeros(n, device=dev)                       # best incidence (|cos| normal vs ray)
    obs = []             # per view: dict of column tensors (observation log)
    crop_obs = []        # per RADIO crop: (object, keyframe, view score, class index, similarity)
    view_names, cam_names = [], []
    next_id = 1
    cos_max = float(np.cos(np.radians(a.max_angle)))
    src = P.KeyframeSource(a.keyframes)
    rows = src.rows[:a.limit] if a.limit else src.rows
    T = dict(load=0.0, encode=0.0, visibility=0.0, prompts=0.0, discovery=0.0, vote=0.0)
    if a.sam3:
        T["sam3"] = 0.0
    if a.classify:
        T["classify"] = 0.0
    stats = dict(keyframes=0, matched=0, created=0, dropped=0, prompts=0, accepted=0,
                 discovery_runs=0, discovery_points=0, discovered=0)
    mask_cache = {}
    if a.classify:
        stats["crops"] = 0
    if a.debug_every:
        os.makedirs(f"{a.out}/debug", exist_ok=True)

    def sync():
        torch.cuda.synchronize()
        return time.time()

    def label_view(img, cam, rr, valid, tag, disc_every, view_k, vname=""):
        """SAM prompts, discovery and votes for one image (fisheye or virtual pinhole view) with camera
        cam and pose row rr; img RGB uint8 H x W x 3, valid robot / image-circle mask H x W."""
        nonlocal next_id
        H, W = img.shape[:2]
        t1 = time.time()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            pred.set_image(img)
        t2 = sync(); T["encode"] += t2 - t1
        vis, pix = LB.visible(pos_t, nrm_t, rr, cam, W, H, valid, a.max_dist, cos_max)
        seen_n[vis] += 1
        pv = pix[vis]
        # geometry of the visible texels: distance, incidence, angle to the camera's optical axis
        Rr_, tr_ = P.kf_pose(rr)
        cc_ = torch.from_numpy(tr_.astype(np.float32)).to(dev)
        ax_ = torch.from_numpy(np.asarray(rr.get("_axis", Rr_[:, 2]), dtype=np.float32)).to(dev)
        ray_ = pos_t[vis] - cc_
        dist_v = ray_.norm(dim=1).clamp(min=1e-6)
        cos_v = ((nrm_t[vis] * ray_).sum(1) / dist_v).abs()
        off_v = torch.rad2deg(torch.acos(((ray_ @ ax_) / dist_v).clamp(-1, 1)))
        min_dist[vis] = torch.minimum(min_dist[vis], dist_v)
        best_cos[vis] = torch.maximum(best_cos[vis], cos_v)
        obj = torch.where((w1[vis] >= 1) & (w1[vis] > w2[vis]), id1[vis], 0).long()
        t3 = sync(); T["visibility"] += t3 - t2

        # --- 3. box prompts for known objects
        li = torch.zeros(H * W, dtype=torch.int32, device=dev)     # slot per pixel; slot -> object in slot_obj
        slot_obj = [0]
        slot_area = [0]
        slot_score = [0.0]
        slot_src = [-1]        # 0 SAM2 prompt, 1 SAM2 discovery, 2 SAM3 instance
        dbg_boxes = []
        sel = obj > 0
        if sel.any():
            o_all = obj[sel]
            uu, vv = pv[sel] % W, pv[sel] // W
            ids, inv, cnt = torch.unique(o_all, return_inverse=True, return_counts=True)
            starts = torch.cumsum(cnt, 0) - cnt
            x0, x1, xm = group_quantiles(inv, uu, len(ids), starts, cnt, (0.02, 0.98, 0.5))
            y0, y1, ym = group_quantiles(inv, vv, len(ids), starts, cnt, (0.02, 0.98, 0.5))
            # interior point: the object's texel closest to its median position
            d = (uu - xm[inv]) ** 2 + (vv - ym[inv]) ** 2
            dmin = torch.full((len(ids),), 2**62, dtype=torch.long, device=dev).scatter_reduce(0, inv, d, "amin")
            ar = torch.arange(len(inv), device=dev)
            best = torch.full((len(ids),), len(inv), dtype=torch.long, device=dev).scatter_reduce(
                0, inv, torch.where(d == dmin[inv], ar, len(inv)), "amin")
            ok = (cnt >= a.min_prompt) & (x1 - x0 >= 8) & (y1 - y0 >= 8)
            cand = torch.nonzero(ok).squeeze(1)
            cand = cand[torch.argsort(cnt[cand], descending=True)][:a.max_prompts]
            if len(cand):
                boxes = torch.stack([x0, y0, x1 + 1, y1 + 1], 1)[cand].float()
                pts = torch.stack([uu[best[cand]], vv[best[cand]]], 1).float()[:, None, :] + 0.5
                oids = ids[cand]
                accepted = []
                for b in range(0, len(cand), 32):
                    sl = slice(b, b + 32)
                    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                        _, coords, labels, box = pred._prep_prompts(pts[sl], torch.ones(pts[sl].shape[:2], dtype=torch.int, device=dev),
                                                                    boxes[sl], None, normalize_coords=True)
                        masks, score, _ = pred._predict(coords, labels, box, multimask_output=False)
                    mk = masks[:, 0].reshape(len(oids[sl]), -1) & valid.view(1, -1)
                    in_m = mk[:, pv[sel]]                                   # B x visible object texels
                    own = o_all[None, :] == oids[sl, None]
                    recall = (in_m & own).sum(1).float() / cnt[cand[sl]].float()
                    part_t = torch.zeros_like(own)
                    if a.parts:
                        # objects mostly inside this mask and much smaller than the prompted one are its parts
                        # (windows in a facade): they do not count as "other" and stay out of the mask
                        inside = torch.zeros((len(own), len(ids)), device=dev).index_add_(1, inv, in_m.float())
                        part = (inside / cnt[None].float() >= a.part_share) & (cnt[None] < a.part_size * cnt[cand[sl], None])
                        part[torch.arange(len(own), device=dev), cand[sl]] = False
                        part_t = part[:, inv]
                    other = (in_m & ~own & ~part_t).sum(1).float() / in_m.sum(1).clamp(min=1).float()
                    acc = (score[:, 0].float() >= a.prompt_score) & (recall >= a.prompt_recall) & (other <= a.prompt_other)
                    if a.grow_px >= 0:
                        # footprint of the object's projected texels, dilated: a mask mostly outside it leaked
                        # (e.g. onto unlabelled wall around a door) -> reject; otherwise clip it, so an object
                        # grows by at most grow_px per view
                        kk, jj = torch.nonzero(own | part_t, as_tuple=True)
                        fp = torch.zeros((len(own), H * W), device=dev)
                        fp[kk, pv[sel][jj]] = 1
                        k_ = 2 * a.grow_px + 1
                        fp0 = fp
                        fp = torch.nn.functional.max_pool2d(fp.view(-1, 1, H, W), k_, 1, a.grow_px).view(len(own), -1) > 0
                        if s3 is not None and s3_votes:
                            thing = torch.tensor([int(g_) in s3_votes for g_ in oids[sl].tolist()], device=dev)
                            if thing.any():
                                k3 = 2 * a.sam3_grow_px + 1
                                fpt = torch.nn.functional.max_pool2d(fp0[thing].view(-1, 1, H, W), k3, 1, a.sam3_grow_px).view(-1, H * W) > 0
                                fp[thing] = fpt
                                stats["sam3_tight_prompts"] = stats.get("sam3_tight_prompts", 0) + int(thing.sum())
                        outside = (mk & ~fp).sum(1).float() / mk.sum(1).clamp(min=1).float()
                        acc &= outside <= a.max_outside
                        mk = mk & fp
                    if a.parts and part_t.any():
                        kk, jj = torch.nonzero(part_t, as_tuple=True)
                        pp = torch.zeros((len(own), H * W), device=dev)
                        pp[kk, pv[sel][jj]] = 1
                        pp = torch.nn.functional.max_pool2d(pp.view(-1, 1, H, W), 3, 1, 1).view(len(own), -1) > 0
                        mk = mk & ~pp
                        stats["part_pixels_removed"] = stats.get("part_pixels_removed", 0) + int((pp.sum(1) > 0).sum())
                        stats["leak_rejected"] = stats.get("leak_rejected", 0) + int(((outside > a.max_outside) & (score[:, 0].float() >= a.prompt_score)).sum())
                    stats["prompts"] += len(oids[sl])
                    for j in torch.nonzero(acc).squeeze(1).tolist():
                        accepted.append((int(mk[j].sum()), mk[j], int(oids[sl][j]), float(score[j, 0])))
                    dbg_boxes += [(boxes[sl][j].tolist(), int(oids[sl][j]), bool(acc[j])) for j in range(len(oids[sl]))]
                for area, m_, o_, sc_p in sorted(accepted, key=lambda x: -x[0]):      # small masks over large ones
                    slot_obj.append(o_)
                    slot_area.append(area)
                    slot_score.append(sc_p); slot_src.append(0)
                    li[m_] = len(slot_obj) - 1
                stats["accepted"] += len(accepted)
        n_prompt_slots = len(slot_obj)
        t4 = sync(); T["prompts"] += t4 - t3

        # --- 3b. SAM3 instances (text prompts): before discovery, over the prompt masks (they are associated
        # by IoU like discovered masks, so an instance continues its object); small instances over large ones
        slot_cls = {}
        s3_ran = False
        if s3 is not None and vname and (not s3_names or vname in s3_names) and view_k % a.sam3_every == 0:
            inst = s3.instances(img, valid)
            s3_ran = True
            for k_, sc_, m_ in sorted(inst, key=lambda x: -int(x[2].sum())):
                slot_obj.append(-1)
                slot_area.append(float(m_.sum()))
                slot_score.append(float(sc_)); slot_src.append(2)
                li[m_.view(-1)] = len(slot_obj) - 1
                slot_cls[len(slot_obj) - 1] = k_
            stats["sam3_views"] = stats.get("sam3_views", 0) + 1
            stats["sam3_instances"] = stats.get("sam3_instances", 0) + len(inst)
            t4b = sync(); T["sam3"] += t4b - t4; t4 = t4b

        # --- 4. discovery on uncovered image areas
        disc = (next_id == 1) or (disc_every > 0 and view_k % disc_every == 0)
        if disc:
            seen = torch.zeros(H * W, dtype=torch.float32, device=dev)
            seen[pv] = 1
            seen = torch.nn.functional.max_pool2d(seen.view(1, 1, H, W), 5, stride=1, padding=2).view(-1) > 0
            n_valid = float(valid.sum())
            # with --parts, masks of large objects (facades) do not block discovery: parts can be found inside
            big = torch.tensor([a.parts and ar_ > a.big_mask * n_valid for ar_ in slot_area], device=dev)
            covered = torch.nn.functional.max_pool2d(((li > 0) & ~big[li]).float().view(1, 1, H, W), 9, stride=1, padding=4).view(-1) > 0
            free = seen & ~covered & valid.view(-1)
            if free.float().mean() >= a.min_uncovered:
                gx = ((torch.arange(a.grid, device=dev) + 0.5) / a.grid)
                gy, gx = torch.meshgrid(gx * H, gx * W, indexing="ij")
                gpts = torch.stack([gx.reshape(-1), gy.reshape(-1)], 1)
                gpix = gpts[:, 1].long() * W + gpts[:, 0].long()
                keep_p = free[gpix]
                if a.seed_tries > 0:
                    # seeds on texels that were in the free area of --seed_tries discovery runs without
                    # becoming part of an object are skipped (plain wall / ground yields nothing again)
                    # texel per pixel; near the camera a texel covers several pixels: a texel of the 5 x 5
                    # neighbourhood (indices < 2^24 are exact in float32)
                    pmap = torch.full((H * W,), -1.0, device=dev)
                    pmap[pv] = vis.float()
                    pmap = torch.nn.functional.max_pool2d(pmap.view(1, 1, H, W), 5, 1, 2).view(-1)
                    tx = pmap[gpix].long()
                    keep_p &= (tx < 0) | (tried_n[tx.clamp(min=0)] < a.seed_tries)
                    fv = free[pv]
                    tried_n[vis[fv]] += 1
                if a.profile:
                    inbig = ((li > 0) & big[li])[gpix]
                    pm2 = torch.full((H * W,), -1.0, device=dev); pm2[pv] = vis.float()
                    pm2 = torch.nn.functional.max_pool2d(pm2.view(1, 1, H, W), 5, 1, 2).view(-1)
                    for k_n, m_ in (("seeds_in_large_masks", keep_p & inbig), ("seeds_free", keep_p & ~inbig),
                                    ("seeds_no_texel", keep_p & (pm2[gpix] < 0)), ("seeds_skipped", free[gpix] & ~keep_p)):
                        stats[k_n] = stats.get(k_n, 0) + int(m_.sum())
                gpts = gpts[keep_p]
                stats["discovery_runs"] += 1; stats["discovery_points"] += len(gpts)
                keep_m, keep_s, keep_b = [], [], []
                for b in range(0, len(gpts), a.disc_batch):
                    p_ = gpts[b:b + a.disc_batch, None, :]
                    if a.profile:
                        td = sync()
                    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                        _, coords, labels, _ = pred._prep_prompts(p_, torch.ones(p_.shape[:2], dtype=torch.int, device=dev),
                                                                  None, None, normalize_coords=True)
                        if a.disc_lowres:
                            logits, ious = decode_lowres(pred, coords, labels)
                        else:
                            logits, ious, _ = pred._predict(coords, labels, None, multimask_output=True, return_logits=True)
                    if a.profile:
                        T["disc_decode"] = T.get("disc_decode", 0.0) + sync() - td
                    logits, ious = logits.flatten(0, 1), ious.flatten(0, 1).float()
                    k_ = ious > 0.8
                    logits, ious = logits[k_], ious[k_]
                    if not len(ious):
                        continue
                    # (with --disc_lowres the stability is measured on the 256 x 256 logits)
                    stab = calculate_stability_score(logits.float(), 0.0, 1.0)
                    k_ = stab >= 0.9
                    if not k_.any():
                        continue
                    if a.disc_lowres:
                        with torch.inference_mode():
                            logits = pred._transforms.postprocess_masks(logits[k_][:, None].float(), pred._orig_hw[-1])[:, 0]
                        ious = ious[k_]
                        k_ = torch.ones(len(logits), dtype=torch.bool, device=dev)
                    mk = (logits[k_] > 0).reshape(int(k_.sum()), -1) & valid.view(1, -1)
                    ious = ious[k_]
                    area = mk.sum(1)
                    k_ = (area >= 200) & ((mk & covered.view(1, -1)).sum(1).float() <= a.max_overlap * area.float())
                    mk, ious = mk[k_], ious[k_]
                    if not len(ious):
                        continue
                    keep_m.append(mk); keep_s.append(ious); keep_b.append(batched_mask_to_box(mk.view(-1, H, W)))
                    # NMS on everything so far keeps the memory bounded
                    M, Sc, B = torch.cat(keep_m), torch.cat(keep_s), torch.cat(keep_b)
                    k_ = batched_nms(B.float(), Sc, torch.zeros_like(Sc), 0.7)
                    keep_m, keep_s, keep_b = [M[k_]], [Sc[k_]], [B[k_]]
                if keep_m:
                    M = keep_m[0]
                    Ms = keep_s[0].tolist()
                    stats["discovered"] += len(M)
                    for j in torch.argsort(M.sum(1), descending=True).tolist():
                        slot_obj.append(-1)                  # object decided by association
                        area_j = float(M[j].sum())
                        # a part replaces a large object's mask only if it is much smaller than it
                        over = (li == 0) | (big[li] & (area_j < a.part_size * torch.tensor(slot_area, device=dev)[li].float()))
                        li[M[j] & over] = len(slot_obj) - 1
                        slot_area.append(area_j)
                        slot_score.append(Ms[j]); slot_src.append(1)
                        big = torch.cat([big, torch.zeros(1, dtype=torch.bool, device=dev)])
        t5 = sync(); T["discovery"] += t5 - t4

        # --- 5. votes
        if a.erode > 0:
            lf = li.float().view(1, 1, H, W)
            k = 2 * a.erode + 1
            edge = (torch.nn.functional.max_pool2d(lf, k, 1, a.erode) != -torch.nn.functional.max_pool2d(-lf, k, 1, a.erode)).view(-1)
        else:
            edge = torch.zeros(H * W, dtype=torch.bool, device=dev)
        l = li[pv].long()
        keep = ~edge[pv]                      # as label_bake: texels at label edges do not count at all
        vv_, l = vis[keep], l[keep]
        masked_n[vv_[l > 0]] += 1
        if (l > 0).any():
            lut = torch.tensor(slot_obj, dtype=torch.int32, device=dev)
            g_of = lut[l]
            d_sel = g_of < 0
            if d_sel.any():
                # discovered masks: IoU association against the objects of all visible texels
                cur = torch.where(w1[vv_] >= 1, id1[vv_], 0).long()
                l_d = torch.where(d_sel, l - n_prompt_slots + 1, 0)
                if slot_cls:
                    # SAM3 instances continue only objects of their own SAM3 class (a tree mask also holds the
                    # wall seen through the foliage and must not take over the wall object); discovered masks
                    # only objects without SAM3 votes
                    sc_l = torch.full((len(slot_obj),), -1, dtype=torch.long, device=dev)
                    for s_, k_ in slot_cls.items():
                        sc_l[s_] = k_
                    kl = sc_l[l]
                    olut = torch.full((next_id + 1,), -1, dtype=torch.long, device=dev)
                    for g_, v_ in s3_votes.items():
                        olut[g_] = max(v_.items(), key=lambda x: x[1])[0]
                    oc_ = olut[cur]
                    g_d, next_id = LB.associate(torch.where(kl < 0, l_d, 0), torch.where(oc_ < 0, cur, 0), next_id,
                                                a.iou, a.min_texels, stats)
                    if a.sam3_second:
                        cur2 = torch.where(w2[vv_] >= 1, id2[vv_], 0).long()
                        oc2_ = olut[cur2]
                    for k_ in torch.unique(kl[kl >= 0]).tolist():
                        cand = torch.where(oc_ == k_, cur, 0)
                        if a.sam3_second:
                            cand = torch.where((cand == 0) & (oc2_ == k_), cur2, cand)
                        g_k, next_id = LB.associate(torch.where(kl == k_, l_d, 0), cand,
                                                    next_id, a.iou, a.min_texels, stats)
                        g_d = torch.where(kl == k_, g_k, g_d)
                else:
                    if s3 is not None and s3_votes:
                        # discovered SAM2 masks do not continue SAM3 objects (a wall mask would grow a door into the wall)
                        olut = torch.zeros(next_id + 1, dtype=torch.bool, device=dev)
                        olut[torch.tensor(list(s3_votes), device=dev)] = True
                        cur = torch.where(olut[cur], 0, cur)
                    g_d, next_id = LB.associate(l_d, cur, next_id, a.iou, a.min_texels, stats)
                g_of = torch.where(d_sel, g_d, g_of)
            mm = g_of > 0
            # --- observation log: one row per (mask slot, object) of this view, before the vote changes labels
            if mm.any():
                kp = keep.nonzero().squeeze(1)[mm]                 # index into vis of the voting texels
                lo, go = l[mm], g_of[mm].long()
                key_ = lo * (next_id + 1) + go
                uk, inv_, cnt_ = torch.unique(key_, return_inverse=True, return_counts=True)
                cf = cnt_.float()
                def gmean(x):
                    return torch.zeros(len(uk), device=dev).index_add_(0, inv_, x) / cf
                s_u, g_u = uk // (next_id + 1), uk % (next_id + 1)
                # the object's visible texels in this view before the vote (coverage denominator)
                vis_obj = torch.bincount(obj, minlength=next_id + 1)
                # masks touching the robot mask / image border
                inval = ~valid.view(1, 1, H, W)
                inval = torch.nn.functional.pad(inval.float(), (1, 1, 1, 1), value=1.0)
                near = torch.nn.functional.max_pool2d(inval, 7, 1, 3)[0, 0, 1:-1, 1:-1].reshape(-1) > 0
                touch = torch.zeros(len(slot_obj), dtype=torch.bool, device=dev)
                touch[torch.unique(li[near & (li > 0)]).long()] = True
                if vname not in view_names:
                    view_names.append(vname)
                cname = rr.get("frame_id", "")
                if cname not in cam_names:
                    cam_names.append(cname)
                sl_t = torch.tensor(slot_score, device=dev); ar_t = torch.tensor(slot_area, device=dev)
                sr_t = torch.tensor(slot_src, device=dev)
                k3_t = torch.full((len(slot_obj),), -1, dtype=torch.long, device=dev)
                for s_, k_ in slot_cls.items():
                    k3_t[s_] = k_
                obs.append(dict(
                    kf=torch.full((len(uk),), int(rr["id"]), dtype=torch.int32), view=torch.full((len(uk),), view_names.index(vname), dtype=torch.int16),
                    cam=torch.full((len(uk),), cam_names.index(cname), dtype=torch.int16),
                    obj=g_u.int().cpu(), src=sr_t[s_u].to(torch.int8).cpu(), sam3_cls=k3_t[s_u].to(torch.int16).cpu(),
                    score=sl_t[s_u].half().cpu(), mask_px=ar_t[s_u].int().cpu(), votes=cnt_.int().cpu(),
                    obj_visible=vis_obj[g_u.clamp(max=len(vis_obj) - 1)].int().cpu(),
                    dist=gmean(dist_v[kp]).half().cpu(), cos=gmean(cos_v[kp]).half().cpu(), off_axis=gmean(off_v[kp]).half().cpu(),
                    touches_border=touch[s_u].cpu()))
            LB.vote(id1, w1, id2, w2, vv_[mm], g_of[mm])
            if s3_ran:
                sc_lut = torch.full((len(slot_obj),), -1, dtype=torch.long, device=dev)
                for s_, k_ in slot_cls.items():
                    sc_lut[s_] = k_
                kk_ = sc_lut[l]
                ss_ = mm & (kk_ >= 0)
                if ss_.any():
                    K_ = len(s3.prompts)
                    pk, pc = torch.unique(g_of[ss_].long() * K_ + kk_[ss_], return_counts=True)
                    for p_, c_ in zip(pk.tolist(), pc.tolist()):
                        d_ = s3_votes.setdefault(p_ // K_, {})
                        d_[p_ % K_] = d_.get(p_ % K_, 0) + c_
                # visible texel-views per object in this SAM3 view (the denominator of the class share)
                # (texels voted for an object in this view count for it even if it is not their first candidate:
                # otherwise the share of a new object in the second slot exceeds 1)
                og = torch.where(mm, g_of, torch.where((w1[vv_] >= 1) & (w1[vv_] > w2[vv_]), id1[vv_], 0)).long()
                gs_, gc_ = torch.unique(og[og > 0], return_counts=True)
                for g_, c_ in zip(gs_.tolist(), gc_.tolist()):
                    s3_seen[g_] = s3_seen.get(g_, 0) + c_
        t6 = sync(); T["vote"] += t6 - t5
        if a.debug_every and stats['keyframes'] % a.debug_every == 0:
            import colorsys
            lab = li.view(H, W).cpu().numpy()
            over = img.copy()
            for s_ in np.unique(lab[lab > 0]):
                o_ = slot_obj[s_]
                col = np.array(colorsys.hsv_to_rgb((o_ * 0.618034) % 1.0, 0.75, 0.95)) * 255 if o_ > 0 else np.array([255, 255, 255])
                m_ = lab == s_
                over[m_] = (0.45 * over[m_] + 0.55 * col).astype(np.uint8)
            for bx, o_, ok_ in dbg_boxes:
                cv2.rectangle(over, (int(bx[0]), int(bx[1])), (int(bx[2]), int(bx[3])), (0, 255, 0) if ok_ else (255, 0, 0), 2)
            cv2.imwrite(f"{a.out}/debug/{tag}.jpg", cv2.cvtColor(np.hstack([img, over]), cv2.COLOR_RGB2BGR))
        return vis, pv

    def classify_kf(r, img_full, vis, pv, W, H):
            t6 = sync()
            # --- 6. views for the classes: objects (confirmed votes) in this keyframe whose view beats their worst kept one
            oc = torch.where((w1[vis] >= 2) & (w1[vis] > w2[vis]), id1[vis], 0).long()
            sc_ = oc > 0
            if sc_.any():
                o_c, pv_c, vis_c = oc[sc_], pv[sc_], vis[sc_]
                ids, inv, cnt = torch.unique(o_c, return_inverse=True, return_counts=True)
                cx = torch.zeros(len(ids), device=dev).index_add_(0, inv, (pv_c % W).float()) / cnt
                cy = torch.zeros(len(ids), device=dev).index_add_(0, inv, (pv_c // W).float()) / cnt
                rad = torch.sqrt((cx / W - 0.5) ** 2 + (cy / H - 0.5) ** 2) / 0.5
                score = (cnt.float() * (1.0 - 0.6 * rad.clamp(max=1.0))).tolist()
                cand = []
                for j, (g, c_) in enumerate(zip(ids.tolist(), cnt.tolist())):
                    if c_ < a.min_view:
                        continue
                    lst = views.get(g, [])
                    worst = lst[-1][0] if len(lst) >= a.views else 0.0
                    if score[j] > worst:
                        cand.append((score[j] / max(worst, 1.0), j, g))
                cand = sorted(cand, reverse=True)[:a.max_crops]
                if cand:
                    img_t = torch.from_numpy(cv2.cvtColor(img_full, cv2.COLOR_BGR2RGB)).to(dev).permute(2, 0, 1)[None].float() / 255
                    camf = P.kf_camera(r, 1.0)
                    R_, tr_ = P.kf_pose(r)
                    Rt_ = torch.from_numpy(R_.astype(np.float32)).to(dev); tt_ = torch.from_numpy(tr_.astype(np.float32)).to(dev)
                    batch = []
                    for _, j, g in cand:
                        cp, cm = RCR.persp_crop(img_t, camf, Rt_, tt_, pos_t[vis_c[inv == j]], 384, 0.3)
                        batch += [cp, cm]
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                        sm, _ = radio(torch.stack(batch))["siglip2"]
                    sm = torch.nn.functional.normalize(sm.float(), dim=-1)
                    for i_, (_, j, g) in enumerate(cand):
                        f_ = torch.nn.functional.normalize(sm[2 * i_] + sm[2 * i_ + 1], dim=0)
                        sv_, si_ = (f_ @ temb.T).max(0)
                        crop_obs.append((g, int(r["id"]), float(score[j]), int(si_), float(sv_)))
                        lst = views.setdefault(g, [])
                        lst.append((score[j], f_)); lst.sort(key=lambda x: -x[0]); del lst[a.views:]
                    stats["crops"] += 2 * len(cand)
            T["classify"] += sync() - t6
    # virtual pinhole views: name:yaw:pitch:every (degrees; yaw > 0 right, pitch > 0 down in the fisheye frame)
    pviews = []
    for i, s in enumerate(v for v in a.persp.split(",") if v.strip()):
        f_ = s.split(":")
        name, yaw, pitch, every = f_[:4]
        dev_ = int(f_[4]) if len(f_) > 4 else a.discover_every
        cy_, sy_ = np.cos(np.radians(float(yaw))), np.sin(np.radians(float(yaw)))
        cp_, sp_ = np.cos(np.radians(float(pitch))), np.sin(np.radians(float(pitch)))
        Ry = np.array([[cy_, 0, sy_], [0, 1, 0], [-sy_, 0, cy_]])
        Rx = np.array([[1, 0, 0], [0, cp_, sp_], [0, -sp_, cp_]])
        pviews.append(dict(name=name, Rv=Ry @ Rx, every=int(every), disc_every=dev_, offset=i, grid={}))
    S = a.persp_size
    fp_ = (S / 2) / np.tan(np.radians(a.persp_fov) / 2)
    pin = dict(model="pinhole", fx=fp_, fy=fp_, cx=(S - 1) / 2, cy=(S - 1) / 2, W=S, H=S)
    fmask_cache = {}

    def view_grid(v, camf, Wf, Hf, ckey):
        """grid_sample grid (fisheye pixels of every view pixel) and the in-image mask; computed once per view
        and camera (ckey: the keyframe's intrinsics, e.g. front / back camera)."""
        if ckey not in v["grid"]:
            g = torch.arange(S, device=dev).float()
            gy, gx = torch.meshgrid((g - pin["cy"]) / fp_, (g - pin["cx"]) / fp_, indexing="ij")
            rays = torch.stack([gx, gy, torch.ones_like(gx)], -1).view(-1, 3) @ torch.from_numpy(v["Rv"].T.astype(np.float32)).to(dev)
            u, w, ok, _ = P.project(camf, rays, xp=torch)
            ok &= (u >= 0) & (u <= Wf - 1) & (w >= 0) & (w <= Hf - 1)
            v["grid"][ckey] = (torch.stack([(u + 0.5) / Wf * 2 - 1, (w + 0.5) / Hf * 2 - 1], -1).view(1, S, S, 2),
                               ok.view(S, S))
        return v["grid"][ckey]

    def half_valid(r, W, H):
        mname = r.get("mask_file") or ""
        valid = mask_cache.get(mname)
        if valid is None:
            m = src.mask(r)
            valid = torch.ones((H, W), dtype=torch.bool, device=dev) if m is None else torch.from_numpy(
                cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST) > 0).to(dev)
            if len(mask_cache) < 32:
                mask_cache[mname] = valid
        return valid

    view_count = {}
    cam_count = {}      # keyframes per camera (frame_id): the view schedule runs per camera
    for r in rows:
        t = time.time()
        img_full = cv2.imread(f"{a.keyframes}/{r['image_file']}")
        k = stats["keyframes"]
        jobs = []
        if not pviews:
            img = cv2.cvtColor(cv2.resize(img_full, None, fx=a.scale, fy=a.scale, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            H, W = img.shape[:2]
            jobs.append((img, P.kf_camera(r, W / int(r["width"])), r, half_valid(r, W, H), f"{r['id']}", a.discover_every, k))
        else:
            Hf, Wf = img_full.shape[:2]
            camf = P.kf_camera(r, 1.0)
            ckey = tuple(r.get(c, "") for c in ("model", "fu", "fv", "cu", "cv", "xi", "alpha", "width", "height"))
            kc = cam_count.get(r.get("frame_id", ""), 0)
            cam_count[r.get("frame_id", "")] = kc + 1
            img_t = torch.from_numpy(cv2.cvtColor(img_full, cv2.COLOR_BGR2RGB)).to(dev).permute(2, 0, 1)[None].float()
            mname = r.get("mask_file") or ""
            fm = fmask_cache.get(mname)
            if fm is None:
                m = src.mask(r)
                fm = torch.ones((1, 1, Hf, Wf), device=dev) if m is None else torch.from_numpy((m > 0).astype(np.float32)).to(dev)[None, None]
                if len(fmask_cache) < 8:
                    fmask_cache[mname] = fm
            R0, t0_ = P.kf_pose(r)
            for v in pviews:
                if (kc + v["offset"]) % v["every"]:
                    continue
                grid, inside = view_grid(v, camf, Wf, Hf, ckey)
                valid = (torch.nn.functional.grid_sample(fm, grid, mode="nearest", align_corners=False)[0, 0] > 0.5) & inside
                if valid.float().mean() < a.persp_min_valid:
                    stats["views_skipped"] = stats.get("views_skipped", 0) + 1
                    continue
                img_v = torch.nn.functional.grid_sample(img_t, grid, mode="bilinear", align_corners=False)[0]
                img_v = img_v.clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy()
                Rw = R0 @ v["Rv"]
                rr = dict(r); rr.update({f"r{i}{j}": Rw[i, j] for i in range(3) for j in range(3)})
                rr["_axis"] = R0[:, 2]
                vk = view_count.get(v["name"], 0)
                jobs.append((img_v, pin, rr, valid, f"{r['id']}_{v['name']}", v["disc_every"], vk, v["name"]))
                view_count[v["name"]] = vk + 1
        T["load"] += time.time() - t
        for job in jobs:
            vis, pv = label_view(*job)
        if a.classify:
            if pviews:   # crops come from the fisheye: its visibility at the label scale
                t_ = time.time()
                W, H = int(int(r["width"]) * a.scale), int(int(r["height"]) * a.scale)
                vis, pix = LB.visible(pos_t, nrm_t, r, P.kf_camera(r, a.scale), W, H, half_valid(r, W, H), a.max_dist, cos_max)
                pv = pix[vis]
                T["visibility"] += sync() - t_
            else:
                H, W = jobs[0][0].shape[:2]
            classify_kf(r, img_full, vis, pv, W, H)
        stats["keyframes"] += 1
        k = stats["keyframes"]
        if k % 25 == 0:
            print(f"{k} keyframes, {next_id - 1} objects, ms per keyframe: " +
                  ", ".join(f"{q} {1000 * s / k:.0f}" for q, s in T.items()) +
                  f" (total {1000 * sum(T.values()) / k:.0f}), GPU {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB, {stats}", flush=True)
    label = LB.final_labels(id1, w1, w2, a.min_object)
    k = max(stats["keyframes"], 1)
    final = np.unique(label[label > 0])
    print(f"done: {stats}; {len(final)} objects with >= {a.min_object} texels; labelled texels {np.mean(label > 0):.2f}; "
          "ms per keyframe: " + ", ".join(f"{q} {1000 * s / k:.0f}" for q, s in T.items()) +
          f" (total {1000 * sum(T.values()) / k:.0f}); GPU peak {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB", flush=True)
    if pviews:
        print("views per keyframe:", {n_: round(c_ / k, 2) for n_, c_ in view_count.items()}, flush=True)
    LB.write_labels(label, chunks, a.export, a.out)
    np.savez_compressed(f"{a.out}/state.npz", id1=id1.cpu().numpy(), w1=w1.cpu().numpy(), id2=id2.cpu().numpy(),
                        w2=w2.cpu().numpy(), seen=seen_n.cpu().numpy(), masked=masked_n.cpu().numpy(), label=label,
                        min_dist=min_dist.half().cpu().numpy(), best_cos=best_cos.half().cpu().numpy())
    import json
    cols = {}
    if obs:
        cols = {c: torch.cat([o[c] for o in obs]).numpy() for c in obs[0]}
    if crop_obs:
        ca = np.array(crop_obs, dtype=np.float64)
        cols.update(crop_obj=ca[:, 0].astype(np.int32), crop_kf=ca[:, 1].astype(np.int32), crop_score=ca[:, 2].astype(np.float32),
                    crop_cls=ca[:, 3].astype(np.int16), crop_sim=ca[:, 4].astype(np.float32))
    np.savez_compressed(f"{a.out}/observations.npz", **cols)
    json.dump(dict(views=view_names, cameras=cam_names, src=["sam2_prompt", "sam2_discovery", "sam3"],
                   sam3_prompts=s3.prompts if s3 is not None else [], radio_classes=classes if a.classify else [],
                   columns={c: str(v.dtype) for c, v in cols.items()},
                   notes="obj = online object ID at the time of the view (texel_label / refine map); dist m; off_axis deg; "
                         "obj_visible = visible texels of obj in this view before the vote (0: new object)"),
              open(f"{a.out}/observations.json", "w"), indent=1)
    print(f"observation log: {len(cols.get('obj', []))} mask observations, {len(crop_obs)} crops", flush=True)
    if a.classify:
        import collections, json, colorsys
        groups = RCR.class_groups(classes)
        lab_t = torch.from_numpy(label.astype(np.int64)).to(dev)
        res = {}
        for g in final.tolist():
            if g not in views:
                continue
            f_ = torch.nn.functional.normalize(sum(v[1] for v in views[g]), dim=0)
            sim = f_ @ temb.T
            geo = RCR.geometry_group(nrm_t[lab_t == g])
            cls, sv, margin = RCR.gated_class(sim, classes, groups, geo[0])
            tv, ti = torch.topk(sim, 3)
            res[g] = dict(cls=cls, sim=sv, margin=margin, geometry=geo, views=len(views[g]),
                          text_only=[[classes[i], round(v, 4)] for i, v in zip(ti.tolist(), tv.tolist())],
                          texels=int((label == g).sum()))
        if s3 is not None:
            # SAM3 class where its instances covered the object often enough
            n_s3 = 0
            for g, d in res.items():
                v_ = s3_votes.get(g)
                if not v_:
                    continue
                k_, c_ = max(v_.items(), key=lambda x: x[1])
                d["sam3"] = {s3.prompts[q]: c for q, c in v_.items()}
                d["sam3_share"] = round(c_ / max(s3_seen.get(g, 0), 1), 3)
                if d["sam3_share"] >= a.sam3_share and s3.prompts[k_] in classes:
                    d["radio_cls"], d["cls"] = d["cls"], s3.prompts[k_]
                    n_s3 += 1
            print(f"SAM3 class for {n_s3} of {len(res)} objects", flush=True)
        json.dump(dict(classes=classes, groups=groups, objects=res), open(f"{a.out}/classes.json", "w"), indent=1)
        vg = sorted(views)
        np.savez(f"{a.out}/view_features.npz", ids=np.array(vg),
                 feat=torch.stack([torch.nn.functional.normalize(sum(v[1] for v in views[g]), dim=0) for g in vg]).cpu().numpy())
        print("classes:", dict(collections.Counter(d["cls"] for d in res.values()).most_common()),
              f"({len(res)} of {len(final)} objects; no view: {len(final) - len(res)})")
        if a.gt:
            gt = {int(k): v for k, v in json.load(open(a.gt)).items()}
            ok = [g for g in gt if g in res and res[g]["cls"] in gt[g]]
            print(f"accuracy (gt objects): {len(ok)}/{len(gt)}; wrong: " +
                  ", ".join(f"{g}:{res[g]['cls']}" for g in gt if g in res and g not in ok) +
                  ("; missing: " + ",".join(str(g) for g in gt if g not in res) if any(g not in res for g in gt) else ""))
        # class map export: texels colored by class
        lut = np.zeros(int(label.max()) + 1, np.int64)
        for g, d in res.items():
            lut[g] = classes.index(d["cls"]) + 1
        LB.write_labels(lut[label], chunks, a.export, f"{a.out}/classes")
        pal = (np.array([colorsys.hsv_to_rgb((i * 0.618034) % 1.0, 0.75, 0.95) for i in range(len(classes) + 1)]) * 255)
        used = sorted({d["cls"] for d in res.values()}, key=classes.index)
        leg = np.full((34 * ((len(used) + 3) // 4) + 10, 1400, 3), 255, np.uint8)
        for i, c in enumerate(used):
            x0, y0 = (i % 4) * 350 + 10, (i // 4) * 34 + 8
            cv2.rectangle(leg, (x0, y0), (x0 + 26, y0 + 24), tuple(int(v) for v in pal[classes.index(c) + 1][::-1]), -1)
            cv2.putText(leg, f"{c} ({sum(1 for d in res.values() if d['cls'] == c)})", (x0 + 34, y0 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        cv2.imwrite(f"{a.out}/classes/legend.png", leg)


if __name__ == "__main__":
    main()
