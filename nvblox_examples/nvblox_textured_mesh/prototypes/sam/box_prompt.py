"""Box-projection prompting: 3D objects -> per-keyframe box + point prompts -> SAM2 masks -> votes.

box_prompt.py <mesh.ply> <keyframe_dir> <sam_dir> <objects.npz> <vis_dir_name> <out_dir_name>

For every keyframe and every 3D object with enough visible vertices (visibility from
<sam_dir>/<vis_dir_name>/<id>.npz, computed at half resolution), the visible vertices are projected
at full resolution; their bounding box and two interior points are the prompt. The mask SAM returns
is the object's mask in this view, so no association is needed. Output per keyframe
<sam_dir>/<out_dir_name>/<id>.npz: vertex, object, vote (+1 inside the mask, -1 inside the box but
outside the mask; vertices within EDGE_PX of the mask border do not vote), score.
"""
import csv, os, sys, time
import numpy as np, cv2, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import raster_meshes as rm  # noqa: E402

MIN_VISIBLE = 30      # visible vertices of an object for a prompt
MIN_BOX_PX = 12       # box side (full resolution)
EDGE_PX = 4           # mask border band without votes (full resolution)
MIN_SCORE = 0.6       # SAM predicted IoU
BATCH = 16            # prompts per SAM call
MULTIMASK = os.environ.get("MULTIMASK", "0") == "1"  # 3 granularities, pick the best footprint match
FOOTPRINT_PX = int(os.environ.get("FOOTPRINT_PX", 15))    # dilation of the projected visible vertices (object footprint)
MIN_PRECISION = 0.6   # share of the mask on the footprint
MIN_RECALL = 0.5      # share of the object's projected vertices inside the mask


def project_ds(p, fx, fy, cx, cy, xi, alpha):
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    d1 = np.linalg.norm(p, axis=1)
    k = xi * d1 + z
    d2 = np.sqrt(x * x + y * y + k * k)
    den = alpha * d2 + (1 - alpha) * k
    return fx * x / den + cx, fy * y / den + cy


def main():
    mesh, kf_dir, sam_dir, objects, vis_name, out_name = sys.argv[1:7]
    os.makedirs(f"{sam_dir}/{out_name}", exist_ok=True)
    torch.cuda.set_per_process_memory_fraction(3.0 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    predictor = SAM2ImagePredictor(build_sam2(
        "configs/sam2.1/sam2.1_hiera_s.yaml",
        os.path.expanduser("~/ISAAC_ROS_WS/venvs/sam/weights/sam2.1_hiera_small.pt"), device="cuda"))
    v, _, _ = rm.load_ply(mesh)
    label = np.load(objects)["label"]
    rows = [r for r in csv.DictReader(open(f"{kf_dir}/keyframes.csv")) if r["modality"] == "color"]
    if os.environ.get("KF_IDS"):
        rows = [r for r in rows if r["id"] in os.environ["KF_IDS"].split(",")]
    debug = os.environ.get("DEBUG_DIR")
    rng = np.random.default_rng(0)
    t0 = time.time()
    n_prompts = 0
    stats = dict(prompts=0, rejected=0)
    for n, r in enumerate(rows):
        out_path = f"{sam_dir}/{out_name}/{r['id']}.npz"
        if os.path.exists(out_path):
            continue
        vis = np.load(f"{sam_dir}/{vis_name}/{r['id']}.npz")["vertices"]
        R = np.array([[float(r[f"r{i}{j}"]) for j in range(3)] for i in range(3)])
        t = np.array([float(r[k]) for k in ("tx", "ty", "tz")])
        W, H = int(r["width"]), int(r["height"])
        u, w = project_ds((v[vis] - t) @ R, *[float(r[k]) for k in ("fu", "fv", "cu", "cv", "xi", "alpha")])
        g = label[vis]
        prompts = []
        for obj in np.unique(g[g > 0]):
            sel = g == obj
            if sel.sum() < MIN_VISIBLE:
                continue
            uu, ww = u[sel], w[sel]
            x0, x1 = np.percentile(uu, [1, 99]); y0, y1 = np.percentile(ww, [1, 99])
            if x1 - x0 < MIN_BOX_PX or y1 - y0 < MIN_BOX_PX:
                continue
            # two interior points: projected vertices closest to the median position
            med = np.array([np.median(uu), np.median(ww)])
            d = np.hypot(uu - med[0], ww - med[1])
            pts = np.stack([uu, ww], 1)[np.argsort(d)[[0, min(len(d) - 1, len(d) // 3)]]]
            prompts.append((obj, np.array([x0, y0, x1, y1]), pts, sel))
        recs = []
        if prompts:
            img = cv2.cvtColor(cv2.imread(f"{kf_dir}/{r['image_file']}"), cv2.COLOR_BGR2RGB)
            dbg = []
            valid = cv2.imread(f"{kf_dir}/{r['mask_file']}", cv2.IMREAD_GRAYSCALE) if r.get("mask_file") else None
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                predictor.set_image(img)
                for b in range(0, len(prompts), BATCH):
                    chunk = prompts[b:b + BATCH]
                    masks, scores, _ = predictor.predict(
                        point_coords=np.stack([p[2] for p in chunk]),
                        point_labels=np.ones((len(chunk), 2), np.int32),
                        box=np.stack([p[1] for p in chunk]), multimask_output=MULTIMASK)
                    stats["prompts"] += len(chunk)
                    masks = np.asarray(masks).reshape(len(chunk), -1, H, W) > 0
                    scores = np.asarray(scores).reshape(len(chunk), -1)
                    ui_all = np.clip(u.astype(int), 0, W - 1); wi_all = np.clip(w.astype(int), 0, H - 1)
                    picked_m, picked_s = [], []
                    for (obj, box, pts, sel), ms, ss in zip(chunk, masks, scores):
                        # pick the granularity that best matches the object's projected footprint
                        fp = np.zeros((H, W), np.uint8)
                        fp[wi_all[sel], ui_all[sel]] = 1
                        fp = cv2.dilate(fp, np.ones((2 * FOOTPRINT_PX + 1,) * 2, np.uint8)) > 0
                        best, best_f1 = 0, -1.0
                        for k_, mk in enumerate(ms):
                            if valid is not None:
                                mk = mk & (valid > 0)
                            prec = (mk & fp).sum() / max(mk.sum(), 1)
                            rec_ = mk[wi_all[sel], ui_all[sel]].mean()
                            f1 = 2 * prec * rec_ / max(prec + rec_, 1e-6)
                            if f1 > best_f1:
                                best, best_f1 = k_, f1
                        picked_m.append(ms[best]); picked_s.append(ss[best])
                    for (obj, box, pts, sel), m, s in zip(chunk, picked_m, picked_s):
                        if valid is not None:
                            m &= valid > 0
                        ui = np.clip(u.astype(int), 0, W - 1); wi = np.clip(w.astype(int), 0, H - 1)
                        # consistency with the 3D object: footprint of its projected visible vertices
                        fp = np.zeros((H, W), np.uint8)
                        fp[wi[sel], ui[sel]] = 1
                        fp = cv2.dilate(fp, np.ones((2 * FOOTPRINT_PX + 1,) * 2, np.uint8)) > 0
                        precision = (m & fp).sum() / max(m.sum(), 1)
                        recall = m[wi[sel], ui[sel]].mean()
                        ok = s >= MIN_SCORE and precision >= MIN_PRECISION and recall >= MIN_RECALL
                        if debug:
                            dbg.append((obj, box, pts, m.copy(), s if ok else -1.0))
                        if not ok:
                            stats["rejected"] += 1
                            continue
                        k = np.ones((2 * EDGE_PX + 1, 2 * EDGE_PX + 1), np.uint8)
                        inner = cv2.erode(m.astype(np.uint8), k) > 0
                        outer = cv2.dilate(m.astype(np.uint8), k) > 0
                        inb = (u >= box[0]) & (u <= box[2]) & (w >= box[1]) & (w <= box[3])
                        pos = inb & inner[wi, ui]
                        neg = inb & ~outer[wi, ui]
                        for flag, vote in ((pos, 1), (neg, -1)):
                            idx = vis[flag]
                            recs.append(np.stack([idx, np.full(len(idx), obj), np.full(len(idx), vote)], 1))
                        n_prompts += 1
        if debug and prompts:
            import colorsys
            over = img.copy()
            for obj, box, pts, m, s in sorted(dbg, key=lambda x: -x[3].sum()):
                if s < 0:
                    continue
                col = np.array(colorsys.hsv_to_rgb((obj * 0.618034) % 1.0, 0.75, 0.95)) * 255
                over[m] = (0.45 * over[m] + 0.55 * col).astype(np.uint8)
                c = tuple(int(x) for x in col)
                cv2.rectangle(over, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), c, 3)
                for p in pts:
                    cv2.circle(over, (int(p[0]), int(p[1])), 7, (255, 255, 255), -1)
                cv2.putText(over, f"{obj}:{s:.2f}", (int(box[0]), int(box[1]) - 6), cv2.FONT_HERSHEY_SIMPLEX, 1.0, c, 2)
            cv2.imwrite(f"{debug}/box_kf{r['id']}.jpg", cv2.cvtColor(np.hstack([img, over])[::2, ::2], cv2.COLOR_RGB2BGR))
        rec = np.concatenate(recs) if recs else np.zeros((0, 3), np.int64)
        np.savez_compressed(out_path, rec=rec.astype(np.int32))
        if n % 20 == 0:
            print(f"{n + 1}/{len(rows)} keyframe {r['id']}: {len(prompts)} prompts, "
                  f"{n_prompts} accepted masks so far, {stats}, {time.time() - t0:.0f} s", flush=True)
    print("done", stats, time.time() - t0)


if __name__ == "__main__":
    main()
