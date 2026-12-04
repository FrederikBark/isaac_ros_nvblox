"""SAM2 automatic masks for all color keyframes -> 16-bit label images.

sam_keyframes.py <keyframe_dir> <out_dir> [scale] [points_per_side] [stride] [limit]
(stride: every n-th keyframe; limit: stop after this many, for timing)
out_dir/labels/<id>.png: uint16, 0 = no mask, k = mask k (1-based, sorted by area descending, so
smaller masks are painted over larger ones: parts win over the surface they lie on).
out_dir/masks.csv: keyframe, label, area_px, predicted_iou, stability_score.
"""
import csv, os, sys, time
import numpy as np, cv2, torch
from sam2.build_sam import build_sam2
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

kf_dir, out_dir = sys.argv[1], sys.argv[2]
scale = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
pps = int(sys.argv[4]) if len(sys.argv) > 4 else 32
stride = int(sys.argv[5]) if len(sys.argv) > 5 else 1
limit = int(sys.argv[6]) if len(sys.argv) > 6 else 0
os.makedirs(f"{out_dir}/labels", exist_ok=True)
# Hard GPU cap (total budget incl. other processes: 7 GB).
torch.cuda.set_per_process_memory_fraction(3.0 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
model = build_sam2("configs/sam2.1/sam2.1_hiera_s.yaml",
                   os.path.expanduser("~/ISAAC_ROS_WS/venvs/sam/weights/sam2.1_hiera_small.pt"), device="cuda")
gen = SAM2AutomaticMaskGenerator(model, points_per_side=pps, points_per_batch=32, pred_iou_thresh=0.8,
                                 stability_score_thresh=0.9, min_mask_region_area=200)
rows = list(csv.DictReader(open(f"{kf_dir}/keyframes.csv")))
rows = [r for r in rows if r["modality"] == "color"][::stride]
# Resume: skip keyframes with a label image (and drop their partial csv rows of the last one).
done = {r["id"] for r in rows if os.path.exists(f"{out_dir}/labels/{r['id']}.png")}
old = list(csv.reader(open(f"{out_dir}/masks.csv"))) if os.path.exists(f"{out_dir}/masks.csv") else []
rows = [r for r in rows if r["id"] not in done]
if limit:
    rows = rows[:limit]
with open(f"{out_dir}/masks.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["keyframe", "label", "area_px", "predicted_iou", "stability_score"])
    for row in old[1:]:
        if row[0] in done:
            w.writerow(row)
    t0 = time.time()
    for n, r in enumerate(rows):
        img = cv2.cvtColor(cv2.imread(f"{kf_dir}/{r['image_file']}"), cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            masks = gen.generate(img)
        masks = sorted(masks, key=lambda m: -m["area"])
        labels = np.zeros(img.shape[:2], np.uint16)
        for k, m in enumerate(masks, 1):
            labels[m["segmentation"]] = k
            w.writerow([r["id"], k, m["area"], f"{m['predicted_iou']:.3f}", f"{m['stability_score']:.3f}"])
        cv2.imwrite(f"{out_dir}/labels/{r['id']}.png", labels)
        if n % 20 == 0:
            print(f"{n + 1}/{len(rows)} keyframes, {len(masks)} masks, {time.time() - t0:.0f} s", flush=True)
print("done", time.time() - t0, "s,", (time.time() - t0) / max(len(rows), 1), "s per keyframe")
