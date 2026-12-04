"""Run SAM2 automatic mask generation on a few keyframes and save overlays."""
import sys, time, os
import numpy as np, cv2, torch
from sam2.build_sam import build_sam2
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

KF = os.path.expanduser("~/bags/tunnel_loop/results/kf_coarse15")
OUT = os.path.dirname(os.path.abspath(__file__))
ids = [int(a) for a in sys.argv[1:]] or [140, 286]
# Hard GPU cap (the total budget incl. other processes is 7 GB): OOM error instead of growth.
torch.cuda.set_per_process_memory_fraction(3.0 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
SCALE = 0.5  # SAM works at 1024 px internally; full-res masks only cost memory
model = build_sam2("configs/sam2.1/sam2.1_hiera_s.yaml",
                   os.path.expanduser("~/ISAAC_ROS_WS/venvs/sam/weights/sam2.1_hiera_small.pt"), device="cuda")
gen = SAM2AutomaticMaskGenerator(model, points_per_side=32, points_per_batch=32, pred_iou_thresh=0.8,
                                 stability_score_thresh=0.9, min_mask_region_area=500)
for k in ids:
    img = cv2.cvtColor(cv2.imread(f"{KF}/color/{k}.png"), cv2.COLOR_BGR2RGB)
    valid = cv2.imread(f"{KF}/color/{k}_mask.png", cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
    if valid is not None:
        valid = cv2.resize(valid, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    torch.cuda.reset_peak_memory_stats(); t = time.time()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        masks = gen.generate(img)
    torch.cuda.synchronize(); dt = time.time() - t
    masks = sorted(masks, key=lambda m: -m["area"])
    over = img.copy()
    rng = np.random.default_rng(0)
    for m in masks:
        c = rng.integers(40, 255, 3)
        over[m["segmentation"]] = (0.45 * over[m["segmentation"]] + 0.55 * c).astype(np.uint8)
    if valid is not None:
        over[valid == 0] = (over[valid == 0] * 0.3).astype(np.uint8)
    cv2.imwrite(f"{OUT}/sam_kf{k}.jpg", cv2.cvtColor(np.hstack([img, over]), cv2.COLOR_RGB2BGR))
    cover = np.zeros(img.shape[:2], bool)
    for m in masks: cover |= m["segmentation"]
    v = valid > 0 if valid is not None else np.ones_like(cover)
    print(f"kf {k}: {len(masks)} masks, {dt:.1f} s, peak GPU {torch.cuda.max_memory_allocated()/2**20:.0f} MiB, "
          f"coverage of valid image {cover[v].mean():.2f}, median area {np.median([m['area'] for m in masks]):.0f} px")
