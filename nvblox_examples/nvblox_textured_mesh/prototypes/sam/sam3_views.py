"""SAM3 text-prompt instances on the undistorted views of keyframes (first 2D test, no map yet).

sam3_views.py <keyframes_dir> <out_dir> [--ids 0,40,80] [--every 40] [--prompts door,window,...]
              [--persp f:0:55,l:-70:-10,r:70:-10,u:0:0] [--model facebook/sam3] [--threshold 0.5]

Views as online_labels.py --persp (name:yaw:pitch, degrees; yaw > 0 right, pitch > 0 down in the
fisheye frame), 1024 px, 90 deg FOV, robot mask applied. The image is encoded once per view; every
prompt reuses the vision features (text features computed once at start).
out_dir/<id>_<view>.jpg  view with instances (color per prompt, score)
out_dir/stats.json       instances per prompt, ms per view (encode, prompts), GPU peak
Needs the gated facebook/sam3 checkpoint (hf auth login).
"""
import argparse, colorsys, json, os, sys, time

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import nvblox_textured_mesh.pipeline as P  # noqa: E402

DEFAULT_PROMPTS = "door,glass door,window,sign,tree,bush,pole,street lamp,bicycle,car,person,stairs,railing"


def view_rotation(yaw, pitch):
    cy, sy = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    cp, sp = np.cos(np.radians(pitch)), np.sin(np.radians(pitch))
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rx = np.array([[1, 0, 0], [0, cp, sp], [0, -sp, cp]])
    return Ry @ Rx


class Sam3:
    """SAM3 with fixed text prompts: instances(img, valid) -> [(prompt index, score, mask H x W bool, GPU)].
    The image is encoded once; the text features are computed once at start."""

    def __init__(self, prompts, model="facebook/sam3", threshold=0.5, mask_threshold=0.5, min_px=50, fp16=True, dev="cuda"):
        from transformers import Sam3Model, Sam3Processor
        from transformers.modeling_outputs import BaseModelOutputWithPooling
        self.dt = torch.float16 if fp16 else torch.float32
        self.dev, self.prompts = dev, list(prompts)
        self.threshold, self.mask_threshold, self.min_px = threshold, mask_threshold, min_px
        if model == "random":   # same architecture, random weights: tests the code path, time and memory
            from transformers import CLIPTokenizerFast, Sam3Config, Sam3ImageProcessor
            self.proc = Sam3Processor(image_processor=Sam3ImageProcessor(),
                                      tokenizer=CLIPTokenizerFast.from_pretrained("openai/clip-vit-base-patch32"))
            self.model = Sam3Model(Sam3Config()).to(self.dt).to(dev).eval()
        else:
            self.proc = Sam3Processor.from_pretrained(model)
            self.model = Sam3Model.from_pretrained(model, torch_dtype=self.dt).to(dev).eval()
        with torch.inference_mode():
            self.ti = self.proc(text=self.prompts, return_tensors="pt", padding=True).to(dev)
            tfa = self.model.get_text_features(input_ids=self.ti.input_ids, attention_mask=self.ti.attention_mask).pooler_output
            self.tf = [BaseModelOutputWithPooling(pooler_output=tfa[k:k + 1]) for k in range(len(self.prompts))]
        self.t_encode = self.t_prompts = 0.0

    def instances(self, img, valid=None):
        found = []
        torch.cuda.synchronize(); t1 = time.time()
        with torch.inference_mode():
            pi = self.proc(images=img, return_tensors="pt").to(self.dev)
            ve = self.model.get_vision_features(pixel_values=pi.pixel_values.to(self.dt))
            torch.cuda.synchronize(); t2 = time.time()
            for k in range(len(self.prompts)):
                o = self.model(vision_embeds=ve, text_embeds=self.tf[k], attention_mask=self.ti.attention_mask[k:k + 1])
                res = self.proc.post_process_instance_segmentation(
                    o, threshold=self.threshold, mask_threshold=self.mask_threshold,
                    target_sizes=pi.get("original_sizes").tolist())[0]
                for mk, sc in zip(res["masks"], res["scores"]):
                    mk = mk.bool() if valid is None else mk.bool() & valid
                    if int(mk.sum()) > self.min_px:
                        found.append((k, float(sc), mk))
        torch.cuda.synchronize(); t3 = time.time()
        self.t_encode += t2 - t1; self.t_prompts += t3 - t2
        return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("keyframes"); ap.add_argument("out")
    ap.add_argument("--ids", default="", help="keyframe ids (default: every --every-th)")
    ap.add_argument("--every", type=int, default=40)
    ap.add_argument("--prompts", default=DEFAULT_PROMPTS)
    ap.add_argument("--persp", default="f:0:55,l:-70:-10,r:70:-10,u:0:0")
    ap.add_argument("--size", type=int, default=1008, help="view size (SAM3 works at 1008)")
    ap.add_argument("--fov", type=float, default=90.0)
    ap.add_argument("--min_valid", type=float, default=0.1)
    ap.add_argument("--model", default="facebook/sam3")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--mask_threshold", type=float, default=0.5)
    ap.add_argument("--fp16", type=int, default=1)
    a = ap.parse_args()
    dev = "cuda"
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    prompts = [p.strip() for p in a.prompts.split(",") if p.strip()]
    s3 = Sam3(prompts, a.model, a.threshold, a.mask_threshold, fp16=bool(a.fp16))
    print(f"model loaded in {time.time() - t0:.1f} s, GPU {torch.cuda.memory_allocated() / 2**20:.0f} MiB")
    pal = (np.array([colorsys.hsv_to_rgb((i * 0.618034) % 1.0, 0.85, 1.0) for i in range(len(prompts))]) * 255).astype(np.uint8)

    import csv
    rows = list(csv.DictReader(open(f"{a.keyframes}/keyframes.csv")))
    ids = [int(x) for x in a.ids.split(",") if x] or [int(r["id"]) for r in rows][::a.every]
    rows = [r for r in rows if int(r["id"]) in set(ids)]
    S = a.size
    fp = (S / 2) / np.tan(np.radians(a.fov) / 2)
    g = torch.arange(S, device=dev).float()
    gy, gx = torch.meshgrid((g - (S - 1) / 2) / fp, (g - (S - 1) / 2) / fp, indexing="ij")
    rays0 = torch.stack([gx, gy, torch.ones_like(gx)], -1).view(-1, 3)
    views = []
    for s in a.persp.split(","):
        n, y, p = s.split(":")[:3]
        views.append((n, view_rotation(float(y), float(p))))
    stats = dict(prompts=prompts, views=0, skipped=0, instances={p: 0 for p in prompts}, ms_encode=0.0, ms_prompts=0.0)
    torch.cuda.reset_peak_memory_stats()
    for r in rows:
        img = cv2.cvtColor(cv2.imread(f"{a.keyframes}/{r['image_file']}"), cv2.COLOR_BGR2RGB)
        Hf, Wf = img.shape[:2]
        cam = P.kf_camera(r, 1.0)
        m = cv2.imread(f"{a.keyframes}/{r['mask_file']}", cv2.IMREAD_GRAYSCALE) if r.get("mask_file") else None
        img_t = torch.from_numpy(img).to(dev).permute(2, 0, 1)[None].float()
        fm = torch.ones((1, 1, Hf, Wf), device=dev) if m is None else torch.from_numpy((m > 0).astype(np.float32)).to(dev)[None, None]
        for name, Rv in views:
            rays = rays0 @ torch.from_numpy(Rv.T.astype(np.float32)).to(dev)
            u, w, ok, _ = P.project(cam, rays, xp=torch)
            ok &= (u >= 0) & (u <= Wf - 1) & (w >= 0) & (w <= Hf - 1)
            grid = torch.stack([(u + 0.5) / Wf * 2 - 1, (w + 0.5) / Hf * 2 - 1], -1).view(1, S, S, 2)
            valid = (torch.nn.functional.grid_sample(fm, grid, mode="nearest", align_corners=False)[0, 0] > 0.5) & ok.view(S, S)
            if valid.float().mean() < a.min_valid:
                stats["skipped"] += 1
                continue
            iv = torch.nn.functional.grid_sample(img_t, grid, mode="bilinear", align_corners=False)[0]
            iv = (iv * valid).clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy()
            e0, p0 = s3.t_encode, s3.t_prompts
            found = [(k, sc, mk.cpu().numpy()) for k, sc, mk in s3.instances(iv, valid)]
            t1, t2, t3 = 0.0, s3.t_encode - e0, s3.t_encode - e0 + s3.t_prompts - p0
            stats["views"] += 1
            stats["ms_encode"] += 1000 * (t2 - t1); stats["ms_prompts"] += 1000 * (t3 - t2)
            vis = iv.copy()
            for k, sc, mk in sorted(found, key=lambda x: -x[2].sum()):
                stats["instances"][prompts[k]] += 1
                vis[mk] = (0.45 * vis[mk] + 0.55 * pal[k]).astype(np.uint8)
                cnt, _ = cv2.findContours(mk.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(vis, cnt, -1, tuple(int(c) for c in pal[k]), 2)
                ys, xs = np.nonzero(mk)
                cv2.putText(vis, f"{prompts[k]} {sc:.2f}", (int(xs.mean()) - 40, int(ys.mean())),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
                cv2.putText(vis, f"{prompts[k]} {sc:.2f}", (int(xs.mean()) - 40, int(ys.mean())),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.imwrite(f"{a.out}/{r['id']}_{name}.jpg", cv2.cvtColor(np.concatenate([iv, vis], 1), cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
            print(f"{r['id']}_{name}: {len(found)} instances, encode {1000 * (t2 - t1):.0f} ms, "
                  f"{len(prompts)} prompts {1000 * (t3 - t2):.0f} ms", flush=True)
    n = max(stats["views"], 1)
    stats.update(ms_encode=stats["ms_encode"] / n, ms_prompts=stats["ms_prompts"] / n,
                 gpu_peak_mib=torch.cuda.max_memory_allocated() / 2**20)
    json.dump(stats, open(f"{a.out}/stats.json", "w"), indent=1)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
