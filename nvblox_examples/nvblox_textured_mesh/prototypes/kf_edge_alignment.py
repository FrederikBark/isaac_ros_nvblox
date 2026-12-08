"""Calibration check: distance of mesh depth edges to image edges in the keyframes, per keyframe set.

kf_edge_alignment.py <mesh.ply.npz> <work_dir> <keyframes_dir>... [--every 3]

mesh.ply.npz: v / f arrays of the mesh (raster_meshes / post_fine.ply.npz). Per keyframe set and every
n-th keyframe: depth buffer of the mesh at half the keyframe resolution (pipeline._depth_one, cached in
work_dir), depth edges = neighbour jumps > 15 % (near side), image edges = Canny on the image at the
same resolution; reports the distance of each depth edge pixel to the nearest image edge (capped at
10 px) inside the eroded keyframe mask. Lower = better aligned (tunnel_loop: factory 2.74 px median,
calibrated intrinsics 2.32, + extrinsics 1.91).
"""
import csv, os, sys
from multiprocessing import Pool

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import nvblox_textured_mesh.pipeline as PL  # noqa: E402


def depth_job(a):
    r, out = a
    if not os.path.exists(out):
        PL._depth_one((r, out, 10.0))
    return out


def main():
    mesh, work = sys.argv[1:3]
    kfs = [k for k in sys.argv[3:] if not k.startswith("--") and not k.isdigit()]
    every = int(sys.argv[sys.argv.index("--every") + 1]) if "--every" in sys.argv else 3
    os.makedirs(work, exist_ok=True)
    for kf in kfs:
        rows = list(csv.DictReader(open(f"{kf}/keyframes.csv")))[::every]
        tag = os.path.basename(os.path.normpath(kf))
        jobs = [(r, f"{work}/{tag}_{r['id']}.npy") for r in rows]
        with Pool(8, initializer=PL._depth_worker_init, initargs=(mesh,)) as pool:
            list(pool.imap_unordered(depth_job, jobs))
        dist = []
        for r, dpath in jobs:
            z = np.load(dpath).astype(np.float32)
            img = cv2.resize(cv2.imread(f"{kf}/{r['image_file']}", cv2.IMREAD_GRAYSCALE), (z.shape[1], z.shape[0]),
                             interpolation=cv2.INTER_AREA)
            m = np.ones(z.shape, bool)
            if r.get("mask_file"):
                m = cv2.resize(cv2.imread(f"{kf}/{r['mask_file']}", cv2.IMREAD_GRAYSCALE), (z.shape[1], z.shape[0]),
                               interpolation=cv2.INTER_NEAREST) > 0
            m = cv2.erode(m.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
            fin = np.isfinite(z) & (z < 10)
            lz = np.log(np.where(fin, z, 10.0))
            e = np.zeros_like(fin)
            for dy, dx in ((0, 1), (1, 0)):
                a_ = lz[:z.shape[0] - dy, :z.shape[1] - dx]; b_ = lz[dy:, dx:]
                j = (np.abs(a_ - b_) > 0.15) & fin[:z.shape[0] - dy, :z.shape[1] - dx] & fin[dy:, dx:]
                e[:z.shape[0] - dy, :z.shape[1] - dx] |= j & (a_ < b_); e[dy:, dx:] |= j & (b_ < a_)
            e &= m
            ie = cv2.Canny(cv2.GaussianBlur(img, (3, 3), 0), 40, 100)
            dt = cv2.distanceTransform((ie == 0).astype(np.uint8), cv2.DIST_L2, 3)
            dist.append(np.minimum(dt[e], 10))
        d = np.concatenate(dist)
        print(f"{tag:28s} depth edge -> image edge: mean {d.mean():.3f} px, median {np.median(d):.2f}, "
              f"within 1 px {100 * (d <= 1).mean():.1f} % ({len(d)} edge px, {len(rows)} keyframes)", flush=True)


if __name__ == "__main__":
    main()
