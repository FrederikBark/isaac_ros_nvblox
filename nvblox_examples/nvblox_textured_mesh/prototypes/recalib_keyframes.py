"""Rewrite keyframes.csv with calibrated double sphere intrinsics (and optionally extrinsics).
recalib_keyframes.py <kf_in> <kf_out> <calib_dir> [--extrinsics graph]
calib_dir: hector_calibration_tools/hector_athena_calibration/config/calibration (wideangle_intrinsics.yaml,
extrinsics.yaml). --extrinsics: world_T_cam = world_T_cam(recorded) * inv(T_base_cam urdf) * T_base_cam(variant);
assumes the recorded tf_static is the URDF (true for tunnel_loop).
Images are symlinked. Pixel centres: c_half = (c + 0.5) * s - 0.5 (as fisheye_camera_relay.py)."""
import argparse, csv, os, yaml, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("kf_in"); ap.add_argument("kf_out"); ap.add_argument("calib")
ap.add_argument("--extrinsics", default=""); a = ap.parse_args()
cams = {c["name"]: c for c in yaml.safe_load(open(f"{a.calib}/wideangle_intrinsics.yaml"))["cameras"]}
ext = yaml.safe_load(open(f"{a.calib}/extrinsics.yaml"))
os.makedirs(a.kf_out, exist_ok=True)
for d in ("color", "masks", "thermal"):
    if os.path.exists(f"{a.kf_in}/{d}") and not os.path.exists(f"{a.kf_out}/{d}"):
        os.symlink(os.path.abspath(f"{a.kf_in}/{d}"), f"{a.kf_out}/{d}")
rows = list(csv.DictReader(open(f"{a.kf_in}/keyframes.csv"))); n = 0
for r in rows:
    cam = r["frame_id"].replace("_optical_frame", "")
    if cam not in cams: continue
    c = cams[cam]; fx, fy, cx, cy, xi, al = c["intrinsics"]
    s = int(r["width"]) / c["resolution"][0]
    assert abs(int(r["height"]) / c["resolution"][1] - s) < 1e-3
    r.update(fu=f"{fx*s:.6f}", fv=f"{fy*s:.6f}", cu=f"{(cx+.5)*s-.5:.6f}", cv=f"{(cy+.5)*s-.5:.6f}", xi=f"{xi:.9f}", alpha=f"{al:.9f}")
    if a.extrinsics:
        T = np.eye(4); T[:3] = [[float(r[f"r{i}{j}"]) for j in range(3)] + [float(r["t" + "xyz"[i]])] for i in range(3)]
        u = np.array(ext["poses"]["urdf"][cam]["matrix"]); g = np.array(ext["poses"][a.extrinsics][cam]["matrix"])
        T = T @ np.linalg.inv(u) @ g   # world_T_cam = world_T_base * base_T_cam(calibrated)
        for i in range(3):
            for j in range(3): r[f"r{i}{j}"] = f"{T[i, j]:.9f}"
            r["t" + "xyz"[i]] = f"{T[i, 3]:.9f}"
    n += 1
w = csv.DictWriter(open(f"{a.kf_out}/keyframes.csv", "w", newline=""), fieldnames=list(rows[0].keys()), lineterminator="\n")
w.writeheader(); w.writerows(rows)
print(f"{n} of {len(rows)} keyframes updated; e.g. {rows[0]['fu']} {rows[0]['cu']} {rows[0]['cv']} xi {rows[0]['xi']} alpha {rows[0]['alpha']}")
