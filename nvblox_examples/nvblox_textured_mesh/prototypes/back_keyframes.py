"""Add back wide-angle camera keyframes to a front keyframe set, from the bag (offline).

back_keyframes.py <bag.mcap> <kf_front_dir> <calib_dir> <out_dir> [--variant graph] [--max_dt 0.05]
                  [--prefix /athena] [--mask static.png] [--variation 0.12] [--robot_dilate 12] [--drop_diff 0.1]

Run with the ROS python (rosbag2_py). For every front keyframe the back image with the closest header
stamp (|dt| <= max_dt) becomes a keyframe:
  pose  map_T_back(t) = map_T_odom(t) * odom_T_base_footprint(t) * base_footprint_T_base_link (tf_static)
                        * base_link_T_back (calib_dir/extrinsics.yaml, --variant), tf interpolated at t;
  intrinsics from calib_dir/wideangle_intrinsics.yaml, scaled to the front keyframes' size (pixel centres
  as fisheye_camera_relay.py);
  mask  valid double sphere projection inside the image and inside --mask (static mask of the camera, e.g.
        hector_athena_calibration/config/back_wideangle_mask.png: the image circle), minus the robot: pixels
        whose exposure-normalised grey value stays at the median image (median |deviation| / median brightness
        < --variation; the robot moves with the camera; an absolute, not relative, deviation as in
        fisheye_self_mask.py, because the dark robot parts are noisy relative to their brightness), enclosed
        holes filled (QR codes), dilated by --robot_dilate px.
        One mask for all back keyframes: it holds the flippers at their usual angle; keyframes whose robot
        region differs from the median image (mean |difference| / median brightness > --drop_diff:
        flippers / arm moved)
        are dropped.
Check printed first: the same chain with the --variant front mount must reproduce the front keyframe poses
(front keyframes from recalib_keyframes.py --extrinsics <variant>).
out_dir: keyframes.csv (front rows unchanged, back rows with ids after the front ids, sorted by stamp),
color -> front images (symlink), back/<id>.png, back/mask.png.
"""
import argparse, bisect, csv, os

import cv2
import numpy as np
import yaml


def quat_to_R(x, y, z, w):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def tf_to_T(tr):
    q, p = tr.transform.rotation, tr.transform.translation
    T = np.eye(4); T[:3, :3] = quat_to_R(q.x, q.y, q.z, q.w); T[:3, 3] = [p.x, p.y, p.z]
    return T, np.array([q.x, q.y, q.z, q.w])


def slerp(q0, q1, a):
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + a * (q1 - q0)
    else:
        th = np.arccos(d)
        q = (np.sin((1 - a) * th) * q0 + np.sin(a * th) * q1) / np.sin(th)
    return q / np.linalg.norm(q)


class Track:
    """Time series of one tf edge, interpolated."""

    def __init__(self):
        self.t, self.p, self.q = [], [], []

    def add(self, t, T, q):
        self.t.append(t); self.p.append(T[:3, 3]); self.q.append(q)

    def finish(self):
        o = np.argsort(self.t)
        self.t = np.array(self.t)[o]; self.p = np.array(self.p)[o]; self.q = np.array(self.q)[o]

    def at(self, t):
        i = bisect.bisect_left(self.t, t)
        i0, i1 = max(i - 1, 0), min(i, len(self.t) - 1)
        a = 0.0 if i0 == i1 else (t - self.t[i0]) / (self.t[i1] - self.t[i0])
        T = np.eye(4)
        T[:3, :3] = quat_to_R(*slerp(self.q[i0], self.q[i1], a))
        T[:3, 3] = (1 - a) * self.p[i0] + a * self.p[i1]
        return T, min(abs(t - self.t[i0]), abs(t - self.t[i1]))


def ds_valid(W, H, fx, fy, cx, cy, xi, al):
    """Pixels with a valid double sphere unprojection."""
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    mx, my = (u - cx) / fx, (v - cy) / fy
    r2 = mx * mx + my * my
    return (al <= 0.5) | (r2 <= 1.0 / (2 * al - 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bag"); ap.add_argument("kf"); ap.add_argument("calib"); ap.add_argument("out")
    ap.add_argument("--variant", default="graph")
    ap.add_argument("--max_dt", type=float, default=0.05)
    ap.add_argument("--prefix", default="/athena")
    ap.add_argument("--variation", type=float, default=0.12)
    ap.add_argument("--robot_dilate", type=int, default=12)
    ap.add_argument("--drop_diff", type=float, default=0.1)
    ap.add_argument("--mask", default="", help="static camera mask (255 = valid, any size)")
    a = ap.parse_args()
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from tf2_msgs.msg import TFMessage
    from sensor_msgs.msg import CompressedImage

    rows = list(csv.DictReader(open(f"{a.kf}/keyframes.csv")))
    stamps = np.array([int(r["stamp_ns"]) for r in rows]) * 1e-9
    ext = yaml.safe_load(open(f"{a.calib}/extrinsics.yaml"))
    cam = {c["name"]: c for c in yaml.safe_load(open(f"{a.calib}/wideangle_intrinsics.yaml"))["cameras"]}["back_wideangle"]
    T_bl_back = np.array(ext["poses"][a.variant]["back_wideangle"]["matrix"])
    T_bl_front = np.array(ext["poses"][a.variant]["front_wideangle"]["matrix"])

    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=a.bag, storage_id="mcap"), rosbag2_py.ConverterOptions("", ""))
    topic_img = f"{a.prefix}/back_wideangle/image_raw/compressed"
    reader.set_filter(rosbag2_py.StorageFilter(topics=[f"{a.prefix}/tf", f"{a.prefix}/tf_static", topic_img]))
    map_odom, odom_bf = Track(), Track()
    T_bf_bl = None
    imgs = {}            # front row index -> (dt, stamp, jpeg bytes)
    n_img = 0
    while reader.has_next():
        topic, data, _ = reader.read_next()
        if topic == topic_img:
            msg = deserialize_message(data, CompressedImage)
            t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            n_img += 1
            i = int(np.argmin(np.abs(stamps - t)))
            dt = abs(stamps[i] - t)
            if dt <= a.max_dt and (i not in imgs or dt < imgs[i][0]):
                imgs[i] = (dt, t, bytes(msg.data))
            continue
        for tr in deserialize_message(data, TFMessage).transforms:
            t = tr.header.stamp.sec + tr.header.stamp.nanosec * 1e-9
            T, q = tf_to_T(tr)
            if tr.header.frame_id == "map" and tr.child_frame_id == "odom":
                map_odom.add(t, T, q)
            elif tr.header.frame_id == "odom" and tr.child_frame_id == "base_footprint_link":
                odom_bf.add(t, T, q)
            elif tr.header.frame_id == "base_footprint_link" and tr.child_frame_id == "base_link":
                T_bf_bl = T
    map_odom.finish(); odom_bf.finish()
    print(f"{n_img} back images, {len(imgs)} of {len(rows)} front keyframes matched (|dt| <= {a.max_dt} s)")

    def map_T_bl(t):
        A, da = map_odom.at(t); B, db = odom_bf.at(t)
        return A @ B @ T_bf_bl, max(da, db)

    # check: the same chain with the front mount of --variant must give the front keyframe poses (expects front
    # keyframes rewritten by recalib_keyframes.py with the same variant)
    errs = []
    for r, t in zip(rows[::10], stamps[::10]):
        Tf = np.eye(4)
        Tf[:3] = [[float(r[f"r{i}{j}"]) for j in range(3)] + [float(r["t" + "xyz"[i]])] for i in range(3)]
        Tc = map_T_bl(t)[0] @ T_bl_front
        dR = Tc[:3, :3].T @ Tf[:3, :3]
        errs.append((np.linalg.norm(Tc[:3, 3] - Tf[:3, 3]), np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1)))))
    errs = np.array(errs)
    print(f"front pose check (tf chain + {a.variant} front mount vs front keyframes): position median {np.median(errs[:, 0]) * 100:.2f} cm "
          f"max {errs[:, 0].max() * 100:.2f} cm, rotation median {np.median(errs[:, 1]):.3f} deg max {errs[:, 1].max():.3f} deg")

    W, H = int(rows[0]["width"]), int(rows[0]["height"])
    s = W / cam["resolution"][0]
    fx, fy, cx, cy, xi, al = cam["intrinsics"]
    fx, fy, cx, cy = fx * s, fy * s, (cx + 0.5) * s - 0.5, (cy + 0.5) * s - 0.5
    os.makedirs(f"{a.out}/back", exist_ok=True)
    for d in ("color", "masks"):
        if os.path.exists(f"{a.kf}/{d}") and not os.path.exists(f"{a.out}/{d}"):
            os.symlink(os.path.realpath(f"{a.kf}/{d}"), f"{a.out}/{d}")
    next_id = max(int(r["id"]) for r in rows) + 1
    grey, back_rows = [], []
    for i in sorted(imgs):
        dt, t, jpg = imgs[i]
        img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_REDUCED_COLOR_2)
        assert img.shape[1] == W and img.shape[0] == H, img.shape
        kid = next_id; next_id += 1
        cv2.imwrite(f"{a.out}/back/{kid}.png", img)
        g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (W // 4, H // 4), interpolation=cv2.INTER_AREA).astype(np.float32)
        grey.append(g)
        T, tf_gap = map_T_bl(t)
        T = T @ T_bl_back
        r = dict(rows[0])
        r.update(id=str(kid), stamp_ns=str(int(round(t * 1e9))), frame_id="back_wideangle_optical_frame",
                 fu=f"{fx:.6f}", fv=f"{fy:.6f}", cu=f"{cx:.6f}", cv=f"{cy:.6f}", xi=f"{xi:.9f}", alpha=f"{al:.9f}",
                 image_file=f"back/{kid}.png", mask_file="back/mask.png", model="double_sphere")
        for k in range(3):
            for j in range(3):
                r[f"r{k}{j}"] = f"{T[k, j]:.9f}"
            r["t" + "xyz"[k]] = f"{T[k, 3]:.9f}"
        back_rows.append(r)
    G = np.stack(grey)
    lit = G.mean(0) > 10.0      # exposure normalisation over one common pixel set (as fisheye_self_mask.py)
    G /= np.maximum(np.median(G[:, lit], axis=1), 1.0)[:, None, None]
    static = np.ones((H // 4, W // 4), bool)
    if a.mask:
        static = cv2.resize(cv2.imread(a.mask, cv2.IMREAD_GRAYSCALE), (W // 4, H // 4), interpolation=cv2.INTER_AREA) > 127
    keep = np.ones(len(G), bool)
    for _ in range(2):      # robot = pixels close to the median image in most keyframes; drop keyframes whose robot
        med = np.median(G[keep], 0)                       # region differs (flippers moved), recompute without them
        scale = np.median(med[static])
        dev = np.median(np.abs(G[keep] - med), 0) / scale
        rob = (dev < a.variation) & static
        diff = np.array([np.mean(np.abs(g[rob] - med[rob])) for g in G]) / scale
        keep = diff <= a.drop_diff
        print(f"robot region: {rob.sum() / static.sum() * 100:.1f} % of the image circle, |difference to median| "
              f"percentiles 50/90/97/99/max {np.round(np.percentile(diff, [50, 90, 97, 99, 100]), 3)}")
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    rob = cv2.morphologyEx(cv2.morphologyEx(rob.astype(np.uint8), cv2.MORPH_OPEN, k5), cv2.MORPH_CLOSE, k5)
    holes = rob.copy()          # fill enclosed holes (QR codes on the flipper plates vary more than the plates)
    ff = np.zeros((holes.shape[0] + 2, holes.shape[1] + 2), np.uint8)
    cv2.floodFill(holes, ff, (0, 0), 1)
    rob = (rob > 0) | (holes == 0)
    n_lbl, lbl, st, _ = cv2.connectedComponentsWithStats(rob.astype(np.uint8))
    rob = np.isin(lbl, [i for i in range(1, n_lbl) if st[i, cv2.CC_STAT_AREA] >= 0.002 * rob.size])
    robot = cv2.resize(rob.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
    robot = cv2.dilate(robot, np.ones((2 * a.robot_dilate + 1,) * 2, np.uint8))
    static = cv2.resize(static.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
    valid = ds_valid(W, H, fx, fy, cx, cy, xi, al) & static & (robot == 0)
    dropped = [r["id"] for r, k in zip(back_rows, keep) if not k]
    back_rows = [r for r, k in zip(back_rows, keep) if k]
    for i in dropped:
        os.remove(f"{a.out}/back/{i}.png")
    print(f"dropped {len(dropped)} back keyframes with a different robot appearance: {dropped}")
    cv2.imwrite(f"{a.out}/back/mask.png", valid.astype(np.uint8) * 255)
    print(f"back mask: {valid.mean() * 100:.1f} % valid ({(robot > 0).mean() * 100:.1f} % robot, "
          f"{(~static).mean() * 100:.1f} % outside the static mask)")
    allr = rows + back_rows
    allr.sort(key=lambda r: int(r["stamp_ns"]))
    with open(f"{a.out}/keyframes.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader(); w.writerows(allr)
    print(f"{len(rows)} front + {len(back_rows)} back keyframes -> {a.out}/keyframes.csv")


if __name__ == "__main__":
    main()
