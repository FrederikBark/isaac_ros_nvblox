# SPDX-FileCopyrightText: Copyright 2026 TU Darmstadt
# SPDX-License-Identifier: Apache-2.0
"""Camera keyframes recorded by the exporter itself (no nvblox keyframe recording needed).

Per camera: images (sensor_msgs/Image or CompressedImage) + CameraInfo (pinhole, or the double
sphere model as distortion_model "double_sphere", D = [xi, alpha], e.g. from fisheye_camera_relay),
the pose of the image frame in the global frame from tf at the image stamp. A new keyframe is taken
when the camera moved min_translation_m or turned min_rotation_deg since its last keyframe.

Images are kept as JPEG (compressed inputs unchanged, raw inputs encoded). Storage:
  memory       in RAM only; bounded by memory_budget_mb: the most redundant keyframes (closest in
               position and viewing direction to another keyframe of the same camera) are dropped
  memory+disk  in RAM, and every keyframe is also written to directory (nvblox keyframe format)
  disk         written to directory, only the metadata stays in RAM (frees RAM; no budget)
save(directory) writes the keyframes in RAM in nvblox's keyframe format (keyframes.csv, color/<id>.jpg,
masks/<frame>.png), readable by post_color_mesh and the pipeline.
"""

import os
import threading

import cv2
import numpy as np

CSV_HEADER = ("id,stamp_ns,modality,frame_id,width,height,fu,fv,cu,cv,"
              "r00,r01,r02,tx,r10,r11,r12,ty,r20,r21,r22,tz,image_file,model,xi,alpha,mask_file")


def quat_to_rot(x, y, z, w):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class Keyframe:
    __slots__ = ("id", "stamp_ns", "frame_id", "width", "height", "fu", "fv", "cu", "cv", "R", "t",
                 "model", "xi", "alpha", "jpeg", "file")

    def row(self, mask_file):
        r = self.R
        vals = [self.id, self.stamp_ns, "color", self.frame_id, self.width, self.height,
                f"{self.fu:.6f}", f"{self.fv:.6f}", f"{self.cu:.6f}", f"{self.cv:.6f}",
                *(f"{v:.9f}" for v in (r[0, 0], r[0, 1], r[0, 2], self.t[0], r[1, 0], r[1, 1], r[1, 2],
                                       self.t[1], r[2, 0], r[2, 1], r[2, 2], self.t[2])),
                self.file or f"color/{self.id}.jpg", self.model, f"{self.xi:.9f}", f"{self.alpha:.9f}",
                mask_file]
        return ",".join(str(v) for v in vals)


class KeyframeRecorder:

    def __init__(self, storage="memory", directory="", memory_budget_mb=2000.0,
                 min_translation_m=0.2, min_rotation_deg=10.0, jpeg_quality=90, mask_directory="",
                 logger=None):
        assert storage in ("memory", "memory+disk", "disk"), storage
        self.storage = storage
        self.directory = os.path.expanduser(directory)
        self.budget = memory_budget_mb * 1e6
        self.min_t = min_translation_m
        self.min_r = np.radians(min_rotation_deg)
        self.jpeg_quality = jpeg_quality
        self.mask_directory = os.path.expanduser(mask_directory)
        self.log = logger
        self.lock = threading.Lock()
        self.keyframes = []          # in insertion order
        self.last = {}               # frame_id -> (R, t) of its last keyframe
        self.masks = {}              # frame_id -> PNG bytes or None
        self.next_id = 0
        self.bytes = 0
        self.dropped = 0
        if storage != "memory":
            if not self.directory:
                raise ValueError("keyframe storage on disk needs a directory")
            os.makedirs(os.path.join(self.directory, "color"), exist_ok=True)
            os.makedirs(os.path.join(self.directory, "masks"), exist_ok=True)
            csv = os.path.join(self.directory, "keyframes.csv")
            if os.path.exists(csv):  # continue an existing directory
                with open(csv) as fh:
                    ids = [int(l.split(",", 1)[0]) for l in list(fh)[1:] if l.strip()]
                self.next_id = max(ids) + 1 if ids else 0
            else:
                with open(csv, "w") as fh:
                    fh.write(CSV_HEADER + "\n")

    # ------------------------------------------------------------------------------- input
    def wants(self, frame_id, R, t):
        last = self.last.get(frame_id)
        if last is None:
            return True
        R0, t0 = last
        dt = np.linalg.norm(t - t0)
        angle = np.arccos(np.clip((np.trace(R0.T @ R) - 1) / 2, -1, 1))
        return dt >= self.min_t or angle >= self.min_r

    def add(self, stamp_ns, frame_id, info, R, t, jpeg=None, rgb=None):
        """info: dict width, height, fu, fv, cu, cv, model, xi, alpha. Either jpeg bytes or an RGB
        array. Returns the keyframe id or None if not taken."""
        with self.lock:
            if not self.wants(frame_id, R, t):
                return None
            if jpeg is None:
                ok, enc = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                                       [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
                if not ok:
                    return None
                jpeg = enc.tobytes()
            k = Keyframe()
            k.id, k.stamp_ns, k.frame_id = self.next_id, stamp_ns, frame_id
            for f in ("width", "height", "fu", "fv", "cu", "cv", "model", "xi", "alpha"):
                setattr(k, f, info[f])
            k.R, k.t, k.jpeg, k.file = R, t, jpeg, None
            self.next_id += 1
            self.last[frame_id] = (R, t)
            self.load_mask(frame_id)
            if self.storage != "memory":
                k.file = f"color/{k.id}.jpg"
                with open(os.path.join(self.directory, k.file), "wb") as fh:
                    fh.write(jpeg)
                self.write_mask(self.directory, frame_id)
                with open(os.path.join(self.directory, "keyframes.csv"), "a") as fh:
                    m = self.mask_file(frame_id) if self.masks.get(frame_id) else ""
                    fh.write(k.row(m) + "\n")
                if self.storage == "disk":
                    k.jpeg = None
            self.keyframes.append(k)
            self.bytes += len(k.jpeg) if k.jpeg is not None else 0
            if self.storage != "disk" and self.bytes > self.budget:
                self.evict()
            return k.id

    # ------------------------------------------------------------------------------ budget
    def evict(self):
        """Drop the most redundant in-memory keyframes until 90 % of the budget is used: per
        camera, the keyframe closest to another one (1 m ~ 30 deg of viewing direction)."""
        target = 0.9 * self.budget
        while self.bytes > target and len(self.keyframes) > 1:
            mem = [i for i, k in enumerate(self.keyframes) if k.jpeg is not None]
            if len(mem) < 2:
                break
            P = np.array([np.r_[self.keyframes[i].t, self.keyframes[i].R[:, 2] / np.radians(30)]
                          for i in mem])
            frames = np.array([self.keyframes[i].frame_id for i in mem])
            nearest = np.full(len(mem), np.inf)
            for f in np.unique(frames):        # per camera: distance to the closest other keyframe
                sel = np.nonzero(frames == f)[0]
                if len(sel) < 2:
                    continue
                try:
                    from scipy.spatial import cKDTree
                    d, _ = cKDTree(P[sel]).query(P[sel], k=2)
                    nearest[sel] = d[:, 1]
                except ImportError:
                    for s0 in range(0, len(sel), 256):
                        q = P[sel[s0:s0 + 256]]
                        d = np.linalg.norm(q[:, None] - P[sel][None], axis=2)
                        d[np.arange(len(q)), np.arange(s0, s0 + len(q))] = np.inf
                        nearest[sel[s0:s0 + 256]] = d.min(1)
            # drop a batch (5 %) per round: the expensive part is the distance matrix
            order = np.argsort(nearest)[:max(1, len(mem) // 20)]
            drop = set()
            for j in order:
                if self.bytes <= target:
                    break
                i = mem[j]
                drop.add(i)
                self.bytes -= len(self.keyframes[i].jpeg)
                self.dropped += 1
            self.keyframes = [k for i, k in enumerate(self.keyframes) if i not in drop]

    # ------------------------------------------------------------------------------- masks
    @staticmethod
    def mask_file(frame_id):
        return "masks/" + frame_id.replace("/", "_") + ".png"

    def load_mask(self, frame_id):
        if frame_id in self.masks:
            return
        data = None
        if self.mask_directory:
            path = os.path.join(self.mask_directory, frame_id.replace("/", "_") + ".png")
            if os.path.exists(path):
                with open(path, "rb") as fh:
                    data = fh.read()
            elif self.log:
                self.log.info(f"no static mask for {frame_id} ({path})")
        self.masks[frame_id] = data

    def write_mask(self, directory, frame_id):
        data = self.masks.get(frame_id)
        if data is None:
            return
        path = os.path.join(directory, self.mask_file(frame_id))
        if not os.path.exists(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as fh:
                fh.write(data)

    # ------------------------------------------------------------------------------ output
    def stats(self):
        with self.lock:
            return dict(keyframes=len(self.keyframes), megabytes=round(self.bytes / 1e6, 1),
                        dropped=self.dropped, storage=self.storage)

    def save(self, directory):
        """Write all keyframes (nvblox keyframe format, JPEG images). Returns the count."""
        directory = os.path.expanduser(directory)
        with self.lock:
            kfs = list(self.keyframes)
        os.makedirs(os.path.join(directory, "color"), exist_ok=True)
        rows = []
        for k in kfs:
            data = self.image_bytes(k)
            if data is None:
                continue
            name = f"color/{k.id}.jpg"
            with open(os.path.join(directory, name), "wb") as fh:
                fh.write(data)
            self.write_mask(directory, k.frame_id)
            m = self.mask_file(k.frame_id) if self.masks.get(k.frame_id) else ""
            file_saved, k.file = k.file, name
            rows.append(k.row(m))
            k.file = file_saved
        with open(os.path.join(directory, "keyframes.csv"), "w") as fh:
            fh.write(CSV_HEADER + "\n" + "".join(r + "\n" for r in rows))
        return len(rows)

    def image_bytes(self, k):
        if k.jpeg is not None:
            return k.jpeg
        if k.file and self.directory:
            path = os.path.join(self.directory, k.file)
            if os.path.exists(path):
                with open(path, "rb") as fh:
                    return fh.read()
        return None

    def stream(self, out):
        """Write all keyframes to a binary stream for the pipeline (--keyframes -): one JSON line
        {"header": [...], "rows": [[...], ...], "sizes": [...], "masks": {file: size}} followed by
        the image bytes and the mask bytes in that order. Returns the count."""
        import json
        with self.lock:
            kfs = list(self.keyframes)
        rows, blobs = [], []
        for k in kfs:
            data = self.image_bytes(k)
            if data is None:
                continue
            m = self.mask_file(k.frame_id) if self.masks.get(k.frame_id) else ""
            rows.append(k.row(m).split(","))
            blobs.append(data)
        masks = {self.mask_file(f): d for f, d in self.masks.items() if d}
        head = dict(header=CSV_HEADER.split(","), rows=rows, sizes=[len(b) for b in blobs],
                    masks={k: len(v) for k, v in masks.items()})
        out.write((json.dumps(head) + "\n").encode())
        for b in blobs:
            out.write(b)
        for v in masks.values():
            out.write(v)
        out.flush()
        return len(rows)
