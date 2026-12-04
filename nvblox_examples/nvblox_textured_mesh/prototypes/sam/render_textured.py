"""Render meshes for comparison: textured OBJ-style data (uv.npz + texture.png) or vertex-colored PLY.

render_textured.py <out.png> <view> <panel> [<panel> ...]
  panel: title=tex:<texture_dir>   (uv.npz + texture.png from texture_bake.py)
         title=ply:<mesh.ply>      (vertex colors, interpolated per pixel)
  view as raster_meshes.py (cam:cx,cy,cz,dist,elev,azim,fov or top:cx,cy,extent)
"""
import sys
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import raster_meshes as rm  # noqa: E402

W, H = 1400, 1000


def raster_bary(v, f, proj):
    """Per pixel: nearest face and barycentric coordinates (perspective-incorrect, fine here)."""
    uv, z = proj(v.astype(np.float64))
    P = uv[f]
    tz = z[f]
    ok = np.isfinite(P).all((1, 2)) & (tz > 0.1).all(1)
    lo = np.floor(np.nan_to_num(P.min(1))).astype(int); hi = np.ceil(np.nan_to_num(P.max(1))).astype(int)
    ok &= (hi[:, 0] >= 0) & (lo[:, 0] < W) & (hi[:, 1] >= 0) & (lo[:, 1] < H)
    size = (hi - lo).max(1)
    ok &= size < 400
    zbuf = np.full(W * H, np.inf, np.float32)
    fbuf = np.full(W * H, -1, np.int64)
    bbuf = np.zeros((W * H, 3), np.float32)
    idx = np.nonzero(ok)[0]
    bucket = np.minimum(2 ** np.ceil(np.log2(np.maximum(size[idx], 1))).astype(int), 512)
    for b in np.unique(bucket):
        sel = idx[bucket == b]
        step = max(1, 3_000_000 // (b + 1) ** 2)
        for s0 in range(0, len(sel), step):
            t_ = sel[s0:s0 + step]
            ox, oy = np.meshgrid(np.arange(b + 1), np.arange(b + 1))
            px = lo[t_, 0][:, None] + ox.ravel()[None] + 0.5
            py = lo[t_, 1][:, None] + oy.ravel()[None] + 0.5
            A, B, C = P[t_, 0], P[t_, 1], P[t_, 2]
            den = (B[:, 1:2] - C[:, 1:2]) * (A[:, 0:1] - C[:, 0:1]) + (C[:, 0:1] - B[:, 0:1]) * (A[:, 1:2] - C[:, 1:2])
            den = np.where(np.abs(den) < 1e-9, 1e-9, den)
            l1 = ((B[:, 1:2] - C[:, 1:2]) * (px - C[:, 0:1]) + (C[:, 0:1] - B[:, 0:1]) * (py - C[:, 1:2])) / den
            l2 = ((C[:, 1:2] - A[:, 1:2]) * (px - C[:, 0:1]) + (A[:, 0:1] - C[:, 0:1]) * (py - C[:, 1:2])) / den
            l3 = 1 - l1 - l2
            inside = (l1 >= 0) & (l2 >= 0) & (l3 >= 0)
            ti, pi = np.nonzero(inside)
            x = px[ti, pi].astype(int); y = py[ti, pi].astype(int)
            m = (x >= 0) & (x < W) & (y >= 0) & (y < H)
            ti, pi, x, y = ti[m], pi[m], x[m], y[m]
            bary = np.stack([l1[ti, pi], l2[ti, pi], l3[ti, pi]], 1)
            depth = (bary * tz[t_[ti]]).sum(1)
            pix = y * W + x
            if len(pix) == 0:
                continue
            order = np.lexsort((depth, pix))
            pix, depth, bary, face = pix[order], depth[order], bary[order], t_[ti][order]
            first = np.r_[True, pix[1:] != pix[:-1]]
            pix, depth, bary, face = pix[first], depth[first], bary[first], face[first]
            better = depth < zbuf[pix]
            pix, depth, bary, face = pix[better], depth[better], bary[better], face[better]
            zbuf[pix] = depth; fbuf[pix] = face; bbuf[pix] = bary
    return fbuf, bbuf


def shade(v, f, fbuf):
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
    light = np.array([0.3, 0.2, 1.0]); light /= np.linalg.norm(light)
    s = 0.55 + 0.45 * np.abs(fn @ light)
    out = np.ones(W * H, np.float32)
    m = fbuf >= 0
    out[m] = s[fbuf[m]]
    return out


def panel(spec, view):
    kind, path = spec.split(":", 1)
    proj, _ = rm.camera(view)
    img = np.ones((W * H, 3), np.float32)
    if kind == "tex":
        d = np.load(f"{path}/uv.npz")
        v, f, uvn = d["v"], d["f"], d["uv"]
        tex = cv2.cvtColor(cv2.imread(f"{path}/texture.png"), cv2.COLOR_BGR2RGB)[::-1]  # back to xatlas rows
        Ht, Wt = tex.shape[:2]
        fbuf, bbuf = raster_bary(v, f, proj)
        m = fbuf >= 0
        uvp = (bbuf[m, :, None] * uvn[f[fbuf[m]]]).sum(1) * np.array([Wt, Ht]) - 0.5
        x0 = np.clip(np.floor(uvp[:, 0]).astype(int), 0, Wt - 2); y0 = np.clip(np.floor(uvp[:, 1]).astype(int), 0, Ht - 2)
        fx = (uvp[:, 0] - x0)[:, None]; fy = (uvp[:, 1] - y0)[:, None]
        t = tex.astype(np.float32)
        col = (t[y0, x0] * (1 - fx) * (1 - fy) + t[y0, x0 + 1] * fx * (1 - fy) +
               t[y0 + 1, x0] * (1 - fx) * fy + t[y0 + 1, x0 + 1] * fx * fy) / 255.0
        img[m] = col
    else:
        v, c, f = rm.load_ply(path)
        fbuf, bbuf = raster_bary(v, f, proj)
        m = fbuf >= 0
        img[m] = (bbuf[m, :, None] * c[f[fbuf[m]]].astype(np.float32)).sum(1) / 255.0
    return img.reshape(H, W, 3)


if __name__ == "__main__":
    out, view = sys.argv[1], sys.argv[2]
    rm.W, rm.H = W, H
    panels = sys.argv[3:]
    fig, axes = plt.subplots(1, len(panels), figsize=(7 * len(panels), 5.2))
    for ax, p in zip(np.atleast_1d(axes), panels):
        title, spec = p.split("=", 1)
        ax.imshow(np.clip(panel(spec, view), 0, 1))
        ax.set_title(title, fontsize=13)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(out, dpi=100)
    print("wrote", out)
