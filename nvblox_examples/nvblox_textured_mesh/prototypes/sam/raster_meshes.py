"""Software z-buffer rasterizer for comparing PLY meshes (no OpenGL/X needed).

Usage: raster_meshes.py out.png view panels...
  view:  top:cx,cy,extent   or   cam:cx,cy,cz,dist,elev_deg,azim_deg,fov_deg
  panel: title=file1.ply[+file2.ply[:tint]]...   (":tint" colors that mesh's
         faces bluish, so the coarse fill is recognizable)
"""
import sys
import pickle
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

W, H = 1400, 1000
_cache = {}


def load_ply(path):
    if path in _cache:
        return _cache[path]
    pk = path + ".npz"
    if os.path.exists(pk) and os.path.getmtime(pk) > os.path.getmtime(path):
        d = np.load(pk)
        _cache[path] = (d["v"], d["c"], d["f"])
        return _cache[path]
    with open(path, "rb") as fh:
        data = fh.read()
    head, body = data.split(b"end_header\n", 1)
    nv = nf = 0
    props = []
    binary = False
    for line in head.decode().splitlines():
        p = line.split()
        if p[:2] == ["format", "binary_little_endian"]:
            binary = True
        if p[:2] == ["element", "vertex"]:
            nv = int(p[2])
        elif p[:2] == ["element", "face"]:
            nf = int(p[2])
        elif p and p[0] == "property" and nf == 0 and p[1] != "list":
            props.append((p[2], {"float": "<f4", "uchar": "u1", "double": "<f8", "int": "<i4", "uint": "<u4", "float32": "<f4", "uint8": "u1"}[p[1]]))
    nprop = len(props)
    if binary:
        vdt = np.dtype(props)
        vrec = np.frombuffer(body, vdt, nv)
        vert = np.stack([vrec[n].astype(np.float32) for n, _ in props], 1)
        frec = np.frombuffer(body, np.dtype([("n", "u1"), ("i", "<i4", 3)]), nf, offset=nv * vdt.itemsize)
        faces = frec["i"].astype(np.int64)
    else:
        lines = body.split(b"\n", nv)
        vert = np.array(b" ".join(lines[:nv]).split(), dtype=np.float32).reshape(nv, nprop)
        faces = np.array(lines[nv].split(), dtype=np.int64).reshape(nf, 4)[:, 1:]
    names = [n for n, _ in props]
    v = vert[:, :3].astype(np.float32)
    if "red" in names:
        c = vert[:, [names.index("red"), names.index("green"), names.index("blue")]].astype(np.uint8)
    else:
        c = np.full((nv, 3), 180, np.uint8)
    np.savez(pk, v=v, c=c, f=faces)
    _cache[path] = (v, c, faces)
    return _cache[path]


def camera(view):
    kind, args = view.split(":")
    a = [float(x) for x in args.split(",")]
    if kind == "top":
        cx, cy, ext = a
        def proj(p):
            s = W / ext
            x = (p[:, 0] - cx) * s + W / 2
            y = H / 2 - (p[:, 1] - cy) * s
            return np.stack([x, y], 1), -p[:, 2]
        return proj, np.array([0, 0, 1.0])
    cx, cy, cz, dist, el, az, fov = a
    el, az = np.radians(el), np.radians(az)
    fwd = -np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    eye = np.array([cx, cy, cz]) - fwd * dist
    right = np.cross(fwd, [0, 0, 1.0]); right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    f = (W / 2) / np.tan(np.radians(fov) / 2)
    def proj(p):
        d = p - eye
        z = d @ fwd
        x = d @ right; y = d @ up
        zz = np.where(z > 0.1, z, np.nan)
        return np.stack([W / 2 + f * x / zz, H / 2 - f * y / zz], 1), z
    return proj, -fwd


def render(meshes, view, return_depth=False):
    if callable(view):
        proj, light_dir = view, None
    else:
        proj, light_dir = camera(view)
    light = np.array([0.3, 0.2, 1.0]); light /= np.linalg.norm(light)
    pix_all, dep_all, col_all = [], [], []
    for (v, c, f), tint in meshes:
        uv, z = proj(v.astype(np.float64))
        tri_uv = uv[f]  # (n,3,2)
        tri_z = z[f].mean(1)
        ok = np.isfinite(tri_uv).all((1, 2)) & (tri_z > 0.1)
        lo = np.floor(tri_uv.min(1)); hi = np.ceil(tri_uv.max(1))
        ok &= (hi[:, 0] >= 0) & (lo[:, 0] < W) & (hi[:, 1] >= 0) & (lo[:, 1] < H)
        size = (hi - lo).max(1)
        ok &= size < 200
        n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        shade = 0.35 + 0.65 * np.abs(n @ light)
        col = c[f].astype(np.float32).mean(1) / 255.0
        if tint:
            col = 0.45 * col + 0.55 * np.array([0.2, 0.45, 1.0])
        col = np.clip(col * shade[:, None], 0, 1)
        idx = np.nonzero(ok)[0]
        s = np.maximum(size[idx], 1).astype(int)
        for b in np.unique(np.minimum(2 ** np.ceil(np.log2(s)).astype(int), 256)):
            sel = idx[np.minimum(2 ** np.ceil(np.log2(np.maximum(size[idx], 1))).astype(int), 256) == b]
            for start in range(0, len(sel), max(1, 4_000_000 // (b + 1) ** 2)):
                t = sel[start:start + max(1, 4_000_000 // (b + 1) ** 2)]
                P = tri_uv[t]
                ox, oy = np.meshgrid(np.arange(b + 1), np.arange(b + 1))
                px = lo[t, 0][:, None] + ox.ravel()[None] + 0.5
                py = lo[t, 1][:, None] + oy.ravel()[None] + 0.5
                a, bb, cc = P[:, 0], P[:, 1], P[:, 2]
                def edge(p0, p1):
                    return (p1[:, 0:1] - p0[:, 0:1]) * (py - p0[:, 1:2]) - (p1[:, 1:2] - p0[:, 1:2]) * (px - p0[:, 0:1])
                e0, e1, e2 = edge(bb, cc), edge(cc, a), edge(a, bb)
                inside = ((e0 >= 0) & (e1 >= 0) & (e2 >= 0)) | ((e0 <= 0) & (e1 <= 0) & (e2 <= 0))
                # tiny triangles: at least the centroid pixel
                cen = P.mean(1)
                tiny = ~inside.any(1)
                ti, pi = np.nonzero(inside)
                xs = np.concatenate([px[ti, pi], cen[tiny, 0]]).astype(int)
                ys = np.concatenate([py[ti, pi], cen[tiny, 1]]).astype(int)
                tt = np.concatenate([t[ti], t[tiny]])
                m = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
                pix_all.append(ys[m] * W + xs[m])
                dep_all.append(tri_z[tt[m]])
                col_all.append(col[tt[m]])
    pix = np.concatenate(pix_all); dep = np.concatenate(dep_all); col = np.concatenate(col_all)
    order = np.argsort(-dep, kind="stable")
    img = np.ones((W * H, 3), np.float32)
    img[pix[order]] = col[order]  # nearest written last
    if return_depth:
        depth = np.full(W * H, np.inf, np.float32)
        depth[pix[order]] = dep[order]
        return img.reshape(H, W, 3), depth.reshape(H, W)
    return img.reshape(H, W, 3)


def main():
    out, view = sys.argv[1], sys.argv[2]
    panels = sys.argv[3:]
    fig, axes = plt.subplots(1, len(panels), figsize=(7 * len(panels), 5.2))
    axes = np.atleast_1d(axes)
    for ax, panel in zip(axes, panels):
        title, files = panel.split("=", 1)
        meshes = []
        for item in files.split("+"):
            path, _, tint = item.partition(":")
            meshes.append((load_ply(path), tint == "tint"))
        ax.imshow(render(meshes, view))
        ax.set_title(title, fontsize=13)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(out, dpi=100)
    print("wrote", out)


if __name__ == "__main__":
    main()
