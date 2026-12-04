"""Offline prototype: SAM keyframe masks -> persistent object IDs on mesh vertices.

label_mesh.py visibility <mesh.ply> <keyframe_dir> <sam_dir> [workers]
    Per keyframe: visible mesh vertices (fisheye z-buffer of the mesh, robot mask, view angle,
    distance) and their SAM label -> <sam_dir>/vis/<id>.npz
label_mesh.py associate <mesh.ply> <keyframe_dir> <sam_dir> [iou]
    Sequential association (keyframe order) + 2-candidate voting per vertex, as planned for
    InstanceVoxel in MetaObjects.MD -> <sam_dir>/objects.npz and <sam_dir>/objects.ply
"""
import csv, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import raster_meshes as rm  # noqa: E402

MAX_DIST = float(os.environ.get("MAX_DIST", 25.0))  # m
MAX_ANGLE = 85.0         # deg between normal and view direction (ground is seen grazing)
OCC_TOL = float(os.environ.get("OCC_TOL", 0.10))  # m (+ OCC_TOL_REL * range) behind the surface
OCC_TOL_REL = float(os.environ.get("OCC_TOL_REL", 0.03))
ERODE_PX = int(os.environ.get("ERODE_PX", 0))  # mask pixels this close to a label edge do not vote
VIS = os.environ.get("VIS", "vis")             # output subdirectory of the visibility step
IGNORE = 65535
NONE = 2**31 - 1   # vote for "no instance" (visible, but outside every mask)
ZERO_W = float(os.environ.get("ZERO_W", 0.0))  # weight of "no instance" votes (0: off)
MIN_OBJECT_VERTICES = 50  # a mask must hit this many vertices to create an object


def read_ply_normals(path):
    """Vertex normals (nx, ny, nz) of a PLY written by nvblox (ASCII or binary)."""
    cache = path + ".normals.npy"
    if os.path.exists(cache) and os.path.getmtime(cache) > os.path.getmtime(path):
        return np.load(cache)
    data = open(path, "rb").read()
    head, body = data.split(b"end_header\n", 1)
    props, nv, binary, in_vertex = [], 0, False, False
    for line in head.decode().splitlines():
        p = line.split()
        if p[:2] == ["format", "binary_little_endian"]:
            binary = True
        if p[:1] == ["element"]:
            in_vertex = p[1] == "vertex"
            if in_vertex:
                nv = int(p[2])
        elif p[:1] == ["property"] and in_vertex:
            props.append((p[2], {"float": "<f4", "uchar": "u1"}[p[1]]))
    names = [q[0] for q in props]
    if binary:
        rec = np.frombuffer(body, np.dtype(props), nv)
        n = np.stack([rec["nx"], rec["ny"], rec["nz"]], 1).astype(np.float32)
    else:
        vert = np.array(b" ".join(body.split(b"\n", nv)[:nv]).split(), np.float32).reshape(nv, -1)
        n = vert[:, [names.index("nx"), names.index("ny"), names.index("nz")]]
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    np.save(cache, n)
    return n


def load_mesh(path):
    # Normals from the PLY (TSDF gradient, consistently pointing to free space); the triangle
    # winding of the nvblox mesh is not consistent enough for face normals.
    v, c, f = rm.load_ply(path)
    return v, c, f, read_ply_normals(path)


def project_ds(p, fx, fy, cx, cy, xi, alpha):
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    d1 = np.linalg.norm(p, axis=1)
    k = xi * d1 + z
    d2 = np.sqrt(x * x + y * y + k * k)
    w1 = alpha / (1 - alpha) if alpha <= 0.5 else (1 - alpha) / alpha
    w2 = (w1 + xi) / np.sqrt(2 * w1 * xi + xi * xi + 1)
    den = alpha * d2 + (1 - alpha) * k
    return fx * x / den + cx, fy * y / den + cy, z > -w2 * d1


def keyframes(kf_dir):
    return [r for r in csv.DictReader(open(f"{kf_dir}/keyframes.csv")) if r["modality"] == "color"]


def visibility_one(args):
    import cv2
    mesh_path, kf_dir, sam_dir, r = args
    v, c, f, n = MESH
    labels = cv2.imread(f"{sam_dir}/labels/{r['id']}.png", cv2.IMREAD_UNCHANGED)
    if ERODE_PX > 0:
        k = np.ones((2 * ERODE_PX + 1, 2 * ERODE_PX + 1), np.uint8)
        edge = cv2.dilate(labels, k) != cv2.erode(labels, k)
        labels = labels.copy()
        labels[edge] = IGNORE
    H, W = labels.shape
    s = W / int(r["width"])
    R = np.array([[float(r[f"r{i}{j}"]) for j in range(3)] for i in range(3)])
    t = np.array([float(r[k]) for k in ("tx", "ty", "tz")])
    prm = [float(r["fu"]) * s, float(r["fv"]) * s, (float(r["cu"]) + 0.5) * s - 0.5,
           (float(r["cv"]) + 0.5) * s - 0.5, float(r["xi"]), float(r["alpha"])]

    def proj(p):
        pc = (p - t) @ R
        u, vv, ok = project_ds(pc, *prm)
        uv = np.stack([u, vv], 1)
        uv[~ok] = np.nan
        return uv, np.linalg.norm(pc, axis=1)

    rm.W, rm.H = W, H
    near = np.linalg.norm(v - t, axis=1) < MAX_DIST + 5.0
    fsel = f[near[f].all(1)]
    _, zb = rm.render([((v, c, fsel), False)], proj, return_depth=True)
    uv, rng = proj(v)
    ok = np.isfinite(uv).all(1) & (rng < MAX_DIST)
    ui = np.clip(np.nan_to_num(uv[:, 0]).astype(int), 0, W - 1)
    vi = np.clip(np.nan_to_num(uv[:, 1]).astype(int), 0, H - 1)
    ok &= (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    mask_file = r.get("mask_file")
    if mask_file:
        m = cv2.imread(f"{kf_dir}/{mask_file}", cv2.IMREAD_GRAYSCALE)
        m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
        ok &= m[vi, ui] > 0
    to_cam = t - v
    ok &= (n * to_cam).sum(1) >= np.cos(np.radians(MAX_ANGLE)) * np.linalg.norm(to_cam, axis=1)
    ok &= rng <= zb[vi, ui] + OCC_TOL + OCC_TOL_REL * rng
    idx = np.nonzero(ok)[0].astype(np.int32)
    np.savez_compressed(f"{sam_dir}/{VIS}/{r['id']}.npz", vertices=idx,
                        labels=labels[vi[idx], ui[idx]].astype(np.uint16))
    return r["id"], len(idx)


def init_worker(mesh_path):
    global MESH
    MESH = load_mesh(mesh_path)


def visibility(mesh_path, kf_dir, sam_dir, workers=6):
    from multiprocessing import Pool
    os.makedirs(f"{sam_dir}/{VIS}", exist_ok=True)
    load_mesh(mesh_path)  # build the cache once
    rows = [r for r in keyframes(kf_dir) if not os.path.exists(f"{sam_dir}/{VIS}/{r['id']}.npz")
            and os.path.exists(f"{sam_dir}/labels/{r['id']}.png")]
    t0 = time.time()
    with Pool(workers, initializer=init_worker, initargs=(mesh_path,)) as pool:
        for n, (k, nv) in enumerate(pool.imap_unordered(
                visibility_one, [(mesh_path, kf_dir, sam_dir, r) for r in rows])):
            if n % 20 == 0:
                print(f"{n + 1}/{len(rows)} keyframe {k}: {nv} visible vertices, {time.time() - t0:.0f} s",
                      flush=True)


def current_labels(id1, w1, w2):
    label = np.where((w1 >= 2) & (w1 > w2) & (id1 != NONE), id1, 0)
    ids, counts = np.unique(label[label > 0], return_counts=True)
    label[~np.isin(label, ids[counts >= MIN_OBJECT_VERTICES])] = 0
    return label


def associate(mesh_path, kf_dir, sam_dir, iou_threshold=0.3, snapshot_every=0):
    v, c, f, n = load_mesh(mesh_path)
    nv = len(v)
    id1 = np.zeros(nv, np.int32); w1 = np.zeros(nv, np.float32)
    id2 = np.zeros(nv, np.int32); w2 = np.zeros(nv, np.float32)
    next_id = 1
    stats = dict(matched=0, created=0, dropped=0)
    snapshots, snapshot_positions, n_done = [], [], 0
    for r in keyframes(kf_dir):
        if not os.path.exists(f"{sam_dir}/{VIS}/{r['id']}.npz"):
            continue
        d = np.load(f"{sam_dir}/{VIS}/{r['id']}.npz")
        keep_v = d["labels"] != IGNORE
        vis, lab = d["vertices"][keep_v], d["labels"][keep_v].astype(np.int64)
        cur = np.where((w1[vis] >= 1.0) & (id1[vis] != NONE), id1[vis], 0)
        # |g_vis|: visible vertices currently labelled g
        g_vis = np.bincount(cur, minlength=next_id)
        sel = lab > 0
        if not sel.any():
            continue
        # intersections (l, g) via a combined key
        key = lab[sel] * (next_id + 1) + cur[sel]
        uk, cnt = np.unique(key, return_counts=True)
        ls, gs = uk // (next_id + 1), uk % (next_id + 1)
        l_size = np.bincount(lab[sel])
        cand = []
        for l, g, inter in zip(ls, gs, cnt):
            if g == 0:
                continue
            iou = inter / (l_size[l] + g_vis[g] - inter)
            cand.append((iou, l, g))
        cand.sort(reverse=True)
        l2g, used = {}, set()
        for iou, l, g in cand:
            if iou < iou_threshold:
                break
            if l in l2g or g in used:
                continue
            l2g[l] = g; used.add(g); stats["matched"] += 1
        for l in np.unique(lab[sel]):
            if l in l2g:
                continue
            if l_size[l] >= MIN_OBJECT_VERTICES:
                l2g[l] = next_id; next_id += 1; stats["created"] += 1
            else:
                stats["dropped"] += 1
        # votes: space-saving update with two candidates per vertex
        lut = np.zeros(lab.max() + 1, np.int32)
        for l, g in l2g.items():
            lut[l] = g
        if ZERO_W > 0:
            lut[0] = NONE
        g_of = lut[lab]
        m = g_of != 0
        vv, gg = vis[m], g_of[m]
        wt = np.where(gg == NONE, ZERO_W, 1.0).astype(np.float32)
        a = id1[vv] == gg
        w1[vv[a]] += wt[a]
        b = ~a & (id2[vv] == gg)
        w2[vv[b]] += wt[b]
        o = ~a & ~b
        w2[vv[o]] -= wt[o]
        rep = o & (w2[vv] <= 0)
        id2[vv[rep]] = gg[rep]; w2[vv[rep]] = wt[rep]
        sw = w2[vv] > w1[vv]
        s_v = vv[sw]
        id1[s_v], id2[s_v] = id2[s_v], id1[s_v].copy()
        w1[s_v], w2[s_v] = w2[s_v], w1[s_v].copy()
        n_done += 1
        snapshot_positions.append([float(r["tx"]), float(r["ty"]), float(r["tz"])])
        if snapshot_every > 0 and n_done % snapshot_every == 0:
            snapshots.append((n_done, current_labels(id1, w1, w2)))
    label = current_labels(id1, w1, w2)
    keep = np.unique(label[label > 0])
    if snapshot_every > 0:
        if not snapshots or snapshots[-1][0] != n_done:
            snapshots.append((n_done, label))
        np.savez_compressed(f"{sam_dir}/snapshots_{VIS}.npz", steps=np.array([k for k, _ in snapshots]),
                            labels=np.stack([l for _, l in snapshots]).astype(np.int32),
                            positions=np.array(snapshot_positions), palette_size=next_id + 1)
    print(f"{next_id - 1} objects created, {len(keep)} with >= {MIN_OBJECT_VERTICES} vertices; "
          f"{stats}; labelled vertices {np.mean(label > 0):.2f}")
    np.savez_compressed(f"{sam_dir}/objects_{VIS}.npz", label=label, w1=w1, w2=w2)
    # colors: golden-ratio hue per id, unlabelled vertices gray (as the original color, dimmed)
    import colorsys
    pal = np.array([colorsys.hsv_to_rgb((i * 0.618034) % 1.0, 0.75, 0.95) for i in range(next_id + 1)])
    col = (pal[label] * 255).astype(np.uint8)
    col[label == 0] = (0.35 * c[label == 0] + 0.65 * 200).astype(np.uint8)
    write_ply(f"{sam_dir}/objects_{VIS}.ply", v, col, f)
    return label


def write_ply(path, v, col, f):
    vert = np.zeros(len(v), [("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                             ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    vert["x"], vert["y"], vert["z"] = v[:, 0], v[:, 1], v[:, 2]
    vert["red"], vert["green"], vert["blue"] = col[:, 0], col[:, 1], col[:, 2]
    face = np.zeros(len(f), [("n", "u1"), ("i", "<i4", 3)])
    face["n"] = 3; face["i"] = f
    with open(path, "wb") as fh:
        fh.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(v)}\n"
                  "property float x\nproperty float y\nproperty float z\n"
                  "property uchar red\nproperty uchar green\nproperty uchar blue\n"
                  f"element face {len(f)}\nproperty list uchar int vertex_indices\nend_header\n").encode())
        fh.write(vert.tobytes()); fh.write(face.tobytes())


if __name__ == "__main__":
    cmd, mesh, kf, sam = sys.argv[1:5]
    if cmd == "visibility":
        visibility(mesh, kf, sam, int(sys.argv[5]) if len(sys.argv) > 5 else 6)
    else:
        associate(mesh, kf, sam, float(sys.argv[5]) if len(sys.argv) > 5 else 0.3,
                  int(sys.argv[6]) if len(sys.argv) > 6 else 0)
