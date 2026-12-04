"""Planar "stuff" segments (walls, ground) by region growing over geometric superpoints.

planes.py <mesh.ply> <superpoints.npy> <out.npz> [angle_deg=15] [dist_m=0.10] [min_area_m2=3]
Output: plane id per vertex (0 = not on a large plane), plus per plane normal, offset, area, kind
(ground: normal within 20 deg of +z; wall: normal within 20 deg of horizontal; other).
"""
import heapq, sys
import numpy as np

import label_mesh as lm
from superpoints import mesh_edges


def main():
    mesh, sp_path, out = sys.argv[1:4]
    angle = np.radians(float(sys.argv[4]) if len(sys.argv) > 4 else 15.0)
    dist = float(sys.argv[5]) if len(sys.argv) > 5 else 0.10
    min_area = float(sys.argv[6]) if len(sys.argv) > 6 else 3.0
    v, c, f, n = lm.load_mesh(mesh)
    sp = np.load(sp_path)
    S = sp.max() + 1
    # vertex areas (a third of the adjacent triangle areas)
    fa = 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)
    va = np.zeros(len(v))
    for k in range(3):
        np.add.at(va, f[:, k], fa / 3)
    # per superpoint: area, area-weighted centroid and normal, second moments for plane fits
    area = np.bincount(sp, va, S)
    cen = np.stack([np.bincount(sp, va * v[:, k], S) for k in range(3)], 1) / np.maximum(area, 1e-9)[:, None]
    nrm = np.stack([np.bincount(sp, va * n[:, k], S) for k in range(3)], 1)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    # superpoint adjacency
    e, dup = mesh_edges(v, f)
    e = np.concatenate([e, dup])
    a, b = sp[e[:, 0]], sp[e[:, 1]]
    m = a != b
    pairs = np.unique(np.sort(np.stack([a[m], b[m]], 1), axis=1), axis=0)
    nbr = [[] for _ in range(S)]
    for p, q in pairs:
        nbr[p].append(q); nbr[q].append(p)
    region = np.full(S, -1)
    planes = []
    cos_a = np.cos(angle)
    for seed in np.argsort(-area):
        if region[seed] >= 0 or area[seed] < 0.05:
            continue
        rid = len(planes)
        region[seed] = rid
        n_r, c_r, a_r = nrm[seed].copy(), cen[seed].copy(), area[seed]
        heap = [(-area[q], q) for q in nbr[seed]]
        heapq.heapify(heap)
        members = [seed]
        while heap:
            _, q = heapq.heappop(heap)
            if region[q] >= 0:
                continue
            if abs(np.dot(nrm[q], n_r)) < cos_a or abs(np.dot(cen[q] - c_r, n_r)) > dist:
                continue
            region[q] = rid
            members.append(q)
            # running area-weighted plane (normal sign aligned to the region)
            nq = nrm[q] if np.dot(nrm[q], n_r) >= 0 else -nrm[q]
            n_r = n_r * a_r + nq * area[q]; n_r /= np.linalg.norm(n_r)
            c_r = (c_r * a_r + cen[q] * area[q]) / (a_r + area[q])
            a_r += area[q]
            for r in nbr[q]:
                if region[r] < 0:
                    heapq.heappush(heap, (-area[r], r))
        planes.append((n_r, c_r, a_r, members))
    # keep large planes, renumber from 1
    keep = [i for i, p in enumerate(planes) if p[2] >= min_area]
    lut = np.zeros(len(planes) + 1, np.int32)
    kinds, normals, offsets, areas = [], [], [], []
    for new, i in enumerate(keep, 1):
        lut[i] = new
        n_r, c_r, a_r, _ = planes[i]
        tilt = np.degrees(np.arccos(min(1.0, abs(n_r[2]))))
        kinds.append("ground" if tilt < 20 else ("wall" if tilt > 70 else "other"))
        normals.append(n_r); offsets.append(-np.dot(n_r, c_r)); areas.append(a_r)
    plane_of_sp = lut[np.where(region >= 0, region, len(planes))]
    label = plane_of_sp[sp]
    np.savez_compressed(out, label=label, normal=np.array(normals), offset=np.array(offsets),
                        area=np.array(areas), kind=np.array(kinds))
    k = np.array(kinds)
    print(f"{len(planes)} regions, {len(keep)} planes >= {min_area} m2 "
          f"(ground {np.sum(k == 'ground')}, wall {np.sum(k == 'wall')}, other {np.sum(k == 'other')}); "
          f"vertices on planes {np.mean(label > 0):.2f} (area {np.sum(va[label > 0]) / va.sum():.2f})")


if __name__ == "__main__":
    main()
