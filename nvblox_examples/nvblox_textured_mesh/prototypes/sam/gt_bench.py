"""3D ground truth for the object labelling: polygons drawn on renders of a textured export, scored per run.

gt_bench.py render <export_dir> <out.png> <view> [--kf <keyframes_dir> <id> <yaw> <pitch> <dist>]
    textured render (1400 x 1000) with a 50 px grid; view as raster_meshes.camera ("cam:cx,cy,cz,dist,
    elev,azim,fov"). --kf: the view of a keyframe's virtual camera (yaw / pitch as online_labels --persp),
    printed as a cam: string.
gt_bench.py eval <export_dir> <gt.json> <label_dir>[:<class_dir>]=<name> ... [--out report.json]
    label_dir: object IDs per texel (texel_label.npy of refine_objects.py or online_labels.py); class_dir:
    classes.json with those IDs (final_classes.py output; default label_dir). gt.json: {"views": {name: view},
    "objects": [{"name", "class", "view", "poly": [[x, y], ...], "kind": "thing" | "stuff"}]}.
    A texel belongs to a GT object if it is visible in the view (depth within 3 cm + 1 %) and its pixel
    lies inside the polygon. Scores the masks (the 3D objects), classes only as a side number:
    things: IoU / precision / recall with the predicted object holding most of its texels (the whole
    predicted object counts, so growth onto the wall lowers precision and IoU), found = IoU >= 0.5,
    fragments = predicted objects holding >= 10 % of its texels; stuff regions (a stretch of wall or
    pavement): purity = share of the largest predicted object, fragments. "class" is optional
    (class accuracy = share of texels whose final class matches, synonym groups below).
gt_bench.py trace <export_dir> <gt.json> <online_dir> <refined_dir> [--out trace.json]
    per GT thing: where refinement wins or loses it. Best online object and best refined object (IoU, P, R);
    the refined object's texels by origin (online object, inside / outside the GT; 0 = filled from unlabelled
    texels); where the GT texels of the online object went; the merges (refine_objects.py id_map.json) that
    built the refined object, with their rule and measurements.
"""
import json, os, sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import raster_meshes as rm      # noqa: E402
import render_textured as rt    # noqa: E402
rm.W, rm.H = rt.W, rt.H

SYN = [{"wall", "building facade"}, {"pavement", "road", "cobblestone ground", "floor", "curb"},
       {"door", "glass door", "gate"}, {"bush", "hedge"}, {"pole", "street lamp"}]


def same_class(a, b):
    return a == b or any(a in s and b in s for s in SYN)


def load_export(d):
    idx = json.load(open(f"{d}/index.json"))
    V, F, UV, CID, T = [], [], [], [], []
    o = 0
    for i, ch in enumerate(idx["chunks"]):
        z = np.load(f"{d}/chunks/{ch['name']}.npz")
        V.append(z["positions"]); F.append(z["triangles"].astype(np.int64) + o); UV.append(z["uvs"]); o += len(z["positions"])
        CID.append(np.full(len(z["triangles"]), i))
        T.append(cv2.cvtColor(cv2.imread(f"{d}/chunks/{ch['name']}.jpg"), cv2.COLOR_BGR2RGB).astype(np.float32) / 255)
    return np.concatenate(V).astype(np.float64), np.concatenate(F), np.concatenate(UV), np.concatenate(CID), T


def render(E, view):
    """Textured image and depth buffer (inf = empty) of a view."""
    V, F, UV, CID, T = E
    proj, _ = rm.camera(view)
    fbuf, bbuf = rt.raster_bary(V, F, proj)
    img = np.ones((rt.W * rt.H, 3), np.float32)
    dep = np.full(rt.W * rt.H, np.inf)
    m = np.nonzero(fbuf >= 0)[0]
    fa = fbuf[m]
    uvp = (bbuf[m, :, None] * UV[F[fa]]).sum(1)
    _, z = proj(V)
    dep[m] = (bbuf[m] * z[F[fa]]).sum(1)
    cid = CID[fa]
    for i in np.unique(cid):
        s = cid == i
        t = T[i]; H, W = t.shape[:2]
        x = np.clip((uvp[s, 0] * W).astype(int), 0, W - 1); y = np.clip((uvp[s, 1] * H).astype(int), 0, H - 1)
        img[m[s]] = t[y, x]
    return img.reshape(rt.H, rt.W, 3), dep.reshape(rt.H, rt.W)


def kf_view(kf_dir, kid, yaw, pitch, dist, fov=70.0):
    import csv
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import sam3_views as S3V
    r = [r for r in csv.DictReader(open(f"{kf_dir}/keyframes.csv")) if int(r["id"]) == kid][0]
    R = np.array([[float(r[f"r{i}{j}"]) for j in range(3)] for i in range(3)])
    t = np.array([float(r[k]) for k in ("tx", "ty", "tz")])
    fwd = R @ S3V.view_rotation(yaw, pitch) @ np.array([0, 0, 1.0])
    c = t + fwd * dist
    el = np.degrees(np.arcsin(-fwd[2])); az = np.degrees(np.arctan2(-fwd[1], -fwd[0]))
    return f"cam:{c[0]:.3f},{c[1]:.3f},{c[2]:.3f},{dist},{el:.2f},{az:.2f},{fov}"


def gt_texels(pos, view, dep, poly, depth_band=0.0):
    """Texels visible in the view inside the polygon; depth_band > 0: only within +- depth_band (m) of their
    median depth (things: the view through a glass pane, a hole in the mesh, must not count)."""
    proj, _ = rm.camera(view)
    uv, z = proj(pos)
    ok = np.isfinite(uv).all(1)
    x = np.where(ok, uv[:, 0], -1).astype(int); y = np.where(ok, uv[:, 1], -1).astype(int)
    ok &= (x >= 0) & (x < rt.W) & (y >= 0) & (y < rt.H)
    d = np.where(ok, dep[np.clip(y, 0, rt.H - 1), np.clip(x, 0, rt.W - 1)], np.inf)
    ok &= np.abs(z - d) < 0.03 + 0.01 * z
    mask = np.zeros((rt.H, rt.W), np.uint8)
    cv2.fillPoly(mask, [np.array(poly, np.int32)], 1)
    ok &= mask[np.clip(y, 0, rt.H - 1), np.clip(x, 0, rt.W - 1)] > 0
    if depth_band > 0 and ok.any():
        ok &= np.abs(z - np.median(z[ok])) <= depth_band
    return np.nonzero(ok)[0]


def gt_all(export, gtf):
    gt = json.load(open(gtf))
    E = load_export(export)
    import label_bake as LB
    _, pos, _, _ = LB.texels(export)
    deps = {vn: render(E, view)[1] for vn, view in gt["views"].items()}
    return gt, [(o, gt_texels(pos, gt["views"][o["view"]], deps[o["view"]], o["poly"],
                              o.get("depth_band", 0.75 if o.get("kind", "thing") == "thing" else 0.0))) for o in gt["objects"]]


def iou_best(lab, tx):
    l = lab[tx]
    ids, cnt = np.unique(l[l > 0], return_counts=True)
    if not len(ids):
        return 0, 0.0, 0.0, 0.0
    g = int(ids[np.argmax(cnt)]); inter = int(cnt.max()); size = int((lab == g).sum())
    return g, inter / (len(tx) + size - inter), inter / size, inter / len(tx)


def trace(export, gtf, online, refined, out=""):
    gt, gts = gt_all(export, gtf)
    lo = np.load(f"{online}/texel_label.npy"); lr = np.load(f"{refined}/texel_label.npy")
    im = json.load(open(f"{refined}/id_map.json"))
    co = {int(g): d["cls"] for g, d in json.load(open(f"{online}/classes.json"))["objects"].items()}
    cr = {int(g): d["cls"] for g, d in json.load(open(f"{refined}/refined.json"))["objects"].items()}
    res = []
    for o, tx in gts:
        if o.get("kind", "thing") != "thing" or not len(tx):
            continue
        g0, iou0, p0, r0 = iou_best(lo, tx)
        g1, iou1, p1, r1 = iou_best(lr, tx)
        ing = np.zeros(len(lo), bool); ing[tx] = True
        # refined object's texels by origin
        sel = lr == g1
        org, oc = np.unique(lo[sel], return_counts=True)
        org_in = {int(g): int(((lo == g) & sel & ing).sum()) for g in org}
        comp = sorted([dict(online=int(g), cls=co.get(int(g), "-"), texels=int(c), in_gt=org_in[int(g)])
                       for g, c in zip(org, oc)], key=lambda d: -d["texels"])
        # where the GT texels of the online object went
        m0 = (lo == g0) & ing
        dst, dc = np.unique(lr[m0], return_counts=True)
        went = {int(d): int(c) for d, c in zip(dst, dc)}
        # merges that grew the component of the online object g0 (replay of the union-find per pass)
        mrg, cur = [], g0
        for step in dict.fromkeys(m["step"] for m in im.get("merges", [])):
            par = {}
            def find(x):
                while par.get(x, x) != x:
                    x = par[x]
                return x
            for m in (m for m in im.get("merges", []) if m["step"] == step):
                r_, c_ = find(m["a"]), find(m["b"])
                if find(cur) in (r_, c_):
                    mrg.append(m)
                par[m["child"]] = m["root"]
            cur = find(cur)
        res.append(dict(name=o["name"], cls=o.get("class", ""), gt_texels=int(len(tx)),
                        online=dict(obj=g0, cls=co.get(g0, "-"), iou=round(iou0, 3), precision=round(p0, 3), recall=round(r0, 3),
                                    size=int((lo == g0).sum())),
                        refined=dict(obj=g1, cls=cr.get(g1, "-"), iou=round(iou1, 3), precision=round(p1, 3), recall=round(r1, 3),
                                     size=int(sel.sum())),
                        online_deleted=g0 in im.get("deleted", []), refined_from=comp[:8], online_gt_went_to=went, merges=mrg))
        d = res[-1]
        print(f"== {o['name']} ({o.get('class', '')}, {len(tx)} GT texels)")
        print(f"   online  obj {g0} {co.get(g0, '-')}: IoU {iou0:.2f} P {p0:.2f} R {r0:.2f} ({d['online']['size']} texels)"
              f"{'  [deleted]' if d['online_deleted'] else ''}")
        print(f"   refined obj {g1} {cr.get(g1, '-')}: IoU {iou1:.2f} P {p1:.2f} R {r1:.2f} ({d['refined']['size']} texels)")
        print("   refined object from: " + ", ".join(f"{c['online']}:{c['cls']} {c['texels']} ({c['in_gt']} in GT)" for c in comp[:6]))
        print(f"   GT texels of online obj {g0} went to: {went}")
        for m in mrg[:12]:
            print(f"   merge [{m['step']}] {m['a']}:{m['cls_a']}({m['size_a']}) + {m['b']}:{m['cls_b']}({m['size_b']}) -> {m['root']}: "
                  f"{m['rule']} dcol {m['dcol']} ndot {m['ndot']} covote {m['covote']} contact {m['contact']}")
    if out:
        json.dump(res, open(out, "w"), indent=1)


def main():
    cmd = sys.argv[1]
    if cmd == "trace":
        trace(*sys.argv[2:6], out=sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else "")
        return
    if cmd == "render":
        export, out, view = sys.argv[2:5]
        if "--kf" in sys.argv:
            k = sys.argv.index("--kf")
            view = kf_view(sys.argv[k + 1], int(sys.argv[k + 2]), float(sys.argv[k + 3]), float(sys.argv[k + 4]), float(sys.argv[k + 5]))
            print(view)
        img, _ = render(load_export(export), view)
        img = (img * 255).astype(np.uint8)
        for x in range(0, rt.W, 50):
            cv2.line(img, (x, 0), (x, rt.H), (255, 0, 0) if x % 100 else (255, 0, 255), 1)
            if x % 100 == 0:
                cv2.putText(img, str(x), (x + 2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 255), 1)
        for y in range(0, rt.H, 50):
            cv2.line(img, (0, y), (rt.W, y), (255, 0, 0) if y % 100 else (255, 0, 255), 1)
            if y % 100 == 0:
                cv2.putText(img, str(y), (2, y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 255), 1)
        cv2.imwrite(out, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        return
    if cmd == "show":     # gt.json overlaid on its views: show <export> <gt.json> <out_prefix>
        export, gtf, pre = sys.argv[2:5]
        gt = json.load(open(gtf)); E = load_export(export)
        for vn, view in gt["views"].items():
            img, _ = render(E, view)
            img = (img * 255).astype(np.uint8)
            for o in gt["objects"]:
                if o["view"] != vn:
                    continue
                p = np.array(o["poly"], np.int32)
                cv2.polylines(img, [p], True, (255, 0, 0) if o.get("kind", "thing") == "thing" else (0, 0, 255), 2)
                cv2.putText(img, f"{o['name']}:{o['class']}", tuple(int(v) for v in p.min(0)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
            cv2.imwrite(f"{pre}_{vn}.jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        return
    # eval
    export, gtf = sys.argv[2:4]
    runs = [a for a in sys.argv[4:] if "=" in a]
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else ""
    gt = json.load(open(gtf))
    E = load_export(export)
    import label_bake as LB
    _, pos, _, _ = LB.texels(export)
    deps = {vn: render(E, view)[1] for vn, view in gt["views"].items()}
    gts = [(o, gt_texels(pos, gt["views"][o["view"]], deps[o["view"]], o["poly"],
                         o.get("depth_band", 0.75 if o.get("kind", "thing") == "thing" else 0.0))) for o in gt["objects"]]
    report = {}
    for spec in runs:
        dirs, name = spec.split("=")
        ldir, cdir = (dirs.split(":") + [dirs])[:2]
        lab = np.load(f"{ldir}/texel_label.npy")
        cf = f"{cdir}/classes.json" if os.path.exists(f"{cdir}/classes.json") else f"{cdir}/refined.json"
        cls = {int(g): d["cls"] for g, d in json.load(open(cf))["objects"].items()}
        size = np.bincount(lab, minlength=int(lab.max()) + 1)
        rows = []
        for o, tx in gts:
            if not len(tx):
                rows.append(dict(name=o["name"], cls=o["class"], texels=0)); continue
            l = lab[tx]
            ids, cnt = np.unique(l[l > 0], return_counts=True)
            r = dict(name=o["name"], cls=o.get("class", ""), kind=o.get("kind", "thing"), texels=int(len(tx)),
                     labelled=round(float((l > 0).mean()), 3), fragments=int((cnt >= 0.1 * len(tx)).sum()),
                     purity=round(float(cnt.max() / len(tx)), 3) if len(ids) else 0.0)
            if o.get("class"):
                r["class_acc"] = round(float(np.mean([same_class(cls.get(int(g), "none"), o["class"]) if g > 0 else False
                                                      for g in l])), 3)
            if o.get("kind", "thing") == "thing":
                if len(ids):
                    g = int(ids[np.argmax(cnt)]); inter = int(cnt.max())
                    iou = inter / (len(tx) + int(size[g]) - inter)
                    r.update(obj=g, obj_cls=cls.get(g, "none"), iou=round(iou, 3),
                             precision=round(inter / int(size[g]), 3), recall=round(inter / len(tx), 3))
                else:
                    r.update(obj=0, obj_cls="none", iou=0.0, precision=0.0, recall=0.0)
            rows.append(r)
        th = [r for r in rows if r.get("kind") == "thing" and r["texels"]]
        st = [r for r in rows if r.get("kind") == "stuff" and r["texels"]]
        mean = lambda rs, k: round(float(np.mean([r[k] for r in rs if k in r])), 3) if any(k in r for r in rs) else None
        summ = dict(things=len(th), found=sum(r["iou"] >= 0.5 for r in th), mean_iou=mean(th, "iou"),
                    mean_precision=mean(th, "precision"), mean_recall=mean(th, "recall"),
                    mean_fragments=mean(th, "fragments"), stuff_purity=mean(st, "purity"),
                    stuff_fragments=mean(st, "fragments"),
                    thing_class_correct=sum(same_class(r["obj_cls"], r["cls"]) for r in th if r["cls"]),
                    stuff_class_acc=mean(st, "class_acc"))
        report[name] = dict(summary=summ, objects=rows)
        print(f"== {name}: {summ}")
    names = list(report)
    print(f"{'object':22s}{'class':12s}" + "".join(f"{n[:22]:>24s}" for n in names))
    for i, (o, tx) in enumerate(gts):
        line = f"{o['name'][:21]:22s}{o['class'][:11]:12s}"
        for n in names:
            r = report[n]["objects"][i]
            if not r["texels"]:
                line += f"{'(no texels)':>24s}"
            elif r.get("kind") == "thing":
                line += f"{'IoU %.2f P %.2f R %.2f f%d' % (r['iou'], r['precision'], r['recall'], r['fragments']):>24s}"
            else:
                line += f"{'purity %.2f f%d' % (r['purity'], r['fragments']):>24s}"
        print(line)
    if out:
        json.dump(report, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
