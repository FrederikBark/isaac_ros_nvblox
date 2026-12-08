"""Classes of the final (refined) objects from radio_crops.py, with the refinement's plausibility rules.

final_classes.py <export_dir> <label_dir> <radio_crops_out> <out_dir> [--variant combined+geo]

label_dir: refine_objects.py output (texel_label.npy). radio_crops_out: radio_crops.py run on that
label_dir (objects.json: per object the class of each crop variant, gated by the object's geometry).
Rules as in refine_objects.py: wall / ceiling with >= 60 % up-facing texels -> the map's most common
ground class, ground with >= 60 % vertical -> wall, >= 60 % down-facing -> ceiling, vertical window /
door / sign objects above --max_thing_m2 -> wall; sky is never assigned (radio_crops.class_groups).
Objects without a usable view keep the refinement's class. With --online, objects whose class came from
SAM3 (online_labels.py --sam3) keep it if the refinement kept it.

out_dir/classes.json   per object: class, source (radio / rule / refine), texels
out_dir/chunks/...     texels colored by class (render with compare_texel_vertex.py), legend.png
"""
import argparse, collections, colorsys, json, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import label_bake as LB  # noqa: E402

GROUND_C = ("floor", "pavement", "road", "grass", "cobblestone ground", "curb")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("export"); ap.add_argument("labels"); ap.add_argument("radio"); ap.add_argument("out")
    ap.add_argument("--variant", default="combined+geo")
    ap.add_argument("--max_thing_m2", type=float, default=15.0)
    ap.add_argument("--texel_area", type=float, default=0.0004, help="m2 per texel")
    ap.add_argument("--online", default="", help="online_labels.py --sam3 output: objects whose class came from SAM3 "
                    "keep it (refined objects keep the ID of an online object)")
    a = ap.parse_args()
    import cv2
    _, pos, nrm, chunks = LB.texels(a.export)
    label = np.load(f"{a.labels}/texel_label.npy")
    rc = json.load(open(f"{a.radio}/objects.json"))
    classes = rc["classes"]
    prev = {}
    if os.path.exists(f"{a.labels}/refined.json"):
        prev = {int(g): d["cls"] for g, d in json.load(open(f"{a.labels}/refined.json"))["objects"].items()}
    sam3 = {}
    if a.online:
        sam3 = {int(g): d["cls"] for g, d in json.load(open(f"{a.online}/classes.json"))["objects"].items() if "radio_cls" in d}
    ids, cnt = np.unique(label[label > 0], return_counts=True)
    nz = nrm[:, 2]
    order = np.argsort(label, kind="stable")
    starts = np.searchsorted(label[order], ids)
    res = {}
    for g, c, s0 in zip(ids.tolist(), cnt.tolist(), starts.tolist()):
        z = nz[order[s0:s0 + c]]
        sh = dict(up=float((z > 0.8).mean()), dn=float((z < -0.8).mean()), vt=float((np.abs(z) < 0.35).mean()))
        d = rc["objects"].get(str(g))
        if g in sam3 and prev.get(g) == sam3[g]:
            cls, src = sam3[g], "sam3"
        elif d is not None and a.variant in d:
            v = d[a.variant]
            cls, src = (v[0] if isinstance(v[0], str) else v[0][0]), "radio"
        else:
            cls, src = prev.get(g, "unknown"), "refine"
        res[g] = dict(cls=cls, source=src, texels=c, **{k: round(x, 2) for k, x in sh.items()})
    gcount = collections.Counter()
    for d in res.values():
        if d["cls"] in GROUND_C:
            gcount[d["cls"]] += d["texels"]
    gcls = gcount.most_common(1)[0][0] if gcount else "floor"
    for g, d in res.items():
        c = d["cls"]
        if c in ("wall", "building facade", "ceiling", "roof") and d["up"] >= 0.6:
            n = gcls
        elif c in ("wall", "building facade") + GROUND_C and d["dn"] >= 0.6:
            n = "ceiling"
        elif c in GROUND_C + ("ceiling", "roof") and d["vt"] >= 0.6:
            n = "wall"
        elif c in ("window", "door", "glass door", "sign", "gate") and d["vt"] >= 0.5 and d["texels"] * a.texel_area > a.max_thing_m2:
            n = "wall"
        else:
            continue
        d["cls"], d["source"], d["was"] = n, "rule", c
    os.makedirs(a.out, exist_ok=True)
    json.dump(dict(variant=a.variant, objects={str(g): d for g, d in res.items()}), open(f"{a.out}/classes.json", "w"), indent=1)
    lut = np.zeros(int(label.max()) + 1, np.int64)
    for g, d in res.items():
        lut[g] = classes.index(d["cls"]) + 1 if d["cls"] in classes else 0
    LB.write_labels(lut[label], chunks, a.export, a.out)
    pal = (np.array([colorsys.hsv_to_rgb((i * 0.618034) % 1.0, 0.75, 0.95) for i in range(len(classes) + 1)]) * 255)
    used = sorted({d["cls"] for d in res.values() if d["cls"] in classes}, key=classes.index)
    leg = np.full((34 * ((len(used) + 3) // 4) + 10, 1400, 3), 255, np.uint8)
    for i, c in enumerate(used):
        x0, y0 = (i % 4) * 350 + 10, (i // 4) * 34 + 8
        cv2.rectangle(leg, (x0, y0), (x0 + 26, y0 + 24), tuple(int(v) for v in pal[classes.index(c) + 1][::-1]), -1)
        cv2.putText(leg, f"{c} ({sum(1 for d in res.values() if d['cls'] == c)})", (x0 + 34, y0 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    cv2.imwrite(f"{a.out}/legend.png", leg)
    src = collections.Counter(d["source"] for d in res.values())
    print(f"{len(res)} objects; class source {dict(src)}; rules: " +
          ", ".join(f"{g}:{d['was']}->{d['cls']}" for g, d in res.items() if d["source"] == "rule"))
    print("classes:", dict(collections.Counter(d["cls"] for d in res.values()).most_common()))
    tex = collections.Counter()
    for d in res.values():
        tex[d["cls"]] += d["texels"]
    print("texel share:", {k: round(100 * v / len(label), 1) for k, v in tex.most_common(10)})


if __name__ == "__main__":
    main()
