"""Post-processing of the online texel objects: merge, delete, fill, snap edges (GPU, 2 cm cells).

refine_objects.py <export_dir> <online_out_dir> <out_dir> [--cell 0.02] ...

Input: online_labels.py --classify output (state.npz, classes.json, view_features.npz).
The texels are binned into cells (--cell); cells carry mean color (texture), mean normal and the
majority object label. 26-neighbourhood between cells via a sorted key table.

1. merge   adjacent objects (>= --min_contact neighbouring cell pairs) are joined when there is no
           color edge between them (mean color of the cells on both sides of the contact, distance
           < --merge_color) and the surface continues across the contact (mean |dot| of the cell
           normals on both sides > --merge_normal), and they either have
           the same class or contest the same texels (second candidate of the vote, --covote share);
           a thing (window, door, ...) and a surface, or two different surfaces (wall, ground, ceiling), never
           merge on co-votes; a co-vote merge without color check still needs surface continuity; objects
           whose up- or down-facing share differs by more than --max_orient never merge.
2. delete  objects of impossible classes on a surface (sky) and unstable objects (mean share of the
           keyframes in which a texel was inside a mask that voted for the leader < --min_support).
3. fill    unlabelled cells take the label of a labelled neighbour if color (< --fill_color) and
           normal (> --fill_normal) match it and the cell's orientation suits the object (no up-facing
           cells into vertical objects etc., --fill_orient; cells of wall / ground / ceiling objects with the
           wrong orientation are released first); repeated --fill_iters times (1 cell per iteration).
4. snap    boundary cells move to the neighbouring object whose adjacent cells match their color
           better (by > --snap_margin), --snap_iters times.

Texels take the label of their cell where it changed (merged, deleted, filled, snapped); other
texels keep their own label (2 cm detail inside the cells is kept).
out_dir: label export as label_bake.py, classes per object (merged objects keep the class of the
larger part), stats.json; out_dir/classes: texels colored by class; id_map.json: where every online object
went (to attribute the online observation log to the refined objects): "online_to_refined" = the refined
object holding most of its texels (0: none), "overlap" = {online: {refined: texels}} (refined 0 = unlabelled),
"merge_root" = {id: root} of both merge passes (ids >= the online maximum are split parts, see "split"),
"merges" = every executed merge with its rule (same_class / covote / strong_covote) and measurements.
"""
import argparse, collections, colorsys, json, os, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import label_bake as LB  # noqa: E402

OFFS = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) if (dx, dy, dz) != (0, 0, 0)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("export"); ap.add_argument("online"); ap.add_argument("out")
    ap.add_argument("--cell", type=float, default=0.02)
    ap.add_argument("--min_contact", type=int, default=20)
    ap.add_argument("--merge_color", type=float, default=0.06)
    ap.add_argument("--merge_normal", type=float, default=0.9)
    ap.add_argument("--covote", type=float, default=0.2)
    ap.add_argument("--covote_mixed", action="store_true", help="old co-vote rule: any classes, no normal check for strong co-votes")
    ap.add_argument("--thing_rules", type=int, default=1, help="things (window, door, tree, sign, ...): co-votes never "
                    "merge two things of different classes (a tree in front of a window contests its texels: occlusion, "
                    "not one object), and two things of the same class need co-votes as well (neighbouring windows are "
                    "separate instances); 0: old rules (MetaObjects.MD §3.20)")
    ap.add_argument("--max_orient", type=float, default=0.5, help="max difference of the up- / down-facing share of two objects to merge")
    ap.add_argument("--fill_orient", type=int, default=1, help="fill only into objects of matching orientation (0: off)")
    ap.add_argument("--max_thing_m2", type=float, default=15.0, help="vertical window / door / sign objects larger than "
                    "this become wall")
    ap.add_argument("--cell_area", type=float, default=0.0004, help="m2 per texel (texel size of the export squared)")
    ap.add_argument("--split_mixed", type=float, default=0.2, help="split surface objects with at least this share of "
                    "both horizontal and vertical texels by orientation (0: off)")
    ap.add_argument("--min_support", type=float, default=0.35)
    ap.add_argument("--fill_color", type=float, default=0.08)
    ap.add_argument("--fill_normal", type=float, default=0.85)
    ap.add_argument("--fill_iters", type=int, default=25)
    ap.add_argument("--thing_grow", type=int, default=2, help="fill iterations for non-surface objects (window, door, tree, ...)")
    ap.add_argument("--snap_margin", type=float, default=0.02)
    ap.add_argument("--snap_iters", type=int, default=3)
    ap.add_argument("--steps", default="merge,delete,fill,snap")
    a = ap.parse_args()
    import cv2, torch
    dev = "cuda"
    torch.cuda.set_per_process_memory_fraction(3.5 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    steps = set(a.steps.split(","))
    t0 = time.time()
    idx, pos, nrm, chunks = LB.texels(a.export)
    col = []
    for c, pix in chunks:
        img = cv2.cvtColor(cv2.imread(f"{a.export}/chunks/{c['name']}.jpg"), cv2.COLOR_BGR2RGB).reshape(-1, 3)
        col.append(img[pix])
    col = np.concatenate(col).astype(np.float32) / 255
    z = np.load(f"{a.online}/state.npz")
    label0 = z["label"].astype(np.int64)
    label_online = label0.copy()
    cls_info = json.load(open(f"{a.online}/classes.json"))["objects"]
    cls = {int(g): d["cls"] for g, d in cls_info.items()}
    P_ = torch.from_numpy(pos).to(dev); N_ = torch.from_numpy(nrm).to(dev); C_ = torch.from_numpy(col).to(dev)
    L = torch.from_numpy(label0).to(dev)
    w1 = torch.from_numpy(z["w1"]).to(dev); w2 = torch.from_numpy(z["w2"]).to(dev)
    id2 = torch.from_numpy(z["id2"].astype(np.int64)).to(dev)
    msk = torch.from_numpy(z["masked"].astype(np.float32)).to(dev)
    stats = dict(objects_in=int(len(np.unique(label0[label0 > 0]))), labelled_in=float((label0 > 0).mean()))
    GROUND_C = ("floor", "pavement", "road", "grass", "cobblestone ground", "curb")
    if a.split_mixed > 0:
        # surface objects (wall / ground / ceiling) that contain both much horizontal and much vertical surface
        # (one SAM mask over facade and street at a grazing angle) are split by orientation: the up-facing
        # texels become a ground object (most common ground class of the map), the down-facing a ceiling
        L0 = L.clone()
        nz = N_[:, 2]
        upm, dnm, vtm = nz > 0.8, nz < -0.8, nz.abs() < 0.35
        sL = L0 > 0
        cnt0 = torch.bincount(L0[sL]).float().clamp(min=1)
        sh = {k: torch.zeros(len(cnt0), device=dev).index_add_(0, L0[sL], m[sL].float()) / cnt0
              for k, m in (("up", upm), ("dn", dnm), ("vt", vtm))}
        gcount = collections.Counter()
        for g, c in cls.items():
            if c in GROUND_C and g < len(cnt0):
                gcount[c] += float(cnt0[g])
        gcls = gcount.most_common(1)[0][0] if gcount else "floor"
        nxt = int(L0.max()) + 1
        splits = {}
        # surface class from the dominant orientation (RADIO picks "wall" for uneven street patches whose mean
        # normal is not clearly up)
        fixed_cls = {}
        for g in torch.nonzero(cnt0 >= 1).squeeze(1).tolist():
            c = cls.get(g)
            if c in ("wall", "building facade", "ceiling", "roof") and sh["up"][g] >= 0.6:
                cls[g] = gcls
            elif c in ("wall", "building facade") + GROUND_C and sh["dn"][g] >= 0.6:
                cls[g] = "ceiling"
            elif c in GROUND_C + ("ceiling", "roof") and sh["vt"][g] >= 0.6:
                cls[g] = "wall"
            elif c in ("window", "door", "glass door", "sign", "gate") and sh["vt"][g] >= 0.5 and \
                    float(cnt0[g]) * a.cell_area > a.max_thing_m2:
                # a facade with many windows looks like "window" to RADIO; no window / door is that large
                cls[g] = "wall"
            if cls.get(g) != c:
                fixed_cls[str(g)] = [c, cls[g]]
        stats["class_by_orientation"] = fixed_cls
        print(f"class by orientation: {len(fixed_cls)} surface objects relabelled", flush=True)
        for g in torch.nonzero(cnt0 >= 1).squeeze(1).tolist():
            if cls.get(g) not in ("wall", "building facade") + GROUND_C + ("ceiling", "roof"):
                continue
            for part, m, c_new in (("up", upm, gcls), ("dn", dnm, "ceiling")):
                if sh[part][g] >= a.split_mixed and sh["vt"][g] >= a.split_mixed:
                    L[(L0 == g) & m] = nxt
                    cls[nxt] = c_new
                    splits[str(g)] = splits.get(str(g), []) + [dict(new=nxt, cls=c_new, share=round(float(sh[part][g]), 2))]
                    nxt += 1
        stats["split_mixed"] = splits
        print(f"split: {len(splits)} mixed surface objects split by orientation -> {nxt - int(L0.max()) - 1} new objects", flush=True)
        del L0
    label0 = L.cpu().numpy()
    n_obj = int(label0.max()) + 1
    # --- cells
    q = torch.floor(P_ / a.cell).long()
    q -= q.min(0).values
    q += 1
    dims = q.max(0).values + 2
    key = (q[:, 0] * dims[1] + q[:, 1]) * dims[2] + q[:, 2]
    ukey, cell = torch.unique(key, return_inverse=True)
    nc = len(ukey)
    cnt = torch.bincount(cell, minlength=nc).float()
    ccol = torch.zeros((nc, 3), device=dev).index_add_(0, cell, C_) / cnt[:, None]
    cnrm = torch.nn.functional.normalize(torch.zeros((nc, 3), device=dev).index_add_(0, cell, N_), dim=1)

    def cell_labels(lab):
        """majority label of the labelled texels per cell (0 if none)."""
        s = lab > 0
        k = cell[s] * n_obj + lab[s]
        uk, c = torch.unique(k, return_counts=True)
        cl, ob = uk // n_obj, uk % n_obj
        best = torch.zeros(nc, dtype=torch.long, device=dev).scatter_reduce(0, cl, c, "amax")
        win = c == best[cl]
        out = torch.zeros(nc, dtype=torch.long, device=dev)
        out[cl[win]] = ob[win]
        return out

    nb = torch.full((nc, len(OFFS)), -1, dtype=torch.long, device=dev)
    for i, (dx, dy, dz) in enumerate(OFFS):
        k2 = ukey + (dx * dims[1] + dy) * dims[2] + dz
        j = torch.searchsorted(ukey, k2).clamp(max=nc - 1)
        nb[:, i] = torch.where(ukey[j] == k2, j, -1)
    cl = cell_labels(L)
    print(f"{len(pos)} texels, {nc} cells of {a.cell * 100:.0f} cm, {time.time() - t0:.1f} s", flush=True)
    remap = torch.arange(n_obj, device=dev)
    remap_total = torch.arange(n_obj, device=dev)
    merge_log = []        # every executed merge: pass, the two objects (roots at that time), rule and measurements

    SUPER = {c: "ground" for c in ("floor", "pavement", "road", "grass", "cobblestone ground", "curb")}
    SUPER.update({"wall": "wall", "building facade": "wall", "ceiling": "ceiling", "roof": "ceiling"})
    STUFF = set(SUPER)

    def merge(L, cl, tag):
        """join adjacent objects without a color edge between them (see module doc); returns remap."""
        a_ = cl[:, None].expand_as(nb)
        b_ = torch.where(nb >= 0, cl[nb.clamp(min=0)], 0)
        m = (a_ > 0) & (b_ > 0) & (a_ != b_)
        ci = torch.arange(nc, device=dev)[:, None].expand_as(nb)[m]
        cj = nb[m]
        A, B = a_[m], b_[m]
        del a_, b_, m
        lo, hi = torch.minimum(A, B), torch.maximum(A, B)
        pk = lo * n_obj + hi
        upk, inv, ncontact = torch.unique(pk, return_inverse=True, return_counts=True)
        side_lo = torch.where(A == lo, ci, cj); side_hi = torch.where(A == lo, cj, ci)
        c_lo = torch.zeros((len(upk), 3), device=dev).index_add_(0, inv, ccol[side_lo]) / ncontact[:, None]
        c_hi = torch.zeros((len(upk), 3), device=dev).index_add_(0, inv, ccol[side_hi]) / ncontact[:, None]
        dcol = (c_lo - c_hi).norm(dim=1) / np.sqrt(3)
        # surface continuity along the contact: local cell normals on both sides (orientation-free)
        ndot = torch.zeros(len(upk), device=dev).index_add_(0, inv, (cnrm[side_lo] * cnrm[side_hi]).sum(1).abs()) / ncontact
        osize = torch.bincount(L, minlength=n_obj).float()
        cv = (L > 0) & (id2 > 0) & (w2 >= 2) & (id2 != L)
        ck = torch.minimum(L[cv], id2[cv]) * n_obj + torch.maximum(L[cv], id2[cv])
        uck, ccnt = torch.unique(ck, return_counts=True)
        covote = torch.zeros(len(upk), device=dev)
        if len(uck):
            j = torch.searchsorted(uck, upk).clamp(max=len(uck) - 1)
            covote = torch.where(uck[j] == upk, ccnt[j].float(), 0.0) / torch.minimum(osize[upk // n_obj], osize[upk % n_obj]).clamp(min=1)
        sup = lambda g: SUPER.get(cls.get(g), cls.get(g))
        same_cls = torch.tensor([sup(int(p) // n_obj) == sup(int(p) % n_obj) for p in upk.tolist()], device=dev, dtype=torch.bool)
        # thing (window, door, tree, ...) vs. stuff (wall, ground, ceiling): contested texels mean a part inside a
        # surface, not one object -> never merged on co-votes
        # likewise two different surfaces (wall / ground / ceiling); a strong co-vote alone still needs the surface
        # to continue across the contact
        fam = lambda g: sup(g) in ("ground", "wall", "ceiling")
        mixed = torch.tensor([fam(int(p) // n_obj) != fam(int(p) % n_obj) or
                              (fam(int(p) // n_obj) and sup(int(p) // n_obj) != sup(int(p) % n_obj)) for p in upk.tolist()],
                             device=dev, dtype=torch.bool)
        strong = (covote > 2 * a.covote) & (ndot > a.merge_normal)
        both_thing = torch.tensor([cls.get(int(p) // n_obj) is not None and cls.get(int(p) % n_obj) is not None and
                                   not fam(int(p) // n_obj) and not fam(int(p) % n_obj) for p in upk.tolist()],
                                  device=dev, dtype=torch.bool)
        # orientation of the whole objects: share of up- and down-facing texels; a mostly horizontal object never
        # joins a mostly vertical one (the smoothed mesh bends continuously at wall / ground corners)
        sL = L > 0
        ocnt = torch.bincount(L[sL], minlength=n_obj).float().clamp(min=1)
        up = torch.zeros(n_obj, device=dev).index_add_(0, L[sL], (N_[sL, 2] > 0.8).float()) / ocnt
        dn = torch.zeros(n_obj, device=dev).index_add_(0, L[sL], (N_[sL, 2] < -0.8).float()) / ocnt
        lo_, hi_ = upk // n_obj, upk % n_obj
        orient = ((up[lo_] - up[hi_]).abs() <= a.max_orient) & ((dn[lo_] - dn[hi_]).abs() <= a.max_orient)
        stats[f"orient_blocked_{tag}"] = int(((ncontact >= a.min_contact) & ~orient).sum())
        if a.covote_mixed:
            mixed[:] = False
            strong = covote > 2 * a.covote
        if a.thing_rules:
            mixed = mixed | (both_thing & ~same_cls)
            same_ok = same_cls & (~both_thing | (covote > a.covote))
            stats[f"thing_blocked_{tag}"] = int(((ncontact >= a.min_contact) & both_thing & ((~same_cls & (covote > a.covote)) |
                                                                                           (same_cls & (covote <= a.covote)))).sum())
        else:
            same_ok = same_cls
        ok = (ncontact >= a.min_contact) & (dcol < a.merge_color) & (ndot > a.merge_normal) & (same_ok | ((covote > a.covote) & ~mixed))
        ok |= (ncontact >= a.min_contact) & strong & ~mixed
        ok &= orient
        sc = same_cls & (ncontact >= a.min_contact)
        if sc.any():
            q_ = lambda x: np.percentile(x[sc].float().cpu().numpy(), [10, 25, 50, 75, 90]).round(3).tolist()
            print(f"  same-class pairs with contact: {int(sc.sum())}; color distance p10..p90 {q_(dcol)}; normal dot {q_(ndot)}; "
                  f"fail color {int((sc & (dcol >= a.merge_color)).sum())}, fail normal {int((sc & (ndot <= a.merge_normal)).sum())}", flush=True)
        parent = list(range(n_obj))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]; x = parent[x]
            return x
        osz = osize.tolist()
        merged = 0
        r_color = ((ncontact >= a.min_contact) & (dcol < a.merge_color) & (ndot > a.merge_normal) & same_ok).tolist()
        r_cov = ((ncontact >= a.min_contact) & (dcol < a.merge_color) & (ndot > a.merge_normal) & (covote > a.covote) & ~mixed).tolist()
        okl, pl = ok.tolist(), upk.tolist()
        dl, nl_, cvl, ncl = dcol.tolist(), ndot.tolist(), covote.tolist(), ncontact.tolist()
        for i_ in range(len(pl)):
            if not okl[i_]:
                continue
            p = pl[i_]
            x, y = find(p // n_obj), find(p % n_obj)
            if x != y:
                if osz[x] < osz[y]:
                    x, y = y, x
                merge_log.append(dict(step=tag, a=p // n_obj, b=p % n_obj, root=x, child=y,
                                      cls_a=cls.get(p // n_obj), cls_b=cls.get(p % n_obj),
                                      size_a=int(osize[p // n_obj]), size_b=int(osize[p % n_obj]),
                                      rule="same_class" if r_color[i_] else "covote" if r_cov[i_] else "strong_covote",
                                      dcol=round(dl[i_], 3), ndot=round(nl_[i_], 3), covote=round(cvl[i_], 3), contact=int(ncl[i_])))
                parent[y] = x; osz[x] += osz[y]; merged += 1
        stats[f"merged_{tag}"] = merged
        print(f"merge ({tag}): {int(ok.sum())} of {len(upk)} adjacent pairs qualify, {merged} merges", flush=True)
        return torch.tensor([find(i) for i in range(n_obj)], device=dev)

    # --- 1. merge
    if "merge" in steps:
        remap = merge(L, cl, "first")
        L = remap[L]; cl = remap[cl]
        remap_total = remap.clone()

    # --- 2. delete
    if "delete" in steps:
        support = torch.where(msk > 0, w1 / msk.clamp(min=1), 0.0)
        s = L > 0
        osup = torch.zeros(n_obj, device=dev).index_add_(0, L[s], support[s]) / torch.bincount(L[s], minlength=n_obj).clamp(min=1).float()
        objs = torch.unique(L[s]).tolist()
        dele = [g for g in objs if float(osup[g]) < a.min_support or cls.get(g) == "sky"]
        stats["deleted"] = {str(g): dict(cls=cls.get(g), support=round(float(osup[g]), 3), texels=int((L == g).sum())) for g in dele}
        if dele:
            dl = torch.tensor(dele, device=dev)
            L[torch.isin(L, dl)] = 0; cl[torch.isin(cl, dl)] = 0
        print(f"delete: {len(dele)} objects (support < {a.min_support} or sky); support quartiles of the rest "
              f"{np.percentile([float(osup[g]) for g in objs if g not in dele], [25, 50, 75]).round(2).tolist()}", flush=True)
    # cell labels from the (merged / cleaned) texel labels
    cl = cell_labels(L)
    cl_orig = cl.clone()

    CH = 300_000          # cells per chunk (GPU memory: CH x 26 neighbours)

    # --- 3. fill
    if "fill" in steps:
        is_stuff = torch.zeros(n_obj, dtype=torch.bool, device=dev)
        for g, c in cls.items():
            if c in STUFF and g < n_obj:
                is_stuff[g] = True
        is_stuff = is_stuff[remap] | is_stuff     # merged roots keep the stuff flag of their parts
        # orientation of each object (share of up- / down-facing texels) and of each cell: horizontal cells do not
        # join vertical objects and vice versa (fill would otherwise run around the smoothed wall / ground corners)
        sL = L > 0
        ocnt = torch.bincount(L[sL], minlength=n_obj).float().clamp(min=1)
        o_up = torch.zeros(n_obj, device=dev).index_add_(0, L[sL], (N_[sL, 2] > 0.8).float()) / ocnt
        o_dn = torch.zeros(n_obj, device=dev).index_add_(0, L[sL], (N_[sL, 2] < -0.8).float()) / ocnt
        c_up, c_dn, c_vert = cnrm[:, 2] > 0.8, cnrm[:, 2] < -0.8, cnrm[:, 2].abs() < 0.35
        if a.fill_orient:
            # cells of a surface object whose orientation contradicts it (ground cells in a wall object) are released
            # and re-filled from neighbours of matching orientation
            st = (cl > 0) & is_stuff[cl]
            bad = st & ((c_up & (o_up[cl] < 0.3)) | (c_dn & (o_dn[cl] < 0.3)) | (c_vert & ((o_up[cl] > 0.7) | (o_dn[cl] > 0.7))))
            cl[bad] = 0
            stats["released_cells"] = int(bad.sum())
        filled = 0
        it = 0
        for it in range(a.fill_iters):
            un = torch.nonzero(cl == 0).squeeze(1)
            upd_i, upd_l = [], []
            for b in range(0, len(un), CH):
                u_ = un[b:b + CH]
                nbu = nb[u_]
                ok = nbu >= 0
                nbc = nbu.clamp(min=0)
                nl = torch.where(ok, cl[nbc], 0)
                front = (nl > 0).any(1)
                if not front.any():
                    continue
                u_, nbc, ok, nl = u_[front], nbc[front], ok[front], nl[front]
                dc = (ccol[nbc] - ccol[u_][:, None]).norm(dim=2) / np.sqrt(3)
                dn = (cnrm[nbc] * cnrm[u_][:, None]).sum(2)
                good = ok & (nl > 0) & (dc < a.fill_color) & (dn > a.fill_normal)
                if a.fill_orient:
                    cu, cd, cv_ = c_up[u_][:, None], c_dn[u_][:, None], c_vert[u_][:, None]
                    good &= ~(cu & (o_up[nl] < 0.3)) & ~(cd & (o_dn[nl] < 0.3)) & ~(cv_ & ((o_up[nl] > 0.7) | (o_dn[nl] > 0.7)))
                if it >= a.thing_grow:
                    good &= is_stuff[nl]
                score = torch.where(good, 1.0 - dc, -1.0)
                bi = score.argmax(1)
                take = score.gather(1, bi[:, None]).squeeze(1) > 0
                upd_i.append(u_[take]); upd_l.append(nl.gather(1, bi[:, None]).squeeze(1)[take])
            n_up = sum(len(x) for x in upd_i)
            if not n_up:
                break
            cl[torch.cat(upd_i)] = torch.cat(upd_l)
            filled += n_up
        stats["filled_cells"] = filled
        print(f"fill: {filled} cells in {it + 1} iterations", flush=True)

    if "merge" in steps and "fill" in steps:
        L2 = torch.where((cl != cl_orig)[cell], cl[cell], L)
        remap2 = merge(L2, cl, "after fill")
        cl = remap2[cl]; L = remap2[L]; cl_orig = remap2[cl_orig]
        remap_total = remap2[remap_total]

    # --- 4. snap
    if "snap" in steps:
        moved = 0
        for it in range(a.snap_iters):
            upd_i, upd_l = [], []
            for b in range(0, nc, CH):
                ci = torch.arange(b, min(b + CH, nc), device=dev)
                nbb = nb[ci]
                nl = torch.where(nbb >= 0, cl[nbb.clamp(min=0)], 0)
                bnd = (cl[ci] > 0) & ((nl > 0) & (nl != cl[ci][:, None])).any(1)
                bi, nlb, nbb = ci[bnd], nl[bnd], nbb[bnd].clamp(min=0)
                own = nlb == cl[bi][:, None]
                # color of the cell vs. the mean color of its own-object neighbours and vs. each other-object neighbour
                cown = (ccol[nbb] * own[..., None]).sum(1) / own.sum(1, keepdim=True).clamp(min=1)
                d_own = (ccol[bi] - cown).norm(dim=1) / np.sqrt(3)
                d_nb = (ccol[nbb] - ccol[bi][:, None]).norm(dim=2) / np.sqrt(3)
                d_nb = torch.where((nlb > 0) & ~own, d_nb, 9.0)
                j = d_nb.argmin(1)
                better = (d_nb.gather(1, j[:, None]).squeeze(1) + a.snap_margin < d_own) & (own.sum(1) <= 13)
                upd_i.append(bi[better]); upd_l.append(nlb.gather(1, j[:, None]).squeeze(1)[better])
            n_up = sum(len(x) for x in upd_i)
            if n_up:
                cl[torch.cat(upd_i)] = torch.cat(upd_l)
            moved += n_up
        stats["snapped_cells"] = moved
        print(f"snap: {moved} cell moves", flush=True)

    # --- back to texels: cells whose label changed overwrite their texels
    changed = cl != cl_orig
    newL = torch.where(changed[cell], cl[cell], L)
    label = newL.cpu().numpy()
    ids, counts = np.unique(label[label > 0], return_counts=True)
    stats.update(objects_out=int(len(ids)), labelled_out=float((label > 0).mean()), seconds=round(time.time() - t0, 1))
    print(json.dumps({k: v for k, v in stats.items() if k != "deleted"}), flush=True)
    os.makedirs(a.out, exist_ok=True)
    LB.write_labels(label, chunks, a.export, a.out)
    # classes: a merged object keeps the class of its root (the larger part)
    classes = json.load(open(f"{a.online}/classes.json"))["classes"]
    out_cls = {int(g): cls.get(int(g), "unknown") for g in ids}
    json.dump(dict(stats=stats, objects={str(g): dict(cls=out_cls[g], texels=int(c)) for g, c in zip(ids, counts)}),
              open(f"{a.out}/refined.json", "w"), indent=1)
    # where every online object went
    ko = label_online > 0
    pk = label_online[ko] * (int(label.max()) + 1) + label[ko]
    upk, pc = np.unique(pk, return_counts=True)
    overlap = collections.defaultdict(dict)
    for k_, c_ in zip(upk.tolist(), pc.tolist()):
        overlap[k_ // (int(label.max()) + 1)][k_ % (int(label.max()) + 1)] = c_
    o2r = {g: max((r_ for r_ in d if r_ > 0), key=lambda r_: d[r_], default=0) for g, d in overlap.items()}
    rt = remap_total.cpu().numpy()
    json.dump(dict(online_to_refined={str(g): int(r_) for g, r_ in sorted(o2r.items())},
                   overlap={str(g): {str(r_): int(c_) for r_, c_ in sorted(d.items(), key=lambda x: -x[1])} for g, d in sorted(overlap.items())},
                   merge_root={str(i): int(r_) for i, r_ in enumerate(rt) if r_ != i},
                   split=stats.get("split_mixed", {}), deleted=sorted(int(g) for g in stats.get("deleted", {})),
                   online_max=int(label_online.max()), merges=merge_log),
              open(f"{a.out}/id_map.json", "w"))
    n_m = sum(1 for g, r_ in o2r.items() if r_ and r_ != g)
    print(f"id map: {len(o2r)} online objects -> {len(set(o2r.values()) - {0})} refined; {n_m} renamed (merged), "
          f"{sum(1 for r_ in o2r.values() if r_ == 0)} without a refined object", flush=True)
    lut = np.zeros(int(label.max()) + 1, np.int64)
    for g in ids:
        lut[g] = classes.index(out_cls[g]) + 1 if out_cls[g] in classes else 0
    LB.write_labels(lut[label], chunks, a.export, f"{a.out}/classes")
    print("classes:", dict(collections.Counter(out_cls.values()).most_common()))


if __name__ == "__main__":
    main()
