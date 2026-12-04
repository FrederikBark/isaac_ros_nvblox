def bake(out, kf_dir):
    import torch, cv2
    torch.cuda.set_per_process_memory_fraction(3.0 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    dev = "cuda"
    tx = np.load(f"{out}/texels.npz")
    pos = torch.from_numpy(tx["pos"]).to(dev)
    nrm = torch.from_numpy(tx["normal"]).to(dev)
    n = len(pos)
    cos_max = float(np.cos(np.radians(MAX_ANGLE)))
    rows = keyframes(kf_dir)
    CH = 4_000_000
    sigma = float(os.environ.get("CONSENSUS_SIGMA", 30.0))
    t0 = time.time()

    def accumulate(ref):
        acc = torch.zeros((n, 3), device=dev)
        wsum = torch.zeros(n, device=dev)
        for k, r in enumerate(rows):
            R, t = pose(r)
            Rt = torch.tensor(R, dtype=torch.float32, device=dev)
            tt = torch.tensor(t, dtype=torch.float32, device=dev)
            Wf, Hf = int(r["width"]), int(r["height"])
            prm = ds_params(r, 1.0)
            img = cv2.cvtColor(cv2.imread(f"{kf_dir}/{r['image_file']}"), cv2.COLOR_BGR2RGB)
            img_t = torch.from_numpy(img).to(dev).permute(2, 0, 1)[None].float()
            mask = cv2.imread(f"{kf_dir}/{r['mask_file']}", cv2.IMREAD_GRAYSCALE) if r.get("mask_file") else None
            valid = (mask > 0) if mask is not None else np.ones((Hf, Wf), bool)
            bd_t = torch.from_numpy(cv2.distanceTransform(valid.astype(np.uint8), cv2.DIST_L2, 5)).to(dev)
            zb = torch.from_numpy(np.load(f"{out}/depth/{r['id']}.npy").astype(np.float32)).to(dev)
            Hd, Wd = zb.shape
            border_w = 0.1 * min(Wf, Hf)
            for s0 in range(0, n, CH):
                p = pos[s0:s0 + CH]
                u, w, ok, rng = project_ds((p - tt) @ Rt, *prm, xp=torch)
                ok &= (u >= 0) & (u < Wf - 1) & (w >= 0) & (w < Hf - 1) & (rng < MAX_DIST) & (rng > 0.2)
                cosang = (nrm[s0:s0 + CH] * (tt - p)).sum(1) / rng
                ok &= cosang >= cos_max          # normals oriented towards the observed free space
                idx = torch.nonzero(ok).squeeze(1)
                if len(idx) == 0:
                    continue
                ui, wi = u[idx], w[idx]
                zd = zb[(wi * 0.5).long().clamp(0, Hd - 1), (ui * 0.5).long().clamp(0, Wd - 1)]
                bdist = bd_t[wi.long(), ui.long()]
                vis = (rng[idx] <= zd + 0.05 + 0.01 * rng[idx]) & (bdist > 0)
                idx, ui, wi, bdist = idx[vis], ui[vis], wi[vis], bdist[vis]
                if len(idx) == 0:
                    continue
                border = torch.minimum(torch.minimum(torch.minimum(ui, Wf - ui), torch.minimum(wi, Hf - wi)), bdist)
                q = cosang[idx] * (border / border_w).clamp(max=1.0) / rng[idx].clamp(min=1.0)
                wgt = q ** EXP
                grid = torch.stack([ui / (Wf - 1) * 2 - 1, wi / (Hf - 1) * 2 - 1], 1)[None, None]
                col = torch.nn.functional.grid_sample(img_t, grid, mode="bilinear", align_corners=True)[0, :, 0].T
                wgt = torch.where((col >= 250).all(1), torch.zeros_like(wgt), wgt)
                gi = idx + s0
                if ref is not None:
                    dist = ((col - ref[gi]) ** 2).mean(1).sqrt()
                    cons = torch.exp(-0.5 * (dist / sigma) ** 2).clamp(min=1e-4)
                    wgt = torch.where(torch.isnan(dist), wgt, wgt * cons)
                acc.index_add_(0, gi, col * wgt[:, None])
                wsum.index_add_(0, gi, wgt)
            if k % 100 == 0:
                print(f"{'consensus' if ref is not None else 'first'} pass: {k + 1}/{len(rows)} keyframes, "
                      f"{time.time() - t0:.0f} s, GPU {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB", flush=True)
        return acc, wsum

    acc, wsum = accumulate(None)
    if sigma > 0:
        ref = torch.where((wsum > 0)[:, None], acc / wsum.clamp(min=1e-30)[:, None], torch.full_like(acc, float("nan")))
        del acc, wsum
        acc, wsum = accumulate(ref)
    colored = wsum > 0
    rgb = torch.where(colored[:, None], acc / wsum.clamp(min=1e-30)[:, None], torch.full_like(acc, -1.0))
    np.savez(f"{out}/texel_colors.npz", rgb=rgb.cpu().numpy().astype(np.float32))
    print(f"colored texels {colored.float().mean().item():.3f}, {time.time() - t0:.0f} s")


