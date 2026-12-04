import numpy as np, torch

def two_step_smooth_gpu(v, f, steps=3, normal_thr_deg=60.0, normal_iters=20, fit_iters=20, dev="cuda"):
    """MeshLab's two-step smoothing (vcg Smooth::VertexCoordPasoDoble, filter_unsharp) on the GPU.
    Deterministic: sums over adjacency lists use segment_reduce, no atomics."""
    sigma = max(0.0, float(np.cos(np.radians(normal_thr_deg))))
    V = torch.from_numpy(np.ascontiguousarray(v, np.float64)).to(dev)
    F = torch.from_numpy(np.ascontiguousarray(f, np.int64)).to(dev)
    nf, nv = len(F), len(V)
    # vertex -> incident faces (sorted by vertex): CSR
    cv = F.reshape(-1)
    cf = torch.arange(nf, device=dev).repeat_interleave(3)
    order = torch.argsort(cv, stable=True)
    vf_v, vf_f = cv[order], cf[order]
    deg = torch.bincount(cv, minlength=nv)
    start = torch.cumsum(deg, 0) - deg
    # face -> faces sharing a vertex (unique, including itself)
    c_deg = deg[cv]                                         # per corner
    rep_f = cf.repeat_interleave(c_deg)
    pos_in = torch.arange(int(c_deg.sum()), device=dev) - torch.repeat_interleave(torch.cumsum(c_deg, 0) - c_deg, c_deg)
    rep_g = vf_f[start[cv].repeat_interleave(c_deg) + pos_in]
    key = torch.unique(rep_f * nf + rep_g)                   # sorted: grouped by face
    pf, pg = key // nf, key % nf
    del rep_f, rep_g, pos_in, key
    ff_len = torch.bincount(pf, minlength=nf)
    vf_len = deg[deg > 0]
    used_v = torch.nonzero(deg > 0).squeeze(1)

    def seg_sum(x, lengths):
        return torch.segment_reduce(x, "sum", lengths=lengths, axis=0)

    for _ in range(steps):
        N = torch.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]], dim=1)
        N = N / N.norm(dim=1, keepdim=True).clamp(min=1e-30)
        for _ in range(normal_iters):
            cosang = (N[pf] * N[pg]).sum(1).clamp(1e-4, 1.0)
            w = torch.where(cosang >= sigma, (cosang - sigma) ** 2, torch.zeros_like(cosang))
            S = seg_sum(N[pg] * w[:, None], ff_len)
            N = S / S.norm(dim=1, keepdim=True).clamp(min=1e-30)
        for _ in range(fit_iters):
            bc = V[F].mean(1)
            Nf, bcf = N[vf_f], bc[vf_f]
            d = (Nf * (bcf - V[vf_v])).sum(1, keepdim=True)
            S = seg_sum(Nf * d, vf_len)
            V = V.index_copy(0, used_v, V[used_v] + S / vf_len[:, None].to(V.dtype))
    out = V.cpu().numpy()
    del V, F
    torch.cuda.empty_cache()
    return out
