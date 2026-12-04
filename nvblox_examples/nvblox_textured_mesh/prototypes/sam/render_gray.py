"""render_gray.py <out.png> <view> title=mesh.ply ...  (flat-shaded gray: geometry only)"""
import sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import raster_meshes as rm
out, view, panels = sys.argv[1], sys.argv[2], sys.argv[3:]
fig, axes = plt.subplots(1, len(panels), figsize=(6.2 * len(panels), 4.8))
for ax, p in zip(axes, panels):
    t, path = p.split("=", 1); v, c, f = rm.load_ply(path)
    ax.imshow(rm.render([((v, np.full_like(c, 200), f), False)], view)); ax.set_title(f"{t} ({len(f) // 1000}k)", fontsize=12); ax.axis("off")
plt.tight_layout(); plt.savefig(out, dpi=90); print("wrote", out)
