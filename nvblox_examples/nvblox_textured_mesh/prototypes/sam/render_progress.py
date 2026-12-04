"""Render the SAM object labels after every snapshot (accumulation over the keyframes).

render_progress.py <mesh.ply> <sam_dir> <out_dir>
Writes <out_dir>/progress_XXX.png per snapshot, progress.gif and progress_grid.png.
"""
import colorsys, os, sys
from multiprocessing import Pool
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import raster_meshes as rm  # noqa: E402

TOP = (-44.0, -8.0, 78.0)                        # cx, cy, extent
OBLIQUE = "cam:-46,-6,0,62,48,235,60"


def colors(label, base, palette_size):
    pal = np.array([colorsys.hsv_to_rgb((i * 0.618034) % 1.0, 0.75, 0.95) for i in range(palette_size)])
    col = (pal[label] * 255).astype(np.uint8)
    un = label == 0
    col[un] = (0.35 * base[un] + 0.65 * 205).astype(np.uint8)
    return col


def frame(args):
    i, step = args
    v, c, f = MESH
    d = np.load(f"{SAM}/snapshots.npz")
    label, pos = d["labels"][i], d["positions"][:step]
    col = colors(label, c, int(d["palette_size"]))
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.4))
    img = rm.render([((v, col, f), False)], "top:%g,%g,%g" % TOP)
    axes[0].imshow(img)
    s = rm.W / TOP[2]
    axes[0].plot((pos[:, 0] - TOP[0]) * s + rm.W / 2, rm.H / 2 - (pos[:, 1] - TOP[1]) * s, "k-", lw=1.2)
    axes[0].plot((pos[-1, 0] - TOP[0]) * s + rm.W / 2, rm.H / 2 - (pos[-1, 1] - TOP[1]) * s, "ro", ms=7)
    axes[1].imshow(rm.render([((v, col, f), False)], OBLIQUE))
    n_obj = len(np.unique(label[label > 0]))
    fig.suptitle(f"after {step} of 290 keyframes: {n_obj} objects, {np.mean(label > 0) * 100:.0f} % of "
                 f"vertices labelled (black: robot path, red: current keyframe)", fontsize=14)
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    path = f"{OUT}/progress_{step:03d}.png"
    plt.savefig(path, dpi=80)
    plt.close(fig)
    return path


def init(mesh, sam, out):
    global MESH, SAM, OUT
    MESH = rm.load_ply(mesh)
    SAM, OUT = sam, out


if __name__ == "__main__":
    mesh, SAM, OUT = sys.argv[1:4]
    os.makedirs(OUT, exist_ok=True)
    steps = list(np.load(f"{SAM}/snapshots.npz")["steps"])
    with Pool(6, initializer=init, initargs=(mesh, SAM, OUT)) as pool:
        paths = pool.map(frame, list(enumerate(steps)))
    from PIL import Image
    frames = [Image.open(p).convert("P", palette=Image.ADAPTIVE) for p in paths]
    frames[0].save(f"{OUT}/progress.gif", save_all=True, append_images=frames[1:] + [frames[-1]] * 4,
                   duration=600, loop=0)
    # grid of six stages
    pick = [paths[k] for k in np.linspace(0, len(paths) - 1, 6).round().astype(int)]
    ims = [Image.open(p) for p in pick]
    w, h = ims[0].size
    grid = Image.new("RGB", (w * 2, h * 3), "white")
    for k, im in enumerate(ims):
        grid.paste(im, ((k % 2) * w, (k // 2) * h))
    grid.save(f"{OUT}/progress_grid.png")
    print("wrote", len(paths), "frames,", f"{OUT}/progress.gif", f"{OUT}/progress_grid.png")
