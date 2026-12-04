"""Export the baked texture mesh as glTF (Y-up) and OBJ, with smooth vertex normals.

export_glb.py <texture_dir> <mesh_with_normals.ply>
Normals come from the simplified mesh (per original vertex) through xatlas' vertex map, so atlas
seams do not show as shading edges. Verifies the texture lookup with trimesh afterwards.
"""
import os, sys
import numpy as np, cv2, trimesh
from PIL import Image

out, mesh = sys.argv[1:3]
d = np.load(f"{out}/uv.npz")
v, f, uv, vmap = d["v"], d["f"], d["uv"], d["vmap"]
# normals of the source mesh
data = open(mesh, "rb").read()
head, body = data.split(b"end_header\n", 1)
nv = int([l for l in head.decode().splitlines() if l.startswith("element vertex")][0].split()[2])
props = [l.split() for l in head.decode().splitlines() if l.startswith("property") and "list" not in l]
dt = np.dtype([(p[2], {"float": "<f4", "uchar": "u1"}[p[1]]) for p in props])
rec = np.frombuffer(body, dt, nv)
n = np.stack([rec["nx"], rec["ny"], rec["nz"]], 1)[vmap]

img = cv2.imread(f"{out}/texture.png")
cv2.imwrite(f"{out}/texture.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
# glTF is Y-up: (x, y, z) -> (x, z, -y); Blender's importer maps it back to Z-up
to_y = lambda a: np.stack([a[:, 0], a[:, 2], -a[:, 1]], 1).astype(np.float32)
mat = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.open(f"{out}/texture.jpg"),
                                          metallicFactor=0.0, roughnessFactor=1.0)
m = trimesh.Trimesh(vertices=to_y(v), faces=f, vertex_normals=to_y(n),
                    visual=trimesh.visual.TextureVisuals(uv=uv, material=mat), process=False)
m.export(f"{out}/mesh.glb", include_normals=True)
# OBJ (Z-up map frame) with vn
with open(f"{out}/mesh.mtl", "w") as fh:
    fh.write("newmtl atlas\nKa 1 1 1\nKd 1 1 1\nmap_Kd texture.png\n")  # PNG: readable everywhere (MeshLab)
with open(f"{out}/mesh.obj", "w") as fh:
    fh.write("mtllib mesh.mtl\nusemtl atlas\n")
    fh.write("".join(f"v {a:.4f} {b:.4f} {c:.4f}\n" for a, b, c in v))
    fh.write("".join(f"vt {a:.6f} {b:.6f}\n" for a, b in uv))
    fh.write("".join(f"vn {a:.4f} {b:.4f} {c:.4f}\n" for a, b, c in n))
    fh.write("".join(f"f {a+1}/{a+1}/{a+1} {b+1}/{b+1}/{b+1} {c+1}/{c+1}/{c+1}\n" for a, b, c in f))

# verification: baked texel colors vs. trimesh's lookup in the exported glb
tx = np.load(f"{out}/texels.npz"); col = np.load(f"{out}/texel_colors.npz")["rgb"]
sel = np.random.default_rng(0).choice(np.nonzero(col[:, 0] >= 0)[0], 20000, replace=False)
face, pos = tx["face"][sel], to_y(tx["pos"][sel])
sc = trimesh.load(f"{out}/mesh.glb", process=False, force="mesh")
mv, mf, muv = np.asarray(sc.vertices), np.asarray(sc.faces), np.asarray(sc.visual.uv)
tri = mv[mf[face]]
v0, v1, v2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], pos - tri[:, 0]
d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
den = d00 * d11 - d01 * d01
b1 = (d11 * d20 - d01 * d21) / den; b2 = (d00 * d21 - d01 * d20) / den; b0 = 1 - b1 - b2
p_uv = b0[:, None] * muv[mf[face, 0]] + b1[:, None] * muv[mf[face, 1]] + b2[:, None] * muv[mf[face, 2]]
c = trimesh.visual.color.uv_to_color(p_uv, sc.visual.material.baseColorTexture)[:, :3].astype(float)
has_n = sc.vertex_normals is not None and len(sc.vertex_normals) == len(sc.vertices)
print(f"mesh.glb {os.path.getsize(f'{out}/mesh.glb') / 1e6:.1f} MB, texture check: mean abs color error "
      f"{np.abs(c - col[sel]).mean():.1f} (0..255), normals in file: {has_n}")
