import sys
import os
import time, numpy as np, json
from nvblox_textured_mesh import pipeline as P
R=os.path.expanduser('~/bags/tunnel_loop/results'); E=sys.argv[1]  # an export directory (with chunks/)
# texel positions/normals from the existing export: rebuild via rasterize_uv of each chunk
idx=json.load(open(E+'/index.json')); pos=[];nrm=[];G=[];PIX=[]
for c in idx['chunks']:
    z=np.load(f"{E}/chunks/{c['name']}.npz"); ch=dict(v=z['positions'].astype(np.float64),f=z['triangles'].astype(np.int64),uv=z['uvs'],W=c['texture'][0],H=c['texture'][1])
    pix,p,n=P.rasterize_uv(ch); PIX.append((pix,c)); pos.append(p); nrm.append(n); G.append(len(p))
pos=np.concatenate(pos); nrm=np.concatenate(nrm); print('texels',len(pos))
src=P.KeyframeSource(R+'/kf_coarse15')
class Cached:
    def __init__(s,src): s.src=src; s.img={r['id']:src.image(r) for r in src.rows}; s.msk={r['id']:src.mask(r) for r in src.rows}; s.rows=src.rows
    def image(s,r): return s.img[r['id']]
    def mask(s,r): return s.msk[r['id']]
t=time.time(); c=Cached(src); print('decode all once %.1f'%(time.time()-t))
import torch
from torch.profiler import profile, ProfilerActivity
rows=src.rows[:60]
P.bake(pos,nrm,rows[:5],c,None,3.0,groups=G)
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    t=time.time(); P.bake(pos,nrm,rows,c,None,3.0,groups=G); torch.cuda.synchronize(); print('60 kf: %.1f s'%(time.time()-t))
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=12))
print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=10))
