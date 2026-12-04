"""eval_incremental.py <dir>: A, B_same, C_inc, C_full exports. Seams of C_inc, chunk categories, texture
difference C_inc vs C_full per category."""
import json, sys, numpy as np, cv2
from collections import defaultdict
I = sys.argv[1]
def idx(n): return {tuple(c['key']): c for c in json.load(open(f'{I}/{n}/index.json'))['chunks']}
A, B, CI, CF = idx('A'), idx('B_same'), idx('C_inc'), idx('C_full')
print('B_same vs A: %d chunks, %d changed versions' % (len(B), sum(A[k]['version'] != c['version'] for k, c in B.items() if k in A)))
plan = [json.loads(l) for l in open(f'{I}/C_inc.log') if l.startswith('{"step": "plan"')][0]
print('C_inc plan:', {k: plan[k] for k in plan if k not in ('step', 'seconds')})
reused = {k for k, c in CI.items() if k in A and A[k]['version'] == c['version']}
geo_same = {k for k, c in CI.items() if k in A and k not in reused and c['triangles'] == A[k]['triangles']}
rebuilt = set(CI) - reused - geo_same
print('C_inc chunks: %d reused, %d re-textured (same geometry), %d rebuilt or new; removed %d' % (len(reused), len(geo_same), len(rebuilt), len(set(A) - set(CI))))
print('  rebuilt:', sorted(rebuilt))
# seams: open edges matched by exactly one other chunk, by category of the chunk pair
edges = defaultdict(list); normals = defaultdict(set)
for k, c in CI.items():
    z = np.load(f"{I}/C_inc/chunks/{c['name']}.npz"); p, t, n = z['positions'], z['triangles'].astype(np.int64), z['normals']
    _, pid = np.unique(p, axis=0, return_inverse=True); pid = pid.ravel(); tp = pid[t]
    e = np.sort(np.concatenate([tp[:, [0, 1]], tp[:, [1, 2]], tp[:, [2, 0]]]), 1)
    ue, cnt = np.unique(e, axis=0, return_counts=True)
    rep = np.zeros(pid.max() + 1, np.int64); rep[pid] = np.arange(len(pid))
    for a, b in ue[cnt == 1]:
        edges[tuple(sorted([p[rep[a]].tobytes(), p[rep[b]].tobytes()]))].append(k)
    for kk, nn in zip(p, n): normals[kk.tobytes()].add((k, nn.tobytes()))
cat = lambda k: 'new' if k in rebuilt else 'kept'
pairs = defaultdict(int)
for v in edges.values():
    if len(set(v)) == 2:
        a, b = sorted(set(v)); pairs[tuple(sorted((cat(a), cat(b))))] += 1
print('matched border edges by chunk pair:', dict(pairs))
# border edges of a new chunk facing a kept neighbour that are not matched: count per chunk pair adjacency
open_new = sum(1 for v in edges.values() if len(set(v)) == 1 and cat(v[0]) == 'new')
print('open (unmatched) edges in new chunks:', open_new)
bad = sum(1 for s in normals.values() if len({c for c, _ in s}) > 1 and len({n for _, n in s}) > 1)
print('border vertices with differing normals:', bad)
# texture: C_inc vs C_full rendered colors per chunk are not comparable texel by texel when the geometry differs;
# compare the mean colour difference of chunks with identical geometry in both
d = defaultdict(list)
for k in CI:
    if k not in CF or CI[k]['triangles'] != CF[k]['triangles']: continue
    a = cv2.imread(f"{I}/C_inc/chunks/{CI[k]['name']}.jpg").astype(float); b = cv2.imread(f"{I}/C_full/chunks/{CF[k]['name']}.jpg").astype(float)
    if a.shape != b.shape: continue
    d['reused' if k in reused else 'retextured' if k in geo_same else 'rebuilt'].append(np.abs(a - b).mean())
for k, v in d.items(): print('texture vs full export, %-10s: %d chunks with identical geometry, mean |diff| %.2f (max chunk %.2f)' % (k, len(v), np.mean(v), np.max(v)))
same_geo = sum(1 for k in CI if k in CF and CI[k]['triangles'] == CF[k]['triangles'])
print('chunks with identical triangle count in C_inc and C_full: %d of %d' % (same_geo, len(CI)))
