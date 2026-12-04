"""seams_incremental.py <export> <previous>: border edges shared between chunks (rebuilt vs kept), normals."""
import json, sys, numpy as np
from collections import defaultdict
E, P = sys.argv[1], sys.argv[2]
idx = {tuple(c['key']): c for c in json.load(open(E + '/index.json'))['chunks']}
prev = {tuple(c['key']): c['version'] for c in json.load(open(P + '/index.json'))['chunks']}
edges = defaultdict(list); nrm = defaultdict(list)
for k, c in idx.items():
    z = np.load(f"{E}/chunks/{c['name']}.npz"); p, t, n = z['positions'], z['triangles'].astype(np.int64), z['normals']
    e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1)
    u, cnt = np.unique(e, axis=0, return_counts=True)
    for a, b in u[cnt == 1]:
        key = tuple(sorted([p[a].tobytes(), p[b].tobytes()])); edges[key].append(k)
        nrm[p[a].tobytes()].append(n[a].tobytes()); nrm[p[b].tobytes()].append(n[b].tobytes())
kind = lambda k: 'kept' if prev.get(k) == idx[k]['version'] else 'new'
pairs = defaultdict(int); open_new = 0
for key, ks in edges.items():
    if len(ks) == 2: pairs[tuple(sorted([kind(ks[0]), kind(ks[1])]))] += 1
    elif kind(ks[0]) == 'new': open_new += 1
print('matched border edges:', dict(pairs), '| open edges in new chunks:', open_new,
      '| shared vertices with differing normals:', sum(len(set(v)) > 1 for v in nrm.values()))
