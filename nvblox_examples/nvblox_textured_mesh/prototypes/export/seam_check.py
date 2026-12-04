import sys, json, numpy as np
from collections import defaultdict
d = sys.argv[1]; idx = json.load(open(d + '/index.json'))
edges = defaultdict(list); normals = defaultdict(set)
for c in idx['chunks']:
    z = np.load(f"{d}/chunks/{c['name']}.npz"); p, t, n = z['positions'], z['triangles'].astype(np.int64), z['normals']
    # weld UV seams inside the chunk by exact position
    _, pid = np.unique(p, axis=0, return_inverse=True); pid = pid.ravel(); tp = pid[t]
    e = np.sort(np.concatenate([tp[:, [0, 1]], tp[:, [1, 2]], tp[:, [2, 0]]]), 1)
    ue, cnt = np.unique(e, axis=0, return_counts=True)
    rep = np.zeros(pid.max() + 1, np.int64); rep[pid] = np.arange(len(pid))
    for a, b in ue[cnt == 1]:
        k = tuple(sorted([p[rep[a]].tobytes(), p[rep[b]].tobytes()]))
        edges[k].append(c['name'])
    for i in range(len(p)):
        pass
    key = [x.tobytes() for x in p]
    for kk, nn in zip(key, n): normals[kk].add((c['name'], nn.tobytes()))
open_edges = len(edges); shared = sum(1 for v in edges.values() if len(set(v)) > 1)
bad_n = 0; sh_v = 0
for kk, s in normals.items():
    chunks = {c for c, _ in s}
    if len(chunks) > 1:
        sh_v += 1; bad_n += len({nb for _, nb in s}) > 1
print(f"{d.split('/')[-1]}: chunks {len(idx['chunks'])}, open edges {open_edges}, of them shared by 2 chunks {shared}, "
      f"vertices on borders {sh_v}, with differing normals {bad_n}")
