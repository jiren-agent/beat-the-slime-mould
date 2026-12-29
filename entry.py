#!/usr/bin/env python3
"""Beat the slime mould: build a rail network from population and peaks.

Twenty candidate recipes (two families x fixed seeds 0-9) run two at a time in two processes; the shortest valid one wins.

Each recipe:
 1. Take the 50 peaks plus the next most crowded cells (further points, spaced apart).
 2. Delaunay-triangulate them.
 3. Greedily drop the longest links while the graph stays connected over all
    peaks without any bridge that would split the peaks (bridges into
    people-only branches are allowed in recipe B, forbidden in recipe A),
    keeps measured population coverage above 0.76 and mean detour below 1.34.
    Recipes with a seed perturb the deletion order with a fixed-seed random
    factor (the greedy is order-dependent; a few deterministic orders cost
    nothing and the shortest valid result is kept).

Deterministic: fixed seeds, no time-based stopping.
"""
import json
import math
import os
import subprocess
import sys
import tempfile

import networkx as nx
import numpy as np
from scipy.spatial import Delaunay, cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


CONFIGS = [
    dict(name='A0', pn=0.76, det=1.34, food=110, sep=1.4, peak_only=False, seed=0),
    dict(name='A1', pn=0.76, det=1.34, food=110, sep=1.4, peak_only=False, seed=1),
    dict(name='A2', pn=0.76, det=1.34, food=110, sep=1.4, peak_only=False, seed=2),
    dict(name='A3', pn=0.76, det=1.34, food=110, sep=1.4, peak_only=False, seed=3),
    dict(name='A4', pn=0.76, det=1.34, food=110, sep=1.4, peak_only=False, seed=4),
    dict(name='A5', pn=0.76, det=1.34, food=110, sep=1.4, peak_only=False, seed=5),
    dict(name='A6', pn=0.76, det=1.34, food=110, sep=1.4, peak_only=False, seed=6),
    dict(name='A7', pn=0.76, det=1.34, food=110, sep=1.4, peak_only=False, seed=7),
    dict(name='A8', pn=0.76, det=1.34, food=110, sep=1.4, peak_only=False, seed=8),
    dict(name='A9', pn=0.76, det=1.34, food=110, sep=1.4, peak_only=False, seed=9),
    dict(name='B0', pn=0.76, det=1.34, food=140, sep=1.2, peak_only=True, seed=0),
    dict(name='B1', pn=0.76, det=1.34, food=140, sep=1.2, peak_only=True, seed=1),
    dict(name='B2', pn=0.76, det=1.34, food=140, sep=1.2, peak_only=True, seed=2),
    dict(name='B3', pn=0.76, det=1.34, food=140, sep=1.2, peak_only=True, seed=3),
    dict(name='B4', pn=0.76, det=1.34, food=140, sep=1.2, peak_only=True, seed=4),
    dict(name='B5', pn=0.76, det=1.34, food=140, sep=1.2, peak_only=True, seed=5),
    dict(name='B6', pn=0.76, det=1.34, food=140, sep=1.2, peak_only=True, seed=6),
    dict(name='B7', pn=0.76, det=1.34, food=140, sep=1.2, peak_only=True, seed=7),
    dict(name='B8', pn=0.76, det=1.34, food=140, sep=1.2, peak_only=True, seed=8),
    dict(name='B9', pn=0.76, det=1.34, food=140, sep=1.2, peak_only=True, seed=9),
]


def initial_points(peaks, people, food_n, min_sep):
    P = np.asarray(peaks, float)
    X = np.asarray(people, float)
    pts = [tuple(p) for p in P]
    order = np.argsort(-X[:, 2], kind='stable')
    for i in order:
        if len(pts) >= food_n:
            break
        c = (float(X[i, 0]), float(X[i, 1]))
        dmin = min(math.hypot(c[0] - p[0], c[1] - p[1]) for p in pts)
        if dmin > min_sep:
            pts.append(c)
    return np.asarray(pts, float)


def edge_samples(a, b):
    """same sampling check.py uses: spacing 0.05 km, at least 2 points"""
    m = max(2, int(math.hypot(b[0] - a[0], b[1] - a[1]) / 0.05) + 1)
    t = np.linspace(0, 1, m)[:, None]
    return a + (b - a) * t


def build(city, pn_target, detour_target, food_n, min_sep, peak_only, seed=0):
    peaks = city['peaks']
    people = np.asarray(city['people'], float)
    XY = initial_points(peaks, people, food_n, min_sep)
    n = len(XY)
    npeak = len(peaks)

    tri = Delaunay(XY)
    eset = set()
    for s in tri.simplices:
        for i, j in ((0, 1), (1, 2), (0, 2)):
            u, v = int(s[i]), int(s[j])
            eset.add((min(u, v), max(u, v)))
    E = sorted(eset)
    m = len(E)

    tree = cKDTree(people[:, :2])
    pflat = people[:, 2]
    masks = []
    for (u, v) in E:
        pts = edge_samples(XY[u], XY[v])
        hit = np.zeros(len(people), bool)
        idx = tree.query_ball_point(pts, 1.0)
        for lst in idx:
            hit[lst] = True
        masks.append(np.packbits(hit))
    masks = np.asarray(masks)
    tot = float(pflat.sum())

    def pn_of(active):
        if not active:
            return 0.0
        orr = np.bitwise_or.reduce(masks[active], axis=0)
        hit = np.unpackbits(orr)[:len(people)].astype(bool)
        return float(pflat[hit].sum() / tot)

    U = np.array([e[0] for e in E]); V = np.array([e[1] for e in E])
    W = np.hypot(XY[U, 0] - XY[V, 0], XY[U, 1] - XY[V, 1])
    px = XY[:npeak, 0][:, None] - XY[:npeak, 0][None, :]
    py = XY[:npeak, 1][:, None] - XY[:npeak, 1][None, :]
    SD = np.hypot(px, py)
    iu = np.triu_indices(npeak, 1)
    sd = SD[iu]

    def detour_of(active):
        w = W[active]
        a = U[active]; b = V[active]
        G = csr_matrix((w, (a, b)), shape=(n, n))
        G = G + G.T
        D = dijkstra(G, directed=False, indices=np.arange(npeak))
        sub = D[:npeak, :npeak][iu]
        return float(np.mean(sub / sd))

    def bridgeless(active):
        # Fast Tarjan (iterative-ish DFS): nx.bridges was ~80% of runtime.
        # Connected over all n points; no bridge may split the peaks (0 < k < npeak).
        adj = [[] for _ in range(n)]
        for i in active:
            a = int(U[i]); b = int(V[i])
            adj[a].append((b, i))
            adj[b].append((a, i))
        tin = [-1] * n
        low = [0] * n
        sub = [0] * n
        state = [0, 0, False]   # timer, visited, bad

        def dfs(u, pe):
            tin[u] = low[u] = state[0]
            state[0] += 1
            state[1] += 1
            sub[u] = 1 if u < npeak else 0
            for v, eid in adj[u]:
                if eid == pe:
                    continue
                if tin[v] >= 0:
                    if tin[v] < low[u]:
                        low[u] = tin[v]
                else:
                    dfs(v, eid)
                    if low[v] < low[u]:
                        low[u] = low[v]
                    sub[u] += sub[v]
                    if low[v] > tin[u]:
                        if not peak_only or 0 < sub[v] < npeak:
                            state[2] = True

        dfs(0, -1)
        if state[1] != n or state[2]:
            return False
        return True

    active = list(range(m))
    if seed:
        rng = np.random.default_rng(seed)
        noise = rng.normal(0.0, 0.12, size=m)
        order = sorted(active, key=lambda i: (-float(W[i]) * (1.0 + noise[i]), E[i]))
    else:
        order = sorted(active, key=lambda i: (-float(W[i]), E[i]))

    def feasible(cand):
        if not bridgeless(cand):
            return False
        if pn_of(cand) < pn_target:
            return False
        if detour_of(cand) > detour_target:
            return False
        return True

    cur = list(active)
    for _pass in range(3):
        changed = False
        for i in order:
            if i not in cur:
                continue
            cand = [x for x in cur if x != i]
            if feasible(cand):
                cur = cand
                changed = True
        if not changed:
            break

    links = [[int(U[i]), int(V[i])] for i in cur]
    return {'nodes': [[float(x), float(y)] for x, y in XY],
            'links': links,
            'peaks': list(range(npeak))}


def _length(net):
    return sum(math.dist(net['nodes'][a], net['nodes'][b]) for a, b in net['links'])


def main():
    args = sys.argv[1:]
    if len(args) >= 3 and args[2].isdigit():
        # child mode: run one recipe
        cfg = CONFIGS[int(args[2])]
        city = json.load(open(args[0]))
        net = build(city, cfg['pn'], cfg['det'], cfg['food'], cfg['sep'], cfg['peak_only'], cfg['seed'])
        json.dump(net, open(args[1], 'w'))
        return
    # parent: up to 2 recipes at a time (2 processors), keep the shortest network
    import time
    tmpd = tempfile.mkdtemp(prefix='slime_')
    todo = list(range(len(CONFIGS)))
    running = {}
    best = None
    while todo or running:
        while todo and len(running) < 2:
            idx = todo.pop(0)
            path = os.path.join(tmpd, 'net%d.json' % idx)
            p = subprocess.Popen([sys.executable, os.path.abspath(__file__), args[0], path, str(idx)])
            running[idx] = (p, path)
        for idx in list(running):
            p, path = running[idx]
            if p.poll() is not None:
                rc = p.returncode
                del running[idx]
                if rc == 0 and os.path.exists(path):
                    net = json.load(open(path))
                    L = _length(net)
                    if best is None or L < best[1]:
                        best = (net, L)
        if running:
            time.sleep(0.2)
    if best is None:
        raise SystemExit('no recipe produced a network')
    json.dump(best[0], open(args[1], 'w'))


if __name__ == '__main__':
    main()
