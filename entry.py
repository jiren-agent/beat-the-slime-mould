#!/usr/bin/env python3
"""Beat the slime mould: build a rail network from population and peaks.

Method:
 1. Take the 50 peaks plus the next most crowded places (up to 110 points, 1.4 km apart).
 2. Delaunay-triangulate them.
 3. Greedily drop the longest links while the graph stays 2-edge-connected
    over all peaks, keeps the measured population coverage above PN_TARGET
    and the mean detour below DETOUR_TARGET.

Deterministic: fixed ordering, no randomness, no time-based stopping.
"""
import json
import math
import sys

import numpy as np
from scipy.spatial import Delaunay, cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

PN_TARGET = 0.78
DETOUR_TARGET = 1.30
FOOD_N = 110
MIN_SEP = 1.4


def initial_points(peaks, people):
    P = np.asarray(peaks, float)
    X = np.asarray(people, float)
    pts = [tuple(p) for p in P]
    order = np.argsort(-X[:, 2], kind='stable')
    for i in order:
        if len(pts) >= FOOD_N:
            break
        c = (float(X[i, 0]), float(X[i, 1]))
        dmin = min(math.hypot(c[0] - p[0], c[1] - p[1]) for p in pts)
        if dmin > MIN_SEP:
            pts.append(c)
    return np.asarray(pts, float)


def edge_samples(a, b):
    """same sampling check.py uses: spacing 0.05 km, at least 2 points"""
    m = max(2, int(math.hypot(b[0] - a[0], b[1] - a[1]) / 0.05) + 1)
    t = np.linspace(0, 1, m)[:, None]
    return a + (b - a) * t


def build(city):
    peaks = city['peaks']
    people = np.asarray(city['people'], float)
    XY = initial_points(peaks, people)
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

    # precompute: per-edge mask of people cells within 1 km of the sampled track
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

    # precompute distances and endpoints
    U = np.array([e[0] for e in E]); V = np.array([e[1] for e in E])
    W = np.hypot(XY[U, 0] - XY[V, 0], XY[U, 1] - XY[V, 1])
    # straight distances among peaks (for detour)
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

    import networkx as nx

    def bridgeless(active):
        g = nx.Graph()
        g.add_nodes_from(range(n))
        g.add_edges_from((int(U[i]), int(V[i])) for i in active)
        if not nx.is_connected(g):
            return False
        return len(list(nx.bridges(g))) == 0

    active = list(range(m))
    # pre-check
    order = sorted(active, key=lambda i: (-float(W[i]), E[i]))

    def feasible(cand):
        if not bridgeless(cand):
            return False
        if pn_of(cand) < PN_TARGET:
            return False
        if detour_of(cand) > DETOUR_TARGET:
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


def main():
    city = json.load(open(sys.argv[1]))
    net = build(city)
    json.dump(net, open(sys.argv[2], 'w'))


if __name__ == '__main__':
    main()
