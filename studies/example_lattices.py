# -*- coding: utf-8 -*-
"""Lattices of other fields: a printed shoe midsole, a porous bone scaffold and a nanowire network. They are drawn in
Fig. 1A and timed at several sizes by 10_other_fields.py. Each lattice is a graph (nodes, edges) with a set of source
nodes, where the load or the current enters, and a set of ground nodes, where it leaves. The current of Fig. 1 follows
from the graph Laplacian with conductance 1/length (uniform members)."""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.interpolate import splprep, splev
from scipy.spatial import Voronoi
from matplotlib.path import Path as MPath


def laplacian_current(nodes, edges, g, inject, ground):
    """Current through every edge: injections `inject` (n,) at the nodes, `ground` nodes held at
    zero potential, edge conductances g. Returns |current| (E,) and the potentials (n,)."""
    n = len(nodes)
    i, j = edges[:, 0], edges[:, 1]
    L = sp.coo_matrix((np.r_[g, g, -g, -g], (np.r_[i, j, i, j], np.r_[i, j, j, i])), shape=(n, n)).tocsr()
    free = np.setdiff1d(np.arange(n), ground)
    v = np.zeros(n)
    v[free] = spla.spsolve(L[free][:, free].tocsc(), inject[free])
    return np.abs(g * (v[i] - v[j])), v


def largest_component(n, edges):
    A = sp.coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n))
    _, lab = sp.csgraph.connected_components(A, directed=False)
    big = np.argmax(np.bincount(lab))
    keep_n = lab == big
    keep_e = keep_n[edges[:, 0]] & keep_n[edges[:, 1]]
    new = -np.ones(n, int)
    new[keep_n] = np.arange(keep_n.sum())
    return keep_n, new[edges[keep_e]]


# ----------------------------------------------------------------------------- shoe midsole
def foot_outline(n=400):
    """Outline of a right-foot midsole in cm (x from heel to toe, y lateral negative)."""
    pts = np.array([(0.0, 0.0), (0.8, -2.7), (4.0, -3.5), (9.0, -3.4), (14.0, -3.8), (18.5, -4.6),
                    (22.5, -4.5), (25.6, -2.9), (26.8, -0.3), (26.3, 2.4), (24.0, 4.3), (20.0, 4.9),
                    (16.0, 3.9), (12.5, 2.6), (8.5, 2.5), (4.0, 3.1), (0.8, 2.6)])
    tck, _ = splprep([np.r_[pts[:, 0], pts[0, 0]], np.r_[pts[:, 1], pts[0, 1]]], s=0.6, per=True)
    x, y = splev(np.linspace(0, 1, n), tck)
    return np.column_stack([x, y])


def midsole(cell=1.2, layers=3):
    """Body-centered cubic strut lattice in a midsole: the foot outline in plan, a profile in
    elevation that is thick at the heel and thin at the toe, with a rocker that lifts the toe.
    Skins of in-plane members on the top and bottom layers. Sources: the top nodes under the heel
    and the ball of the foot (a Gaussian pressure map), ground: the bottom nodes in contact with the
    floor (bottom below 0.3 cm)."""
    out = foot_outline()
    path = MPath(out)

    def bottom(x):                                          # rocker: the toe lifts by 1.2 cm
        return 1.2 * np.clip((x - 17.0) / 10.0, 0, 1) ** 2 + 0.5 * np.clip((2.5 - x) / 2.5, 0, 1) ** 2

    def thick(x):                                           # heel 3.2 cm, toe 1.2 cm
        return 3.2 - 2.0 * np.clip(x / 26.0, 0, 1) ** 1.2

    xs = np.arange(-1.0, 28.0, cell)
    ys = np.arange(-6.0, 6.0, cell)
    nodes, idx = [], {}

    def add(key, x, y, kz):
        if key not in idx:
            idx[key] = len(nodes)
            nodes.append((x, y, bottom(x) + thick(x) * kz / layers))
        return idx[key]

    edges = []
    for a, x in enumerate(xs):
        for b, y in enumerate(ys):
            cx, cy = x + cell / 2, y + cell / 2
            if not path.contains_point((cx, cy)):
                continue
            for k in range(layers):
                c = add(("c", a, b, k), cx, cy, k + 0.5)
                for da in (0, 1):
                    for db in (0, 1):
                        for dk in (0, 1):
                            q = add(("v", a + da, b + db, k + dk), x + da * cell, y + db * cell, k + dk)
                            edges.append((c, q))
    for key, i in list(idx.items()):
        if key[0] != "v" or key[3] not in (0, layers):
            continue
        for d in ((1, 0), (0, 1)):
            nb = ("v", key[1] + d[0], key[2] + d[1], key[3])
            if nb in idx:
                edges.append((i, idx[nb]))
    nodes = np.array(nodes)
    edges = np.unique(np.sort(np.array(edges), axis=1), axis=0)
    keep, edges = largest_component(len(nodes), edges)
    nodes = nodes[keep]
    x, y, z = nodes.T
    top = np.isclose(z, bottom(x) + thick(x))
    bot = np.isclose(z, bottom(x)) & (bottom(x) < 0.3)
    heel = np.exp(-(((x - 4.0) / 2.6) ** 2 + (y / 2.2) ** 2))
    ball = 0.8 * np.exp(-(((x - 19.5) / 2.6) ** 2 + ((y + 0.3) / 2.8) ** 2))
    inject = np.where(top, heel + ball, 0.0)
    xo = out[:, 0]
    rim = dict(top=np.column_stack([out, bottom(xo) + thick(xo)]), bottom=np.column_stack([out, bottom(xo)]))
    return dict(nodes=nodes, edges=edges, inject=inject / inject.sum(), ground=np.where(bot)[0],
                outline=out, rim=rim)


# ----------------------------------------------------------------------------- bone scaffold
def scaffold(n_seeds=300, radius=1.0, height=2.4, seed=3, patch=0.45):
    """Open-cell random (Voronoi) strut network in a cylinder, the trabecular-like architecture of
    porous bone scaffolds and implants. Sources: the top nodes under a central patch (a load
    through a post), ground: every bottom node."""
    rng = np.random.default_rng(seed)
    pts = []
    while len(pts) < n_seeds:
        p = rng.uniform([-1.25, -1.25, -0.3], [1.25, 1.25, height + 0.3])
        if np.hypot(p[0], p[1]) < 1.25 * radius:
            pts.append(p)
    vor = Voronoi(np.array(pts))
    V = vor.vertices
    inside = (np.hypot(V[:, 0], V[:, 1]) <= radius) & (V[:, 2] >= 0) & (V[:, 2] <= height)
    E = set()
    for ridge in vor.ridge_vertices:
        if -1 in ridge:
            continue
        r = ridge + [ridge[0]]
        for a, b in zip(r[:-1], r[1:]):
            if inside[a] and inside[b]:
                E.add((min(a, b), max(a, b)))
    edges = np.array(sorted(E))
    used = np.unique(edges)
    new = -np.ones(len(V), int)
    new[used] = np.arange(len(used))
    nodes, edges = V[used], new[edges]
    keep, edges = largest_component(len(nodes), edges)
    nodes = nodes[keep]
    z = nodes[:, 2]
    top = (z > height - 0.18) & (np.hypot(nodes[:, 0], nodes[:, 1]) < patch)
    bot = z < 0.18
    inject = top.astype(float)
    return dict(nodes=nodes, edges=edges, inject=inject / inject.sum(), ground=np.where(bot)[0],
                radius=radius, height=height)


# ----------------------------------------------------------------------------- nanowire network
def nanowires(n=260, length=0.24, seed=11, side=1.0):
    """Random network of conducting sticks in a square of the given side (nanowire coatings), n
    sticks per unit area times side^2, electrodes on the left (source) and right (ground) edges. Nodes
    at stick crossings and at the electrodes, edges are the stick segments between consecutive nodes.
    The crossings are searched among the sticks of neighboring cells of a grid of the stick length."""
    n = int(round(n * side * side))
    rng = np.random.default_rng(seed)
    c = rng.uniform(0, side, (n, 2))
    th = rng.uniform(0, np.pi, n)
    d = 0.5 * length * np.column_stack([np.cos(th), np.sin(th)])
    P0, P1 = c - d, c + d
    R = P1 - P0
    # candidate pairs: sticks whose centers lie in the same or neighboring grid cells
    nc = int(np.ceil(side / length)) + 2
    key = np.floor(c / length).astype(np.int64)
    kid = (key[:, 0] + 1) * nc + (key[:, 1] + 1)
    order = np.argsort(kid, kind="stable")
    cells = {}
    ks, first, cnt = np.unique(kid[order], return_index=True, return_counts=True)
    for k_, f_, c_ in zip(ks, first, cnt):
        cells[int(k_)] = order[f_:f_ + c_]
    A, B = [], []
    for k_, mem in cells.items():
        for off in (0, 1, nc - 1, nc, nc + 1):
            other = cells.get(k_ + off)
            if other is None:
                continue
            a = np.repeat(mem, len(other)); b = np.tile(other, len(mem))
            m = a < b if off == 0 else a != b
            A.append(a[m]); B.append(b[m])
    pair = np.unique(np.sort(np.column_stack([np.concatenate(A), np.concatenate(B)]), axis=1), axis=0)
    a, b = pair[:, 0], pair[:, 1]
    r, s_ = R[a], R[b]
    den = r[:, 0] * s_[:, 1] - r[:, 1] * s_[:, 0]
    q = P0[b] - P0[a]
    with np.errstate(divide="ignore", invalid="ignore"):
        ta = (q[:, 0] * s_[:, 1] - q[:, 1] * s_[:, 0]) / den
        tb = (q[:, 0] * r[:, 1] - q[:, 1] * r[:, 0]) / den
    p = P0[a] + ta[:, None] * r
    ok = (np.abs(den) >= 1e-12) & (ta >= 0) & (ta <= 1) & (tb >= 0) & (tb <= 1)
    ok &= (p[:, 0] >= 0) & (p[:, 0] <= side) & (p[:, 1] >= 0) & (p[:, 1] <= side)
    t_all = [[] for _ in range(n)]
    pts, keyid = [], {}

    def node(pt, k):
        if k not in keyid:
            keyid[k] = len(pts)
            pts.append(pt)
        return keyid[k]

    for i in np.where(ok)[0]:
        k = node(p[i], ("x", int(a[i]), int(b[i])))
        t_all[a[i]].append((ta[i], k))
        t_all[b[i]].append((tb[i], k))
    src, gnd = [], []
    for i in range(n):
        ri = R[i]
        for xe, lst in ((0.0, src), (float(side), gnd)):
            if abs(ri[0]) > 1e-12:
                t = (xe - P0[i][0]) / ri[0]
                if 0 <= t <= 1:
                    pt = P0[i] + t * ri
                    if 0 <= pt[1] <= side:
                        k = node(pt, ("e", i, xe))
                        t_all[i].append((t, k))
                        lst.append(k)
    E = []
    for i in range(n):
        seq = sorted(t_all[i])
        for (_, u), (_, v) in zip(seq[:-1], seq[1:]):
            if u != v:
                E.append((u, v))
    nodes = np.column_stack([np.array(pts), np.zeros(len(pts))])
    edges = np.unique(np.sort(np.array(E), axis=1), axis=0)
    inject = np.zeros(len(nodes))
    inject[src] = 1.0
    keep, edges = largest_component(len(nodes), edges)
    nodes, inject = nodes[keep], inject[keep]
    new = -np.ones(len(keep), int)
    new[keep] = np.arange(keep.sum())
    gnd = new[np.array(gnd)]
    gnd = gnd[gnd >= 0]
    return dict(nodes=nodes, edges=edges, inject=inject / max(inject.sum(), 1e-12), ground=gnd,
                sticks=(P0, P1))


def with_current(lat):
    L = np.linalg.norm(lat["nodes"][lat["edges"][:, 1]] - lat["nodes"][lat["edges"][:, 0]], axis=1)
    g = 1.0 / np.maximum(L, 1e-9)
    cur, v = laplacian_current(lat["nodes"], lat["edges"], g, lat["inject"], lat["ground"])
    lat = dict(lat)
    lat["current"] = cur
    lat["potential"] = v
    return lat
