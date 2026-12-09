# -*- coding: utf-8 -*-
"""The lattice as an electrical network: the current fed in with the loads, the electrical
resistance and its change after damage, and the count of shortest paths from the loads to the root.

Current. The weighted graph Laplacian L = B^T diag(k_e) B with k_e = E A_e / L_e. Currents f
(the vertical loads) fed in at the joints, the root joints grounded:
    L_ff v_f = f_f,   i_e = k_e (v_i - v_j),   e = (i, j).
current() returns |i_e|.

Resistance. Conductances g_e = A_e / L_e (any constant factor cancels), currents I_i fed in at the
loaded joints, the root grounded: R = P / I^2 with P = sum_i I_i v_i. Removing one member e changes
the power by the Sherman-Morrison formula (Hager 1989)
    dP = (i_e^2 / g_e) / (1 - g_e R_e),   dR / R = dP / P,
with R_e the effective resistance between the ends of the member (Klein & Randic 1993); g_e R_e = 1
is a bridge. After a joint hit the electrodes at removed joints and at joints cut off from the root
are left open, and R is compared with the intact R of the same electrodes, so dR >= 0 (Rayleigh's
monotonicity law).

Path count. Load-weighted edge betweenness on the shortest paths from the loaded joints to the
root joints (Freeman 1977; Brandes 2001).

tests/test_package.py checks it against saved reference outputs.
"""
from __future__ import annotations

from collections import defaultdict

import networkx as nx
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve

from .fem import Decomposition


def root_boundary_nodes(nodes, axis=1, tol=None):
    """Joints at the minimum span coordinate (the root face)."""
    nodes = np.asarray(nodes, dtype=float)
    vals = nodes[:, int(axis)]
    vmin = float(np.min(vals)); vmax = float(np.max(vals))
    span = max(vmax - vmin, 1e-12)
    if tol is None:
        tol = max(1e-9, 1e-6 * span)
    return np.where(np.abs(vals - vmin) <= float(tol))[0]


def vertical_loads(F, n_nodes):
    """Per-joint vertical load (the z component) of a nodal force vector with 6, 3 or 1 DOF per joint."""
    fv = np.asarray(F, dtype=float).reshape(-1)
    if fv.size == n_nodes * 6:
        return fv.reshape(n_nodes, 6)[:, 2]
    if fv.size == n_nodes * 3:
        return fv.reshape(n_nodes, 3)[:, 2]
    if fv.size == n_nodes:
        return fv
    raise ValueError(f"cannot infer the vertical load from a vector of size {fv.size} for {n_nodes} joints")


def current(nodes, edges, areas, F, E):
    """|i_e|: the current through every member when the vertical loads of F are fed in at the joints
    and the root joints are grounded, conductance k_e = E A_e / L_e."""
    nodes_arr = np.asarray(nodes, dtype=float)
    edges_arr = np.asarray(edges, dtype=int)
    areas_arr = np.asarray(areas, dtype=float)
    n_nodes = nodes_arr.shape[0]
    fs = vertical_loads(F, n_nodes)
    d = nodes_arr[edges_arr[:, 1]] - nodes_arr[edges_arr[:, 0]]
    Ln = np.linalg.norm(d, axis=1)
    if np.any(Ln < 1e-15):
        raise ValueError("Zero-length member.")
    k_e = float(E) * areas_arr / Ln
    rows = np.concatenate([edges_arr[:, 0], edges_arr[:, 1], edges_arr[:, 0], edges_arr[:, 1]])
    cols = np.concatenate([edges_arr[:, 1], edges_arr[:, 0], edges_arr[:, 0], edges_arr[:, 1]])
    data = np.concatenate([-k_e, -k_e, k_e, k_e])
    Lap = sp.coo_matrix((data, (rows, cols)), shape=(n_nodes, n_nodes)).tocsr()
    tgt = root_boundary_nodes(nodes_arr, axis=1, tol=None)
    free = np.setdiff1d(np.arange(n_nodes), tgt)
    Lff = Lap[free][:, free].tocsc()
    phi = np.zeros(n_nodes)
    phi[free] = spla.spsolve(Lff, fs[free])
    I_e = k_e * (phi[edges_arr[:, 0]] - phi[edges_arr[:, 1]])
    return np.abs(I_e)


# ---------------------------------------------------------------------------
# Resistance
# ---------------------------------------------------------------------------

class Resistance:
    """Electrical resistance of the lattice: conductance A/L, currents fed in at the loaded joints
    in proportion to their vertical load, root grounded."""

    def __init__(self, nodes, edges, areas, root_nodes, currents):
        self.nodes = np.asarray(nodes, float); self.edges = np.asarray(edges, int)
        self.n = len(nodes)
        self.g = np.asarray(areas, float).ravel() / np.linalg.norm(
            self.nodes[self.edges[:, 1]] - self.nodes[self.edges[:, 0]], axis=1)
        i, j = self.edges[:, 0], self.edges[:, 1]
        self.Lap = sp.coo_matrix((np.r_[self.g, self.g, -self.g, -self.g], (np.r_[i, j, i, j], np.r_[i, j, j, i])),
                                 shape=(self.n, self.n)).tocsr()
        self.root = np.asarray(root_nodes, int)
        self.free = np.setdiff1d(np.arange(self.n), self.root)
        self.pos = -np.ones(self.n, dtype=int); self.pos[self.free] = np.arange(len(self.free))
        self.f = np.asarray(currents, float)
        self.lu = Decomposition(self.Lap[self.free][:, self.free])
        self.phi = np.zeros(self.n); self.phi[self.free] = self.lu.solve(self.f[self.free])
        self.C = float(self.f[self.free] @ self.phi[self.free])          # power P = sum I_i V_i

    def member_currents(self):
        i, j = self.edges[:, 0], self.edges[:, 1]
        return self.g * (self.phi[i] - self.phi[j])

    def effective_resistance(self):
        """R_e between the ends of every member (grounded root), from the factorized Laplacian."""
        nf = len(self.free)
        Linv = self.lu.solve(np.eye(nf))
        i, j = self.edges[:, 0], self.edges[:, 1]
        pi, pj = self.pos[i], self.pos[j]
        R = np.zeros(len(self.edges))
        a = pi >= 0; b = pj >= 0
        R[a] += Linv[pi[a], pi[a]]
        R[b] += Linv[pj[b], pj[b]]
        ab = a & b
        R[ab] -= 2.0 * Linv[pi[ab], pj[ab]]
        return R

    def member_removal_dR(self):
        """Resistance change dR/R (%) of removing each member alone (Sherman-Morrison update),
        same electrodes; bridges (g R = 1) give NaN. Returns (dR, g R)."""
        I = self.member_currents()
        R = self.effective_resistance()
        lev = self.g * R
        with np.errstate(divide="ignore", invalid="ignore"):
            dP = (I ** 2 / self.g) / (1.0 - lev)
        dP = np.where(lev > 1.0 - 1e-9, np.nan, dP)
        return 100.0 * dP / self.C, lev

    def member_removal_dR_solves(self, members=None, block=64):
        """member_removal_dR() for the given members (default all) without the inverse of the
        Laplacian: the effective resistance of each member from one solve with the factorized
        Laplacian, in blocks of right-hand sides. The same numbers, for lattices too large for the
        inverse. Returns dR/R (%) per member."""
        members = np.arange(len(self.edges)) if members is None else np.asarray(members, int)
        I = self.member_currents()
        out = np.empty(len(members))
        nf = len(self.free)
        for b0 in range(0, len(members), block):
            blk = members[b0:b0 + block]
            pi, pj = self.pos[self.edges[blk, 0]], self.pos[self.edges[blk, 1]]
            B = np.zeros((nf, len(blk)))
            cols = np.arange(len(blk))
            a = pi >= 0; B[pi[a], cols[a]] += 1.0
            b = pj >= 0; B[pj[b], cols[b]] -= 1.0
            Re = np.einsum("ij,ij->j", B, self.lu.solve(B))
            g = self.g[blk]; lev = g * Re
            with np.errstate(divide="ignore", invalid="ignore"):
                dP = (I[blk] ** 2 / g) / (1.0 - lev)
            out[b0:b0 + len(blk)] = np.where(lev > 1.0 - 1e-9, np.nan, 100.0 * dP / self.C)
        return out


def compliance(nodes, edges, areas, root, f, keep=None):
    """Power P = f^T v of the network (conductance A/L), loads f at the joints, root grounded;
    joints cut off from the root are held at zero potential, so their currents do not enter P."""
    n = len(nodes)
    keep = np.ones(len(edges), bool) if keep is None else keep
    e = edges[keep]
    g = areas[keep] / np.linalg.norm(nodes[e[:, 1]] - nodes[e[:, 0]], axis=1)
    i, j = e[:, 0], e[:, 1]
    _, lab = connected_components(coo_matrix((np.ones(len(e)), (i, j)), shape=(n, n)), directed=False)
    con = np.isin(lab, np.unique(lab[root]))
    Lm = coo_matrix((np.r_[g, g, -g, -g], (np.r_[i, j, i, j], np.r_[i, j, j, i])), shape=(n, n)).tocsr()
    isroot = np.zeros(n, bool); isroot[root] = True
    free = np.where(con & ~isroot)[0]
    return float(f[free] @ spsolve(Lm[free][:, free].tocsc(), f[free]))


def cut_off(nodes, edges, keep, root):
    """Joints that the damage disconnects from the root."""
    n = len(nodes)
    e = edges[keep]
    _, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)
    return ~np.isin(lab, np.unique(lab[root]))


def resistance_change(nodes, edges, areas, root, f, keep):
    """Resistance change dR/R (%) of a damaged state, solved on the damaged network: the current of an
    electrode at a removed joint goes to the surviving joints next to it (damage.transfer_loads, as the
    loads), and R is compared with the intact R of the same electrodes, so dR/R >= 0."""
    from .damage import transfer_loads
    f3 = np.zeros(3 * len(nodes)); f3[2::3] = f
    fj = transfer_loads(nodes, edges, root, keep, f3, dpn=3)[2::3]
    fj = np.where(cut_off(nodes, edges, keep, root), 0.0, fj)
    return 100.0 * (compliance(nodes, edges, areas, root, fj, keep) / compliance(nodes, edges, areas, root, fj) - 1.0)


# ---------------------------------------------------------------------------
# Path count
# ---------------------------------------------------------------------------

def _graph(n_nodes, edges, edge_weights=None):
    g = nx.Graph()
    g.add_nodes_from(range(int(n_nodes)))
    if edge_weights is None:
        g.add_edges_from((int(i), int(j)) for i, j in edges)
    else:
        for (i, j), w in zip(edges, edge_weights):
            g.add_edge(int(i), int(j), weight=float(w))
    return g


def edge_weights(nodes, edges, areas=None, E=1.0, mode="length"):
    """Member lengths for the shortest paths: 'length' L, 'area_scaled' L/A, 'compliance' L/(EA)."""
    mode = str(mode).lower()
    L = np.linalg.norm(np.asarray(nodes, float)[np.asarray(edges)[:, 1]] - np.asarray(nodes, float)[np.asarray(edges)[:, 0]], axis=1)
    if mode == "length":
        return L
    areas = np.asarray(areas, dtype=float).reshape(-1)
    if mode == "area_scaled":
        return L / areas
    if mode in ("compliance", "l_over_ea", "length_over_ea"):
        return L / (float(E) * areas)
    raise ValueError(f"unknown edge weight mode {mode}")


def path_count(nodes, edges, areas, F, E, mode):
    """Load-weighted edge betweenness on the shortest paths from the loaded joints to the root
    joints, normalized by its largest value. mode: the member length ('length', 'area_scaled' or
    'compliance'); the studies use 'area_scaled' (path_count_mode)."""
    nodes = np.asarray(nodes, dtype=float); edges = np.asarray(edges, dtype=int)
    if len(edges) == 0:
        return np.zeros((0,), dtype=float)
    fz = np.abs(vertical_loads(F, nodes.shape[0]))
    source_nodes = np.where(fz > 1e-12)[0]
    source_weights = fz[source_nodes]
    target_nodes = root_boundary_nodes(nodes, axis=1, tol=None)
    w = edge_weights(nodes, edges, areas=areas, E=E, mode=mode)
    g = _graph(nodes.shape[0], edges, edge_weights=w)
    tset = set(map(int, target_nodes.tolist()))
    keep = np.array([int(s) not in tset for s in source_nodes], dtype=bool)
    source_nodes = source_nodes[keep]; source_weights = source_weights[keep]
    if len(source_nodes) == 0 or len(target_nodes) == 0:
        return np.zeros((len(edges),), dtype=float)
    if np.all(source_weights <= 0.0):
        source_weights = np.ones_like(source_weights)
    source_weights = np.clip(source_weights, 0.0, None)
    source_weights = source_weights / max(np.sum(source_weights), 1e-16)
    # sources grouped by their weight rounded to four decimals, one betweenness call per group
    w_rounded = np.round(source_weights, 4)
    groups = defaultdict(list)
    for s, wr in zip(source_nodes.tolist(), w_rounded.tolist()):
        groups[wr].append(int(s))
    accum = {}
    tgt = [int(t) for t in target_nodes.tolist()]
    for ws_grp, srcs in groups.items():
        bc_grp = nx.edge_betweenness_centrality_subset(g, sources=srcs, targets=tgt, normalized=False,
                                                       weight="weight")
        for e, val in bc_grp.items():
            accum[e] = accum.get(e, 0.0) + float(ws_grp) * float(val)
    vals = np.zeros((len(edges),), dtype=float)
    for k, (i, j) in enumerate(edges):
        vals[k] = accum.get((int(i), int(j)), accum.get((int(j), int(i)), 0.0))
    if np.max(vals) > 0.0:
        vals = vals / np.max(vals)
    return vals


def path_count_mode(family):
    """The member length of the path count: L/A for every family ("area_scaled")."""
    return "area_scaled"
