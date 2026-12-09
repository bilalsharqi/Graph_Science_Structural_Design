# -*- coding: utf-8 -*-
"""Lattices laid out by the current.

The current through the spanwise interval j of width dy_j, from the per-member demand d_e (the
current of every case on the baseline lattice with uniform areas, normalized by its largest value,
the largest over the cases), d_j = (1/dy_j) sum_e d_e l_ej with l_ej the length of member e
projected on the span within the interval. The cells per unit span follow max(d_j, d_max / 4), so no
cell is more than four times wider than another: the square and graded hexagonal lattices apply the
profile to their bays, the Voronoi lattice to its seed density. The maximum flow from every joint to
the root counts the paths to the root that share no member (Ford & Fulkerson 1956).
"""
from __future__ import annotations

import numpy as np

from .design import demand
from .lattices import build, parameters
from .settings import A_INIT, E_MOD
from .wing import supports


def spanwise_flow_profile(nodes, edges, d, n_bays):
    """The current through each spanwise interval: sum_e d_e (spanwise extent of e inside the
    interval) / interval width."""
    y0 = np.minimum(nodes[edges[:, 0], 1], nodes[edges[:, 1], 1])
    y1 = np.maximum(nodes[edges[:, 0], 1], nodes[edges[:, 1], 1])
    span = float(nodes[:, 1].max())
    dy = span / n_bays
    rho = np.zeros(n_bays, dtype=float)
    for b in range(n_bays):
        lo, hi = b * dy, (b + 1) * dy
        overlap = np.clip(np.minimum(y1, hi) - np.maximum(y0, lo), 0.0, None)
        rho[b] = float(np.sum(d * overlap)) / dy
    return rho


def span_weights_from_demand(rho, contrast_cap=4.0):
    """Bay-size weights 1 / max(rho, rho_max / cap), normalized by the smallest."""
    rho = np.asarray(rho, dtype=float).reshape(-1)
    peak = float(np.max(rho))
    if peak <= 0.0:
        return np.ones_like(rho)
    floor = peak / float(contrast_cap)
    w = 1.0 / np.maximum(rho, floor)
    return w / w.min()


def min_root_disjoint_paths_per_station(nodes, edges, root_tol=1e-9):
    """For every spanwise station (unique y), the smallest number over its joints of paths to the
    root that share no member (all root joints merged into one source; maximum flow with unit
    capacities)."""
    import networkx as nx
    g = nx.Graph()
    g.add_nodes_from(range(len(nodes)))
    g.add_edges_from((int(a), int(b)) for a, b in edges)
    root_nodes = np.where(nodes[:, 1] <= root_tol)[0]
    SRC = -1
    for r in root_nodes:
        g.add_edge(SRC, int(r))
    cap = {e: (len(nodes) if SRC in e else 1) for e in g.edges}
    nx.set_edge_attributes(g, cap, "capacity")
    out = {}
    for y in np.unique(np.round(nodes[:, 1], 9)):
        if y <= root_tol:
            continue
        station = np.where(np.isclose(nodes[:, 1], y, atol=1e-9))[0]
        k_min = min(nx.maximum_flow_value(g, SRC, int(n), capacity="capacity") for n in station)
        out[float(y)] = int(k_min)
    return out


def generate(family, loads, cap=4.0, baseline=None):
    """The lattice of the family laid out by the current of the load cases. loads(nodes) returns the
    (6-DOF) load matrix of the cases on a lattice. baseline: the (nodes, edges) of the baseline lattice
    whose current gives the load profile (by default the baseline lattice is built). Returns
    dict(nodes, edges, root, tip, profile, rho, cell, k_paths, demand, baseline)."""
    n0, e0 = build(family) if baseline is None else baseline
    F0 = loads(n0)
    d = demand(n0, e0, F0, E_MOD, area=A_INIT)
    if family in ("square", "graded_hex"):
        rho = spanwise_flow_profile(n0, e0, d, int(parameters(family)["ny"]))
        wgt = span_weights_from_demand(rho, contrast_cap=cap)
        prof = {"span_weight_profile": [float(x) for x in wgt]}
        cell = wgt / wgt.min()
    else:
        rho = spanwise_flow_profile(n0, e0, d, 12)
        dens = np.maximum(rho, float(rho.max()) / cap)
        prof = {"span_density_profile": [float(x) for x in dens]}
        cell = (1.0 / dens) / (1.0 / dens).min()
    ng, eg = build(family, **prof)
    root, tip = supports(ng)
    kp = int(min(min_root_disjoint_paths_per_station(ng, eg).values()))
    return dict(nodes=ng, edges=eg, root=root, tip=tip, profile=prof, rho=np.asarray(rho, float),
                cell=np.asarray(cell, float), k_paths=kp, demand=d, baseline=(n0, e0))
