# -*- coding: utf-8 -*-
"""Damage models: the joint hit and the member fracture.

Joint hit at joint j: every joint within HIT_RADIUS (20 mm) of joint j is removed with every member
at it, only the part of the lattice connected to the root is kept, and joints other than the root
joints left with fewer than three members are peeled off, repeatedly. The load of every removed joint
is carried by the rest of the lattice (transfer_loads): it goes to the surviving joints that
were connected to it, with the same force and moment, as an MSC Nastran RBE3 element distributes the load
of its reference point. Member fracture: one member is removed.

local_mechanisms finds the joints at the edge of a damage whose remaining members span fewer than
three independent directions. tests/test_package.py checks the keep mask of every joint hit of the three
lattices against saved reference outputs.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from .settings import HIT_RADIUS


def _components(n, edges):
    if len(edges) == 0:
        return np.arange(n)
    A = sp.coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n))
    return connected_components(A, directed=False)[1]


def joint_hit(nodes, edges, root, j, radius=HIT_RADIUS, min_degree=3):
    """Keep mask (E,) of the members that survive a hit at joint j."""
    nodes = np.asarray(nodes, float); edges = np.asarray(edges, int)
    n = len(nodes)
    root = np.asarray(root, int)
    isroot = np.zeros(n, bool); isroot[root] = True
    alive = np.linalg.norm(nodes - nodes[int(j)], axis=1) > float(radius)
    # root-connected part
    e = edges[alive[edges[:, 0]] & alive[edges[:, 1]]]
    lab = _components(n, e)
    rlab = np.unique(lab[root[alive[root]]])
    alive &= np.isin(lab, rlab)
    # peel joints (not root joints) with fewer than min_degree members, repeatedly
    while True:
        e = edges[alive[edges[:, 0]] & alive[edges[:, 1]]]
        deg = np.bincount(e.ravel(), minlength=n)
        low = alive & ~isroot & (deg < min_degree)
        if not low.any():
            break
        alive &= ~low
    keep = alive[edges[:, 0]] & alive[edges[:, 1]]
    lab = _components(n, edges[keep])
    used = np.unique(edges[keep].ravel())
    if len(used) and len(np.unique(lab[used])) > 1:
        raise RuntimeError(f"joint hit at {j}: the damaged lattice is not connected")
    return keep


def removed_joints(nodes, edges, root, keep):
    """Joints that a damage removes: the joints no longer connected to the root through the kept members
    (a joint with no kept member included)."""
    from .fem import orphans
    return orphans(np.asarray(edges, int), len(nodes), root, np.asarray(keep, bool))


def _receivers(nodes, edges, alive, r, max_rings=4):
    """The surviving joints that take the load of the removed joint r: the joints connected to r by a member
    of the intact lattice that survive. When none survives, or the receivers lie on one line (they could not
    carry a moment about it), the next ring of joints of the intact lattice is added, up to max_rings."""
    n = len(nodes)
    adj = [[] for _ in range(n)]
    for a, b in edges:
        adj[a].append(b); adj[b].append(a)
    seen, ring, got = {r}, [r], []
    for _ in range(max_rings):
        nxt = sorted({b for a in ring for b in adj[a] if b not in seen})
        if not nxt:
            break
        seen.update(nxt)
        got += [b for b in nxt if alive[b]]
        ring = nxt
        if len(got) >= 3:
            d = nodes[got] - nodes[got].mean(axis=0)
            if np.linalg.matrix_rank(d, tol=1e-9 * max(1.0, np.abs(d).max())) >= 2:
                break
    return got


def transfer_loads(nodes, edges, root, keep, F, dpn=6):
    """Loads F (rows dpn per joint, then any rows of points inside the members, columns the load cases)
    with the load of every removed joint moved to its receivers (_receivers) with the same force and the
    same moment, the distribution of an MSC Nastran RBE3 element with equal weights: at receiver i, at
    d_i from the centroid of the receivers, f_i = f/m + (J^-1 M) x d_i with J = sum(|d_i|^2 I - d_i d_i^T)
    and M the moment of the load about the centroid. Returns F unchanged when the damage removes no joint."""
    nodes = np.asarray(nodes, float); edges = np.asarray(edges, int)
    gone = removed_joints(nodes, edges, root, keep)
    if len(gone) == 0:
        return F
    F = np.array(F, float, copy=True)
    one = F.ndim == 1
    Fm = F[:, None] if one else F
    n = len(nodes)
    alive = np.ones(n, bool); alive[gone] = False
    for r in gone:
        f = Fm[dpn * r:dpn * r + 3].copy()
        mom = Fm[dpn * r + 3:dpn * r + 6].copy() if dpn == 6 else np.zeros_like(f)
        if not np.any(f) and not np.any(mom):
            continue
        got = _receivers(nodes, edges, alive, int(r))
        if not got:
            raise RuntimeError(f"no surviving joint takes the load of joint {r}")
        x = nodes[got]; c = x.mean(axis=0); d = x - c; m = len(got)
        M = np.cross(nodes[r] - c, f.T).T + mom                       # 3 x cases
        J = sum(np.dot(di, di) * np.eye(3) - np.outer(di, di) for di in d)
        th = np.linalg.pinv(J) @ M                                    # 3 x cases
        for i, g in enumerate(got):
            Fm[dpn * g:dpn * g + 3] += f / m + np.cross(th.T, d[i]).T
        Fm[dpn * r:dpn * r + dpn] = 0.0
    return Fm[:, 0] if one else Fm


def loose_joints(nodes, edges, root, keep, gone=None, tol=1e-8):
    """Joints that take part in a mechanism of the damaged pin-jointed graph (Pellegrino & Calladine 1986): the joints
    that move in a displacement of the null space of the compatibility matrix, with the root joints and the removed
    joints held."""
    nodes = np.asarray(nodes, float); e = np.asarray(edges, int)[np.asarray(keep, bool)]
    gone = removed_joints(nodes, edges, root, keep) if gone is None else gone
    n = len(nodes)
    held = np.zeros(n, bool); held[np.asarray(root, int)] = True; held[np.asarray(gone, int)] = True
    held[np.setdiff1d(np.arange(n), np.unique(e.ravel()))] = True
    free = np.where(~held)[0]
    pos = -np.ones(n, int); pos[free] = np.arange(len(free))
    d = nodes[e[:, 1]] - nodes[e[:, 0]]
    d = d / np.linalg.norm(d, axis=1)[:, None]
    C = np.zeros((len(e), 3 * len(free)))
    for k, (i, j) in enumerate(e):
        if pos[i] >= 0:
            C[k, 3 * pos[i]:3 * pos[i] + 3] = -d[k]
        if pos[j] >= 0:
            C[k, 3 * pos[j]:3 * pos[j] + 3] = d[k]
    _, sv, Vt = np.linalg.svd(C, full_matrices=True)
    rank = int((sv > tol * sv[0]).sum())
    null = Vt[rank:]
    if len(null) == 0:
        return np.zeros(0, int)
    move = np.sqrt((null.reshape(len(null), len(free), 3) ** 2).sum(axis=(0, 2)))
    return free[move > 1e-6]


def tip_after_damage(nodes, edges, root, tip, keep, wing=None):
    """The joint where the tip deflection of a damaged lattice is read. This is the tip joint when it survives. When the
    damage removes the tip joint, it is the surviving joint nearest to the tip joint among the surviving joints at the
    same chordwise location (the same share of the local chord), or the nearest surviving joint when no joint at that
    chordwise location survives. A joint that the damage leaves free to move in the pin-jointed graph (local_mechanisms)
    (loose_joints, and not already free in the intact graph) is passed over, so that the frame FEM and the GT surrogate
    FEM read the deflection at the same joint."""
    gone = removed_joints(nodes, edges, root, keep)
    if int(tip) not in set(int(g) for g in gone):
        return int(tip)
    from .wing import planform_xle_and_chord, wingbox
    nodes = np.asarray(nodes, float); edges = np.asarray(edges, int); keep = np.asarray(keep, bool)
    alive = np.ones(len(nodes), bool); alive[gone] = False
    alive[np.setdiff1d(np.arange(len(nodes)), np.unique(edges[keep].ravel()))] = False
    loose = np.setdiff1d(loose_joints(nodes, edges, root, keep, gone),                 # left loose by the damage
                         loose_joints(nodes, edges, root, np.ones(len(edges), bool), np.zeros(0, int)))
    alive[loose] = False
    x_le, chord = planform_xle_and_chord(nodes[:, 1], wing or wingbox())
    share = (nodes[:, 0] - x_le) / chord
    same = alive & (np.abs(share - share[int(tip)]) < 1e-6)
    cand = np.where(same if same.any() else alive)[0]
    return int(cand[np.argmin(np.linalg.norm(nodes[cand] - nodes[int(tip)], axis=1))])


def member_fracture(n_edges, e):
    keep = np.ones(int(n_edges), bool)
    keep[int(e)] = False
    return keep


def local_mechanisms(nodes, edges, keep, removed, root, exclude=None, tol=1e-3, adj=None):
    """Joints at the edge of the damage whose remaining members span fewer than three independent
    directions: infinitesimal mechanisms of the pin-jointed graph (Pellegrino & Calladine 1986).
    Root joints and the joints in `exclude` (cut off and clamped) are skipped. A sufficient, not
    necessary, test for a mechanism."""
    skip = set(np.asarray(root).tolist()) | (set() if exclude is None else set(np.asarray(exclude).tolist()))
    ends = np.unique(edges[removed].ravel())
    out = []
    for v in ends:
        if int(v) in skip:
            continue
        es = (np.where(keep & ((edges[:, 0] == v) | (edges[:, 1] == v)))[0] if adj is None
              else np.array([e for e in adj[int(v)] if keep[e]], dtype=int))
        if len(es) == 0:
            continue
        d = nodes[edges[es, 1]] - nodes[edges[es, 0]]
        d = d / np.linalg.norm(d, axis=1)[:, None]
        if len(es) < 3:
            out.append(int(v)); continue
        sv = np.linalg.svd(d, compute_uv=False)
        if sv[-1] < tol * sv[0]:
            out.append(int(v))
    return out
