# -*- coding: utf-8 -*-
"""The graph-theoretic (GT) surrogate FEM: the lattice as a pin-jointed graph, three displacements
per joint, K = C^T diag(EA/L) C with C the compatibility matrix (the direction cosines of each
member at its two joints), a Laplacian with 3 x 3 blocks. Each member carries only an axial force.
One symmetric sparse factorization per structure for all its load cases (the factorization of
fem.py), every damaged lattice a new model, joints cut off from the root clamped.

The formulation is the mechanical response of Ortiz-Tavarez, Stephenson & Mao (arXiv:2508.04616,
2025), D = Q K C, implemented by the same group in the ResponseGT software
(github.com/owuordickson/response-gt, GPL-3.0). This package does not use that software. The
code below is an independent implementation, with the member areas as variables, the 3D lattice,
many load cases on one factorization, member stresses and member buckling, and damaged lattices
as new models. tests/test_package.py checks it against saved reference outputs.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse import coo_matrix

from .fem import Decomposition


def compatibility_matrix(nodes, edges):
    """C (E x 3N): elongation of every member from the joint displacements, and the lengths."""
    nodes = np.asarray(nodes, dtype=float)
    edges = np.asarray(edges, dtype=int)
    n_nodes = nodes.shape[0]
    n_edges = edges.shape[0]
    d = nodes[edges[:, 1]] - nodes[edges[:, 0]]
    lengths = np.linalg.norm(d, axis=1)
    dirs = d / lengths[:, None]
    e_idx = np.arange(n_edges)
    ii, jj = edges[:, 0], edges[:, 1]
    rows = np.tile(e_idx, 6)
    cols = np.concatenate([3 * ii, 3 * ii + 1, 3 * ii + 2, 3 * jj, 3 * jj + 1, 3 * jj + 2])
    data = np.concatenate([-dirs[:, 0], -dirs[:, 1], -dirs[:, 2],
                           +dirs[:, 0], +dirs[:, 1], +dirs[:, 2]])
    B = coo_matrix((data, (rows, cols)), shape=(n_edges, 3 * n_nodes)).tocsr()
    return B, lengths


class GTSurrogateFEM:
    def __init__(self, nodes, edges, areas, E, root_nodes, tip_node, reg=0.0, extra_fixed=None, _B=None, _L=None):
        self.nodes = np.asarray(nodes, float); self.edges = np.asarray(edges, int)
        self.areas = np.asarray(areas, float).ravel(); self.E = float(E)
        self.n = len(self.nodes)
        if _B is None:
            B, L = compatibility_matrix(self.nodes, self.edges)
        else:
            B, L = _B, _L
        self.B = sp.csr_matrix(B); self.L = np.asarray(L, float)
        self.k = self.E * self.areas / self.L
        K = (self.B.T @ sp.diags(self.k) @ self.B).tocsr()
        self.reg = float(reg)
        if reg > 0:
            K = K + reg * sp.eye(3 * self.n, format="csr")
        self.K = K
        self.root = np.asarray(root_nodes, int)
        fx = self.root if extra_fixed is None else np.unique(np.r_[self.root, np.asarray(extra_fixed, int)])
        self.fixed = np.unique(np.r_[3 * fx, 3 * fx + 1, 3 * fx + 2]).astype(int)
        self.free = np.setdiff1d(np.arange(3 * self.n), self.fixed)
        self.Kff = K[self.free][:, self.free].tocsr()
        self.lu = Decomposition(self.Kff)
        self.tip = int(tip_node)
        self.pos = -np.ones(3 * self.n, dtype=int); self.pos[self.free] = np.arange(len(self.free))

    @property
    def Bf(self):
        """Compatibility matrix on the free DOFs (for the mechanism count)."""
        return self.B[:, self.free].tocsr()

    def damaged(self, keep, extra_fixed=None):
        """New model of the lattice with members ~keep removed (same regularization, cut-off
        joints in extra_fixed clamped)."""
        keep = np.asarray(keep, bool)
        from .damage import tip_after_damage                # the tip deflection, when the damage removes the tip joint
        return GTSurrogateFEM(self.nodes, self.edges[keep], self.areas[keep], self.E, self.root,
                              tip_after_damage(self.nodes, self.edges, self.root, self.tip, keep),
                              reg=self.reg, extra_fixed=extra_fixed)

    def solve_damaged(self, keep, F, extra_fixed=None):
        """Statics of the lattice with members ~keep removed, as a new model. Returns (U, recover
        dict over all members, removed members zero)."""
        keep = np.asarray(keep, bool)
        from .damage import transfer_loads                  # the rest of the lattice carries the loads of removed joints
        F = np.asarray(F, float)
        F = transfer_loads(self.nodes, self.edges, self.root, keep, F, dpn=6 if F.shape[0] == 6 * self.n else 3)
        U = self.damaged(keep, extra_fixed).solve(F)
        r = self.recover(U, keep=keep)
        from .damage import tip_after_damage                # the tip deflection, when the damage removes the tip joint
        t = tip_after_damage(self.nodes, self.edges, self.root, self.tip, keep)
        if t != self.tip:
            r["tip"] = np.linalg.norm(U[3 * t:3 * t + 3], axis=0)
        return U, r

    @staticmethod
    def f3(F6_or_3, n):
        F = np.asarray(F6_or_3, float)
        if F.shape[0] == 6 * n:
            F = F.reshape(n, 6, -1)[:, :3].reshape(3 * n, -1) if F.ndim == 2 else F.reshape(n, 6)[:, :3].ravel()
        return F

    def solve(self, F):
        F = self.f3(F, self.n); Fm = F[:, None] if F.ndim == 1 else F
        U = np.zeros((3 * self.n, Fm.shape[1]))
        U[self.free] = self.lu.solve(np.ascontiguousarray(Fm[self.free]))
        return U

    def recover(self, U, areas=None, keep=None):
        areas = self.areas if areas is None else areas
        ext = self.B @ U
        N = (self.E * areas / self.L)[:, None] * ext
        if keep is not None:
            N = N * keep[:, None]
        s = np.abs(N) / areas[:, None]
        I = areas ** 2 / (4 * np.pi)
        Pcr = np.pi ** 2 * self.E * I / self.L ** 2
        ub = np.where(N < 0, np.abs(N) / Pcr[:, None], 0.0)
        tip = np.linalg.norm(U[3 * self.tip:3 * self.tip + 3], axis=0)
        return dict(sigma=s, N=N, ub=ub, tip=tip)


def mechanisms(nodes, edges, root, tip=0):
    """Number of mechanisms of the pin-jointed graph with the root clamped (Pellegrino &
    Calladine 1986): free DOFs minus the rank of the compatibility matrix."""
    tm = GTSurrogateFEM(nodes, edges, np.full(len(edges), 1e-4), 1.0, root, tip)
    return int(len(tm.free) - np.linalg.matrix_rank(tm.Bf.toarray()))
