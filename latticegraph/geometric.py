# -*- coding: utf-8 -*-
"""Consistent geometric stiffness of a 3D Euler-Bernoulli frame element under a unit axial force,
in global axes, for the Rayleigh-Ritz buckling estimate of the graph estimate (Przemieniecki 1968;
McGuire, Gallagher & Ziemian 2000). Bending in the local x-y plane uses DOFs
(v1, rz1, v2, rz2) = (1, 5, 7, 11), bending in x-z uses (w1, ry1, w2, ry2) = (2, 4, 8, 10):
    (N/L) [[ 6/5,  L/10, -6/5,  L/10],
           [ L/10, 2L^2/15, -L/10, -L^2/30],
           [-6/5, -L/10,  6/5, -L/10],
           [ L/10, -L^2/30, -L/10, 2L^2/15]]
with the signs of the rotation terms reversed in the x-z plane (the same matrix as fem.kg_local).
"""
from __future__ import annotations

import numpy as np


def kg_local_batch(N, L):
    N = np.asarray(N, float); L = np.asarray(L, float)
    a = N / L
    kg = np.zeros((len(N), 12, 12))
    B = np.array([[6 / 5, 1 / 10, -6 / 5, 1 / 10],
                  [1 / 10, 2 / 15, -1 / 10, -1 / 30],
                  [-6 / 5, -1 / 10, 6 / 5, -1 / 10],
                  [1 / 10, -1 / 30, -1 / 10, 2 / 15]])
    Lp = np.array([[0, 1, 0, 1], [1, 2, 1, 2], [0, 1, 0, 1], [1, 2, 1, 2]])
    for dofs, sgn in (((1, 5, 7, 11), np.array([1, 1, 1, 1])), ((2, 4, 8, 10), np.array([1, -1, 1, -1]))):
        S = np.outer(sgn, sgn)
        for i in range(4):
            for j in range(4):
                kg[:, dofs[i], dofs[j]] += a * (L ** Lp[i, j]) * B[i, j] * S[i, j]
    return kg


def to_global(T, kl):
    """T^T k T for a batch of 12 x 12 element matrices."""
    return np.matmul(np.transpose(T, (0, 2, 1)), np.matmul(kl, T))


def unit_kg_global(L, T):
    """Global geometric stiffness of every member under a unit axial force."""
    return to_global(T, kg_local_batch(np.ones(len(L)), L))
