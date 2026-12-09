# -*- coding: utf-8 -*-
"""Damaged states of a design: the FEM analysis of a damaged state and the graph estimate.

FEM analysis of a damaged state (fem_state): the damaged lattice is a new model (one assembly and decomposition, statics
of every load case, one frame buckling solution for each load case).

Graph estimate (GraphScan): one FEM analysis of the intact design (statics and frame buckling of every load case), then
for every damaged state the GT surrogate FEM on the damaged lattice (a new model) and
  stress  the surrogate member stress corrected by the difference between the FEM and the surrogate on the intact design,
          for the same member and load case. The correction is the larger of an additive and a multiplicative one
          (ratio limited to [1, 5]), as in corrections of a low-fidelity model (Chang et al. 1993; Eldred et al. 2004).
  tip     the surrogate tip deflection of the damaged lattice times the ratio of FEM to surrogate on the intact design.
  frame   the Rayleigh-Ritz estimate of frame buckling on the six lowest buckling modes of the intact design under each
          of the three load cases with the largest frame buckling load fraction, enriched with the six unknowns of the
          joints at the edge of the damage (ritz.RitzBuckling.estimate_local), from the surrogate member forces.
The surrogate carries a small grounding spring at every unknown (REG times the median axial stiffness EA/L), so that a
damaged state that leaves a mechanism of the pin-jointed graph still has a solution. The intact model of the
corrections carries the same springs. The largest ratio to a limit of a damaged state is the largest of
sigma / 250 MPa, the frame buckling load fraction / 0.67 and tip / 250 mm over the load cases, and a damaged state is
flagged for the FEM when its graph estimate exceeds 0.9.

With several beam elements per member (fem.set_elements_per_member) the FEM analyses and the Ritz basis use the refined
frame model and the surrogate stays as it is. The enrichment at the edge of the damage then holds the joints there with
the static shape of their members and two bowing shapes of each of these members (ritz.RitzBuckling).
"""
from __future__ import annotations

import time

import numpy as np

from .damage import local_mechanisms
from .fem import FrameModel
from .ritz import RitzBuckling
from .settings import BUCK_ALLOW, SIGMA_ALLOW, TIP_MAX
from .gt_surrogate_fem import GTSurrogateFEM

SA, BA, TA = SIGMA_ALLOW / 1e6, BUCK_ALLOW, 1e3 * TIP_MAX      # MPa, -, mm
REG = 1e-6
FLAG = 0.9
N_SEEDS = 3


def utilization(sig, asm, tip):
    """Largest ratio to a limit: stress (MPa), frame buckling load fraction, tip deflection (mm)."""
    return np.maximum.reduce([np.asarray(sig) / SA, np.asarray(asm) / BA, np.asarray(tip) / TA])


def fem_state(fm, keep, F):
    """FEM analysis of one damaged state: largest stress (MPa), frame buckling load fraction and
    tip deflection (mm) of every case."""
    rd, Nf, asm = fm.analyze_damaged(keep, F)
    sig = rd["vm"].max(axis=0) / 1e6
    tp = 1e3 * rd["tip"]
    return dict(sig=sig.tolist(), asm=asm.tolist(), tip=tp.tolist(), u=float(utilization(sig, asm, tp).max()))


class GraphScan:
    """The graph estimate of the damaged states of one design. The set-up makes the FEM analysis of the intact design,
    the Ritz basis, the surrogate and the corrections, and state() estimates one damaged state."""

    def __init__(self, nodes, edges, areas, root, tip, F, E, n_seeds=N_SEEDS):
        self.nodes, self.edges, self.areas = np.asarray(nodes, float), np.asarray(edges, int), np.asarray(areas, float)
        self.root, self.F = np.asarray(root, int), F
        fm = FrameModel(nodes, edges, areas, E, root, tip)
        rp = fm.recover(fm.solve(F))
        # FEM analysis of the intact design: frame buckling of every load case. The load cases with the
        # largest load fraction give the Ritz basis.
        self.asm_intact = np.array([fm.buckling_intact(rp["N"][:, k]) for k in range(F.shape[1])])
        self.seeds = [int(k) for k in np.argsort(-self.asm_intact)[:n_seeds]]
        self.rz = RitzBuckling(fm, [rp["N"][:, k] for k in self.seeds], n_modes=6)
        L = np.linalg.norm(self.nodes[self.edges[:, 1]] - self.nodes[self.edges[:, 0]], axis=1)
        reg = REG * float(np.median(E * self.areas / L))
        self.tm = GTSurrogateFEM(nodes, edges, areas, E, root, tip, reg=reg)
        rt = self.tm.recover(self.tm.solve(F))
        self.d_add = rp["vm"] - rt["sigma"]
        self.r_mul = np.clip(rp["vm"] / np.maximum(rt["sigma"], 1e-3 * rt["sigma"].max()), 1.0, 5.0)
        self.c_tip = rp["tip"] / rt["tip"]
        self.fm = fm
        self.intact = dict(sig=(rp["vm"].max(axis=0) / 1e6).tolist(), asm=self.asm_intact.tolist(),
                           tip=(1e3 * rp["tip"]).tolist())

    def state(self, keep, rings=1):
        keep = np.asarray(keep, bool)
        rm = np.where(~keep)[0]
        orph = self.fm.orphans(keep)
        U, BN = self.tm.solve_damaged(keep, self.F, extra_fixed=orph)
        sg, Ng = BN["sigma"], BN["N"]
        kk = keep[:, None]
        s_est = np.maximum(np.where(kk, sg + self.d_add, 0.0), np.where(kk, sg * self.r_mul, 0.0)).max(axis=0) / 1e6
        t_est = 1e3 * BN["tip"] * self.c_tip
        a_est = np.atleast_1d(self.rz.estimate_local(Ng, rm, exclude=orph, rings=rings))
        mech = local_mechanisms(self.nodes, self.edges, keep, rm, self.root, exclude=orph, adj=self.rz.adj)
        return dict(sig=s_est.tolist(), asm=a_est.tolist(), tip=t_est.tolist(),
                    u=float(utilization(s_est, a_est, t_est).max()), mech=mech)


def graph_scan(nodes, edges, areas, root, tip, F, keeps, E, rings=1):
    """The graph estimate of every damaged state in keeps: (results, total time, set-up time, the GraphScan)."""
    t0 = time.perf_counter()
    g = GraphScan(nodes, edges, areas, root, tip, F, E)
    t_setup = time.perf_counter() - t0
    out = [g.state(keep, rings=rings) for keep in keeps]
    return out, time.perf_counter() - t0, t_setup, g
