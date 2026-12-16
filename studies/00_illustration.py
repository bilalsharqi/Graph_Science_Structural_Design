# -*- coding: utf-8 -*-
"""The numbers behind the illustrations of Fig. 1.

(a) A cell of four joints and five members, with its graph Laplacian and the effective resistance between the ends
    of its diagonal.
(b) A flat panel of 7 by 4 joints with equal member areas as an electrical network. The current is fed in with an
    elliptic lift and leaves at the root. The current after the hit of one joint, and the change of the resistance.
(c) The three models of the square lattice, with the number of unknowns and of nonzero matrix entries of the
    electrical network (graph Laplacian), of the GT surrogate FEM and of the frame FEM.

Writes results/00_illustration/illustration.json.
Usage: python3 studies/00_illustration.py"""
from common import *  # noqa: F401,F403
import scipy.sparse as sp

# ---- (a) the cell
cn = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
ce = np.array([[0, 1], [1, 2], [2, 3], [3, 0], [0, 2]])
Lc = np.zeros((4, 4))
for i, j in ce:
    Lc[i, i] += 1; Lc[j, j] += 1; Lc[i, j] -= 1; Lc[j, i] -= 1
Lp = np.linalg.pinv(Lc)
R02 = float(Lp[0, 0] + Lp[2, 2] - 2 * Lp[0, 2])

# ---- (b) the flat panel
NS, NC, H = 7, 4, 0.25
pn = np.array([[H * c, H * s, 0.0] for s in range(NS) for c in range(NC)])
pe, kind = [], []
for s in range(NS - 1):
    for c in range(NC):
        pe.append((NC * s + c, NC * (s + 1) + c)); kind.append("span")
for s in range(NS):
    for c in range(NC - 1):
        pe.append((NC * s + c, NC * s + c + 1)); kind.append("chord")
for s in range(NS - 1):
    a = NC * s
    pairs = [(a + 1, a + 4), (a + 1, a + 6), (a + 3, a + 6)] if s % 2 == 0 else [(a, a + 5), (a + 2, a + 5), (a + 2, a + 7)]
    for p in pairs:
        pe.append(p); kind.append("diag")
pe = np.array(pe)
root = np.arange(NC)
span = H * (NS - 1)
w = np.sqrt(np.clip(1 - (pn[:, 1] / span) ** 2, 0, None)); w[root] = 0.0
w = w / w.sum()                                       # elliptic lift, total 1
ap = np.full(len(pe), 1.0)
HIT = NC * 3 + 1                                      # the joint at the middle station, second line
keep = ~((pe[:, 0] == HIT) | (pe[:, 1] == HIT))


def panel_current(keep_):
    """Member currents (0 for removed members), electrodes at removed or cut-off joints open."""
    f = np.where(NW.cut_off(pn, pe, keep_, root), 0.0, w)
    g = ap / np.linalg.norm(pn[pe[:, 1]] - pn[pe[:, 0]], axis=1)
    e = pe[keep_]; gk = g[keep_]
    n = len(pn)
    Lm = sp.coo_matrix((np.r_[gk, gk, -gk, -gk], (np.r_[e[:, 0], e[:, 1], e[:, 0], e[:, 1]],
                                                  np.r_[e[:, 0], e[:, 1], e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
    con = ~NW.cut_off(pn, pe, keep_, root)
    free = np.where(con & ~np.isin(np.arange(n), root))[0]
    v = np.zeros(n)
    v[free] = sp.linalg.spsolve(Lm[free][:, free].tocsc(), f[free])
    i = np.where(keep_, g * (v[pe[:, 0]] - v[pe[:, 1]]), 0.0)
    return i


I0 = panel_current(np.ones(len(pe), bool))
I1 = panel_current(keep)
dR = float(NW.resistance_change(pn, pe, ap, root, w, keep))

# ---- (c) the three models of the square lattice
n, e, areas, rt, tip = reference("square")
free = np.setdiff1d(np.arange(len(n)), rt)
g = areas / np.linalg.norm(n[e[:, 1]] - n[e[:, 0]], axis=1)
Lap = sp.coo_matrix((np.r_[g, g, -g, -g], (np.r_[e[:, 0], e[:, 1], e[:, 0], e[:, 1]], np.r_[e[:, 0], e[:, 1], e[:, 1], e[:, 0]])),
                    shape=(len(n), len(n))).tocsr()[free][:, free]
tm = SU.GTSurrogateFEM(n, e, areas, E, rt, tip)
fm = FE.FrameModel(n, e, areas, E, rt, tip)


def nnz(A):
    A = sp.csr_matrix(A).copy(); A.data[np.abs(A.data) <= 1e-12 * np.abs(A.data).max()] = 0.0; A.eliminate_zeros()
    return int(A.nnz)


models = dict(network=dict(unknowns=int(Lap.shape[0]), nnz=nnz(Lap)),
              surrogate=dict(unknowns=int(tm.Kff.shape[0]), nnz=nnz(tm.Kff)),
              frame=dict(unknowns=int(fm.Kff.shape[0]), nnz=nnz(fm.Kff)))
save("00_illustration", "illustration",
     dict(cell=dict(nodes=cn.tolist(), edges=ce.tolist(), L=Lc.tolist(), R_diagonal=R02),
          panel=dict(nodes=pn.tolist(), edges=pe.tolist(), kind=kind, root=root.tolist(), weights=w.tolist(), hit=HIT,
                     I_intact=I0.tolist(), I_hit=I1.tolist(), dR_pct=dR),
          models=dict(lattice="square", joints=len(n), members=len(e), root=len(rt), **models)),
     __file__)
print("cell R diagonal %.3f | panel %d joints %d members, hit %d, dR %.2f %% | square lattice" % (R02, len(pn), len(pe), HIT, dR), models)
