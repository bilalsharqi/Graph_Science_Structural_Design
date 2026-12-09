# -*- coding: utf-8 -*-
"""Rayleigh-Ritz estimate of the frame buckling load fraction for many load
cases and damaged states from a few FEM buckling solves.

The linear buckling problem of the paper, (K + lambda K_G(N)) phi = 0, is
written as -K_G phi = gamma K phi with gamma = 1 / lambda; the frame buckling
load fraction is u = gamma_max. K_G is linear in the member forces N, so with
a fixed basis Phi (the buckling modes of a few seed cases, K-orthonormal),
      Phi^T (-K_G(N)) Phi = - sum_e N_e G_e,   G_e = Phi_e^T kg_e(N_e = 1) Phi_e,
and every further case costs one small (m x m) eigenproblem. Removing members
subtracts their projected stiffness Phi_e^T k_e Phi_e (their forces are zero).
By the Rayleigh-Ritz principle the estimate never exceeds the exact value for
the same member forces (Bathe, Finite Element Procedures, Ch. 10-11); with
forces from another model (the GT surrogate FEM) it is an estimate, not a bound. How well
it ranks cases and states is measured against the exact solves.

With the refined frame model (every member split into m elements, fem.set_elements_per_member)
the basis is the modes of the refined model, and every member is described in the coordinates of
component mode synthesis (Craig & Bampton 1968): the twelve unknowns of its two joints, the interior
points following the static shape of the member under them (constraint modes, the cubic shape of
the one-element model), and its own bowing between the joints with the joints held (the leading
modes of the member alone under compression, `bubbles` of them, in the two planes). All elements
of a member carry the force of the member, so the projected matrices add up per member. The local
enrichment of a damaged state takes the joints at the edge of the damage in these coordinates and
the bowing shapes of the members at those joints.
"""
from __future__ import annotations

import numpy as np

from . import geometric as GM


def _gen_eig_max(A, B):
    """Largest eigenvalue of A_k x = g B x for a stack A (K,m,m), one SPD B."""
    Lc = np.linalg.cholesky(0.5 * (B + B.T))
    Li = np.linalg.inv(Lc)
    C = np.matmul(np.matmul(Li, 0.5 * (A + np.transpose(A, (0, 2, 1)))), Li.T)
    return np.linalg.eigvalsh(C)[:, -1]


class RitzBuckling:
    def __init__(self, fm, seed_forces=None, n_modes=6, basis=None, bubbles=2, split=None):
        """fm: FrameModel; seed_forces: list of signed member-force vectors (FEM),
        whose buckling modes form the basis; or basis: given vectors on the free
        DOFs of fm (e.g. the modes of the previous design, recycled).
        With the refined model (fm.m > 1): bubbles, the bowing shapes of every member (even, the
        two planes alike). split forces the member coordinates with fm.m = 1 (a check: with
        bubbles=0 they give the estimates of the one-element code)."""
        self.fm = fm
        self.split = (fm.m > 1) if split is None else bool(split)
        Kff = fm.Kff
        if basis is None:
            Phi = np.column_stack([fm.buckling_intact(N, modes=True, k=n_modes)[1] for N in seed_forces])
        else:
            Phi = np.asarray(basis, float)
        Kr = Phi.T @ (Kff @ Phi)
        w, Q = np.linalg.eigh(0.5 * (Kr + Kr.T))
        keep = w > 1e-10 * w.max()
        Phi = Phi @ (Q[:, keep] / np.sqrt(w[keep]))                 # K-orthonormal
        self.m = Phi.shape[1]
        full = np.zeros((fm.ndof, self.m)); full[fm.free] = Phi
        self.adj = [[] for _ in range(fm.n)]
        for e, (i, j) in enumerate(fm.edges):
            self.adj[i].append(e); self.adj[j].append(e)
        self.isfree = np.zeros(fm.ndof, bool); self.isfree[fm.free] = True
        self.I = np.eye(self.m)
        if self.split:
            self._setup_split(full, int(bubbles))
            return
        Pe = full[fm.didx]                                            # (E,12,m)
        PeT = np.transpose(Pe, (0, 2, 1))
        kg1g = fm.kg1g
        self.kgPe = np.matmul(kg1g, Pe)                               # (E,12,m)
        self.kPe = np.matmul(fm.kglob, Pe)                            # (E,12,m)
        self.G = np.matmul(PeT, self.kgPe)                            # (E,m,m)
        self.S = np.matmul(PeT, self.kPe)                             # (E,m,m)
        self.Gflat = self.G.reshape(len(fm.edges), -1)
        self.kg1g = kg1g
        self.KPhi = fm.K @ full                                       # (ndof,m)

    def _setup_split(self, full, q):
        """Member coordinates (see the module note): per member the stiffness and the unit
        geometric stiffness of its elements on its own unknowns (joints first, then the interior
        points), the constraint modes H and the q bowing modes, the matrices in the member
        coordinates (Kc, Kgc) and their coupling with the basis (KcP, KgcP), and the projected
        matrices of the basis per member (S, G)."""
        fm = self.fm
        if q % 2:
            raise ValueError("bubbles: an even number (the two planes alike)")
        me = fm.m
        n_m = len(fm.edges)
        chain = fm.chain if me > 1 else fm.edges
        order = np.concatenate([chain[:, [0, me]], chain[:, 1:me]], axis=1)          # (E, m+1) points
        sd = (6 * order[:, :, None] + np.arange(6)[None, None, :]).reshape(n_m, -1)   # unknowns per member
        nd = sd.shape[1]
        blk = np.r_[0, np.arange(2, me + 1), 1]                                       # chain position -> block
        Ks = np.zeros((n_m, nd, nd)); Kgs = np.zeros((n_m, nd, nd))
        kg = fm.kglob.reshape(n_m, me, 12, 12); g1 = fm.kg1g.reshape(n_m, me, 12, 12)
        for k in range(me):
            li = np.r_[6 * blk[k] + np.arange(6), 6 * blk[k + 1] + np.arange(6)]
            Ks[:, li[:, None], li[None, :]] += kg[:, k]
            Kgs[:, li[:, None], li[None, :]] += g1[:, k]
        nc = 12 + q
        Psi = np.zeros((n_m, nd, nc))
        Psi[:, :12, :12] = np.eye(12)
        self.gamma = np.zeros((n_m, q))
        if nd > 12:
            Kii, Kib = Ks[:, 12:, 12:], Ks[:, 12:, :12]
            Psi[:, 12:, :12] = -np.linalg.solve(Kii, Kib)                          # constraint modes
            if q:
                Li = np.linalg.inv(np.linalg.cholesky(Kii))
                C = np.matmul(np.matmul(Li, Kgs[:, 12:, 12:]), np.transpose(Li, (0, 2, 1)))
                g, Y = np.linalg.eigh(0.5 * (C + np.transpose(C, (0, 2, 1))))
                Psi[:, 12:, 12:] = np.matmul(np.transpose(Li, (0, 2, 1)), Y[:, :, -q:])   # K-normalized bowing modes
                self.gamma = g[:, -q:]
        elif q:
            raise ValueError("bowing shapes need interior points (fm.m > 1)")
        PsiT = np.transpose(Psi, (0, 2, 1))
        self.Kc = np.matmul(PsiT, np.matmul(Ks, Psi))                                 # (E, nc, nc)
        self.Kgc = np.matmul(PsiT, np.matmul(Kgs, Psi))
        Ph = full[sd]                                                                 # (E, nd, m)
        KsPh, KgsPh = np.matmul(Ks, Ph), np.matmul(Kgs, Ph)
        PhT = np.transpose(Ph, (0, 2, 1))
        self.S = np.matmul(PhT, KsPh)                                                 # (E, m, m)
        self.G = np.matmul(PhT, KgsPh)
        self.Gflat = self.G.reshape(n_m, -1)
        self.KcP = np.matmul(PsiT, KsPh)                                              # (E, nc, m)
        self.KgcP = np.matmul(PsiT, KgsPh)
        self.q, self.nc = q, nc

    def estimate(self, N, removed=None):
        """N: (E,) or (E,K) signed member forces -> buckling load fraction estimate(s)."""
        N = np.asarray(N, float)
        one = N.ndim == 1
        Nm = N[:, None] if one else N
        Kr = self.I.copy()
        if removed is not None and len(removed):
            Kr = Kr - self.S[np.asarray(removed)].sum(axis=0)
        A = -(Nm.T @ self.Gflat).reshape(-1, self.m, self.m)
        try:
            out = np.maximum(_gen_eig_max(A, Kr), 0.0)
        except np.linalg.LinAlgError:
            out = np.full(Nm.shape[1], np.inf)
        return out[0] if one else out

    def local_dofs(self, removed, local_nodes=None, exclude=None, rings=1):
        fm = self.fm
        rm = np.asarray(removed, int)
        rmset = set(rm.tolist())
        if local_nodes is None:
            local_nodes = set(np.unique(fm.edges[rm].ravel()).tolist())
            for _ in range(rings - 1):
                grow = set()
                for v in local_nodes:
                    for e in self.adj[v]:
                        if e not in rmset:
                            grow |= {int(fm.edges[e, 0]), int(fm.edges[e, 1])}
                local_nodes |= grow
            local_nodes = np.array(sorted(local_nodes), dtype=int)
        ex = set(fm.root.tolist()) | (set() if exclude is None else set(np.asarray(exclude, int).tolist()))
        loc = [int(v) for v in local_nodes if int(v) not in ex and any(e not in rmset for e in self.adj[int(v)])]
        b = np.array([6 * v + k for v in loc for k in range(6) if self.isfree[6 * v + k]], dtype=int)
        return loc, b, rmset

    def estimate_local(self, N, removed, local_nodes=None, exclude=None, rings=1):
        """Estimate with the basis enriched by the six DOFs of every joint at the
        ends of the removed members (rings=1), and of their neighbours as well
        (rings=2): a mixed basis of global modes and local joint DOFs, which
        describes the structure away from the damage with the modes and any
        local mode at its edge with the joint DOFs (compare component mode
        synthesis, Craig & Bampton 1968). Any subspace gives a Rayleigh-Ritz
        estimate, so the bound of estimate() holds for the same forces."""
        if self.split:
            return self._estimate_local_split(N, removed, local_nodes, exclude, rings)
        fm = self.fm
        N = np.asarray(N, float); one = N.ndim == 1
        Nm = N[:, None] if one else N
        rm = np.asarray(removed, int)
        loc, b, rmset = self.local_dofs(rm, local_nodes, exclude, rings)
        if b.size == 0:
            return self.estimate(N, removed=rm)
        nb, m = len(b), self.m
        posb = -np.ones(fm.ndof, dtype=int); posb[b] = np.arange(nb)
        # damaged stiffness blocks: intact blocks minus the removed members
        Kpp = self.I - (self.S[rm].sum(axis=0) if len(rm) else 0.0)
        Kbp = self.KPhi[b].copy()
        Kbb = fm.K[b][:, b].toarray()
        if len(rm):
            pr = posb[fm.didx[rm]]                                       # (r,12)
            ok = pr >= 0
            np.add.at(Kbp, pr[ok], -self.kPe[rm][ok])
            okk = ok[:, :, None] & ok[:, None, :]
            ri = np.broadcast_to(pr[:, :, None], okk.shape)[okk]; ci = np.broadcast_to(pr[:, None, :], okk.shape)[okk]
            np.add.at(Kbb, (ri, ci), -fm.kglob[rm][okk])
        Kred = np.block([[Kpp, Kbp.T], [Kbp, Kbb]])
        w, Q = np.linalg.eigh(0.5 * (Kred + Kred.T))
        ok = w > 1e-10 * w.max()
        T = Q[:, ok] / np.sqrt(w[ok])                                   # Kred-orthonormal
        # geometric stiffness blocks of the elements touching the local joints,
        # as linear maps of their forces (stacked), then all cases at once
        el = np.array(sorted({e for v in loc for e in self.adj[v] if e not in rmset}), dtype=int)
        pe = posb[fm.didx[el]]                                           # (n_el,12)
        ok = pe >= 0
        ei = np.broadcast_to(np.arange(len(el))[:, None], pe.shape)
        Pbp = np.zeros((len(el), nb, m)); Pbb = np.zeros((len(el), nb, nb))
        np.add.at(Pbp, (ei[ok], pe[ok]), self.kgPe[el][ok])
        okk = ok[:, :, None] & ok[:, None, :]
        e3 = np.broadcast_to(np.arange(len(el))[:, None, None], okk.shape)[okk]
        ri = np.broadcast_to(pe[:, :, None], okk.shape)[okk]; ci = np.broadcast_to(pe[:, None, :], okk.shape)[okk]
        np.add.at(Pbb, (e3, ri, ci), self.kg1g[el][okk])
        K = Nm.shape[1]
        Gpp = (Nm.T @ self.Gflat).reshape(K, m, m)
        Ne = Nm[el].T                                                    # (K, n_el)
        Gbp = (Ne @ Pbp.reshape(len(el), -1)).reshape(K, nb, m)
        Gbb = (Ne @ Pbb.reshape(len(el), -1)).reshape(K, nb, nb)
        top = np.concatenate([Gpp, np.transpose(Gbp, (0, 2, 1))], axis=2)
        bot = np.concatenate([Gbp, Gbb], axis=2)
        Gred = np.concatenate([top, bot], axis=1)                        # (K, m+nb, m+nb)
        A = -np.matmul(np.matmul(T.T, 0.5 * (Gred + np.transpose(Gred, (0, 2, 1)))), T)
        g = np.linalg.eigvalsh(0.5 * (A + np.transpose(A, (0, 2, 1))))[:, -1]
        out = np.maximum(g, 0.0)
        return out[0] if one else out

    def _estimate_local_split(self, N, removed, local_nodes=None, exclude=None, rings=1):
        """estimate_local() in the member coordinates: the six unknowns of every joint at the edge of
        the damage, the members at these joints following them with their constraint modes, and
        the bowing shapes of these members."""
        fm = self.fm
        N = np.asarray(N, float); one = N.ndim == 1
        Nm = N[:, None] if one else N
        rm = np.asarray(removed, int)
        loc, b, rmset = self.local_dofs(rm, local_nodes, exclude, rings)
        if b.size == 0:
            return self.estimate(N, removed=rm)
        m, q, nc = self.m, self.q, self.nc
        nj = len(b)
        posb = -np.ones(fm.ndof, dtype=int); posb[b] = np.arange(nj)
        ls = np.array(sorted({e for v in loc for e in self.adj[v] if e not in rmset}), dtype=int)
        nl = len(ls)
        ends = fm.edges[ls]
        P = -np.ones((nl, nc), dtype=int)                                # local position of each member coordinate
        P[:, :6] = posb[6 * ends[:, :1] + np.arange(6)[None, :]]
        P[:, 6:12] = posb[6 * ends[:, 1:2] + np.arange(6)[None, :]]
        P[:, 12:] = nj + q * np.arange(nl)[:, None] + np.arange(q)[None, :]
        nb = nj + q * nl
        ok = P >= 0
        okk = ok[:, :, None] & ok[:, None, :]
        ri = np.broadcast_to(P[:, :, None], okk.shape)[okk]; ci = np.broadcast_to(P[:, None, :], okk.shape)[okk]
        # damaged stiffness: the basis without the removed members, the local block from the kept
        # members at the edge joints
        Kpp = self.I - (self.S[rm].sum(axis=0) if len(rm) else 0.0)
        Kbp = np.zeros((nb, m)); Kbb = np.zeros((nb, nb))
        np.add.at(Kbp, P[ok], self.KcP[ls][ok])
        np.add.at(Kbb, (ri, ci), self.Kc[ls][okk])
        Kred = np.block([[Kpp, Kbp.T], [Kbp, Kbb]])
        w, Q = np.linalg.eigh(0.5 * (Kred + Kred.T))
        keep = w > 1e-10 * w.max()
        T = Q[:, keep] / np.sqrt(w[keep])                               # Kred-orthonormal
        # geometric blocks of the local members as linear maps of their forces, then all cases
        li = np.broadcast_to(np.arange(nl)[:, None], P.shape)
        Pbp = np.zeros((nl, nb, m)); Pbb = np.zeros((nl, nb, nb))
        np.add.at(Pbp, (li[ok], P[ok]), self.KgcP[ls][ok])
        e3 = np.broadcast_to(np.arange(nl)[:, None, None], okk.shape)[okk]
        np.add.at(Pbb, (e3, ri, ci), self.Kgc[ls][okk])
        K = Nm.shape[1]
        Gpp = (Nm.T @ self.Gflat).reshape(K, m, m)
        Ne = Nm[ls].T
        Gbp = (Ne @ Pbp.reshape(nl, -1)).reshape(K, nb, m)
        Gbb = (Ne @ Pbb.reshape(nl, -1)).reshape(K, nb, nb)
        top = np.concatenate([Gpp, np.transpose(Gbp, (0, 2, 1))], axis=2)
        bot = np.concatenate([Gbp, Gbb], axis=2)
        Gred = np.concatenate([top, bot], axis=1)
        A = -np.matmul(np.matmul(T.T, 0.5 * (Gred + np.transpose(Gred, (0, 2, 1)))), T)
        g = np.linalg.eigvalsh(0.5 * (A + np.transpose(A, (0, 2, 1))))[:, -1]
        out = np.maximum(g, 0.0)
        return out[0] if one else out
