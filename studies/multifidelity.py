# -*- coding: utf-8 -*-
"""The multi-fidelity design for the loss of any joint, for any lattice (Fig. 4B, SI Tables S10 and S12).

The design keeps a working set, the list of joint hits that the design is strengthened against. In every step the graph
estimate of every joint hit adds the joint hits above a limit to the working set, and the member areas are updated for
the intact design and the joint hits in the working set. When the mass has settled, the FEM analyzes the joint hits that
the graph estimate flags (above 0.9 of a limit) and the joint hits that leave a mechanism. The overstressed members of a
joint hit that fails are enlarged and the graph estimate is made again, until no analyzed joint hit fails.

The graph estimate (latticegraph.scan.GraphScan) needs one FEM analysis of the intact design, which gives the stress
correction and the buckling shapes. For the area update the graph estimate also returns the member results of a joint
hit: the corrected stress and the member buckling fraction of every member and, for a load case whose frame buckling
load fraction exceeds the target, the members that hold 90 % of the strain energy of its leading buckling shapes.

Used by 06_design_joint_loss_multifidelity.py (the three baseline lattices) and 08_candidates_joint_loss.py (the
screening candidates)."""
import hashlib
import time

import common  # noqa: F401  (paths and the settings of the frame FEM)
import numpy as np
from latticegraph import design as DE
from latticegraph import scan as SCm
from latticegraph import settings as ST
from latticegraph.fem import FrameModel

TARGET = 0.99 * ST.BUCK_ALLOW        # target of the frame buckling load fraction in the area update
ETA, DAMP = 0.5, 0.5                 # exponent and damping of the area update
WINDOW, TOL = 5, 1e-2                # the mass has settled when it varies by less than TOL over WINDOW steps
MAX_STEP = 60


def key(*arrays):
    """A short name for a design, used to match a saved step with its design."""
    h = hashlib.md5()
    for a in arrays:
        h.update(np.ascontiguousarray(np.asarray(a, float)).tobytes())
    return h.hexdigest()[:16]


class GraphEstimate(SCm.GraphScan):
    """The graph estimate of latticegraph.scan, which also keeps its FEM analysis of the intact design (rp) for the area
    update."""

    def __init__(self, nodes, edges, areas, root, tip, F, E, n_seeds=SCm.N_SEEDS):
        self.nodes, self.edges, self.areas = np.asarray(nodes, float), np.asarray(edges, int), np.asarray(areas, float)
        self.root, self.F = np.asarray(root, int), F
        fm = SCm.FrameModel(nodes, edges, areas, E, root, tip)
        rp = fm.recover(fm.solve(F))
        self.asm_intact = np.array([fm.buckling_intact(rp["N"][:, k]) for k in range(F.shape[1])])
        self.seeds = [int(k) for k in np.argsort(-self.asm_intact)[:n_seeds]]
        self.rz = SCm.RitzBuckling(fm, [rp["N"][:, k] for k in self.seeds], n_modes=6)
        L = np.linalg.norm(self.nodes[self.edges[:, 1]] - self.nodes[self.edges[:, 0]], axis=1)
        reg = SCm.REG * float(np.median(E * self.areas / L))
        self.tm = SCm.GTSurrogateFEM(nodes, edges, areas, E, root, tip, reg=reg)
        rt = self.tm.recover(self.tm.solve(F))
        self.d_add = rp["vm"] - rt["sigma"]
        self.r_mul = np.clip(rp["vm"] / np.maximum(rt["sigma"], 1e-3 * rt["sigma"].max()), 1.0, 5.0)
        self.c_tip = rp["tip"] / rt["tip"]
        self.fm, self.rp = fm, rp


def ritz_modes(rz, Ncase, rm, exclude, thr, n_modes=6, frac=0.9, rings=1):
    """The leading buckling shapes of a damaged lattice under one load case, from the Rayleigh-Ritz estimate of
    latticegraph.ritz. Returns, for each shape with a load fraction above thr, the load fraction and the members that
    hold the share `frac` of the strain energy of the shape. rm: the removed members, exclude: joints left without
    support."""
    fm = rz.fm
    rm = np.asarray(rm, int)
    loc, b, rmset = rz.local_dofs(rm, None, exclude, rings)
    m, q, nc = rz.m, rz.q, rz.nc
    nj = len(b)
    posb = -np.ones(fm.ndof, dtype=int); posb[b] = np.arange(nj)
    ls = np.array(sorted({ee for v in loc for ee in rz.adj[v] if ee not in rmset}), dtype=int)
    nl = len(ls)
    Kpp = rz.I - (rz.S[rm].sum(axis=0) if len(rm) else 0.0)
    Gpp = (Ncase @ rz.Gflat).reshape(m, m)
    if nl == 0:
        Kred, Gred, P, ok = Kpp, Gpp, None, None
    else:
        ends = fm.edges[ls]
        P = -np.ones((nl, nc), dtype=int)
        P[:, :6] = posb[6 * ends[:, :1] + np.arange(6)[None, :]]
        P[:, 6:12] = posb[6 * ends[:, 1:2] + np.arange(6)[None, :]]
        P[:, 12:] = nj + q * np.arange(nl)[:, None] + np.arange(q)[None, :]
        nb = nj + q * nl
        ok = P >= 0
        okk = ok[:, :, None] & ok[:, None, :]
        ri = np.broadcast_to(P[:, :, None], okk.shape)[okk]; ci = np.broadcast_to(P[:, None, :], okk.shape)[okk]
        Kbp = np.zeros((nb, m)); Kbb = np.zeros((nb, nb))
        np.add.at(Kbp, P[ok], rz.KcP[ls][ok])
        np.add.at(Kbb, (ri, ci), rz.Kc[ls][okk])
        Kred = np.block([[Kpp, Kbp.T], [Kbp, Kbb]])
        li = np.broadcast_to(np.arange(nl)[:, None], P.shape)
        Pbp = np.zeros((nl, nb, m)); Pbb = np.zeros((nl, nb, nb))
        np.add.at(Pbp, (li[ok], P[ok]), rz.KgcP[ls][ok])
        e3 = np.broadcast_to(np.arange(nl)[:, None, None], okk.shape)[okk]
        np.add.at(Pbb, (e3, ri, ci), rz.Kgc[ls][okk])
        Ne = Ncase[ls]
        Gbp = np.tensordot(Ne, Pbp, axes=(0, 0)); Gbb = np.tensordot(Ne, Pbb, axes=(0, 0))
        Gred = np.block([[Gpp, Gbp.T], [Gbp, Gbb]])
    w, Q = np.linalg.eigh(0.5 * (Kred + Kred.T))
    kw = w > 1e-10 * w.max()
    T = Q[:, kw] / np.sqrt(w[kw])
    A = -(T.T @ (0.5 * (Gred + Gred.T)) @ T)
    g, Y = np.linalg.eigh(0.5 * (A + A.T))
    out = []
    for i in range(1, min(n_modes, len(g)) + 1):
        if g[-i] <= thr:
            break
        z = T @ Y[:, -i]
        zp = z[:m]
        en = np.einsum("i,eij,j->e", zp, rz.S, zp)
        if nl:
            zb = z[m:]
            zc = np.where(ok, zb[np.clip(P, 0, None)], 0.0)
            en[ls] += 2.0 * np.einsum("ec,ecm,m->e", zc, rz.KcP[ls], zp) + np.einsum("ec,ecd,ed->e", zc, rz.Kc[ls], zc)
        en[rm] = 0.0
        en = np.maximum(en, 0.0)
        o = np.argsort(-en)
        c = np.cumsum(en[o]) / max(en.sum(), 1e-300)
        out.append((float(g[-i]), o[: int(np.searchsorted(c, frac) + 1)]))
    return out


def hit_members(g, keep):
    """The graph estimate of one joint hit with its member results. u is the largest ratio to a limit, smax and bmax the
    largest stress and member buckling fraction of every member, crit the buckling shapes above the target."""
    keep = np.asarray(keep, bool)
    rm = np.where(~keep)[0]
    orph = g.fm.orphans(keep)
    _, BN = g.tm.solve_damaged(keep, g.F, extra_fixed=orph)
    sg, Ng = BN["sigma"], BN["N"]
    kk = keep[:, None]
    s_mc = np.maximum(np.where(kk, sg + g.d_add, 0.0), np.where(kk, sg * g.r_mul, 0.0))
    s_case = s_mc.max(axis=0) / 1e6
    t_est = 1e3 * BN["tip"] * g.c_tip
    a_est = np.atleast_1d(g.rz.estimate_local(Ng, rm, exclude=orph, rings=1))
    crit = []
    for k in np.where(a_est > TARGET)[0]:
        crit += ritz_modes(g.rz, Ng[:, k], rm, orph, TARGET)
    return dict(u=float(SCm.utilization(s_case, a_est, t_est).max()), smax=s_mc.max(axis=1),
                bmax=np.where(kk, BN["ub"], 0.0).max(axis=1), a_max=float(a_est.max()), crit=crit)


class Lattice:
    """A lattice with its load cases and its joint hits. ids names the joints that can be hit and keeps holds, for each
    of them in the same order, the members that survive the hit."""

    def __init__(self, nodes, edges, root, tip, F, E, ids, keeps):
        self.n, self.e, self.root, self.tip, self.F, self.E = nodes, edges, root, tip, F, E
        self.ids, self.keeps = [int(j) for j in ids], list(keeps)
        self.t = dict(graph_estimates=0.0, fem_hits=0.0, fix=0.0, update=0.0)      # time spent in each kind of work

    def mass(self, A):
        return DE.mass_of(self.n, self.e, A)

    def graph_estimate(self, A):
        """The graph estimate of every joint hit of design A: u of every joint hit, and whether the intact design is
        within its limits in the FEM analysis that the graph estimate contains."""
        t0 = time.perf_counter()
        g = GraphEstimate(self.n, self.e, A, self.root, self.tip, self.F, self.E)
        rp = g.rp
        jr = DE.joint_ratio(self.e, A, len(self.n))
        intact_ok = bool(rp["vm"].max() <= DE.SIG_A and g.asm_intact.max() <= DE.UB_A and rp["tip"].max() <= DE.TIP_A
                         and jr <= DE.MAX_RATIO * (1 + 1e-6))
        out = dict(intact_ok=intact_ok, extra_buck=0, u=[float(g.state(k)["u"]) for k in self.keeps])
        self.t["graph_estimates"] += time.perf_counter() - t0
        return out

    def graph_estimate_with_working_set(self, A, W, thr=1.0):
        """The graph estimate of every joint hit of design A, for one step of the design. Returns u of every joint hit,
        the working set W (positions in keeps) grown by the joint hits above thr, and the member results of the intact
        design and of the joint hits in the working set for the area update."""
        t0 = time.perf_counter()
        g = GraphEstimate(self.n, self.e, A, self.root, self.tip, self.F, self.E)
        rp = g.rp
        jr = DE.joint_ratio(self.e, A, len(self.n))
        intact_ok = bool(rp["vm"].max() <= DE.SIG_A and g.asm_intact.max() <= DE.UB_A and rp["tip"].max() <= DE.TIP_A
                         and jr <= DE.MAX_RATIO * (1 + 1e-6))
        out = dict(intact_ok=intact_ok, extra_buck=0)
        smax, bmax = rp["vm"].max(axis=1).copy(), rp["ub"].max(axis=1).copy()
        asm_max = float(g.asm_intact.max())
        crit = []
        for k in np.where(g.asm_intact > TARGET)[0]:
            _, V = g.fm.buckling_intact(rp["N"][:, k], modes=True); out["extra_buck"] += 1
            crit += [(q, g.fm.mode_energy_set(phi)) for q, phi in DE._modes_above(g.fm, rp["N"][:, k], V, TARGET)]
        per = [hit_members(g, keep) for keep in self.keeps]
        u = [h["u"] for h in per]
        new = sorted({i for i, x in enumerate(u) if x > thr} - set(W))
        W2 = sorted(set(W) | set(new))
        for i in W2:
            h = per[i]
            smax = np.maximum(smax, h["smax"]); bmax = np.maximum(bmax, h["bmax"])
            asm_max = max(asm_max, h["a_max"]); crit += h["crit"]
        out.update(u=u, W=W2, new=new, smax=smax, bmax=bmax, asm_max=asm_max, crit=crit)
        self.t["graph_estimates"] += time.perf_counter() - t0
        return out

    def update(self, A, est):
        """One step of the area update of latticegraph.design.optimize, from the member results in est."""
        t0 = time.perf_counter()
        s = est["smax"].copy()
        if est["asm_max"] > TARGET:
            for q, mem in est["crit"]:
                s[mem] = np.maximum(s[mem], DE.SIG_T * np.sqrt(q / TARGET))
        util = np.maximum(np.abs(s) / DE.SIG_T, est["bmax"] / DE.UB_A)
        new = np.clip(A * util ** (1.0 / (1.0 + ETA)), DE.A_MIN, DE.A_MAX)
        new = np.clip(DAMP * new + (1.0 - DAMP) * A, DE.A_MIN, DE.A_MAX)
        new = DE.node_area_compatibility(edges=self.e, areas=new, max_ratio=DE.MAX_RATIO, a_max=DE.A_MAX)
        self.t["update"] += time.perf_counter() - t0
        return new

    def mechanism_hits(self):
        """The joint hits (positions in keeps) that leave a mechanism in the pin-jointed graph of the damaged lattice. The
        number of mechanisms is the number of free degrees of freedom of the joints still connected to the root minus
        the rank of the compatibility matrix (Pellegrino and Calladine 1986). The GT surrogate FEM cannot analyze a
        mechanism, so the FEM analyzes these joint hits together with the flagged joint hits. The count depends only on
        the layout of the lattice, so it is made once."""
        if getattr(self, "_mech", None) is None:
            from latticegraph.fem import orphans
            from latticegraph.gt_surrogate_fem import GTSurrogateFEM
            t0 = time.perf_counter()
            self._mech = []
            for i, keep in enumerate(self.keeps):
                keep = np.asarray(keep, bool)
                tm = GTSurrogateFEM(self.n, self.e[keep], np.ones(int(keep.sum())), 1.0, self.root, self.tip, reg=1.0,
                                    extra_fixed=orphans(self.e, len(self.n), self.root, keep))
                B = tm.Bf.toarray()
                if len(tm.free) - np.linalg.matrix_rank(B) > 0:
                    self._mech.append(i)
            self.t_mechanism = time.perf_counter() - t0
        return self._mech

    def fem_hits(self, A, idx):
        """One FEM analysis of design A after each joint hit in idx (positions in keeps)."""
        t0 = time.perf_counter()
        fm = FrameModel(self.n, self.e, A, self.E, self.root, self.tip) if idx else None
        out = {i: SCm.fem_state(fm, self.keeps[i], self.F) for i in idx}
        self.t["fem_hits"] += time.perf_counter() - t0
        return out

    def confirm_with_fem(self, A, est, cnt, rounds=8):
        """FEM analyses of the joint hits that the graph estimate flags and, with self.mechanism set, of the joint hits
        that leave a mechanism. The overstressed members of a failing joint hit (or of the intact design) are enlarged
        and the graph estimate is made again, until no analyzed joint hit fails."""
        log = []
        mech = set(self.mechanism_hits()) if getattr(self, "mechanism", False) else set()
        for rd in range(rounds):
            flag = sorted({i for i, x in enumerate(est["u"]) if x > SCm.FLAG} | mech)
            sc = self.fem_hits(A, flag); cnt["fem_hits"] += len(flag)
            bad = [i for i in flag if sc[i]["u"] > 1.0]
            log.append(dict(round=rd, mass=self.mass(A), n_flag=len(flag), n_mechanism=len(mech), n_fail=len(bad), intact_ok=est["intact_ok"],
                            flagged=[self.ids[i] for i in flag], u_graph_flagged=[float(est["u"][i]) for i in flag],
                            u_fem_flagged=[float(sc[i]["u"]) for i in flag]))
            if not bad and est["intact_ok"]:
                return A, est, log, True
            states = [self.keeps[i] for i in bad] + ([] if est["intact_ok"] else [np.ones(len(self.e), bool)])
            t0 = time.perf_counter()
            fx = DE.fem_correct(self.n, self.e, A, self.F, self.root, self.tip, states, self.E)
            self.t["fix"] += time.perf_counter() - t0
            A = fx["areas"]; cnt["fix_struct"] += fx["n_struct"]; cnt["fix_buck"] += fx["n_buck"]
            est = self.graph_estimate(A); cnt["graph_estimates"] += 1
        return A, est, log, False

    def design(self, A0, thr=1.0, on_step=None, steps0=None):
        """The multi-fidelity design for the loss of any joint, starting from the intact design A0. In every step the
        graph estimate of every joint hit adds the joint hits above thr to the working set, and the area update covers
        the intact design and the joint hits in the working set. The mass has settled when it varies by less than 1 %
        over five steps made with the same working set. The FEM then confirms the design (confirm_with_fem).
        on_step is called with every step so that the caller can save it, and steps0 holds the saved steps of an
        earlier run, which are replayed. Returns the member areas and the log of the design."""
        cnt = dict(graph_estimates=0, fem_hits=0, fix_struct=0, fix_buck=0, extra_buck=0, steps=0)
        self.t = dict.fromkeys(self.t, 0.0)
        t0 = time.perf_counter()
        A = np.asarray(A0, float)
        W, hist, last, settled = [], [], -1, False
        log = dict(mass_start=self.mass(A), thr=thr, steps=[])
        steps0 = list(steps0 or [])
        for it in range(MAX_STEP):
            if it < len(steps0):
                st = steps0[it]
                assert st["key"] == key(A) and st["W_before"] == W, "saved step of another design"
                est = dict(u=st["u"], W=st["W"], new=st["new"], intact_ok=st["intact_ok"], extra_buck=st["extra_buck"])
                A_next = np.array(st["areas_next"])
            else:
                est = self.graph_estimate_with_working_set(A, W, thr)
                A_next = self.update(A, est)
                st = dict(it=it, key=key(A), W_before=list(W), u=est["u"], W=est["W"], new=est["new"],
                          intact_ok=est["intact_ok"], extra_buck=est["extra_buck"], areas_next=A_next.tolist(),
                          mass=self.mass(A))
                if on_step:
                    on_step(st)
            W = list(est["W"])
            if est["new"]:
                last = it
            cnt["graph_estimates"] += 1; cnt["extra_buck"] += est["extra_buck"]; cnt["steps"] += 1
            hist.append(self.mass(A))
            log["steps"].append(dict(it=it, mass=hist[-1], worst_graph=max(est["u"]), n_working_set=len(W),
                                     n_new=len(est["new"]), n_flag=int(sum(x > SCm.FLAG for x in est["u"])),
                                     intact_ok=est["intact_ok"]))
            since = hist[last + 1:]                          # masses of the designs updated with the present working set
            if (not est["new"] and len(since) >= WINDOW
                    and (max(since[-WINDOW:]) - min(since[-WINDOW:])) / np.mean(since[-WINDOW:]) < TOL):
                settled = True
                break
            A = A_next
        if not settled:
            est = self.graph_estimate(A); cnt["graph_estimates"] += 1
        log.update(mass_settled=self.mass(A), working_set=[self.ids[i] for i in W])
        u_first = [float(x) for x in est["u"]]
        A, est, conf, ok = self.confirm_with_fem(A, est, cnt)
        log.update(settled=settled, confirm=conf, confirmed=ok, mass=self.mass(A), counts=cnt,
                   u_graph_before_confirm=u_first, u_graph=[float(x) for x in est["u"]],
                   t_records=dict(self.t), wall_records=time.perf_counter() - t0)
        return A, log
