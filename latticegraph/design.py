# -*- coding: utf-8 -*-
"""Member areas for many load cases and damaged states: the area update in the manner of fully
stressed design (Haftka & Gurdal 1992; Patnaik et al. 1993) extended to member buckling
(Khot et al. 1977), the FEM analysis that verifies a design, and the one-shot design from the current.

Area update, every iteration: per member u_e = max over the cases and states of
(|sigma| / 200 MPa, u_b / u_b,allow); with the FEM as solver, a frame buckling load fraction above
the allowed one raises u_e (amp="uniform": every member to at least sqrt(u_asm / u_allow);
amp="local": the members that hold 90 % of the strain energy of each of the six lowest modes above
the limit, intact or damaged); A <- clip(beta A u^(1/(1+eta)) + (1-beta) A), eta = 0.5, beta = damp,
the full step (beta = 1) by default and half the step in the design for the loss of any joint, whose update
follows the worst of many damaged states; the
smaller members at each joint are thickened until the area ratio holds. A design is accepted when
its mass varies by less than 1 % over five iterations and an FEM analysis finds every limit satisfied under every
load case and damaged state; with the surrogate as solver, this is the only FEM analysis.

One-shot design: the current of every case on the lattice with uniform areas, normalized by its
largest value, the largest over the cases per member d_e; A_e = A_min + s d_e, the scale s fitted to
the stress target in two surrogate analyses of every case; every compressed member at least the
area that keeps it within the allowed fraction of its Euler load; the area ratio rule; the FEM
check of every case follows.

With the FEM as solver, the frame buckling of every case is solved in every iteration. The counters
count the structures factorized and the buckling solves. tests/test_package.py checks one optimization against
a saved reference output.
"""
from __future__ import annotations

import time
from collections import defaultdict

import numpy as np

from .fem import FrameModel, joint_ratio, orphans
from .network import current
from .settings import A_INIT, A_MAX, A_MIN, BUCK_ALLOW, E_MOD, MAX_RATIO, RHO, SIGMA_ALLOW, SIGMA_TARGET, TIP_MAX
from .gt_surrogate_fem import GTSurrogateFEM
from .damage import transfer_loads

SIG_T, SIG_A, UB_A, TIP_A = SIGMA_TARGET, SIGMA_ALLOW, BUCK_ALLOW, TIP_MAX


def mass_of(nodes, edges, areas):
    L = np.linalg.norm(nodes[edges[:, 1]] - nodes[edges[:, 0]], axis=1)
    return float(RHO * np.sum(areas * L))


def node_area_compatibility(edges, areas, max_ratio=MAX_RATIO, a_max=float("inf")):
    """Raise the area of any under-sized member so that, at every joint, the largest member area is
    at most max_ratio times the smallest; areas only increase; then clip at a_max."""
    if max_ratio <= 1.0 or max_ratio == float("inf"):
        return areas.copy()
    edges = np.asarray(edges, dtype=int)
    areas = np.asarray(areas, dtype=float).copy()
    n_edges = len(edges)
    node_edges = defaultdict(list)
    for e in range(n_edges):
        i, j = int(edges[e, 0]), int(edges[e, 1])
        node_edges[i].append(e)
        node_edges[j].append(e)
    max_passes = 4 * n_edges
    for _ in range(max_passes):
        changed = False
        for edge_list in node_edges.values():
            if len(edge_list) < 2:
                continue
            a_node_max = max(areas[e] for e in edge_list)
            floor = a_node_max / max_ratio
            for e in edge_list:
                if areas[e] < floor:
                    areas[e] = floor
                    changed = True
        if not changed:
            break
    return np.minimum(areas, a_max)


def demand(nodes, edges, F, E=E_MOD, area=A_MIN):
    """d_e: the current of every case on the lattice with uniform areas, normalized by its largest
    value, the largest over the cases (columns of F) per member. The value of the uniform area does
    not change d_e (the one-shot design uses A_min and the generation A_init, as their sources)."""
    d = np.zeros(len(edges), dtype=float)
    areas = np.full(len(edges), float(area))
    for k in range(F.shape[1]):
        cfb = current(nodes, edges, areas, F[:, k], E)
        peak = float(np.max(np.abs(cfb)))
        if peak > 0.0:
            d = np.maximum(d, np.abs(cfb) / peak)
    return d


def _modes_above(fm, N, V, thr):
    """(load fraction, full-DOF mode) of the columns of V above thr (intact)."""
    KG = fm.kga(N)
    out = []
    for i in range(V.shape[1]):
        q = float(V[:, i] @ (-(KG @ V[:, i]))) / float(V[:, i] @ (fm.Kff @ V[:, i]))
        if q > thr:
            phi = np.zeros(fm.ndof); phi[fm.free] = V[:, i]; out.append((q, phi))
    return out


def evaluate(nodes, edges, areas, cases, root, tip, E=E_MOD, backend="beam", states=None, asm=True,
             amp="uniform", amp_target=UB_A):
    """Results of all cases (columns of `cases`, 6 DOFs per joint) on the intact structure and on
    each damaged state (keep masks, cut-off joints clamped). Returns the per-member largest stress
    and member buckling fraction, the largest frame buckling load fraction, tip deflection and stress,
    per-state data and the counts of structures factorized and buckling solves."""
    E_ = len(edges)
    smax = np.zeros(E_); bmax = np.zeros(E_)
    asm_max, tip_max, sig_max = 0.0, 0.0, 0.0
    per, crit = [], []
    n_struct, n_buck = 0, 0
    if backend == "beam":
        fm = FrameModel(nodes, edges, areas, E, root, tip); n_struct += 1
        U = fm.solve(cases); r = fm.recover(U)
        smax = np.maximum(smax, r["vm"].max(axis=1)); bmax = np.maximum(bmax, r["ub"].max(axis=1))
        if asm:
            a_case = np.array([fm.buckling_intact(r["N"][:, k]) for k in range(cases.shape[1])])
            n_buck += cases.shape[1]
        else:
            a_case = np.zeros(cases.shape[1])
        per.append(dict(state="intact", sigma=r["vm"].max(axis=0), asm=a_case, tip=r["tip"]))
        asm_max = max(asm_max, float(a_case.max())); tip_max = max(tip_max, float(r["tip"].max()))
        sig_max = max(sig_max, float(r["vm"].max()))
        if asm and amp == "local":
            for k in np.where(a_case > amp_target)[0]:
                g, V = fm.buckling_intact(r["N"][:, k], modes=True); n_buck += 1
                crit += [(q, fm.mode_energy_set(phi)) for q, phi in _modes_above(fm, r["N"][:, k], V, amp_target)]
        for keep in (states or []):
            n_struct += 1
            if asm and amp == "local":
                rd, Nm, ad, modes = fm.analyze_damaged(keep, cases, modes_above=amp_target)
                crit += [(q, fm.mode_energy_set(phi, keep=keep)) for lst in modes.values() for q, phi in lst]
            else:
                rd, Nm, ad = fm.analyze_damaged(keep, cases, buckle=None if asm else [])
                ad = np.nan_to_num(ad, nan=0.0)
            n_buck += cases.shape[1] if asm else 0
            sm = np.zeros((E_, cases.shape[1])); bm = np.zeros_like(sm)
            sm[rd["idx"]] = rd["vm"]; bm[rd["idx"]] = rd["ub"]
            smax = np.maximum(smax, sm.max(axis=1)); bmax = np.maximum(bmax, bm.max(axis=1))
            per.append(dict(state="damaged", sigma=sm.max(axis=0), asm=ad, tip=rd["tip"]))
            asm_max = max(asm_max, float(ad.max())); tip_max = max(tip_max, float(rd["tip"].max()))
            sig_max = max(sig_max, float(sm.max()))
    else:
        tm = GTSurrogateFEM(nodes, edges, areas, E, root, tip)
        U = tm.solve(cases); r = tm.recover(U)
        smax = r["sigma"].max(axis=1); bmax = r["ub"].max(axis=1)
        per.append(dict(state="intact", sigma=r["sigma"].max(axis=0), asm=None, tip=r["tip"]))
        tip_max = float(r["tip"].max()); sig_max = float(r["sigma"].max())
        for keep in (states or []):
            orph = orphans(edges, len(nodes), root, keep)
            tmd = GTSurrogateFEM(nodes, edges[keep], areas[keep], E, root, tip, reg=1e-6 * np.median(E * areas / tm.L),
                             extra_fixed=orph)
            rd = tmd.recover(tmd.solve(transfer_loads(nodes, edges, root, keep, cases)))
            sm = np.zeros((E_, cases.shape[1])); bm = np.zeros_like(sm)
            sm[keep] = rd["sigma"]; bm[keep] = rd["ub"]
            smax = np.maximum(smax, sm.max(axis=1)); bmax = np.maximum(bmax, bm.max(axis=1))
    return dict(smax=smax, bmax=bmax, asm_max=asm_max, tip_max=tip_max, sig_max=sig_max, per=per,
                crit=crit, n_struct=n_struct, n_buck=n_buck)


def _check_from(ev, edges, areas, n_nodes):
    jr = joint_ratio(edges, areas, n_nodes)
    ok = (ev["sig_max"] <= SIG_A) and (ev["asm_max"] <= UB_A) and (ev["tip_max"] <= TIP_A) and (jr <= MAX_RATIO * (1 + 1e-6))
    return dict(passed=bool(ok), sigma_mpa=ev["sig_max"] / 1e6, asm=ev["asm_max"], tip_mm=1e3 * ev["tip_max"],
                joint=jr, per=ev["per"], n_struct=ev["n_struct"], n_buck=ev["n_buck"])


def check(nodes, edges, areas, cases, root, tip, E=E_MOD, states=None):
    """The FEM analysis that verifies a design: every limit under every load case (and damaged state)."""
    ev = evaluate(nodes, edges, areas, cases, root, tip, E, "beam", states, asm=True)
    return _check_from(ev, edges, areas, len(nodes))


def optimize(nodes, edges, cases, root, tip, E=E_MOD, backend="beam", states=None,
             a_min=A_MIN, a_max=A_MAX, a_init=A_INIT, eta=0.5, damp=1.0, max_ratio=MAX_RATIO,
             window=5, tol=1e-2, max_iter=200, verbose=False, areas0=None, amp="uniform", amp_target=UB_A,
             state=None, on_iter=None):
    """Area update until the mass has settled and an FEM analysis verifies the design. backend: "beam" (the FEM in
    every iteration, and the FEM analysis of the last iteration verifies the design) or "truss" (the GT surrogate FEM
    in every iteration and one FEM analysis at the end). areas0: a starting design. The returned counters give the
    structures factorized and the buckling solutions of the FEM, the iterations, and the time spent in the FEM analyses
    that verify the design (t_check, for the surrogate). on_iter(state) is called after every iteration with what is
    needed to continue an interrupted run, and state takes such a dict to continue from it."""
    t0 = time.perf_counter()
    areas = np.full(len(edges), a_init) if areas0 is None else np.asarray(areas0, float).copy()
    hist, restart, n_checks, chk = [], -1, 0, None
    t_check = 0.0
    cnt = dict(fem_struct=0, fem_buck=0, truss_struct=0, check_struct=0, check_buck=0)
    it0 = 0
    if state is not None:                          # resume an interrupted run where on_iter left it
        areas = np.asarray(state["areas"], float).copy(); hist = list(state["hist"])
        restart, n_checks = int(state["restart"]), int(state["n_checks"])
        cnt, t_check, it0 = dict(state["cnt"]), float(state["t_check"]), int(state["it"])
    for it in range(it0, max_iter):
        ev = evaluate(nodes, edges, areas, cases, root, tip, E, backend, states, asm=(backend == "beam"),
                      amp=amp, amp_target=amp_target)
        if backend == "beam":
            cnt["fem_struct"] += ev["n_struct"]; cnt["fem_buck"] += ev["n_buck"]
        else:
            cnt["truss_struct"] += 1 + len(states or [])
        m = mass_of(nodes, edges, areas); hist.append(m)
        s = ev["smax"].copy()
        if backend == "beam" and ev["asm_max"] > amp_target:
            if amp == "local":
                for a_k, mem in ev["crit"]:
                    s[mem] = np.maximum(s[mem], SIG_T * np.sqrt(a_k / amp_target))
            else:
                s = np.maximum(s, SIG_T * np.sqrt(ev["asm_max"] / amp_target))
        util = np.maximum(np.abs(s) / SIG_T, ev["bmax"] / UB_A)
        new = np.clip(areas * util ** (1.0 / (1.0 + eta)), a_min, a_max)
        if damp != 1.0:
            new = np.clip(damp * new + (1.0 - damp) * areas, a_min, a_max)
        new = node_area_compatibility(edges=edges, areas=new, max_ratio=max_ratio, a_max=a_max)
        if len(hist) >= window and it - restart >= window:
            rec = np.asarray(hist[-window:])
            if (rec.max() - rec.min()) / rec.mean() < tol:
                n_checks += 1
                if backend == "beam":
                    chk = _check_from(ev, edges, areas, len(nodes))
                else:
                    tc = time.perf_counter()
                    chk = check(nodes, edges, areas, cases, root, tip, E, states)
                    t_check += time.perf_counter() - tc
                    cnt["check_struct"] += chk["n_struct"]; cnt["check_buck"] += chk["n_buck"]
                if chk["passed"]:
                    return dict(areas=areas, mass=m, n_iter=it + 1, converged=True, hist=hist,
                                n_checks=n_checks, check=chk, wall=time.perf_counter() - t0, counts=cnt, t_check=t_check)
                restart = it
                if verbose:
                    print("  check fail", it, round(chk["sigma_mpa"], 1), round(chk["asm"], 4), round(chk["tip_mm"], 1),
                          round(chk["joint"], 3), flush=True)
        if verbose:
            print(it, round(m, 4), flush=True)
        areas = new
        if on_iter is not None:
            on_iter(dict(it=it + 1, areas=areas.tolist(), hist=list(hist), restart=restart, n_checks=n_checks,
                         cnt=dict(cnt), t_check=t_check))
    return dict(areas=areas, mass=hist[-1], n_iter=max_iter, converged=False, hist=hist, n_checks=n_checks,
                check=chk, wall=time.perf_counter() - t0, counts=cnt, t_check=t_check)


def _demand_damaged(nodes, edges, F, E, keep, root, area=A_MIN):
    """d_e of the lattice with the members ~keep removed, as demand: the loads of the removed joints go to
    the surviving joints (damage.transfer_loads), and the joints cut off from the root are grounded with it;
    one factorization for every case."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import splu
    from .network import root_boundary_nodes, vertical_loads
    n = len(nodes); keep = np.asarray(keep, bool)
    F = transfer_loads(nodes, edges, root, keep, F)
    ee = edges[keep]
    k = float(E) * area / np.linalg.norm(nodes[ee[:, 1]] - nodes[ee[:, 0]], axis=1)
    Lap = sp.coo_matrix((np.r_[-k, -k, k, k], (np.r_[ee[:, 0], ee[:, 1], ee[:, 0], ee[:, 1]],
                                               np.r_[ee[:, 1], ee[:, 0], ee[:, 0], ee[:, 1]])), shape=(n, n)).tocsr()
    gnd = np.union1d(root_boundary_nodes(nodes, axis=1), orphans(edges, n, root, keep))
    free = np.setdiff1d(np.arange(n), gnd)
    fv = np.column_stack([vertical_loads(F[:, c], n) for c in range(F.shape[1])])
    phi = np.zeros((n, F.shape[1]))
    phi[free] = splu(Lap[free][:, free].tocsc()).solve(np.ascontiguousarray(fv[free]))
    cur = np.zeros((len(edges), F.shape[1]))
    cur[keep] = np.abs(k[:, None] * (phi[ee[:, 0]] - phi[ee[:, 1]]))
    peak = cur.max(axis=0)
    return (cur[:, peak > 0] / peak[peak > 0]).max(axis=1) if np.any(peak > 0) else np.zeros(len(edges))


def oneshot(nodes, edges, cases, root, tip, E=E_MOD, a_min=A_MIN, a_max=A_MAX, a_init=A_INIT,
            max_ratio=MAX_RATIO, buckling_allow=UB_A, states=None):
    """The one-shot design: areas A_min + s d from the current, two surrogate analyses of every case
    for the scale s, the member buckling bound on the area of every compressed member, the joint
    area ratio, clip. states (keep masks of damaged states): the design for the intact lattice and
    every state at once, d_e the largest over the intact lattice and the states, the scale fitted to
    the largest stress of every state and case, the buckling bound under the most compressive force
    of any state (the surrogate of a damaged state as in evaluate). Without states, the design of the
    intact lattice alone, unchanged."""
    t0 = time.perf_counter()
    L = np.linalg.norm(nodes[edges[:, 1]] - nodes[edges[:, 0]], axis=1)
    d = demand(nodes, edges, cases, E)
    for keep in (states or []):
        d = np.maximum(d, _demand_damaged(nodes, edges, cases, E, keep, root))
    d = d / max(float(d.max()), 1e-30)
    scale = float(a_init)
    for _ in range(2):
        areas = a_min + scale * d
        tm = GTSurrogateFEM(nodes, edges, areas, E, root, tip)
        r = tm.recover(tm.solve(cases))
        sig = float(np.max(r["sigma"]))
        N_worst = r["N"].min(axis=1)
        if states:
            reg = 1e-6 * np.median(E * areas / tm.L)
            for keep in states:
                tmd = GTSurrogateFEM(nodes, edges[keep], areas[keep], E, root, tip, reg=reg,
                                     extra_fixed=orphans(edges, len(nodes), root, keep))
                rd = tmd.recover(tmd.solve(transfer_loads(nodes, edges, root, keep, cases)))
                sig = max(sig, float(np.max(rd["sigma"])))
                nk = np.zeros(len(edges)); nk[keep] = rd["N"].min(axis=1)
                N_worst = np.minimum(N_worst, nk)
        scale *= sig / SIG_T
    areas = a_min + scale * d
    comp = N_worst < 0.0
    I_req = np.abs(N_worst) * L ** 2 / (np.pi ** 2 * E * buckling_allow)
    areas = np.where(comp, np.maximum(areas, np.sqrt(4.0 * np.pi * I_req)), areas)
    areas = node_area_compatibility(edges=edges, areas=areas, max_ratio=max_ratio, a_max=a_max)
    areas = np.clip(areas, a_min, a_max)
    return dict(areas=areas, mass=mass_of(nodes, edges, areas), wall=time.perf_counter() - t0,
                truss_struct=2 * (1 + len(states or [])))


def fem_correct(nodes, edges, areas, cases, root, tip, states, E=E_MOD, target=0.99 * UB_A, a_min=A_MIN,
                a_max=A_MAX, max_ratio=MAX_RATIO, sig_target=SIG_A):
    """The FEM correction of a design at the states that exceed a limit (keep masks; all True: the
    intact design). Each state is analyzed by the FEM; the members that hold 90 % of the strain energy
    of every frame buckling mode above the target (0.99 x 0.67, as the FEM optimization) are raised by
    the square root of the load fraction over the target, since the buckling load of a member grows
    with the square of its area; a member above the allowed stress is raised by its stress over the
    allowed one (or over sig_target, when given below the allowed stress: a member whose stress is set
    by bending at an unbraced joint sheds less than its area gain, so raising it to the allowed stress
    itself approaches the limit from above); a tip deflection above its limit raises every member by
    the ratio. Then the area ratio rule and clip. Returns the areas, the members raised, whether every
    state was within its limits at the given areas (stress, frame buckling and tip deflection), and the
    counts (structures factorized, buckling solves)."""
    fm = FrameModel(nodes, edges, areas, E, root, tip)
    f = np.ones(len(edges))
    n_struct, n_buck = 0, 0
    within = True
    for keep in states:
        keep = np.asarray(keep, bool)
        if keep.all():
            r = fm.recover(fm.solve(cases)); n_struct += 1
            N, vm, tip_ = r["N"], r["vm"], r["tip"]
            modes = []
            for k in range(cases.shape[1]):
                n_buck += 1
                if fm.buckling_intact(N[:, k]) > target:
                    g, V = fm.buckling_intact(N[:, k], modes=True); n_buck += 1
                    modes += [(q, fm.mode_energy_set(phi)) for q, phi in _modes_above(fm, N[:, k], V, target)]
            sm = vm.max(axis=1)
        else:
            rd, Nm, ad, md = fm.analyze_damaged(keep, cases, modes_above=target); n_struct += 1
            n_buck += cases.shape[1] + len(md)
            modes = [(q, fm.mode_energy_set(phi, keep=keep)) for lst in md.values() for q, phi in lst]
            sm = np.zeros(len(edges)); sm[rd["idx"]] = rd["vm"].max(axis=1)
            tip_ = rd["tip"]
        for q, mem in modes:
            f[mem] = np.maximum(f[mem], np.sqrt(q / target))
        f = np.maximum(f, np.where(sm > sig_target, sm / sig_target, 1.0))
        if float(np.max(tip_)) > TIP_A:
            f = np.maximum(f, float(np.max(tip_)) / TIP_A)
        within = within and float(sm.max()) <= SIG_A and all(q <= UB_A for q, _ in modes) and float(np.max(tip_)) <= TIP_A
    new = node_area_compatibility(edges=edges, areas=np.asarray(areas, float) * f, max_ratio=max_ratio, a_max=a_max)
    new = np.clip(new, a_min, a_max)
    return dict(areas=new, raised=np.where(f > 1.0)[0], within=within, n_struct=n_struct, n_buck=n_buck)
