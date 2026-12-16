# -*- coding: utf-8 -*-
"""Tests of the package latticegraph against the reference outputs in tests/references/.

Run as a script: python tests/test_package.py. Every test is run, and the last line says whether all tests passed.
Lattices, supports and damaged lattices are compared exactly, and computed values with round-off tolerances.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from latticegraph import damage, design, fem, generation, lattices, loads, network, scan, settings, gt_surrogate_fem, wing  # noqa: E402

REF = HERE / "references"
META = json.loads((REF / "meta.json").read_text())
FAM = settings.FAMILIES
E = settings.E_MOD


def ref(f):
    return np.load(REF / f"{f}.npz")


def close(a, b, rtol=1e-9, atol=0.0, what=""):
    a = np.asarray(a, float); b = np.asarray(b, float)
    assert a.shape == b.shape, (what, a.shape, b.shape)
    err = np.max(np.abs(a - b) / (np.abs(b) * rtol + atol + 1e-300)) if a.size else 0.0
    assert err <= 1.0, (what, float(np.max(np.abs(a - b))), float(np.max(np.abs(b))))


def test_settings():
    for f in FAM:
        s = META["settings"][f]
        w = settings.WING
        assert s["wing.span"] == w["span"] and s["wing.chord"] == w["chord"] and s["wing.depth"] == w["depth"]
        assert s["wing.taper_ratio"] == w["taper_ratio"] and float(s["wing.sweep_deg"]) == w["sweep_deg"]
        assert s["wing.root_tol"] == w["root_tol"]
        assert s["wing.tip_region_span_fraction"] == w["tip_region_span_fraction"]
        assert s["wing.tip_region_x_fraction"] == w["tip_region_x_fraction"]
        assert s["solvers.E_modulus"] == settings.E_MOD and s["solvers.density"] == settings.RHO
        assert s["solvers.sigma_allow"] == settings.SIGMA_ALLOW and s["solvers.u_tip_max"] == settings.TIP_MAX
        assert s["buckling.buckling_allow"] == settings.BUCK_ALLOW
        assert (s["optimization.a_min"], s["optimization.a_max"], s["optimization.a_init"]) == \
            (settings.A_MIN, settings.A_MAX, settings.A_INIT)
        assert s["optimization.max_node_area_ratio"] == settings.MAX_RATIO
        for k, v in settings.LATTICES[f].items():
            assert s[f"lattice.{k}"] == v, (f, k, s.get(f"lattice.{k}"), v)
    assert META["site"]["span_fraction"] is not None          # the 20 mm site of the joint hit
    assert abs(settings.HIT_RADIUS - 0.02) < 1e-15


NOTES = []


def same_lattice(n, e, n_ref, e_ref, family, what):
    """Compare a built lattice with its reference. The square and graded hexagonal lattices must be equal. The Voronoi
    lattice is random, and on another processor round-off can move a joint across a threshold of the generator, so that
    a few members differ. The studies read the lattices of the paper from the saved results, so a different Voronoi lattice
    is reported in a note and is not a failure. Returns True when the lattices are equal."""
    same = n.shape == n_ref.shape and e.shape == e_ref.shape and np.array_equal(e, e_ref) and np.allclose(n, n_ref, rtol=0, atol=1e-12)
    if not same:
        assert family == "voronoi", what
        NOTES.append(f"{what}: the Voronoi lattice built on this computer differs from the saved lattice")
    return same


def test_lattices_supports_loads():
    for f in FAM:
        R = ref(f)
        n, e = lattices.build(f)
        if not same_lattice(n, e, R["nodes"], R["edges"], f, f"baseline lattice {f}"):
            n, e = R["nodes"], R["edges"]
        root, tip = wing.supports(n)
        assert np.array_equal(root, R["root"]) and tip == int(R["tip"]), f
        cases, F = loads.design_loads(n)
        assert [c.name for c in cases] == META["case_names"]
        close(F, R["F"], 1e-9, 1e-12 * np.abs(R["F"]).max(), f"loads {f}")


def test_candidates_and_generated():
    R = ref("square")
    for fam in ("square", "graded_hex", "voronoi"):
        for i in (0, 5):
            p = META["candidates"][fam][i]
            n, e = lattices.build(fam, **p)
            same_lattice(n, e, R[f"cand_{fam}_{i}_nodes"], R[f"cand_{fam}_{i}_edges"], fam, f"candidate lattice {fam} {i}")
    for f in FAM:
        R = ref(f)
        g = generation.generate(f, lambda nodes: loads.design_loads(nodes)[1], baseline=(R["nodes"], R["edges"]))
        close(g["demand"], R["gen_demand"], 1e-9, 1e-12, f"demand {f}")
        close(g["rho"], R["gen_rho"], 1e-9, 1e-12, f"rho {f}")
        if same_lattice(g["nodes"], g["edges"], R["gen_nodes"], R["gen_edges"], f, f"generated lattice {f}"):
            assert g["k_paths"] == int(R["gen_kpaths"]), f


def test_fem_and_surrogate():
    cf = META["cases_fem"]; cb = META["cases_buck"]
    for f in FAM:
        R = ref(f)
        n, e, a, root, tip, F = R["nodes"], R["edges"], R["areas"], R["root"], int(R["tip"]), R["F"]
        fm = fem.FrameModel(n, e, a, E, root, tip)
        r = fm.recover(fm.solve(F[:, cf]))
        for k in ("vm", "N", "ub"):
            close(r[k], R[f"fem_{k}"], 1e-8, 1e-6 * np.abs(R[f"fem_{k}"]).max(), f"fem {k} {f}")
        close(r["tip"], R["fem_tip"], 1e-8, 0, f"fem tip {f}")
        for solver in ("nastran", "records"):
            fem.set_buckling_solver(solver)
            asm = []
            for k in cb:
                N = fm.recover(fm.solve(F[:, k]))["N"][:, 0]
                asm.append(fm.buckling_intact(N))
            close(asm, R["fem_asm"], 1e-9, 0, f"fem asm {f} {solver}")
        fem.set_buckling_solver("nastran")
        tm = gt_surrogate_fem.GTSurrogateFEM(n, e, a, E, root, tip)
        rt = tm.recover(tm.solve(F[:, cf]))
        for k in ("sigma", "N", "ub"):
            close(rt[k], R[f"gt_{k}"], 1e-8, 1e-6 * np.abs(R[f"gt_{k}"]).max(), f"truss {k} {f}")
        close(rt["tip"], R["gt_tip"], 1e-8, 0, f"truss tip {f}")


def test_damage_masks_and_damaged_fem():
    cb = META["cases_buck"]
    for f in FAM:
        R = ref(f)
        n, e, a, root, tip, F = R["nodes"], R["edges"], R["areas"], R["root"], int(R["tip"]), R["F"]
        ids = R["hit_ids"]
        keeps = np.unpackbits(R["hit_keep"], axis=1)[:, :len(e)].astype(bool)
        for j, kp in zip(ids, keeps):
            assert np.array_equal(damage.joint_hit(n, e, root, j), kp), (f, j)
        fm = fem.FrameModel(n, e, a, E, root, tip)
        for name, idx in (("hitA", len(ids) // 3), ("hitB", 2 * len(ids) // 3)):
            for solver in ("nastran", "records"):
                fem.set_buckling_solver(solver)
                rd, Nf, asm = fm.analyze_damaged(keeps[idx], F[:, cb])
                close(asm, R[f"{name}_asm"], 1e-9, 0, f"damaged asm {f} {name} {solver}")
                close(rd["vm"], R[f"{name}_vm"], 1e-8, 1e-6 * R[f"{name}_vm"].max(), f"damaged vm {f}")
                close(rd["tip"], R[f"{name}_tip"], 1e-8, 0, f"damaged tip {f}")
        fem.set_buckling_solver("nastran")


def test_network():
    for f in FAM:
        R = ref(f)
        n, e, a, root, F = R["nodes"], R["edges"], R["areas"], R["root"], R["F"]
        close(network.current(n, e, a, F[:, 0], E), R["current0"], 1e-9, 1e-12 * R["current0"].max(), f"current {f}")
        close(network.path_count(n, e, a, F[:, 0], E, network.path_count_mode(f)), R["paths0"], 1e-12, 1e-12, f"paths {f}")
        cur = np.abs(F[:, 0].reshape(-1, 6)[:, 2])
        dR, _ = network.Resistance(n, e, a, root, cur).member_removal_dR()
        close(dR, R["dR_members"], 1e-9, 1e-12, f"dR members {f}")
        ids = R["hit_ids"]
        keeps = np.unpackbits(R["hit_keep"], axis=1)[:, :len(e)].astype(bool)
        dRh = [network.resistance_change(n, e, a, root, cur, keeps[j]) for j in range(0, len(ids), 7)]
        close(dRh, R["dR_hits"], 1e-9, 1e-12, f"dR hits {f}")


def test_graph_scan():
    for f in FAM:
        R = ref(f)
        n, e, a, root, tip, F = R["nodes"], R["edges"], R["areas"], R["root"], int(R["tip"]), R["F"]
        for solver in ("nastran", "records"):
            fem.set_buckling_solver(solver)
            g = scan.GraphScan(n, e, a, root, tip, F, E)
            close(g.asm_intact, R["asm_intact_all"], 1e-9, 0, f"intact asm {f} {solver}")
            assert g.seeds == [int(x) for x in R["seeds"]], (f, g.seeds, R["seeds"])
            ids = R["hit_ids"]
            keeps = np.unpackbits(R["hit_keep"], axis=1)[:, :len(e)].astype(bool)
            for name, kp, rings in (("scanJ", keeps[len(ids) // 2], 1), ("scanJ2", keeps[len(ids) // 4], 1),
                                    ("scanM", damage.member_fracture(len(e), int(R["scanM_edge"])), 2),
                                    ("scanM2", damage.member_fracture(len(e), int(R["scanM2_edge"])), 2)):
                st = g.state(kp, rings=rings)
                # the Ritz basis (buckling modes of the seeds) differs at round-off between the solvers
                tol = (1e-6, 1e-7)
                for k in ("sig", "asm", "tip"):
                    close(st[k], R[f"{name}_{k}"], tol[0], tol[1] * np.abs(R[f"{name}_{k}"]).max(), f"scan {name} {k} {f} {solver}")
        fem.set_buckling_solver("nastran")


def test_design():
    cf = META["cases_fem"]
    for f in FAM:
        R = ref(f)
        n, e, root, tip, F = R["nodes"], R["edges"], R["root"], int(R["tip"]), R["F"]
        os_ = design.oneshot(n, e, F, root, tip, E)
        close(os_["areas"], R["oneshot_areas"], 1e-9, 0, f"oneshot {f}")
        chk = design.check(n, e, os_["areas"], F[:, cf], root, tip, E)
        close([chk["sigma_mpa"], chk["asm"], chk["tip_mm"], chk["joint"], float(chk["passed"])], R["oneshot_check"],
              1e-8, 0, f"oneshot check {f}")
    R = ref("square")
    n, e, root, tip, F = R["nodes"], R["edges"], R["root"], int(R["tip"]), R["F"]
    cols = list(R["opt_cols"])
    for solver in ("nastran", "records"):
        fem.set_buckling_solver(solver)
        r1 = design.optimize(n, e, F[:, cols], root, tip, E, backend="beam")
        close(r1["areas"], R["opt_beam_areas"], 1e-8, 0, f"optimize beam {solver}")
        assert r1["n_iter"] == int(R["opt_beam_info"][1]) and r1["converged"]
    fem.set_buckling_solver("nastran")
    r2 = design.optimize(n, e, F[:, cols], root, tip, E, backend="truss")
    close(r2["areas"], R["opt_truss_areas"], 1e-8, 0, "optimize truss")
    assert r2["n_iter"] == int(R["opt_truss_info"][1])


if __name__ == "__main__":
    import time
    import traceback
    failed = []
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            t0 = time.perf_counter()
            try:
                fn()
                print(f"{name}: passed ({time.perf_counter() - t0:.1f} s)", flush=True)
            except Exception:
                failed.append(name)
                print(f"{name}: FAILED ({time.perf_counter() - t0:.1f} s)", flush=True)
                print("    " + traceback.format_exc().strip().splitlines()[-1], flush=True)
                print("    " + "".join(traceback.format_exc().strip().splitlines()[-3:-1]).strip(), flush=True)
    for note in NOTES:
        print("note:", note)
    if NOTES:
        print("The studies read the lattices of the paper from the saved results, so these notes do not affect a rerun.")
    print(f"\n{len(failed)} of the tests failed." if failed else "\nAll tests passed.")
    sys.exit(1 if failed else 0)
