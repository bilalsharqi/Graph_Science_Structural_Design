# -*- coding: utf-8 -*-
"""Candidate screening (Fig. 4D, SI Table S11, SI Fig. S5).

The candidates are drawn by a Latin hypercube sample (McKay, Beckman and Conover 1979) of the parameters of each family.
  square             number of cells along the span and along the chord, grading along the span
  graded hexagonal   number of cells along the span and along the chord, cell scale at the root and at the tip
  Voronoi            density of the cells, density scale at the root and at the tip, random seed

Every candidate is screened in two ways.
  Graph tools   The one-shot design, followed by the area update with the GT surrogate FEM until the mass has settled,
                gives the design and its mass, and one FEM analysis verifies the design. The graph estimate of every
                joint hit of this design gives the damage tolerance.
  FEM           The FEM optimization gives the mass. An FEM analysis of every joint hit of that design gives the damage
                tolerance.
The number of mechanisms of the pin-jointed graph of the candidate is recorded as well.

The lattice of a candidate is read from results/08_candidate_lattices/. A random lattice can come out
slightly different on another processor, and the saved lattices make every computer screen the same candidates.
The FEM optimization and the FEM analyses of a candidate are saved in logs/checkpoints/ as they are computed, so a run
that is started again continues where it stopped.

Writes results/08_candidate_screening/<family>__<index>.json and .npz.
Usage: python3 studies/08_candidate_screening.py <family> <start> <stop>"""
from common import *  # noqa: F401,F403
from scipy.stats import qmc

N_CAND = {"square": 12, "graded_hex": 12, "voronoi": 10}
MAX_STEP = 40                # most steps of the area update with the GT surrogate FEM
SEED = {"square": 11, "graded_hex": 13, "voronoi": 14}


def candidates(family):
    n = N_CAND[family]
    u = qmc.LatinHypercube(d=4, seed=SEED[family]).random(n)
    out = []
    for x in u:
        if family == "square":
            g = 0.6 + 0.4 * x[2]
            p = dict(ny=int(round(10 + 8 * x[0])), nx=int(round(2 + 2 * x[1])), root_cell_scale=g, tip_cell_scale=2.0 - g)
        elif family == "graded_hex":
            p = dict(ny=int(round(10 + 8 * x[0])), nx=int(round(2 + 2 * x[1])), root_cell_scale=0.4 + 0.6 * x[2],
                     tip_cell_scale=1.0 + 1.0 * x[3])
        else:
            p = dict(density_scale=0.6 + 0.4 * x[0], root_density_scale=1.0 + 0.6 * x[1],
                     tip_density_scale=0.5 + 0.5 * x[2], random_seed=int(1 + 998 * x[3]))
        out.append({k: (int(v) if isinstance(v, (int, np.integer)) else float(v)) for k, v in p.items()})
    return out


if __name__ == "__main__":
    family, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    FE.set_buckling_solver("records")
    for i, p in enumerate(candidates(family)[a:b], start=a):
        if exists("08_candidate_screening", f"{family}__{i:02d}"):
            continue
        n, e = LA.build(family, **p)
        lat = PAPER_RES / "08_candidate_lattices" / f"{family}__{i:02d}.npz"     # the saved lattice of this candidate
        if lat.exists():
            z = np.load(lat)
            if z["nodes"].shape != n.shape or not np.array_equal(z["edges"], e):
                print(f"{family} {i:2d} lattice loaded from its saved file (the lattice built on this computer differs)", flush=True)
            n, e = z["nodes"], z["edges"]
        root, tip = WG.supports(n)
        cases, F = loads_of(n)
        ids = joint_ids(n, root)
        keeps = [DM.joint_hit(n, e, root, j) for j in ids]
        mech = SU.mechanisms(n, e, root)
        # screening with the graph tools
        t0 = time.perf_counter()
        os_ = DE.oneshot(n, e, F, root, tip, E)
        t_os = time.perf_counter() - t0
        t0 = time.perf_counter()
        gd = DE.optimize(n, e, F, root, tip, E, backend="truss", areas0=os_["areas"], max_iter=MAX_STEP)
        t_gd = time.perf_counter() - t0 - gd["t_check"]          # the area update, without its FEM analysis
        c_gd = gd.get("check") or DE.check(n, e, gd["areas"], F, root, tip, E)
        m_gd = DE.mass_of(n, e, gd["areas"])
        sg, t_gs, t_gs_setup, _ = SC.graph_scan(n, e, gd["areas"], root, tip, F, keeps, E)
        # screening with the FEM
        CK = CHECKPOINTS / f"candidate_screening_{family}_{i:02d}"
        CK.mkdir(parents=True, exist_ok=True)
        fo = CK / "opt.json"
        saved = json.loads(fo.read_text()) if fo.exists() else {}
        t0 = time.perf_counter()
        if "result" in saved:
            r = dict(saved["result"], areas=np.array(saved["result"]["areas"]))
        else:
            r = DE.optimize(n, e, F, root, tip, E, state=saved.get("state"),
                            on_iter=lambda st: fo.write_text(json.dumps(dict(state=st))))
            fo.write_text(json.dumps(dict(result=dict(areas=r["areas"].tolist(), mass=r["mass"], converged=r["converged"],
                                                      n_iter=r["n_iter"], counts=r["counts"]))))
        t_opt = time.perf_counter() - t0
        fs = CK / "scan.jsonl"
        done = {}
        if fs.exists():
            for line in fs.read_text().splitlines():
                if line.strip():
                    d = json.loads(line); done[d["j"]] = d["x"]
        t0 = time.perf_counter()
        fm = None
        with open(fs, "a") as out:
            for j, keep in zip(ids, keeps):
                if int(j) not in done:
                    fm = fm or FE.FrameModel(n, e, r["areas"], E, root, tip)
                    done[int(j)] = SC.fem_state(fm, keep, F)
                    out.write(json.dumps(dict(j=int(j), x=done[int(j)])) + "\n"); out.flush()
        sf = [done[int(j)] for j in ids]
        t_fs = time.perf_counter() - t0
        uf = np.array([x["u"] for x in sf]); ug = np.array([x["u"] for x in sg])
        save("08_candidate_screening", f"{family}__{i:02d}",
             dict(family=family, index=i, params=p, n_nodes=len(n), n_members=len(e), n_states=len(ids), joint_ids=ids,
                  mechanisms=mech, mass_oneshot=os_["mass"], mass_graph=m_gd, graph_steps=gd["n_iter"],
                  graph_converged=gd["converged"], graph_fem_analyses=gd["n_checks"],
                  graph_check=dict(passed=c_gd["passed"], sigma=c_gd["sigma_mpa"], asm=c_gd["asm"], tip=c_gd["tip_mm"],
                                   ub_member=c_gd["ub_member"], joint=c_gd["joint"]),
                  mass_fem=r["mass"], fem_converged=r["converged"], fem_iter=r["n_iter"], fem_counts=r["counts"],
                  u_gt=ug.tolist(), u_fem=uf.tolist(), n_viol_fem=int((uf > 1).sum()), n_flag_gt=int((ug > 1).sum()),
                  fem_lim={k: [max(x[k]) for x in sf] for k in ("sig", "asm", "tip")},
                  gt_lim={k: [max(x[k]) for x in sg] for k in ("sig", "asm", "tip")},
                  t_oneshot_records=t_os, t_graph_design_records=t_gd, t_gt_scan_records=t_gs, t_gt_scan_setup_records=t_gs_setup,
                  t_fem_opt_records=t_opt, t_fem_scan_records=t_fs),
             __file__, arrays=dict(nodes=n, edges=e, areas_fem=r["areas"], areas_oneshot=os_["areas"], areas_graph=gd["areas"]))
        print(f"{family} {i:2d} {p} joints {len(n)} mechanisms {mech} | design with the graph tools {m_gd:.2f} kg {'within limits' if c_gd['passed'] else 'above a limit'} "
              f"| FEM optimization {r['mass']:.2f} kg converged {r['converged']} | largest ratio to a limit, graph estimate {ug.max():.2f} FEM {uf.max():.2f} "
              f"| time, graph tools {t_os + t_gd + t_gs:.1f} s FEM {t_opt + t_fs:.1f} s", flush=True)
