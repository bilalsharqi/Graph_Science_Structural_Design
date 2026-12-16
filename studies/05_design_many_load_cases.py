# -*- coding: utf-8 -*-
"""Design for many load cases with the graph tools (Fig. 4A).

  truss183     The member areas of a baseline lattice are optimized with the GT surrogate FEM in every step, and one
               FEM analysis verifies the finished design.
  oneshot183   The one-shot design sets the member areas in one step from the current of the 183 load cases, and one
               FEM analysis verifies it.

Both are compared with the FEM optimization of the same lattice (02_reference_designs.py).

Writes results/05_design_many_load_cases/<family>__<run>.json and .npz.
Usage: python3 studies/05_design_many_load_cases.py <family> <truss183|oneshot183>"""
from common import *  # noqa: F401,F403

family, run = sys.argv[1], sys.argv[2]
FE.set_buckling_solver("records")
n, e, root, tip = baseline(family)
cases, F = loads_of(n)
t0 = time.perf_counter()
if run == "truss183":
    r = DE.optimize(n, e, F, root, tip, E, backend="truss", verbose=True)
    areas, chk = r["areas"], r["check"]
    info = dict(converged=r["converged"], n_iter=r["n_iter"], n_checks=r["n_checks"], counts=r["counts"], hist=r["hist"])
elif run == "oneshot183":
    o = DE.oneshot(n, e, F, root, tip, E)
    areas = o["areas"]
    chk = DE.check(n, e, areas, F, root, tip, E)
    info = dict(converged=None, n_iter=0, n_checks=1, counts=dict(truss_struct=o["truss_struct"], check_struct=chk["n_struct"],
                                                                  check_buck=chk["n_buck"]), hist=[o["mass"]])
else:
    raise SystemExit(run)
wall = time.perf_counter() - t0
ref = load("02_reference_designs", family)
mass = DE.mass_of(n, e, areas)
per = chk["per"][0]
save("05_design_many_load_cases", f"{family}__{run}",
     dict(family=family, run=run, mass=mass, mass_fem=ref["mass"], dm_pct=100 * (mass / ref["mass"] - 1), wall_records=wall,
          check=dict(passed=chk["passed"], sigma_mpa=chk["sigma_mpa"], asm=chk["asm"], tip_mm=chk["tip_mm"], ub_member=chk["ub_member"], joint=chk["joint"]),
          per_case=dict(sigma_mpa=(per["sigma"] / 1e6).tolist(), asm=per["asm"].tolist(), tip_mm=(1e3 * per["tip"]).tolist()),
          min_area_share=float(np.mean(areas <= 1.01 * ST.A_MIN)), **info),
     __file__, arrays=dict(nodes=n, edges=e, areas=areas))
print(family, run, "mass %.3f kg (FEM %.3f, %+.2f %%) check %s sigma %.0f asm %.3f tip %.0f | %.0f s"
      % (mass, ref["mass"], 100 * (mass / ref["mass"] - 1), chk["passed"], chk["sigma_mpa"], chk["asm"], chk["tip_mm"], wall), flush=True)
