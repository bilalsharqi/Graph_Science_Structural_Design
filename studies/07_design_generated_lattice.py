# -*- coding: utf-8 -*-
"""Design of a generated lattice with the graph tools (Fig. 4C).

The member areas of the generated lattice are optimized with the GT surrogate FEM in every step, starting from its
one-shot design (07_lattice_generation.py oneshot183), and one FEM analysis verifies the finished design. If the FEM
analysis finds a limit exceeded, the optimization continues and the FEM analysis is repeated. The design is compared
with the FEM optimization of the same lattice (07_lattice_generation.py fem183).

Writes results/07_lattice_generation/<family>__truss183.json and .npz.
Usage: python3 studies/07_design_generated_lattice.py <family>"""
from common import *  # noqa: F401,F403

family = sys.argv[1]
MAX_STEP = 40
FE.set_buckling_solver("records")
z = np.load(RES / "07_lattice_generation" / f"{family}__oneshot183.npz")
n, e, A0 = z["nodes"], z["edges"], z["areas"]
root, tip = WG.supports(n)
cases, F = loads_of(n)
fem = load("07_lattice_generation", f"{family}__fem183")
one = load("07_lattice_generation", f"{family}__oneshot183")
t0 = time.perf_counter()
r = DE.optimize(n, e, F, root, tip, E, backend="truss", areas0=A0, max_iter=MAX_STEP)
wall = time.perf_counter() - t0
chk = r.get("check") or DE.check(n, e, r["areas"], F, root, tip, E)
areas = r["areas"]
mass = DE.mass_of(n, e, areas)
save("07_lattice_generation", f"{family}__truss183",
     dict(family=family, run="truss183", start="oneshot183", mass=mass, mass_fem=fem["mass"], n_fem=fem["n_iter"],
          dm_pct=100 * (mass / fem["mass"] - 1), mass_oneshot=one["mass"], dm_oneshot_pct=100 * (one["mass"] / fem["mass"] - 1),
          converged=r["converged"], n_steps=r.get("n_iter"), fem_analyses=r.get("n_checks"), counts=r.get("counts"),
          hist=r.get("hist"), t_check_records=r.get("t_check"), wall_records=wall,
          t_surrogate_records=wall - (r.get("t_check") or 0.0),
          check=dict(passed=chk["passed"], sigma_mpa=chk["sigma_mpa"], asm=chk["asm"], tip_mm=chk["tip_mm"], ub_member=chk["ub_member"], joint=chk["joint"])),
     __file__, arrays=dict(nodes=n, edges=e, areas=areas))
print(family, "GT surrogate optimization from the one-shot design: %.3f kg (%+.2f %% against the FEM optimization "
      "%.3f kg), %s steps, %s FEM analyses, confirmed %s | %.0f s (FEM %.0f s)"
      % (mass, 100 * (mass / fem["mass"] - 1), fem["mass"], r.get("n_iter"), r.get("n_checks"), chk["passed"], wall,
         r.get("t_check") or 0.0), flush=True)
