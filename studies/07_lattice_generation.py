# -*- coding: utf-8 -*-
"""Lattice generation (Fig. 4C).

The current of the 183 load cases on the baseline lattice lays out a new lattice of the family. A random lattice
can come out slightly different on another processor. When that happens the generated lattice of the paper is read
from results/07_lattice_generation/, so that every computer designs the same lattice. The member areas of the generated lattice are
then set in two ways, with the FEM optimization (fem183) and with the one-shot design verified by one FEM analysis
(oneshot183).

Writes results/07_lattice_generation/<family>__layout.json and .npz, and <family>__<run>.json and .npz.
Usage: python3 studies/07_lattice_generation.py <family> <fem183|oneshot183>"""
from common import *  # noqa: F401,F403

family, run = sys.argv[1], sys.argv[2]
FE.set_buckling_solver("records")
t0 = time.perf_counter()
g = GEN.generate(family, lambda nodes: loads_of(nodes)[1], baseline=baseline(family)[:2])
t_layout = time.perf_counter() - t0
ng, eg, root, tip = g["nodes"], g["edges"], g["root"], g["tip"]
lat = PAPER_RES / "07_lattice_generation" / f"{family}__layout.npz"        # the generated lattice of the paper
if lat.exists():
    z = np.load(lat)
    if z["nodes"].shape != ng.shape or not np.array_equal(z["edges"], eg):
        print(f"{family} generated lattice loaded from its saved file (the lattice built on this computer differs)", flush=True)
        ng, eg = z["nodes"], z["edges"]
        root, tip = WG.supports(ng)
cases, F = loads_of(ng)
if not exists("07_lattice_generation", f"{family}__layout"):
    save("07_lattice_generation", f"{family}__layout",
         dict(family=family, n_nodes=len(ng), n_members=len(eg), k_paths=g["k_paths"], profile=g["profile"],
              rho=(g["rho"] / g["rho"].max()).tolist(), cell=g["cell"].tolist(), n_nodes_baseline=len(g["baseline"][0]),
              n_members_baseline=len(g["baseline"][1]), t_layout_records=t_layout, mechanisms=SU.mechanisms(ng, eg, root)),
         __file__, arrays=dict(nodes=ng, edges=eg))
t0 = time.perf_counter()
if run == "oneshot183":
    o = DE.oneshot(ng, eg, F, root, tip, E)
    areas = o["areas"]
    chk = DE.check(ng, eg, areas, F, root, tip, E)
    info = dict(converged=None, n_iter=0, counts=dict(truss_struct=2, check_struct=chk["n_struct"], check_buck=chk["n_buck"]))
elif run == "fem183":
    r = DE.optimize(ng, eg, F, root, tip, E, backend="beam", verbose=True)
    areas, chk = r["areas"], r["check"]
    info = dict(converged=r["converged"], n_iter=r["n_iter"], counts=r["counts"], hist=r["hist"])
else:
    raise SystemExit(run)
wall = time.perf_counter() - t0
mass = DE.mass_of(ng, eg, areas)
ref = load("02_reference_designs", family)
save("07_lattice_generation", f"{family}__{run}",
     dict(family=family, run=run, mass=mass, mass_baseline_fem=ref["mass"], dm_vs_baseline_fem_pct=100 * (mass / ref["mass"] - 1),
          check=dict(passed=chk["passed"], sigma_mpa=chk["sigma_mpa"], asm=chk["asm"], tip_mm=chk["tip_mm"], ub_member=chk["ub_member"], joint=chk["joint"]),
          wall_records=wall, **info),
     __file__, arrays=dict(nodes=ng, edges=eg, areas=areas))
print(family, run, "generated %d joints %d members, paths %d | mass %.3f kg (baseline FEM %.3f, %+.2f %%) check %s | %.0f s"
      % (len(ng), len(eg), g["k_paths"], mass, ref["mass"], 100 * (mass / ref["mass"] - 1), chk["passed"], wall), flush=True)
