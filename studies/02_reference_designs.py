# -*- coding: utf-8 -*-
"""The reference designs, the FEM optimization that every design with the graph tools is compared with.

The member areas of a baseline lattice are optimized for the 183 load cases with an FEM analysis in every step,
starting from uniform areas of 100 mm^2. The optimization stops when the mass varies by less than 1 % over five steps
and the FEM analysis finds every limit satisfied under every load case.

Writes results/02_reference_designs/<family>.json and .npz.
Usage: python3 studies/02_reference_designs.py <family>"""
from common import *  # noqa: F401,F403

family = sys.argv[1]
FE.set_buckling_solver("records")
n, e, root, tip = baseline(family)
cases, F = loads_of(n)
t0 = time.perf_counter()
r = DE.optimize(n, e, F, root, tip, E, backend="beam", verbose=True)
wall = time.perf_counter() - t0
chk = r["check"]
per = chk["per"][0]
names = [c.name for c in cases]
rec = dict(family=family, n_joints=len(n), n_members=len(e), n_root=len(root), n_cases=F.shape[1],
           mass=r["mass"], converged=r["converged"], n_iter=r["n_iter"], n_checks=r["n_checks"], counts=r["counts"],
           wall_records=wall, hist=r["hist"],
           check=dict(passed=chk["passed"], sigma_mpa=chk["sigma_mpa"], asm=chk["asm"], tip_mm=chk["tip_mm"], ub_member=chk["ub_member"], joint=chk["joint"]),
           per_case=dict(sigma_mpa=(per["sigma"] / 1e6).tolist(), asm=per["asm"].tolist(), tip_mm=(1e3 * per["tip"]).tolist()),
           worst=dict(sigma=names[int(np.argmax(per["sigma"]))], asm=names[int(np.argmax(per["asm"]))],
                      tip=names[int(np.argmax(per["tip"]))]),
           min_area_share=float(np.mean(r["areas"] <= 1.01 * ST.A_MIN)))
save("02_reference_designs", family, rec, __file__, arrays=dict(nodes=n, edges=e, areas=r["areas"]))
print(family, "mass %.3f kg, %d iterations, converged %s, check %s (sigma %.0f MPa, asm %.3f, tip %.0f mm), %.0f s"
      % (r["mass"], r["n_iter"], r["converged"], chk["passed"], chk["sigma_mpa"], chk["asm"], chk["tip_mm"], wall), flush=True)
