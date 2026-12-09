# -*- coding: utf-8 -*-
"""Mesh convergence of the frame FEM (SI Table S6).

On a reference design, with 1, 2, 4 and 8 beam elements per member: the largest stress, the largest frame buckling load
fraction and the largest tip deflection over the 183 load cases, and the six lowest natural frequencies. The studies
use four beam elements per member.

Writes results/02_reference_designs/<family>__mesh.json.
Usage: python3 studies/02_mesh_convergence.py <family>"""
from common import *  # noqa: F401,F403
from latticegraph import modes as MO

family = sys.argv[1]
M_LIST = (1, 2, 4, 8)
FE.set_buckling_solver("records")
n, e, areas, root, tip = reference(family)
cases, F = loads_of(n)
rows = []
t0 = time.perf_counter()
for m in M_LIST:
    FE.set_elements_per_member(m)
    chk = DE.check(n, e, areas, F, root, tip, E)
    pts, el, _ = FE.split_members(n, e, m)
    fr = MO.fem_modes(pts, el, np.repeat(areas, m), root, E)
    rows.append(dict(m=m, sigma_mpa=chk["sigma_mpa"], asm=chk["asm"], tip_mm=chk["tip_mm"], f_hz=fr["f"].tolist(),
                     unknowns=int(fr["n_dof"])))
    print(family, "m = %d: stress %.3f MPa, frame buckling fraction %.4f, tip %.3f mm, frequencies %s Hz"
          % (m, chk["sigma_mpa"], chk["asm"], chk["tip_mm"], np.round(fr["f"], 3)), flush=True)
FE.set_elements_per_member(ELEMENTS)
ref_row = rows[M_LIST.index(8)]
for r in rows:
    r["asm_vs_8_pct"] = 100 * (r["asm"] / ref_row["asm"] - 1)
    r["f_vs_8_pct"] = (100 * (np.array(r["f_hz"]) / np.array(ref_row["f_hz"]) - 1)).tolist()
save("02_reference_designs", f"{family}__mesh", dict(family=family, m=list(M_LIST), rows=rows, elements_used=ELEMENTS,
                                               wall_records=time.perf_counter() - t0), __file__)
