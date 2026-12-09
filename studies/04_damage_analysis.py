# -*- coding: utf-8 -*-
"""Damage analysis of a reference design (Fig. 3 and Fig. 2B).

Every joint hit, or every member fracture, under the 183 load cases, with the FEM and with the graph estimate.

FEM             One FEM analysis of the damaged lattice for each damaged state.
Graph estimate  The GT surrogate FEM on the damaged lattice, corrected with one FEM analysis of the intact design, and
                a Rayleigh-Ritz estimate of frame buckling. A damaged state is flagged above 0.9 of a limit.
Resistance      For joint hits, the change of the electrical resistance of the lattice.

<start> and <stop> give the range of damaged states, so that a long study can run in parts. Every damaged state is
saved in logs/checkpoints/ as it is computed, so a run that is started again continues where it stopped. Every 25th
damaged state is also solved with the second eigenvalue solver of the package, and the largest difference of the frame
buckling load fractions is recorded.

Writes results/04_damage_analysis/<family>__<kind>__<start>_<stop>.json.
Usage: python3 studies/04_damage_analysis.py <family> <joints|members> <start> <stop>"""
from common import *  # noqa: F401,F403
from common import _default

family, kind, a, b = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
FE.set_buckling_solver("records")
n, e, areas, root, tip = reference(family)
cases, F = loads_of(n)
ids = joint_ids(n, root) if kind == "joints" else list(range(len(e)))
ids = ids[a:b]
rings = 1 if kind == "joints" else 2
t0 = time.perf_counter()
fm = FE.FrameModel(n, e, areas, E, root, tip)
g = SC.GraphScan(n, e, areas, root, tip, F, E)
t_setup = time.perf_counter() - t0
cur = np.abs(F[:, case_index(cases)].reshape(-1, 6)[:, 2])
rows = []
CK = CHECKPOINTS
CK.mkdir(parents=True, exist_ok=True)
ckf = CK / f"damage_analysis_{family}_{kind}_{a}_{b}.jsonl"
done = {}
if ckf.exists():
    for line in ckf.read_text().splitlines():
        if line.strip():
            r = json.loads(line); done[r["id"]] = r
out = open(ckf, "a")
for i, s in enumerate(ids):
    if int(s) in done:
        rows.append(done[int(s)])
        continue
    keep = DM.joint_hit(n, e, root, s) if kind == "joints" else DM.member_fracture(len(e), s)
    t1 = time.perf_counter()
    fr = SC.fem_state(fm, keep, F)
    t_fem = time.perf_counter() - t1
    t1 = time.perf_counter()
    gr = g.state(keep, rings=rings)
    t_gt = time.perf_counter() - t1
    row = dict(id=int(s), cut=int((~keep).sum()), orphans=int(len(fm.orphans(keep))),
               sig=fr["sig"], asm=fr["asm"], tip=fr["tip"], u=fr["u"],
               sig_gt=gr["sig"], asm_gt=gr["asm"], tip_gt=gr["tip"], u_gt=gr["u"], mech=gr["mech"],
               t_fem_records=t_fem, t_gt=t_gt)
    if kind == "joints":
        row["dR"] = float(NW.resistance_change(n, e, areas, root, cur, keep))
    if (a + i) % 25 == 0:
        FE.set_buckling_solver("nastran")
        fn = SC.fem_state(fm, keep, F)
        FE.set_buckling_solver("records")
        x, y = np.array(fr["asm"]), np.array(fn["asm"])
        row["check_nastran_asm_reldiff"] = float(np.max(np.abs(x - y) / np.maximum(np.abs(y), 1e-12)))
    out.write(json.dumps(row, default=_default) + "\n"); out.flush()
    rows.append(row)
    if (i + 1) % 10 == 0:
        print(family, kind, a + i + 1, "of", b, round(time.perf_counter() - t0, 1), "s", flush=True)
save("04_damage_analysis", f"{family}__{kind}__{a}_{b}",
     dict(family=family, kind=kind, start=a, stop=b, n_cases=F.shape[1], case_names=[c.name for c in cases],
          rings=rings, electrode_case=ELECTRODE_CASE, seeds=g.seeds, intact=g.intact, t_setup=t_setup,
          wall=time.perf_counter() - t0, rows=rows), __file__)
print(family, kind, a, b, "done", round(time.perf_counter() - t0, 1), "s", flush=True)
