# -*- coding: utf-8 -*-
"""Resistance after the fracture of each member (SI Section 3).

The change of the electrical resistance after the loss of each member of a reference design, for all members at once
from the intact network (Sherman-Morrison formula). As a test, 30 members are solved again on the damaged network.

Writes results/04_damage_analysis/<family>__resistance.json.
Usage: python3 studies/04_resistance_after_damage.py <family>"""
from common import *  # noqa: F401,F403

family = sys.argv[1]
n, e, areas, root, tip = reference(family)
cases, F = loads_of(n)
cur = np.abs(F[:, case_index(cases)].reshape(-1, 6)[:, 2])
t0 = time.perf_counter()
res = NW.Resistance(n, e, areas, root, cur)
dR, lev = res.member_removal_dR()
t_all = time.perf_counter() - t0
sample = np.linspace(0, len(e) - 1, 30).astype(int)
direct = [float(NW.resistance_change(n, e, areas, root, cur, DM.member_fracture(len(e), k))) for k in sample]
save("04_damage_analysis", f"{family}__resistance",
     dict(family=family, electrode_case=ELECTRODE_CASE, dR=[None if not np.isfinite(x) else float(x) for x in dR],
          bridges=int(np.isnan(dR).sum()), t_all=t_all, sample=sample.tolist(), dR_direct=direct,
          max_diff_direct=float(np.max(np.abs(np.array(direct) - dR[sample])))), __file__)
print(family, "members", len(e), "bridges", int(np.isnan(dR).sum()), "max |closed - direct| %.2e" %
      float(np.max(np.abs(np.array(direct) - dR[sample]))), flush=True)
