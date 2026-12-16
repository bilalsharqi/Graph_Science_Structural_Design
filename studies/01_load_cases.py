# -*- coding: utf-8 -*-
"""The 183 design load cases of the wingbox (SI Fig. S2, SI Table S4).

The 61 flight conditions lie on the boundary of the flight envelope of the design load rules for light aircraft
(14 CFR Part 23): maneuvers at positive and negative load factor, gusts between V_C and V_D, rolling between V_A and
V_D with the aileron down and up, and level flight. Each flight condition is combined with three lift distributions
(elliptic, Schrenk and vortex lattice).

Writes results/01_load_cases/loads.json.
Usage: python3 studies/01_load_cases.py"""
from common import *  # noqa: F401,F403

d = LD.derived()
conds = LD.envelope_conditions(d)
cases = LD.design_cases(d)
rows = []
for c in conds:
    rows.append(dict(name=c.name, group=c.group, n=c.n, v=c.v, aileron=c.aileron_deg, **{k: float(v) for k, v in LD.condition_aero(c, d).items()}))
n0, e0, root, tip = baseline("square")
_, F = loads_of(n0)
fz = F.reshape(len(n0), 6, -1)[:, 2].sum(axis=0)
out = dict(n_conditions=len(conds), n_cases=len(cases), models=list(LD.MODELS), aircraft=LD.AIRCRAFT,
           derived={k: float(v) for k, v in d.items() if np.isscalar(v)}, conditions=rows,
           cases=[dict(name=c.name, condition=c.condition, group=c.group, model=c.model, n=c.n, v=c.v,
                       half_lift=c.half_lift, aileron_dlift=c.aileron_dlift) for c in cases],
           total_vertical_load_square=fz.tolist())
save("01_load_cases", "loads", out, __file__)
print(len(conds), "conditions,", len(cases), "cases; groups",
      {g: sum(r["group"] == g for r in rows) for g in ("manoeuvre", "gust", "roll", "level")})
