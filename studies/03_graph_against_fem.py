# -*- coding: utf-8 -*-
"""The graph tools against the FEM on intact lattices (Fig. 2, SI Table S8).

(a) Load paths. On a baseline lattice with uniform member areas, for every load case: the current through the lattice as
    an electrical network fed by the vertical loads, and the count of shortest paths from the loaded joints to the root.
    Each is correlated with the FEM stress of the members. The values of the 5 g maneuver are kept for the figures.
(b) Response. On the reference design, for every load case: the member forces, the largest stress and the tip deflection
    of the GT surrogate FEM against the frame FEM.
(c) The number of mechanisms and of states of self-stress of the pin-jointed graph (Pellegrino and Calladine 1986).

Writes results/03_graph_against_fem/<family>.json and .npz.
Usage: python3 studies/03_graph_against_fem.py <family>"""
from common import *  # noqa: F401,F403

family = sys.argv[1]
ke = case_index(loads_of(baseline(family)[0])[0])
# ---- (a) load paths on the lattice with uniform member areas
n0, e0, root0, tip0 = baseline(family)
cases, F0 = loads_of(n0)
a0 = np.full(len(e0), ST.A_INIT)
fm0 = FE.FrameModel(n0, e0, a0, E, root0, tip0)
r0 = fm0.recover(fm0.solve(F0))
sig0 = np.abs(r0["vm"])
r_cur, r_paths, has_fz = [], [], []
cur_ke = paths_ke = None
for k in range(F0.shape[1]):
    fz = F0[:, k].reshape(-1, 6)[:, 2]
    if np.max(np.abs(fz)) <= 0:
        r_cur.append(None); r_paths.append(None); has_fz.append(False); continue
    c = NW.current(n0, e0, a0, F0[:, k], E)
    p = NW.path_count(n0, e0, a0, F0[:, k], E, NW.path_count_mode(family))
    r_cur.append(float(np.corrcoef(c, sig0[:, k])[0, 1])); r_paths.append(float(np.corrcoef(p, sig0[:, k])[0, 1]))
    has_fz.append(True)
    if k == ke:
        cur_ke, paths_ke = c, p
# ---- (b) response of the reference design
n, e, areas, root, tip = reference(family)
_, F = loads_of(n)
fm = FE.FrameModel(n, e, areas, E, root, tip)
rf = fm.recover(fm.solve(F))
tm = SU.GTSurrogateFEM(n, e, areas, E, root, tip)
rt = tm.recover(tm.solve(F))
rows = []
for k, c in enumerate(cases):
    sf, st = rf["vm"][:, k], rt["sigma"][:, k]
    rows.append(dict(case=c.name, sig_fem=float(sf.max() / 1e6), sig_gt=float(st.max() / 1e6),
                     r_stress=float(np.corrcoef(st, sf)[0, 1]), r_force=float(np.corrcoef(rt["N"][:, k], rf["N"][:, k])[0, 1]),
                     tip_fem=float(1e3 * rf["tip"][k]), tip_gt=float(1e3 * rt["tip"][k])))
env_f, env_t = rf["vm"].max(axis=1), rt["sigma"].max(axis=1)
# ---- (c) mechanisms and states of self-stress of the pin-jointed graph
B = tm.Bf.toarray()
rank = int(np.linalg.matrix_rank(B))
jf = len(tm.free) // 3
counts = dict(free_joints=jf, members=len(e), maxwell=int(len(e) - 3 * jf), mechanisms=int(3 * jf - rank),
              self_stress=int(len(e) - rank))
bending = float(np.median((rf["vm"] - np.abs(rf["N"]) / areas[:, None]).max(axis=1) / np.maximum(rf["vm"].max(axis=1), 1)))
save("03_graph_against_fem", family,
     dict(family=family, electrode_case=ELECTRODE_CASE, case_names=[c.name for c in cases], has_vertical_load=has_fz,
          r_current=r_cur, r_paths=r_paths, rows=rows, counts=counts, bending_share_fem=bending,
          envelope=dict(r=float(np.corrcoef(env_t, env_f)[0, 1]), max_fem=float(env_f.max() / 1e6),
                        max_gt=float(env_t.max() / 1e6))),
     __file__,
     arrays=dict(b_nodes=n0, b_edges=e0, b_root=root0, b_current=cur_ke, b_paths=paths_ke, b_sig=sig0[:, ke],
                 r_nodes=n, r_edges=e, r_areas=areas, r_root=root, r_N_fem=rf["N"][:, ke], r_N_gt=rt["N"][:, ke],
                 r_sig_fem=rf["vm"][:, ke], r_sig_gt=rt["sigma"][:, ke],
                 r_current=NW.current(n, e, areas, F[:, ke], E)))
rc = np.array([x for x in r_cur if x is not None]); rp = np.array([x for x in r_paths if x is not None])
print(family, "r current median %.3f [%.3f, %.3f], case %s %.3f | r paths median %.3f | force r min %.5f | stress low %.1f to %.1f %% | tip %.2f %%"
      % (np.median(rc), rc.min(), rc.max(), ELECTRODE_CASE, r_cur[ke], np.median(rp), min(x["r_force"] for x in rows),
         100 * min(x["sig_gt"] / x["sig_fem"] - 1 for x in rows), 100 * max(x["sig_gt"] / x["sig_fem"] - 1 for x in rows),
         100 * max(abs(x["tip_gt"] / x["tip_fem"] - 1) for x in rows)), counts, flush=True)
