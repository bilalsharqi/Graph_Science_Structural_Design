# -*- coding: utf-8 -*-
"""Test of the flags on a screening candidate (SI Table S12).

An FEM analysis of the intact design and of every joint hit of the multi-fidelity design of one candidate
(08_candidates_joint_loss.py multifidelity), compared with the graph estimate of the same design. The test is not part
of the design or of its time. Each FEM analysis is saved in logs/checkpoints/ as it is computed.

Writes results/08_candidates_joint_loss/<family>__<index>__multifidelity__fem_of_every_joint_hit.json.
Usage: python3 studies/08_fem_of_every_joint_hit.py <family> <index>"""
from common import *  # noqa: F401,F403

family, i = sys.argv[1], int(sys.argv[2])
FE.set_buckling_solver("records")
name = f"{family}__{i:02d}__multifidelity"
rec = load("08_candidates_joint_loss", name)
z = np.load(RES / "08_candidates_joint_loss" / f"{name}.npz")
n, e, A = z["nodes"], z["edges"], z["areas"]
root, tip = WG.supports(n)
cases, F = loads_of(n)
ids = joint_ids(n, root)
keeps = [DM.joint_hit(n, e, root, j) for j in ids]
t0 = time.perf_counter()
chk = DE.check(n, e, A, F, root, tip, E)                     # the intact design
f = CHECKPOINTS / f"fem_of_every_joint_hit_{family}_{i:02d}.jsonl"
f.parent.mkdir(parents=True, exist_ok=True)
done = {}
if f.exists():
    for line in f.read_text().splitlines():
        d = json.loads(line); done[d["j"]] = d["x"]
fm = None
with open(f, "a") as out:
    for j, keep in zip(ids, keeps):
        if j not in done:
            fm = fm or FE.FrameModel(n, e, A, E, root, tip)
            done[j] = SC.fem_state(fm, keep, F)
            out.write(json.dumps(dict(j=int(j), x=done[j])) + "\n"); out.flush()
u_fem = [done[j]["u"] for j in ids]                          # largest ratio to a limit of every joint hit, FEM
u_graph = rec["u_graph"]                                     # the same from the graph estimate
flagged = {k for k, x in enumerate(u_graph) if x > SC.FLAG}
missed = [int(ids[k]) for k, x in enumerate(u_fem) if x > 1.0 and k not in flagged]
save("08_candidates_joint_loss", f"{name}__fem_of_every_joint_hit",
     dict(family=family, index=i, mass=rec["mass"], intact_passed=bool(chk["passed"]), worst_fem=max(u_fem),
          n_fail=int(sum(x > 1.0 for x in u_fem)), missed=missed, u_fem=u_fem, u_graph=u_graph, wall_records=time.perf_counter() - t0),
     __file__)
print(f"{name}: intact within limits {chk['passed']}, largest ratio to a limit in the FEM {max(u_fem):.3f}, "
      f"failing {sum(x > 1.0 for x in u_fem)}, not flagged {missed}", flush=True)
