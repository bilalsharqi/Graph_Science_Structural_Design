# -*- coding: utf-8 -*-
"""Design for the loss of any joint with the graph tools, the multi-fidelity design (Fig. 4B, SI Table S10).

Starts from the intact design for many load cases (05_design_many_load_cases.py, optimized with the GT surrogate FEM)
and makes it tolerate the loss of any joint with multifidelity.py: the graph estimate of every joint hit builds the
working set, and the FEM analyzes only the flagged joint hits and the joint hits that leave a mechanism.

To test the flags, the script then makes an FEM analysis of the intact design and of every joint hit of the finished
design. This test is not part of the design or of its time.

Every step of the design and every FEM analysis of the test is saved in logs/checkpoints/ as it is computed, so a run
that is started again continues where it stopped.

Reads the records of 05_design_many_load_cases.py and 06_design_joint_loss_fem.py (fem_flag) of the same lattice.
Writes results/06_design_joint_loss_multifidelity/<family>.json and .npz.
Usage: python3 studies/06_design_joint_loss_multifidelity.py <family>"""
from common import *  # noqa: F401,F403
import multifidelity as MF

family = sys.argv[1]
FE.set_buckling_solver("records")
n, e, areas_ref, root, tip = reference(family)
cases, F = loads_of(n)
ids = joint_ids(n, root)                                     # the joints that can be hit
keeps = [DM.joint_hit(n, e, root, j) for j in ids]           # for each joint hit, the members that survive
L = MF.Lattice(n, e, root, tip, F, E, ids, keeps)
L.mechanism = True                                           # the FEM also analyzes the joint hits that leave a mechanism
z = np.load(RES / "05_design_many_load_cases" / f"{family}__truss183.npz")
assert np.array_equal(z["nodes"], n) and np.array_equal(z["edges"], e)
A0 = z["areas"]                                              # the intact design, the start of the design
CK = CHECKPOINTS / f"joint_loss_multifidelity_{family}"
CK.mkdir(parents=True, exist_ok=True)
steps0 = [json.loads(f.read_text()) for f in sorted(CK.glob("step_*.json"))]


def on_step(st):
    (CK / f"step_{st['it']:02d}.json").write_text(json.dumps(st))
    print(family, "step", st["it"], "mass %.3f" % st["mass"], "largest graph estimate %.3f" % max(st["u"]), "working set", len(st["W"]),
          "new", len(st["new"]), "intact within limits", st["intact_ok"], flush=True)


# ---- the multi-fidelity design
A, log = L.design(A0, on_step=on_step, steps0=steps0)
ff = load("06_design_joint_loss_fem", f"{family}__fem_flag")          # the FEM-only design, for the comparison
rec = dict(family=family, mass_fem_only=ff["mass"], working_set_fem_only=ff["D"], mass_ref=DE.mass_of(n, e, areas_ref),
           flag=SC.FLAG, target=MF.TARGET, eta=MF.ETA, damp=MF.DAMP, window=MF.WINDOW, tol=MF.TOL, n_states=len(ids),
           dm_pct=100 * (log["mass"] / ff["mass"] - 1), **log)
rec.update(mechanism_hits=[int(ids[i]) for i in L.mechanism_hits()], t_mechanism_records=L.t_mechanism)
print(family, "multi-fidelity design: settled %.3f kg, confirmed %.3f kg (%+.2f %% against the FEM-only design %.3f kg), "
      "working set %d joint hits (FEM only %d), counts %s"
      % (log["mass_settled"], log["mass"], rec["dm_pct"], ff["mass"], len(log["working_set"]), len(ff["D"]), log["counts"]), flush=True)

# ---- the test of the flags: an FEM analysis of the intact design and of every joint hit of the finished design
chk = DE.check(n, e, A, F, root, tip, E)
f = CK / f"full_{MF.key(A)}.jsonl"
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
u_fem = [done[j]["u"] for j in ids]
flagged = {i for i, x in enumerate(log["u_graph"]) if x > SC.FLAG}
rec.update(evidence=dict(intact_passed=bool(chk["passed"]), worst_fem=max(u_fem), n_fail=int(sum(x > 1.0 for x in u_fem)),
                         missed=[int(ids[i]) for i, x in enumerate(u_fem) if x > 1.0 and i not in flagged]),
           u_fem={str(j): x for j, x in zip(ids, u_fem)})
print(family, "FEM analysis of every joint hit: intact within limits %s, largest ratio to a limit %.3f, failing %d, not flagged %s"
      % (chk["passed"], max(u_fem), rec["evidence"]["n_fail"], rec["evidence"]["missed"]), flush=True)
save("06_design_joint_loss_multifidelity", family, rec, __file__, arrays=dict(nodes=n, edges=e, areas_start=A0, areas=A))
