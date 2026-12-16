# -*- coding: utf-8 -*-
"""Design for the loss of any joint with the FEM only, the reference design of Fig. 4B (SI Table S10).

The member areas of a reference design are changed until every limit holds under the 183 load cases on the intact
lattice and after a hit at any joint. A working set holds the joint hits that the design is strengthened against
(Stolpe 2019). Each round makes an FEM analysis of every joint hit, adds the joint hits that cause failure to the
working set, and optimizes the member areas for the intact lattice and the joint hits in the working set. The rounds
stop when no joint hit causes failure.

The run is long. Every FEM analysis and every step of an optimization is saved in logs/checkpoints/ as it is computed,
so a run that is started again continues where it stopped and gives the same result.

Writes results/06_design_joint_loss_fem/<family>__fem_flag.json and .npz.
Usage: python3 studies/06_design_joint_loss_fem.py <family>"""
import hashlib

from common import *  # noqa: F401,F403

family, method = sys.argv[1], "fem_flag"           # fem_flag is the name of this design in the saved results
FE.set_buckling_solver("records")
n, e, areas_ref, root, tip = reference(family)
cases, F = loads_of(n)
K = F.shape[1]                                       # number of load cases
ids = joint_ids(n, root)                             # the joints that can be hit
keeps = {j: DM.joint_hit(n, e, root, j) for j in ids}        # for each joint hit, the members that survive
TARGET = 0.99 * ST.BUCK_ALLOW                        # target of the frame buckling load fraction in the area update
opt = dict(amp="local", amp_target=TARGET, damp=0.5, verbose=True)      # settings of the area update with damaged states
MAX_ROUNDS = 8
CK = CHECKPOINTS / f"joint_loss_fem_{family}_{method}"
CK.mkdir(parents=True, exist_ok=True)


def key(*arrays):
    """A short name for a design (and a working set), used to find its saved results."""
    h = hashlib.md5()
    for a in arrays:
        h.update(np.ascontiguousarray(np.asarray(a, float)).tobytes())
    return h.hexdigest()[:16]


t_all = time.perf_counter()
A = areas_ref.copy()                                 # member areas of the design
D, rounds = set(), []                                # the working set and the record of every round
# counts of the work done: structures factorized and buckling solves of the optimizations (opt) and of the FEM analyses of
# joint hits (scan), and FEM analyses of every joint hit (fem_scans). This design makes no graph estimate (gt), and the
# two counters stay in the record because the summary reads them for every design.
tot = dict(opt_struct=0, opt_buck=0, opt_iter=0, scan_struct=0, scan_buck=0, gt_setups=0, gt_states=0, fem_scans=0)


def optimize_areas(A, D):
    """Optimize the member areas for the intact lattice and the joint hits in the working set D, starting from A."""
    f = CK / f"opt_{key(A, sorted(D))}.json"
    saved = json.loads(f.read_text()) if f.exists() else {}
    if "result" in saved:
        r = dict(saved["result"], areas=np.array(saved["result"]["areas"]))
    else:
        t0 = time.perf_counter()
        r = DE.optimize(n, e, F, root, tip, E, states=[keeps[j] for j in sorted(D)], areas0=A, state=saved.get("state"),
                        on_iter=lambda st: f.write_text(json.dumps(dict(state=st))), **opt)
        f.write_text(json.dumps(dict(result=dict(areas=r["areas"].tolist(), mass=r["mass"], converged=r["converged"],
                                                  n_iter=r["n_iter"], counts=r["counts"], t=time.perf_counter() - t0))))
    c = r["counts"]
    tot["opt_struct"] += c["fem_struct"]; tot["opt_buck"] += c["fem_buck"]; tot["opt_iter"] += r["n_iter"]
    return r


def fem_of_joint_hits(A, js):
    """One FEM analysis of design A after each joint hit in js. Returns the results and the time."""
    f = CK / f"scan_{key(A)}.jsonl"
    done = {}
    if f.exists():
        for line in f.read_text().splitlines():
            d = json.loads(line); done[d["j"]] = (d["x"], d["t"])
    fm = None
    with open(f, "a") as out:
        for j in js:
            if j in done:
                continue
            fm = fm or FE.FrameModel(n, e, A, E, root, tip)
            t0 = time.perf_counter(); x = SC.fem_state(fm, keeps[j], F); t = time.perf_counter() - t0
            out.write(json.dumps(dict(j=int(j), x=x, t=t)) + "\n"); out.flush()
            done[j] = (x, t)
    tot["scan_struct"] += len(js) + 1; tot["scan_buck"] += len(js) * K
    return {j: done[j][0] for j in js}, float(sum(done[j][1] for j in js))


passed, final = False, None
for rd in range(MAX_ROUNDS):
    rec = dict(round=rd, mass_before=DE.mass_of(n, e, A))
    sc, t = fem_of_joint_hits(A, ids); tot["fem_scans"] += 1; rec["t_scan_fem"] = t
    viol = {j for j, x in sc.items() if x["u"] > 1.0}            # the joint hits that cause failure
    rec["n_viol_fem"] = len(viol)
    new = viol - D
    if not viol:
        passed, final = True, sc
        rounds.append(rec); break
    rec["added"] = sorted(new)
    D |= new
    t0 = time.perf_counter(); r = optimize_areas(A, D); A = r["areas"]
    rec.update(mass=r["mass"], converged=r["converged"], n_iter=r["n_iter"], t_size=time.perf_counter() - t0)
    rounds.append(rec)
    print(family, method, "round", rd, "added", len(new), "working set", len(D), "mass", round(r["mass"], 3),
          "converged", r["converged"], flush=True)
wall = time.perf_counter() - t_all
m = DE.mass_of(n, e, A)
save("06_design_joint_loss_fem", f"{family}__{method}",
     dict(family=family, method=method, amp=opt["amp"], mass=m, mass_ref=DE.mass_of(n, e, areas_ref),
          premium_pct=100 * (m / DE.mass_of(n, e, areas_ref) - 1), passed=passed, n_states=len(ids), D=sorted(D),
          n_D=len(D), rounds=rounds, totals=tot, wall_records=wall,
          final_scan=None if final is None else {str(j): x["u"] for j, x in final.items()}),
     __file__, arrays=dict(nodes=n, edges=e, areas=A, D=np.array(sorted(D))))
print(f"{family} {method}: mass {m:.3f} kg ({100 * (m / DE.mass_of(n, e, areas_ref) - 1):+.1f} %), within limits {passed}, "
      f"working set {len(D)}, rounds {len(rounds)}, wall {wall:.0f} s", flush=True)
