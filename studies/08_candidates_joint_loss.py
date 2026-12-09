# -*- coding: utf-8 -*-
"""Candidate screening with a damage requirement (SI Table S12).

  oneshot <family> <start> <stop>   For every candidate of 08_candidate_screening.py without a mechanism, the one-shot
                                    design for the intact lattice and every joint hit. Its mass ranks the candidates.
  rank                              Prints the ranking and the five lightest candidates.
  multifidelity <family> <index>    The multi-fidelity design for the loss of any joint (multifidelity.py) of one
                                    candidate, starting from its intact design with the GT surrogate FEM. Every step
                                    is saved in logs/checkpoints/ so that a run can be started again.

Reads the records of 08_candidate_screening.py.
Writes results/08_candidates_joint_loss/<family>__<index>__oneshot.json and <family>__<index>__multifidelity.json, each
with its .npz.
Usage: python3 studies/08_candidates_joint_loss.py oneshot <family> <start> <stop> | rank | multifidelity <family> <index>"""
import importlib.util

from common import *  # noqa: F401,F403
import multifidelity as MF

STUDY = "08_candidates_joint_loss"
N_LIGHTEST = 5
_spec = importlib.util.spec_from_file_location("screening", Path(__file__).parent / "08_candidate_screening.py")
SCREENING = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(SCREENING)


def lattice(family, i):
    """Candidate i of the family: its screening record and the lattice with its load cases and joint hits."""
    rec = load("08_candidate_screening", f"{family}__{i:02d}")
    z = np.load(RES / "08_candidate_screening" / f"{family}__{i:02d}.npz")
    n, e = z["nodes"], z["edges"]
    root, tip = WG.supports(n)
    cases, F = loads_of(n)
    ids = joint_ids(n, root)
    keeps = [DM.joint_hit(n, e, root, j) for j in ids]
    assert ids == rec["joint_ids"]
    return rec, MF.Lattice(n, e, root, tip, F, E, ids, keeps)


def base(rec):
    """What every record of this study repeats from the screening record of the candidate."""
    return dict(family=rec["family"], index=rec["index"], params=rec["params"], n_nodes=rec["n_nodes"],
                n_members=rec["n_members"], n_states=rec["n_states"], mechanisms=rec["mechanisms"],
                mass_intact_oneshot=rec["mass_oneshot"], mass_intact_fem=rec["mass_fem"],
                flag=SC.FLAG, target=MF.TARGET, eta=MF.ETA, damp=MF.DAMP, window=MF.WINDOW, tol=MF.TOL)


def candidates(family):
    """The candidates of the family without a mechanism."""
    return [i for i in range(SCREENING.N_CAND[family]) if not load("08_candidate_screening", f"{family}__{i:02d}")["mechanisms"]]


def run_oneshot(family, a, b):
    for i in candidates(family):
        name = f"{family}__{i:02d}__oneshot"
        if not a <= i < b or exists(STUDY, name):
            continue
        rec, L = lattice(family, i)
        t0 = time.perf_counter()
        A = DE.oneshot(L.n, L.e, L.F, L.root, L.tip, E, states=L.keeps)["areas"]
        t = time.perf_counter() - t0
        save(STUDY, name, dict(base(rec), mass=L.mass(A), t_oneshot_records=t), __file__,
             arrays=dict(nodes=L.n, edges=L.e, areas=A))
        print(f"{family} {i:2d} one-shot design for every joint hit {L.mass(A):.3f} kg (intact one-shot design "
              f"{rec['mass_oneshot']:.3f}, intact FEM optimization {rec['mass_fem']:.3f}) | {t:.1f} s", flush=True)


def run_multifidelity(family, i):
    name = f"{family}__{i:02d}__multifidelity"
    if exists(STUDY, name):
        return
    rec, L = lattice(family, i)
    L.mechanism = True                       # the FEM also analyzes the joint hits that leave a mechanism
    # the start: the intact design, 20 steps of the optimization with the GT surrogate FEM and no FEM analysis
    t0 = time.perf_counter()
    r = DE.optimize(L.n, L.e, L.F, L.root, L.tip, E, backend="truss", max_iter=20, window=21)
    t_start = time.perf_counter() - t0
    A0 = r["areas"]
    CK = CHECKPOINTS / f"candidate_multifidelity_{family}_{i:02d}"
    CK.mkdir(parents=True, exist_ok=True)
    steps0 = [json.loads(f.read_text()) for f in sorted(CK.glob("step_*.json"))]

    def on_step(st):
        (CK / f"step_{st['it']:02d}.json").write_text(json.dumps(st))
        print(f"{family} {i:2d} step {st['it']} mass {st['mass']:.3f} largest graph estimate {max(st['u']):.3f} "
              f"working set {len(st['W'])} new {len(st['new'])}", flush=True)

    A, log = L.design(A0, on_step=on_step, steps0=steps0)
    log.update(t_start_records=t_start, mass_start=L.mass(A0))
    log.update(mechanism_hits=[int(L.ids[k]) for k in L.mechanism_hits()], t_mechanism_records=L.t_mechanism)
    save(STUDY, name, dict(base(rec), **log), __file__, arrays=dict(nodes=L.n, edges=L.e, areas_start=A0, areas=A))
    c0 = log["confirm"][0]
    print(f"{family} {i:2d} multi-fidelity design: start {L.mass(A0):.3f} kg, settled {log['mass_settled']:.3f} kg, confirmed "
          f"{log['mass']:.3f} kg, working set {len(log['working_set'])}, steps {log['counts']['steps']}, analyzed with the FEM "
          f"{c0['n_flag']} failing {c0['n_fail']}, rounds {len(log['confirm'])}, FEM analyses of joint hits "
          f"{log['counts']['fem_hits']} | {log['wall_records']:.0f} s", flush=True)


def rank():
    rows = []
    for fam in FAMILIES:
        for i in candidates(fam):
            if exists(STUDY, f"{fam}__{i:02d}__oneshot"):
                o = load(STUDY, f"{fam}__{i:02d}__oneshot")
                rows.append(dict(family=fam, index=i, mass=o["mass"], intact_fem=o["mass_intact_fem"],
                                 intact_oneshot=o["mass_intact_oneshot"]))
    rows.sort(key=lambda r: r["mass"])
    print("rank  family      index  one-shot design for every joint hit (kg)  intact one-shot design (kg)  intact FEM optimization (kg)")
    for k, r in enumerate(rows):
        print(f"{k + 1:4d}  {r['family']:10s} {r['index']:5d}  {r['mass']:40.3f}  {r['intact_oneshot']:27.3f}  {r['intact_fem']:28.3f}")
    lightest = [(r["family"], r["index"]) for r in rows[:N_LIGHTEST]]
    print("the five lightest candidates:", lightest)
    return rows, lightest


if __name__ == "__main__":
    FE.set_buckling_solver("records")
    what = sys.argv[1]
    if what == "oneshot":
        run_oneshot(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    elif what == "rank":
        rank()
    elif what == "multifidelity":
        run_multifidelity(sys.argv[2], int(sys.argv[3]))
    else:
        raise SystemExit(what)
