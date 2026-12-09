# -*- coding: utf-8 -*-
"""Timing of the studies (SI Tables S13 and S14). One process at a time, one thread.

The FEM side does what MSC Nastran does: one assembly and one factorization per structure shared by all its load
cases, the stresses of every member, and one frame buckling eigenvalue solution per load case and structure with six
roots (the "nastran" solver of latticegraph.fem). The frame FEM has four beam elements per member, except in the units
call and statics, where one element per member gives the same member forces and deflections.

Every measurement is appended to results/timing/<pass>/<key>.json. Units:
  call    <family>          one solution of the current and one FEM statics solution (one load case) on the baseline
                            lattice with uniform areas
  statics <family>          the statics of the 183 load cases on the reference design, GT surrogate FEM and frame FEM
  intact  <family> [record] one FEM analysis of the intact design (statics and frame buckling of the 183 load cases),
                            which is the time of one step of an FEM optimization
  state   <family> <joints|members> <i>   one FEM analysis of a sampled damaged state, and the graph estimate of the
                            same damaged state
  gscan   <family> <joints|members> [start stop]   the graph estimate of every damaged state, with its FEM analysis of
                            the intact design (or of a range of damaged states, for a long study run in parts)
  res     <family>          the change of the resistance after every joint hit, and after every member fracture
  fscan   <family> <joints|members> <start> <stop>   FEM analyses of a range of damaged states timed from start to end,
                            a test of the counted FEM times
  task    <family> <truss183|oneshot183|gen_oneshot183|fem183>   a whole design from the lattice and its 183 load cases,
                            with the FEM analysis that verifies it
  screen  <family> <index>  the screening of one candidate with the graph tools (mechanisms, one-shot design, graph
                            estimate of every joint hit)
  design  <family> <study/record>   the FEM analysis of the design in a record of another study (the FEM optimization of a
                            screening candidate): the intact design and three sampled joint hits
  modes   <family>          the six lowest natural modes, frame FEM and GT surrogate FEM

The FEM time of a long task is the number of its FEM analyses, counted in its record, times the median time of one FEM
analysis. summary.py computes it and tests it against tasks timed from start to end (fem183, fscan). Every time is the
median of its repeats. A unit shorter than a second times its two computations in blocks of 10 runs after 3 warm-up
runs, in the order A, B, B, A, so that a slow drift of the computer affects both alike.
Usage: python3 studies/timing.py <pass> <unit> <args...>"""
from common import *  # noqa: F401,F403

PASS, UNIT, ARGS = sys.argv[1], sys.argv[2], sys.argv[3:]
TDIR = RES / "timing" / PASS
TDIR.mkdir(parents=True, exist_ok=True)
FE.set_buckling_solver("nastran")
N_SAMPLE = 6
tic = time.perf_counter


W, N_BLOCK = 3, 10          # warm-up runs and timed runs of a block (units shorter than a second)


def paired(fa, fb, n=N_BLOCK, w=W):
    """Times of fa and fb in blocks A, B, B, A, each of n timed runs after w warm-up runs."""
    out = {0: [], 1: []}
    for k in (0, 1, 1, 0):
        fn = (fa, fb)[k]
        for _ in range(w):
            fn()
        for _ in range(n):
            t0 = tic(); fn(); out[k].append(tic() - t0)
    return out[0], out[1]


def append(key, rec):
    f = TDIR / f"{key}.json"
    d = json.loads(f.read_text()) if f.exists() else []
    d.append(dict(rec, date=time.strftime("%Y-%m-%d %H:%M:%S"), computer=provenance(__file__)["computer"]))
    f.write_text(json.dumps(d, indent=1, default=float))


def sample_ids(n, e, root, kind):
    ids = joint_ids(n, root) if kind == "joints" else list(range(len(e)))
    return [ids[int(k)] for k in np.linspace(0, len(ids) - 1, N_SAMPLE)]


def keep_of(n, e, root, kind, s):
    return DM.joint_hit(n, e, root, s) if kind == "joints" else DM.member_fracture(len(e), s)


family = ARGS[0]
if UNIT == "call":
    n, e, root, tip = baseline(family)
    cases, F = loads_of(n)
    f = F[:, case_index(cases)]
    a = np.full(len(e), ST.A_INIT)

    def fem_call():                       # statics: one element per member gives the forces and deflections
        fm = FE.FrameModel(n, e, a, E, root, tip, elements=1)    # of the converged mesh
        return fm.recover(fm.solve(f))

    def cur_call():
        return NW.current(n, e, a, f, E)

    out = dict(zip(("fem_statics", "current"), paired(fem_call, cur_call)))
    append(f"call__{family}", dict(t_fem_statics=out["fem_statics"], t_current=out["current"]))
    print(family, "FEM statics %.2f ms, current %.3f ms (median)" % (1e3 * np.median(out["fem_statics"]), 1e3 * np.median(out["current"])))

elif UNIT == "statics":
    n, e, areas, root, tip = reference(family)
    cases, F = loads_of(n)
    def fem183():                         # statics: one element per member, as in the unit "call"
        fm = FE.FrameModel(n, e, areas, E, root, tip, elements=1); fm.recover(fm.solve(F))

    def sur183():
        tm = SU.GTSurrogateFEM(n, e, areas, E, root, tip); tm.recover(tm.solve(F))

    tf, tg = paired(fem183, sur183)
    append(f"statics__{family}", dict(t_fem=tf, t_surrogate=tg))
    print(family, "statics 183: FEM %.3f s, surrogate %.4f s (median)" % (np.median(tf), np.median(tg)))

elif UNIT == "intact":
    study = ARGS[1] if len(ARGS) > 1 else "02_reference_designs"
    if study == "02_reference_designs":
        n, e, areas, root, tip = reference(family)
    else:                                                    # the design in a record of another study
        z = np.load(RES / f"{study}.npz"); n, e = z["nodes"], z["edges"]
        areas = z["areas"] if "areas" in z.files else z["areas_fem"]
        root, tip = WG.supports(n)
    cases, F = loads_of(n)
    t = []
    for _ in range(3):
        t0 = tic(); ev = DE.evaluate(n, e, areas, F, root, tip, E, "beam", None, asm=True); t.append(tic() - t0)
    append(f"intact__{family}__{study.replace('/', '__')}", dict(t=t, n_buck=ev["n_buck"]))
    print(family, study, "intact FEM analysis, 183 cases: %.2f s (median)" % np.median(t))

elif UNIT == "state":
    kind, i = ARGS[1], int(ARGS[2])
    n, e, areas, root, tip = reference(family)
    cases, F = loads_of(n)
    s = sample_ids(n, e, root, kind)[i]
    keep = keep_of(n, e, root, kind, s)
    fm = FE.FrameModel(n, e, areas, E, root, tip)
    g = SC.GraphScan(n, e, areas, root, tip, F, E)
    tf, tg = [], []
    for _ in range(3):
        t0 = tic(); SC.fem_state(fm, keep, F); tf.append(tic() - t0)
        t0 = tic(); g.state(keep, rings=1 if kind == "joints" else 2); tg.append(tic() - t0)
    append(f"state__{family}__{kind}", dict(state=int(s), t_fem=tf, t_graph=tg))
    print(family, kind, s, "FEM %.2f s, graph %.4f s (median)" % (np.median(tf), np.median(tg)))

elif UNIT == "gscan":
    kind = ARGS[1]
    n, e, areas, root, tip = reference(family)
    cases, F = loads_of(n)
    ids = joint_ids(n, root) if kind == "joints" else list(range(len(e)))
    a, b = (int(ARGS[2]), int(ARGS[3])) if len(ARGS) > 3 else (0, len(ids))
    keeps = [keep_of(n, e, root, kind, s) for s in ids[a:b]]
    t0 = tic()
    out, t_all, t_setup, g = SC.graph_scan(n, e, areas, root, tip, F, keeps, E, rings=1 if kind == "joints" else 2)
    t = tic() - t0
    key = f"gscan__{family}__{kind}" + ("" if (a, b) == (0, len(ids)) else f"__{a}_{b}")
    append(key, dict(t=t, t_setup=t_setup, n=len(keeps), start=a, stop=b, n_all=len(ids)))
    print(family, kind, "graph scan of %d states: %.1f s (set-up %.1f s)" % (len(keeps), t, t_setup))

elif UNIT == "fscan":
    kind, a, b = ARGS[1], int(ARGS[2]), int(ARGS[3])
    n, e, areas, root, tip = reference(family)
    cases, F = loads_of(n)
    ids = (joint_ids(n, root) if kind == "joints" else list(range(len(e))))[a:b]
    keeps = [keep_of(n, e, root, kind, s) for s in ids]
    t0 = tic(); fm = FE.FrameModel(n, e, areas, E, root, tip); t_model = tic() - t0
    t0 = tic()
    for keep in keeps:
        SC.fem_state(fm, keep, F)
    t = tic() - t0
    append(f"fscan__{family}__{kind}__{a}_{b}", dict(t=t, t_model=t_model, n=len(ids), start=a, stop=b))
    print(family, kind, a, b, "FEM scan of %d states: %.1f s" % (len(ids), t))

elif UNIT == "res":
    n, e, areas, root, tip = reference(family)
    cases, F = loads_of(n)
    cur = np.abs(F[:, case_index(cases)].reshape(-1, 6)[:, 2])
    ids = joint_ids(n, root)
    keeps = [DM.joint_hit(n, e, root, j) for j in ids]
    def every_joint():
        for kp in keeps:
            NW.resistance_change(n, e, areas, root, cur, kp)

    def every_member():
        NW.Resistance(n, e, areas, root, cur).member_removal_dR()

    tj, tm_ = paired(every_joint, every_member)
    append(f"res__{family}", dict(t_joints=tj, t_members=tm_, n_joints=len(ids), n_members=len(e)))
    print(family, "resistance: every joint hit %.2f s, every member %.4f s (median)" % (np.median(tj), np.median(tm_)))

elif UNIT == "task":
    run = ARGS[1]
    n0, e0, root0, tip0 = baseline(family)
    cases0, F0 = loads_of(n0)                                # the lattice and its loads: the input of every task

    def loads_fn(nodes):
        return F0 if nodes.shape == n0.shape and np.array_equal(nodes, n0) else loads_of(nodes)[1]

    n_iter = 0
    t0 = tic()
    if run == "gen_oneshot183":
        g = GEN.generate(family, loads_fn)
        n, e, root, tip = g["nodes"], g["edges"], g["root"], g["tip"]
        cases, F = loads_of(n)                               # the loads of the generated lattice
        t_layout = tic() - t0
    else:
        n, e, root, tip, F = n0, e0, root0, tip0, F0
        t_layout = 0.0
    t1 = tic()
    if run in ("oneshot183", "gen_oneshot183"):
        o = DE.oneshot(n, e, F, root, tip, E); t_graph = tic() - t1
        t2 = tic(); chk = DE.check(n, e, o["areas"], F, root, tip, E); t_check = tic() - t2
        mass = o["mass"]
    elif run == "truss183":
        r = DE.optimize(n, e, F, root, tip, E, backend="truss")
        t_check = r["t_check"]; t_graph = tic() - t1 - t_check; mass = r["mass"]; n_iter = r["n_iter"]
    elif run == "fem183":
        r = DE.optimize(n, e, F, root, tip, E, backend="beam")
        t_graph = 0.0; t_check = 0.0; mass = r["mass"]; n_iter = r["n_iter"]
    else:
        raise SystemExit(run)
    t = tic() - t0
    append(f"task__{family}__{run}", dict(t=t, t_layout=t_layout, t_graph=t_graph, t_check=t_check, mass=mass, n_iter=n_iter))
    print(family, run, "%.1f s (layout %.1f, graph %.2f, FEM check %.1f), mass %.3f, %d iterations"
          % (t, t_layout, t_graph, t_check, mass, n_iter))

elif UNIT == "screen":
    import importlib.util
    spec = importlib.util.spec_from_file_location("screening", Path(__file__).parent / "08_candidate_screening.py")
    screening = importlib.util.module_from_spec(spec); spec.loader.exec_module(screening)
    i = int(ARGS[1])
    p = screening.candidates(family)[i]
    n, e = LA.build(family, **p)
    lat = PAPER_RES / "08_candidate_lattices" / f"{family}__{i:02d}.npz"     # the recorded lattice of this candidate
    if lat.exists():
        z = np.load(lat); n, e = z["nodes"], z["edges"]
    root, tip = WG.supports(n)
    cases, F = loads_of(n)
    ids = joint_ids(n, root)
    keeps = [DM.joint_hit(n, e, root, j) for j in ids]
    t0 = tic()
    mech = SU.mechanisms(n, e, root)
    o = DE.oneshot(n, e, F, root, tip, E)
    SC.graph_scan(n, e, o["areas"], root, tip, F, keeps, E)
    t = tic() - t0
    append(f"screen__{family}__{i:02d}", dict(t_graph=t, n_states=len(ids), mechanisms=mech))
    print(family, i, "screening with the graph tools %.1f s" % t)

elif UNIT == "design":
    study = ARGS[1]
    z = np.load(RES / f"{study}.npz"); n, e = z["nodes"], z["edges"]
    areas = z["areas"] if "areas" in z.files else z["areas_fem"]
    root, tip = WG.supports(n)
    cases, F = loads_of(n)
    ids = joint_ids(n, root)
    sample = [ids[int(k)] for k in np.linspace(0, len(ids) - 1, 3)]
    t = []
    for _ in range(3):
        t0 = tic(); DE.evaluate(n, e, areas, F, root, tip, E, "beam", None, asm=True); t.append(tic() - t0)
    fm = FE.FrameModel(n, e, areas, E, root, tip)
    ts = []
    for s in sample:
        keep = DM.joint_hit(n, e, root, s)
        t0 = tic(); SC.fem_state(fm, keep, F); ts.append(tic() - t0)
    append(f"design__{study.replace('/', '__')}", dict(t_intact=t, t_states=ts, states=[int(s) for s in sample], n_states=len(ids)))
    print(family, study, "FEM analysis, 183 cases: intact %.2f s, damaged %.2f s (median)" % (np.median(t), np.median(ts)))

elif UNIT == "modes":
    from latticegraph import modes as MO
    n, e, areas, root, tip = reference(family)
    pts, el, _ = FE.split_members(n, e, ELEMENTS)          # the frame FEM of the studies
    ae = np.repeat(areas, ELEMENTS)
    k = load("09_natural_frequencies", family)["k_needed"]               # its modes up to the sixth global mode
    tf, tg = paired(lambda: MO.fem_modes(pts, el, ae, root, E, k=k), lambda: MO.gt_modes(n, e, areas, root, E))
    append(f"modes__{family}", dict(t_fem=tf, t_surrogate=tg))
    print(family, "modes: FEM %.3f s, surrogate %.4f s (median)" % (np.median(tf), np.median(tg)))
else:
    raise SystemExit(f"unknown unit {UNIT}")
