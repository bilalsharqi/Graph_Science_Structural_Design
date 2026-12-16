# -*- coding: utf-8 -*-
"""Speedup of the resistance on lattices of other fields (Fig. 2C, SI Table S9).

The time to find the effect of every member fracture with the electrical network, against the time with the FEM, on
lattices of four fields at several sizes: the wingbox (the square lattice with finer cells), a printed shoe midsole, a
porous bone scaffold and a nanowire network (example_lattices.py).

FEM        A new frame model of the lattice after each member fracture, statics of one load case and the member
           stresses, with one beam element per member.
Network    The change of the resistance after each member fracture, from one factorization of the intact network.

The FEM time of one member fracture is the median over three member fractures drawn at random, and the time for every
member fracture is the number of members times that time. The network is timed from start to end. Above 4,096 members
the network time is measured on a random sample of 4,096 members.

Writes results/10_other_fields/<field>__<size>.json and, with "summary", results/10_other_fields/summary.json (the
power law of the speedup of each field).
Usage: python3 studies/10_other_fields.py <field> <size> | summary"""
from common import *  # noqa: F401,F403
try:
    import resource                    # peak memory, not available on Windows
except ImportError:
    resource = None
import example_lattices as EX

OUT = "10_other_fields"
FIELDS = ("wingbox", "midsole", "scaffold", "nanowire")
SIZES = {"wingbox": (1, 2, 3, 4, 5), "midsole": (1.2, 0.85, 0.6, 0.45), "scaffold": (300, 1000, 2000, 3000),
         "nanowire": (1, 2, 4, 8)}
SAMPLE = 4096                    # above this number of members the network is timed on a random sample
tic = time.perf_counter


def model(field, size):
    """The lattice of a field at one size: nodes (m), members, areas, clamped joints, one load case F1 (6 values for each
    joint), the currents fed in at the joints, and the tip joint."""
    if field == "wingbox":
        k = int(size)
        n, e = LA.build("square", ny=14 * k, nx=3 * k, nz=2 * k)
        root, tip = WG.supports(n)
        areas = np.full(len(e), ST.A_INIT)
        cases, F = loads_of(n)
        F1 = F[:, case_index(cases)]
        return n, e, areas, root, F1, np.abs(F1.reshape(-1, 6)[:, 2]), tip
    if field == "midsole":
        L = EX.midsole(cell=float(size), layers=int(round(3 * 1.2 / float(size)))); direction = (0.0, 0.0, -1.0)
    elif field == "scaffold":
        L = EX.scaffold(n_seeds=int(size)); direction = (0.0, 0.0, -1.0)
    elif field == "nanowire":
        L = EX.nanowires(side=float(size)); direction = (-1.0, 0.0, 0.0)       # 260 sticks of length 0.24 per unit area
    else:
        raise SystemExit(f"unknown field {field}")
    n = L["nodes"] * 0.01                                          # cm to m
    e = L["edges"]
    Lm = np.linalg.norm(n[e[:, 1]] - n[e[:, 0]], axis=1)
    areas = np.full(len(e), np.pi * (0.05 * np.median(Lm)) ** 2)
    w = np.asarray(L["inject"], float)
    F1 = np.zeros(6 * len(n))
    for c in range(3):
        F1[c::6] = 100.0 * w * direction[c]
    return n, e, areas, np.asarray(L["ground"], int), F1, w, int(np.argmax(w))


def timed(fn, min_total=1.0, max_rep=20):
    """Median time of one call after one untimed call, repeated to about min_total seconds."""
    fn()
    t0 = tic(); fn(); t1 = tic() - t0
    ts = [t1]
    if t1 < min_total:
        for _ in range(int(min(max_rep, max(3, np.ceil(min_total / max(t1, 1e-6))))) - 1):
            t0 = tic(); fn(); ts.append(tic() - t0)
    return float(np.median(ts))


if sys.argv[1] == "summary":
    recs = [json.loads(p.read_text()) for p in sorted((RES / OUT).glob("*__*.json"))]
    fits = {}
    for field in FIELDS:
        q = sorted([r for r in recs if r["field"] == field], key=lambda r: r["n_elements"])
        if len(q) < 2:
            continue
        x = np.log10([r["n_elements"] for r in q]); y = np.log10([r["speedup"] for r in q])
        b, a = np.polyfit(x, y, 1)
        fits[field] = dict(slope=float(b), intercept=float(a), n_points=len(q), elements=[r["n_elements"] for r in q],
                           speedup=[r["speedup"] for r in q], at_1e6=float(10 ** (a + 6 * b)))
        print(field, "speedup = %.0f x members^%.2f, measured from %d to %d members, at a million members %.0fx"
              % (10 ** a, b, q[0]["n_elements"], q[-1]["n_elements"], 10 ** (a + 6 * b)), flush=True)
    save(OUT, "summary", dict(fits=fits), __file__)
    raise SystemExit

field, size = sys.argv[1], sys.argv[2]
FE.set_elements_per_member(1)                                      # one beam element per member
t0 = tic()
n, e, areas, root, F1, cur, tip = model(field, size)
t_model = tic() - t0
N = len(e)
rng = np.random.default_rng(7)
sample = rng.choice(N, size=4, replace=False)
fm = FE.FrameModel(n, e, areas, E, root, tip)
t_state = []
for j, s in enumerate(sample):
    keep = np.ones(N, bool); keep[s] = False
    if j == 0:
        fm.analyze_damaged(keep, F1, buckle=[])                    # a first run that is not timed
        continue
    t_state.append(timed(lambda: fm.analyze_damaged(keep, F1, buckle=[])))
del fm
t_fem_state = float(np.median(t_state))
ids = np.arange(N) if N <= SAMPLE else np.sort(rng.choice(N, size=SAMPLE, replace=False))


def network_scan():
    res = NW.Resistance(n, e, areas, root, cur)
    return res.member_removal_dR_solves(ids)


t_net = timed(network_scan)
t_set = timed(lambda: NW.Resistance(n, e, areas, root, cur))
check = None
if N <= 2000:                                                      # test against the inverse of the Laplacian
    res = NW.Resistance(n, e, areas, root, cur)
    d1, _ = res.member_removal_dR(); d2 = res.member_removal_dR_solves()
    ok = np.isfinite(d1) & np.isfinite(d2)
    check = float(np.max(np.abs(d1[ok] - d2[ok])))
net_scan = t_net if N <= SAMPLE else t_set + (t_net - t_set) * N / len(ids)
fem_scan = N * t_fem_state
rec = dict(field=field, size=float(size), n_joints=int(len(n)), n_elements=int(N), fem_unknowns=int(len(n) * 6 - 6 * len(root)),
           t_model=t_model, t_fem_state=t_fem_state, t_fem_states=t_state, t_network_scan_timed=t_net, t_network_setup=t_set,
           n_members_timed=int(len(ids)), fem_scan=fem_scan, network_scan=net_scan, speedup=fem_scan / net_scan,
           max_diff_vs_inverse=check, peak_memory_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6 if resource else None)
save(OUT, f"{field}__{size}", rec, __file__)
print(field, size, "%d members: FEM analysis of one member fracture %.4f s, resistance after every member fracture %.3f s, speedup %.0f, %.2f GB"
      % (N, t_fem_state, net_scan, rec["speedup"], rec["peak_memory_gb"]), flush=True)
