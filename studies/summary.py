# -*- coding: utf-8 -*-
"""The results of the studies, computed from the saved results in results/. Every number that the paper reports comes from
here. Writes results/summary.json, every number that the paper reports.
(10_other_fields.py writes its own summary to results/10_other_fields/summary.json.)

Times and speedups. Every time comes from the two timing runs in results/timing/ (timing.py). The time of a run is the
median of its repeats, and a reported time is the average of the two runs. The speedups of each run alone are kept to
show that the two runs agree.
The FEM time of a long task is the number of FEM analyses of the task, counted in its record, times the median time of
one FEM analysis of that design. The graph tools are timed from start to end, with their FEM analyses. As a test of
the counted FEM times, the FEM optimization of two lattices and the FEM analysis of every joint hit of the square
lattice were also timed from start to end.
Usage: python3 studies/summary.py"""
from common import *  # noqa: F401,F403
import glob
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

SA, BA, TA = SC.SA, SC.BA, SC.TA
OUT = {}
GROUPS = ("manoeuvre", "gust", "roll", "level")
LIFT = ("elliptic", "schrenk", "vlm")
TD = RES / "timing"


def med(x):
    return float(np.median(np.asarray(x, float)))


def util(sig, asm, tip):
    return SC.utilization(sig, asm, tip)


def rho(a, b):
    return float(spearmanr(a, b).correlation)


# ---------------------------------------------------------------- load cases and reference designs
L = load("01_load_cases", "loads")
cond_group = {c["name"]: c["group"] for c in L["conditions"]}


def subgroup(c):
    """The line of the flight envelope a condition lies on."""
    if c["group"] == "manoeuvre":
        return "maneuver_pos" if c["n"] > 0 else "maneuver_neg"
    if c["group"] == "gust":
        return "gust_up" if c["name"].startswith("gust+") else "gust_down"
    if c["group"] == "roll":
        return "roll_down" if c["aileron"] > 0 else "roll_up"
    return "level"


sub = {}
for c in L["conditions"]:
    sub.setdefault(subgroup(c), []).append(c)
OUT["loads"] = dict(n_conditions=L["n_conditions"], n_cases=L["n_cases"], models=L["models"],
                    groups={g: sum(c["group"] == g for c in L["conditions"]) for g in GROUPS},
                    n_range=[min(c["n"] for c in L["conditions"]), max(c["n"] for c in L["conditions"])],
                    v_range=[min(c["v"] for c in L["conditions"]), max(c["v"] for c in L["conditions"])],
                    derived=L["derived"], aircraft=L["aircraft"],
                    subgroups={k: dict(n=len(v), v=[min(c["v"] for c in v), max(c["v"] for c in v)],
                                       load_factor=[min(c["n"] for c in v), max(c["n"] for c in v)],
                                       aileron=[min(c["aileron"] for c in v), max(c["aileron"] for c in v)])
                               for k, v in sub.items()})
OUT["reference"] = {f: {k: load("02_reference_designs", f)[k] for k in ("mass", "n_iter", "converged", "check", "worst", "n_joints",
                                                                  "n_members", "n_root", "min_area_share", "counts")}
                    for f in FAMILIES}

# ---------------------------------------------------------------- graph tools against the FEM on intact lattices
p3 = {}
for f in FAMILIES:
    r = load("03_graph_against_fem", f)
    rc = np.array([x for x in r["r_current"] if x is not None]); rp = np.array([x for x in r["r_paths"] if x is not None])
    ke = r["case_names"].index(r["electrode_case"])
    rows = r["rows"]
    es = np.array([x["sig_gt"] / x["sig_fem"] - 1 for x in rows]); et = np.array([x["tip_gt"] / x["tip_fem"] - 1 for x in rows])
    sf = np.array([x["sig_fem"] for x in rows]); sg = np.array([x["sig_gt"] for x in rows])
    p3[f] = dict(r_current_case=r["r_current"][ke], r_paths_case=r["r_paths"][ke], r_current_median=med(rc),
                 r_current_range=[float(rc.min()), float(rc.max())], r_paths_median=med(rp),
                 r_paths_range=[float(rp.min()), float(rp.max())], n_cases_vertical=int(sum(r["has_vertical_load"])),
                 r_force_min=float(min(x["r_force"] for x in rows)), r_stress_median=med([x["r_stress"] for x in rows]),
                 sig_low_pct=[float(-100 * es.max()), float(-100 * es.min())], tip_max_pct=float(100 * np.abs(et).max()),
                 rho_cases_sig=rho(sg, sf), worst_case_same=bool(np.argmax(sf) == np.argmax(sg)),
                 counts=r["counts"], bending_share=r["bending_share_fem"], envelope=r["envelope"])
OUT["p3"] = p3


# ---------------------------------------------------------------- damage analysis
def scan_records(f, kind):
    """The records of the damage analysis of one lattice and their rows (one row for each damaged state, in the order of
    the damaged states)."""
    files = sorted(glob.glob(str(RES / "04_damage_analysis" / f"{f}__{kind}__*_*.json")))
    recs_ = [json.loads(Path(x).read_text()) for x in files]
    rows = {}
    for r in recs_:
        for x in r["rows"]:
            rows[x["id"]] = x
    return recs_, [rows[k] for k in sorted(rows)]


p4 = {}
for f in FAMILIES:
    p4[f] = {}
    n_, e_, a_, root_, tip_ = reference(f)
    for kind in ("joints", "members"):
        recs_, R = scan_records(f, kind)
        n_expected = len(joint_ids(n_, root_)) if kind == "joints" else len(e_)
        if len(R) != n_expected:
            p4[f][kind] = dict(complete=False, n=len(R), n_expected=n_expected)
            continue
        names = recs_[0]["case_names"]
        U = np.array([util(r["sig"], r["asm"], r["tip"]) for r in R])            # (states, cases)
        UG = np.array([util(r["sig_gt"], r["asm_gt"], r["tip_gt"]) for r in R])
        u, ug = U.max(axis=1), UG.max(axis=1)
        fail, flag = u > 1.0, ug > SC.FLAG
        pair_fail = U > 1.0
        missed = []
        for i in np.where(fail & ~flag)[0]:
            k = int(np.argmax(U[i])); r = R[i]
            which = ["stress", "frame buckling", "tip"][int(np.argmax([r["sig"][k] / SA, r["asm"][k] / BA, r["tip"][k] / TA]))]
            missed.append(dict(id=r["id"], u=float(u[i]), u_graph=float(ug[i]), case=names[k], limit=which, cut=r["cut"],
                               orphans=r["orphans"], mech=r["mech"]))
        kf = np.where(pair_fail)[1]
        intact = recs_[0]["intact"]
        rec = dict(complete=True, n=len(R), n_cases=U.shape[1], n_fail=int(fail.sum()), n_flag=int(flag.sum()),
                   n_found=int((fail & flag).sum()), n_false=int((flag & ~fail).sum()), missed=missed,
                   fail_pairs=int(pair_fail.sum()), pairs=int(U.size),
                   fail_by_limit=dict(stress=int(sum(max(r["sig"]) > SA for r in R)),
                                      buckling=int(sum(max(r["asm"]) > BA for r in R)),
                                      tip=int(sum(max(r["tip"]) > TA for r in R))),
                   fail_pairs_by_group={g: int(sum(cond_group[names[k].split("|")[0]] == g for k in kf)) for g in GROUPS},
                   fail_pairs_by_lift={m: int(sum(names[k].split("|")[1] == m for k in kf)) for m in LIFT},
                   fail_cases=sorted({names[k] for k in kf}),
                   rho_pairs=rho(UG.ravel(), U.ravel()), rho_states=rho(ug, u),
                   worst_u=float(u.max()), worst_u_graph=float(ug.max()),
                   u_intact=float(util(np.array(intact["sig"]), np.array(intact["asm"]), np.array(intact["tip"])).max()),
                   seeds=[names[k] for k in recs_[0]["seeds"]],
                   nastran_check_max_reldiff=float(max(r["check_nastran_asm_reldiff"] for r in R if "check_nastran_asm_reldiff" in r)),
                   n_nastran_checks=int(sum("check_nastran_asm_reldiff" in r for r in R)),
                   n_mech_states=int(sum(len(r["mech"]) > 0 for r in R)))
        if kind == "joints":
            dR = np.array([r["dR"] for r in R])
            rec.update(dR_fail_above1=int((fail & (dR > 1.0)).sum()), dR_nonfail_above1=int((~fail & (dR > 1.0)).sum()),
                       n_nonfail=int((~fail).sum()), dR_min_fail=float(dR[fail].min()) if fail.any() else None,
                       dR_median_nonfail=med(dR[~fail]) if (~fail).any() else None, rho_dR_u=rho(dR, u))
        else:
            rf = RES / "04_damage_analysis" / f"{f}__resistance.json"
            if rf.exists():
                rr = json.loads(rf.read_text())
                dR = np.array([np.nan if x is None else x for x in rr["dR"]])
                fin = np.isfinite(dR)
                rec.update(dR_fail_above1=int((fail & (dR > 1.0)).sum()), dR_nonfail_above1=int((~fail & (dR > 1.0)).sum()),
                           n_nonfail=int((~fail).sum()), bridges=rr["bridges"], fail_bridges=int((fail & ~fin).sum()),
                           dR_min_fail=float(np.nanmin(dR[fail])) if (fail & fin).any() else None,
                           rho_dR_u=rho(dR[fin], u[fin]))
        p4[f][kind] = rec
        p4[f].setdefault("_U", {})[kind] = (U, UG)
    if all(p4[f].get(k, {}).get("complete") for k in ("joints", "members")):
        (Uj, UGj), (Um, UGm) = p4[f]["_U"]["joints"], p4[f]["_U"]["members"]
        U, UG = np.vstack([Uj, Um]), np.vstack([UGj, UGm])
        u, ug = U.max(axis=1), UG.max(axis=1)
        q = {k: sum(p4[f][kind][k] for kind in ("joints", "members")) for k in ("n", "n_fail", "n_flag", "n_found", "n_false",
                                                                              "fail_pairs", "pairs")}
        p4[f]["all"] = dict(q, rho_pairs=rho(UG.ravel(), U.ravel()), rho_states=rho(ug, u),
                            missed=p4[f]["joints"]["missed"] + p4[f]["members"]["missed"])
    p4[f].pop("_U", None)
OUT["p4"] = p4

# ---------------------------------------------------------------- design for many load cases with the graph tools
p5 = {}
for f in FAMILIES:
    p5[f] = {}
    a1 = np.load(RES / "02_reference_designs" / f"{f}.npz")["areas"]
    for run in ("truss183", "oneshot183"):
        if exists("05_design_many_load_cases", f"{f}__{run}"):
            r = load("05_design_many_load_cases", f"{f}__{run}")
            a2 = np.load(RES / "05_design_many_load_cases" / f"{f}__{run}.npz")["areas"]
            p5[f][run] = dict(mass=r["mass"], dm_pct=r["dm_pct"], passed=r["check"]["passed"], n_checks=r["n_checks"],
                              n_iter=r["n_iter"], counts=r["counts"], check=r["check"], min_area_share=r["min_area_share"],
                              areas_r=float(np.corrcoef(a1, a2)[0, 1]), areas_median_reldiff=med(np.abs(a2 / a1 - 1)))
OUT["p5"] = p5

# ---------------------------------------------------------------- design for the loss of any joint, FEM only
p6 = {}
for f in FAMILIES:
    if exists("06_design_joint_loss_fem", f"{f}__fem_flag"):
        r = load("06_design_joint_loss_fem", f"{f}__fem_flag")
        p6[f] = dict(fem_flag=dict(mass=r["mass"], mass_ref=r["mass_ref"], premium=r["premium_pct"], passed=r["passed"],
                                   n_states=r["n_states"], n_D=r["n_D"], D=r["D"], rounds=len(r["rounds"]), totals=r["totals"],
                                   viol_fem=[x.get("n_viol_fem") for x in r["rounds"]],
                                   missed=sum(len(x.get("missed", [])) for x in r["rounds"]),
                                   final_worst=max(r["final_scan"].values()) if r.get("final_scan") else None))
    if exists("06_design_joint_loss_multifidelity", f) and f in p6:
        r = load("06_design_joint_loss_multifidelity", f)
        c = r["counts"]
        # FEM analyses: one FEM analysis of the intact design per graph estimate of every joint hit, the FEM analyses of
        # the flagged joint hits and of the joint hits that leave a mechanism, and those of the joint hits that are corrected
        p6[f]["multifidelity"] = dict(mass=r["mass"], mass_ref=r["mass_ref"], premium=100 * (r["mass"] / r["mass_ref"] - 1),
                                      dm_pct=100 * (r["mass"] / p6[f]["fem_flag"]["mass"] - 1), n_states=r["n_states"],
                                      n_working_set=len(r["working_set"]), n_mechanism_hits=len(r["mechanism_hits"]),
                                      counts=c, fem_analyses=c["graph_estimates"] + c["fem_hits"] + c["fix_struct"],
                                      worst_fem=r["evidence"]["worst_fem"], missed=len(r["evidence"]["missed"]))
        t = p6[f]["fem_flag"]["totals"]
        p6[f]["fem_flag"]["fem_analyses"] = sum(v for k, v in t.items() if k.endswith("_struct") and k not in ("oneshot_truss_struct", "truss_struct"))
OUT["p6"] = p6

# ---------------------------------------------------------------- lattice generation
p7 = {}
for f in FAMILIES:
    if exists("07_lattice_generation", f"{f}__layout"):
        lay = load("07_lattice_generation", f"{f}__layout")
        p7[f] = dict(n_nodes=lay["n_nodes"], n_members=lay["n_members"], k_paths=lay["k_paths"], mechanisms=lay["mechanisms"],
                     n_nodes_baseline=lay["n_nodes_baseline"], n_members_baseline=lay["n_members_baseline"],
                     rho=lay["rho"], cell=lay["cell"])
        for run in ("fem183", "oneshot183"):
            if exists("07_lattice_generation", f"{f}__{run}"):
                r = load("07_lattice_generation", f"{f}__{run}")
                p7[f][run] = dict(mass=r["mass"], dm_pct=r["dm_vs_baseline_fem_pct"], passed=r["check"]["passed"],
                                  check=r["check"], n_iter=r.get("n_iter"), counts=r.get("counts"))
OUT["p7"] = p7


# ---------------------------------------------------------------- candidate screening
def hit_weights(nodes, ids, n=20000, seed=2027):
    """Share of uniformly random impact sites on the planform (either skin) that map to each joint
    (the nearest joint of the chosen skin), normalized over the joints that can be hit."""
    w = WG.wingbox()
    rng = np.random.default_rng(seed)
    lam = float(w.taper_ratio)
    eta, xi, uu = rng.random((3, 4 * n))
    ok = uu <= 1.0 - (1.0 - lam) * eta
    eta, xi = eta[ok][:n], xi[ok][:n]
    top = rng.random(len(eta)) < 0.5
    y = eta * w.span
    xle, c = WG.planform_xle_and_chord(y, w)
    x = np.asarray(xle) + xi * np.asarray(c)
    z = nodes[:, 2]
    wts = np.zeros(len(nodes))
    for mask_s, skin in ((top, np.abs(z - z.max()) < 1e-6), (~top, np.abs(z - z.min()) < 1e-6)):
        idx = np.where(skin)[0]
        _, k = cKDTree(nodes[idx][:, :2]).query(np.c_[x[mask_s], y[mask_s]])
        np.add.at(wts, idx[k], 1.0)
    wts = wts / wts.sum()
    out = wts[np.asarray(ids)]
    return out / out.sum()


def pareto(m, p):
    idx = []
    for i in range(len(m)):
        if np.isfinite(m[i]) and not np.any((m <= m[i]) & (p <= p[i]) & ((m < m[i]) | (p < p[i]))):
            idx.append(i)
    return set(idx)


def screening(rows8, sel):
    fam = np.array([r["family"] for r in rows8]); m_os = np.array([r["mass_graph"] for r in rows8])            # the mass of the design with the graph tools
    m_fem = np.array([r["mass_fem"] for r in rows8])
    p_fem = np.array([r["p_fem"] for r in rows8]); p_gt = np.array([r["p_gt"] for r in rows8])
    P_fem = pareto(np.where(sel, m_fem, np.inf), np.where(sel, p_fem, np.inf))
    P_gt = pareto(np.where(sel, m_os, np.inf), np.where(sel, p_gt, np.inf))
    rng_b = np.random.default_rng(7); idx = np.where(sel)[0]; bm, bp = [], []
    for _ in range(4000):
        b = rng_b.choice(idx, len(idx), replace=True)
        bm.append(spearmanr(m_os[b], m_fem[b]).correlation); bp.append(spearmanr(p_gt[b], p_fem[b]).correlation)
    tot = ((p_fem[sel] - p_fem[sel].mean()) ** 2).sum()
    within = sum(((p_fem[sel & (fam == g)] - p_fem[sel & (fam == g)].mean()) ** 2).sum() for g in np.unique(fam[sel]))
    return dict(n=int(sel.sum()), rho_mass=rho(m_os[sel], m_fem[sel]), rho_p=rho(p_gt[sel], p_fem[sel]),
                rho_mass_ci95=[float(np.nanpercentile(bm, 2.5)), float(np.nanpercentile(bm, 97.5))],
                rho_p_ci95=[float(np.nanpercentile(bp, 2.5)), float(np.nanpercentile(bp, 97.5))],
                rho_mass_within={g: rho(m_os[sel & (fam == g)], m_fem[sel & (fam == g)]) for g in np.unique(fam[sel])},
                rho_p_within={g: rho(p_gt[sel & (fam == g)], p_fem[sel & (fam == g)]) for g in np.unique(fam[sel])},
                p_fem_by_family={g: dict(mean=float(p_fem[sel & (fam == g)].mean()), min=float(p_fem[sel & (fam == g)].min()),
                                         max=float(p_fem[sel & (fam == g)].max())) for g in np.unique(fam[sel])},
                between_family_share_p=float(1 - within / tot) if tot > 0 else None,
                graph_over_fem_pct=dict(median=float(100 * np.median(m_os[sel] / m_fem[sel] - 1)),
                                          min=float(100 * np.min(m_os[sel] / m_fem[sel] - 1)),
                                          max=float(100 * np.max(m_os[sel] / m_fem[sel] - 1))),
                pareto_fem=sorted(int(i) for i in P_fem), pareto_gt=sorted(int(i) for i in P_gt),
                pareto_overlap=len(P_fem & P_gt), n_pareto_fem=len(P_fem), n_pareto_gt=len(P_gt))


rows8 = []
for fn in sorted(glob.glob(str(RES / "08_candidate_screening" / "*__[0-9][0-9].json"))):
    r = json.loads(Path(fn).read_text())
    z = np.load(fn.replace(".json", ".npz"))
    wts = hit_weights(z["nodes"], r["joint_ids"])
    r["p_fem"] = float(np.sum(wts * (np.array(r["u_fem"]) > 1))); r["p_gt"] = float(np.sum(wts * (np.array(r["u_gt"]) > 1)))
    rows8.append(r)
if rows8:
    rigid = np.array([r["mechanisms"] == 0 for r in rows8])
    OUT["p8"] = dict(n=len(rows8), per_family={g: sum(r["family"] == g for r in rows8) for g in FAMILIES}, n_rigid=int(rigid.sum()),
                     mechanism_candidates=[f"{r['family']} {r['index']}" for r in rows8 if r["mechanisms"] > 0],
                     rigid=screening(rows8, rigid), all=screening(rows8, np.ones(len(rows8), bool)),
                     graph_fail_check=[f"{r['family']} {r['index']}" for r in rows8 if not r["graph_check"]["passed"]],
                     fem_not_converged=[f"{r['family']} {r['index']}" for r in rows8 if not r["fem_converged"]],
                     rows=[dict(family=r["family"], index=r["index"], params=r["params"], n_nodes=r["n_nodes"],
                                n_members=r["n_members"], n_states=r["n_states"], mass_oneshot=r["mass_oneshot"], mass_graph=r["mass_graph"],
                                mass_fem=r["mass_fem"], p_fem=r["p_fem"], p_gt=r["p_gt"], mechanisms=r["mechanisms"],
                                graph_pass=r["graph_check"]["passed"], ub_member=r["graph_check"]["ub_member"], fem_iter=r["fem_iter"],
                                fem_converged=r["fem_converged"]) for r in rows8])

# ---------------------------------------------------------------- natural frequencies
p9 = {}
for f in FAMILIES:
    if exists("09_natural_frequencies", f):
        r = load("09_natural_frequencies", f)
        p9[f] = {k: r[k] for k in ("names", "axial_share", "f_fem", "f_gt_paired", "d_gt_pct", "mac", "f_frame_lumped",
                                   "d_frame_lumped_pct", "mac_frame_lumped", "n_modes", "n_pair", "n_dof_fem", "n_dof_gt")}
        if exists("09_natural_frequencies", f"{f}__nastran"):
            q = load("09_natural_frequencies", f"{f}__nastran")
            p9[f]["nastran"] = {k: q[k] for k in ("f_nastran_paired", "d_fem_vs_nastran_pct", "mac", "nastran_version",
                                                  "run_date", "listing")}
OUT["p9"] = p9
nas = [abs(x) for f in p9 if "nastran" in p9[f] for x in p9[f]["nastran"]["d_fem_vs_nastran_pct"]]
if nas:
    OUT["p9_nastran"] = dict(n_modes=len(nas), max_abs_pct=max(nas), second_max_abs_pct=sorted(nas)[-2],
                             min_mac=min(x for f in p9 if "nastran" in p9[f] for x in p9[f]["nastran"]["mac"]),
                             version=sorted({p9[f]["nastran"]["nastran_version"] for f in p9 if "nastran" in p9[f]}),
                             run_date=sorted({p9[f]["nastran"]["run_date"] for f in p9 if "nastran" in p9[f]}))


# ---------------------------------------------------------------- times and speedups
def trecs(key, passes):
    out = []
    for p in passes:
        fp = TD / p / f"{key}.json"
        if fp.exists():
            out += json.loads(fp.read_text())
    return out


def avg(x):
    return float(np.mean(np.asarray(x, float)))


def pooled(key, field, passes):
    """The average over the passes (timing runs) of the median of the repeats of a field in each pass."""
    per = []
    for p in passes:
        v = []
        for r in trecs(key, [p]):
            x = r[field]
            v += list(x) if isinstance(x, list) else [x]
        if v:
            per.append(med(v))
    return avg(per) if per else None


def state_time(key, field, passes):
    """The average over the passes of the median over the sampled states of the median of the repeats of
    each state."""
    per = []
    for p in passes:
        by = {}
        for r in trecs(key, [p]):
            by.setdefault(r["state"], []).extend(r[field])
        if by:
            per.append(med([med(v) for v in by.values()]))
    return avg(per) if per else None


def gscan_time(f, kind, passes):
    """The time of the graph estimate of every damaged state with its set-up: timed from start to end, or in parts with
    the set-up counted once (the median of the set-ups of the parts). The average over the timing runs."""
    per = []
    for p in passes:
        whole = trecs(f"gscan__{f}__{kind}", [p])
        if whole:
            per.append(med([r["t"] for r in whole]))
            continue
        rows = [r for fp in glob.glob(str(TD / p / f"gscan__{f}__{kind}__*_*.json")) for r in json.loads(Path(fp).read_text())]
        if not rows:
            continue
        parts = sorted({(r["start"], r["stop"]) for r in rows})
        if sum(b - a for a, b in parts) != rows[0]["n_all"] or parts[0][0] != 0:
            continue
        setup = med([r["t_setup"] for r in rows])
        per.append(setup + sum(med([r["t"] - r["t_setup"] for r in rows if (r["start"], r["stop"]) == c]) for c in parts))
    return avg(per) if per else None


def speedups(passes):
    """The measured times, the FEM times from the FEM analyses saved by the studies, and the speedups, for the timing
    runs."""
    S = {}
    for f in FAMILIES:
        T, X = {}, {}
        T["call_fem"] = pooled(f"call__{f}", "t_fem_statics", passes)
        T["call_current"] = pooled(f"call__{f}", "t_current", passes)
        T["statics_fem"] = pooled(f"statics__{f}", "t_fem", passes)
        T["statics_surrogate"] = pooled(f"statics__{f}", "t_surrogate", passes)
        T["intact"] = pooled(f"intact__{f}__02_reference_designs", "t", passes)
        T["state_joint"] = state_time(f"state__{f}__joints", "t_fem", passes)
        T["state_member"] = state_time(f"state__{f}__members", "t_fem", passes)
        T["gscan_joints"] = gscan_time(f, "joints", passes)
        T["gscan_members"] = gscan_time(f, "members", passes)
        T["modes_fem"] = pooled(f"modes__{f}", "t_fem", passes)
        T["modes_surrogate"] = pooled(f"modes__{f}", "t_surrogate", passes)
        for run in ("truss183", "oneshot183", "gen_oneshot183"):
            T[f"task_{run}"] = pooled(f"task__{f}__{run}", "t", passes)
            T[f"task_{run}_check"] = pooled(f"task__{f}__{run}", "t_check", passes)
        ok = lambda *k: all(T.get(x) is not None for x in k)  # noqa: E731
        if ok("call_fem", "call_current"):
            X["load_paths"] = T["call_fem"] / T["call_current"]
        if ok("statics_fem", "statics_surrogate"):
            X["statics183"] = T["statics_fem"] / T["statics_surrogate"]
        if ok("modes_fem", "modes_surrogate"):
            X["modes"] = T["modes_fem"] / T["modes_surrogate"]
        for kind, ts, tg in (("joints", "state_joint", "gscan_joints"), ("members", "state_member", "gscan_members")):
            q = p4.get(f, {}).get(kind)
            if q and q.get("complete") and ok(ts):
                T[f"fem_scan_{kind}"] = q["n"] * T[ts]
                if ok(tg):
                    T[f"confirm_{kind}"] = q["n_flag"] * T[ts]
                    X[f"scan_{kind}"] = T[f"fem_scan_{kind}"] / T[tg]
                    X[f"scan_{kind}_confirm"] = T[f"fem_scan_{kind}"] / (T[tg] + T[f"confirm_{kind}"])
        if all(k in T for k in ("fem_scan_joints", "fem_scan_members", "confirm_joints", "confirm_members")):
            T["fem_scan_all"] = T["fem_scan_joints"] + T["fem_scan_members"]
            T["gscan_all"] = T["gscan_joints"] + T["gscan_members"]
            T["confirm_all"] = T["confirm_joints"] + T["confirm_members"]
            X["scan_all"] = T["fem_scan_all"] / T["gscan_all"]
            X["scan_all_confirm"] = T["fem_scan_all"] / (T["gscan_all"] + T["confirm_all"])
        if ok("intact"):
            T["fem_opt"] = OUT["reference"][f]["n_iter"] * T["intact"]
            for run in ("truss183", "oneshot183", "gen_oneshot183"):
                if ok(f"task_{run}"):
                    X[run] = T["fem_opt"] / T[f"task_{run}"]
                    X[f"{run}_without_check"] = T["fem_opt"] / max(T[f"task_{run}"] - T[f"task_{run}_check"], 1e-9)
        if f in p6 and ok("intact", "state_joint", "statics_fem"):
            # the time of the FEM-only design for the loss of any joint, from its counted FEM analyses
            K = 183
            c = p6[f]["fem_flag"]["totals"]
            scan_states = c["scan_buck"] / K
            scan_models = c["scan_struct"] - scan_states
            t_opt = c["opt_iter"] * T["intact"] + (c["opt_struct"] - c["opt_iter"]) * T["state_joint"]
            t_fem_scan = scan_states * T["state_joint"] + scan_models * T["statics_fem"]
            T["failsafe"] = dict(fem_flag=dict(t_opt=t_opt, t_fem_scan=t_fem_scan, t=t_opt + t_fem_scan))
            if "multifidelity" in p6[f] and ok("task_truss183", "gscan_joints"):
                # the multi-fidelity design: the design for many load cases that it starts from (graph steps), the test for
                # mechanisms, its graph estimates of every joint hit (each with its FEM analysis of the intact design) and its
                # FEM analyses of joint hits
                c = p6[f]["multifidelity"]["counts"]
                t_mf = (T["task_truss183"] - T["task_truss183_check"] + load("06_design_joint_loss_multifidelity", f).get("t_mechanism_records", 0.0)
                        + c["graph_estimates"] * T["gscan_joints"] + (c["fem_hits"] + c["fix_struct"]) * T["state_joint"]
                        + c.get("extra_buck", 0) * T["intact"] / K)
                T["failsafe"]["multifidelity"] = dict(t=t_mf)
                X["joint_loss"] = T["failsafe"]["fem_flag"]["t"] / t_mf
        if exists("07_lattice_generation", f"{f}__truss183") and ok("fem_opt", "task_gen_oneshot183"):
            # lattice generation as the paper reports it: the layout and the one-shot design with the FEM analysis that
            # verifies the design (timed), and the optimization with the GT surrogate FEM (its time in the saved result)
            T["generation"] = T["task_gen_oneshot183"] + load("07_lattice_generation", f"{f}__truss183")["t_surrogate_records"]
            X["generation"] = T["fem_opt"] / T["generation"]
            X["generation_without_check"] = T["fem_opt"] / (T["generation"] - T["task_gen_oneshot183_check"])
        S[f] = dict(times=T, speedups=X)
    # candidate screening: for each candidate, the FEM time from the counted FEM analyses of its FEM optimization
    scr = {}
    one = dict(n=0, t_fem_opt=0.0, t_design=0.0, t_fem_analysis=0.0)
    for r in OUT.get("p8", {}).get("rows", []):
        key = f"{r['family']}__{r['index']:02d}"
        tg = pooled(f"screen__{key}", "t_graph", passes)
        ti = pooled(f"design__08_candidate_screening__{key}", "t_intact", passes)
        ts = pooled(f"design__08_candidate_screening__{key}", "t_states", passes)
        if tg and ti and ts:
            t_fem = r["fem_iter"] * ti + r["n_states"] * ts
            scr[key] = dict(t_fem=t_fem, t_graph=tg, speedup=t_fem / tg, rigid=r["mechanisms"] == 0)
        to = pooled(f"candidate__{key}", "t_design", passes)
        if ti and to and r["mechanisms"] == 0:
            # with no damage requirement: the design with the graph tools (the one-shot design and the area update with the
            # GT surrogate FEM) and the FEM analysis that verifies it, against the FEM optimization of the candidate
            one["n"] += 1; one["t_fem_opt"] += r["fem_iter"] * ti; one["t_fem_analysis"] += ti
            one["t_design"] += to
    if scr:
        rig = {k: v for k, v in scr.items() if v["rigid"]}
        S["screening"] = dict(per_candidate=scr, n=len(scr),
                              total=sum(x["t_fem"] for x in scr.values()) / sum(x["t_graph"] for x in scr.values()),
                              range=[min(x["speedup"] for x in scr.values()), max(x["speedup"] for x in scr.values())],
                              median=med([x["speedup"] for x in scr.values()]),
                              range_rigid=[min(x["speedup"] for x in rig.values()), max(x["speedup"] for x in rig.values())] if rig else None)
        if rig:
            # the candidates without a mechanism, which are the candidates that the screening designs and ranks
            S["screening"].update(n_rigid=len(rig), total_rigid=sum(x["t_fem"] for x in rig.values()) / sum(x["t_graph"] for x in rig.values()),
                                  t_fem_mean=sum(x["t_fem"] for x in rig.values()) / len(rig),
                                  t_graph_mean=sum(x["t_graph"] for x in rig.values()) / len(rig))
        if one["n"]:
            n = one["n"]
            S["screening"]["design"] = dict(n=n, t_fem_opt=one["t_fem_opt"] / n, t_design=one["t_design"] / n,
                                            t_fem_analysis=one["t_fem_analysis"] / n, without_check=one["t_fem_opt"] / one["t_design"],
                                            with_check=one["t_fem_opt"] / (one["t_design"] + one["t_fem_analysis"]))
    return S


passes = sorted(p.name for p in TD.iterdir() if p.is_dir() and p.name.startswith("pass")) if TD.exists() else []
OUT["timing"] = dict(passes=passes, pooled=speedups(passes), per_pass={p: speedups([p]) for p in passes})
(RES / "summary.json").write_text(json.dumps(OUT, indent=1, default=float))

if __name__ == "__main__":
    def show(x, nd=3):
        return json.dumps(x, indent=0, default=lambda v: round(float(v), nd))
    print("===== p3", show({f: {k: v for k, v in p3[f].items() if k not in ("counts", "envelope")} for f in FAMILIES})[:3000])
    for k in ("p4", "p5", "p6", "p7"):
        print("=====", k)
        print(show(OUT.get(k))[:6000])
    if "p8" in OUT:
        print("===== p8", show({k: v for k, v in OUT["p8"].items() if k != "rows"}))
    print("===== timing (pooled)")
    for f, v in OUT["timing"]["pooled"].items():
        print(f, show(v.get("speedups", v))[:3000])
    # the speedups of the four design studies as the paper reports them (Table 1 and the SI tables of the design studies)
    P = OUT["timing"]["pooled"]
    X = {f: P[f]["speedups"] for f in FAMILIES if f in P}
    if all("joint_loss" in X.get(f, {}) and "generation" in X[f] for f in FAMILIES) and "design" in P.get("screening", {}):
        row = lambda k, fmt: " / ".join(format(X[f][k], fmt) for f in FAMILIES)       # noqa: E731
        cnt = lambda d: " / ".join(str(p6[f][d]["fem_analyses"]) for f in FAMILIES)   # noqa: E731
        sc = P["screening"]
        print("===== speedups of the design studies in the paper (square / graded hexagonal / Voronoi, average of the timing runs)")
        print("Design for many load cases        graph steps %s x, with the FEM analysis that verifies the design %s x"
              % (row("truss183_without_check", ",.0f"), row("truss183", ".1f")))
        print("Design for the loss of any joint  %s x, FEM analyses %s against %s with the FEM only"
              % (row("joint_loss", ".3g"), cnt("multifidelity"), cnt("fem_flag")))
        print("Lattice generation                graph steps %s x, with the FEM analysis that verifies the design %s x"
              % (row("generation_without_check", ",.0f"), row("generation", ".1f")))
        print("Candidate screening               graph steps %s x, with the FEM analysis that verifies the design %.2f x, with the "
              "damage analysis %.0f x (%d candidates without a mechanism)"
              % (format(sc["design"]["without_check"], ",.0f"), sc["design"]["with_check"], sc["total_rigid"], sc["n_rigid"]))
