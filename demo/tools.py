# -*- coding: utf-8 -*-
"""The functions behind the three demos. Each function does one step that the paper names (an FEM analysis, the GT
surrogate FEM, the graph estimate of a joint hit, ...) by calling the package `latticegraph`, and returns the few
results that a demo prints. The demos themselves only call these functions and print."""
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "studies"))

import numpy as np                                                    # noqa: E402
import common                                                         # noqa: E402  (paths, 4 beam elements per member)
from latticegraph import damage, design, fem, loads as load_cases, network, scan, settings, wing   # noqa: E402
from latticegraph import gt_surrogate_fem as surrogate              # noqa: E402

E_MODULUS = settings.E_MOD                # aluminum, 70 GPa
FLAG_THRESHOLD = scan.FLAG                # a joint hit is flagged when its graph estimate exceeds 0.9 of a limit
RECORDS = REPO / "results"
fem.set_buckling_solver("records")        # the frame buckling solver that made the saved results of the paper


# ------------------------------------------------------------------------------------------------ structures and loads
def load_lattice(family):
    """The baseline lattice of the paper (family: "square", "graded_hex" or "voronoi") with uniform member areas."""
    z = np.load(RECORDS / "02_reference_designs" / f"{family}.npz")
    return _lattice(family, z["nodes"], z["edges"], np.full(len(z["edges"]), settings.A_INIT))


def load_design(family):
    """The reference design of the paper: the baseline lattice with the member areas of its FEM optimization."""
    z = np.load(RECORDS / "02_reference_designs" / f"{family}.npz")
    return _lattice(family, z["nodes"], z["edges"], z["areas"])


def _lattice(family, nodes, edges, areas):
    root, tip = wing.supports(nodes)
    return SimpleNamespace(family=family, nodes=nodes, edges=edges, areas=areas, root=root, tip=tip,
                           n_joints=len(nodes), mass=design.mass_of(nodes, edges, areas))


def design_load_cases(lattice):
    """The 183 design load cases (61 flight conditions times three lift distributions) as forces on the joints."""
    cases, forces = load_cases.design_loads(lattice.nodes)
    return SimpleNamespace(names=[c.name for c in cases], forces=forces, n=forces.shape[1])


# ------------------------------------------------------------------------------------------------ analyses
def frame_fem(lattice, loads):
    """Statics of the frame FEM under every load case: member forces, member stresses and tip deflection."""
    t0 = time.perf_counter()
    model = fem.FrameModel(lattice.nodes, lattice.edges, lattice.areas, E_MODULUS, lattice.root, lattice.tip)
    r = model.recover(model.solve(loads.forces))
    return SimpleNamespace(member_force=r["N"], stress=r["vm"], tip_deflection=r["tip"], seconds=time.perf_counter() - t0)


def gt_surrogate_fem(lattice, loads):
    """Statics of the GT surrogate FEM (pin-jointed, built on the graph Laplacian) under every load case."""
    t0 = time.perf_counter()
    model = surrogate.GTSurrogateFEM(lattice.nodes, lattice.edges, lattice.areas, E_MODULUS, lattice.root, lattice.tip)
    r = model.recover(model.solve(loads.forces))
    return SimpleNamespace(member_force=r["N"], stress=r["sigma"], tip_deflection=r["tip"], seconds=time.perf_counter() - t0)


def electrical_current(lattice, loads, case):
    """The current through every member when the lattice is an electrical network fed by the loads of one case."""
    k = loads.names.index(case)
    t0 = time.perf_counter()
    current = network.current(lattice.nodes, lattice.edges, lattice.areas, loads.forces[:, k], E_MODULUS)
    return SimpleNamespace(current=current, case_index=k, seconds=time.perf_counter() - t0)


def correlation(a, b):
    return float(np.corrcoef(np.ravel(a), np.ravel(b))[0, 1])


def smallest_correlation_over_load_cases(a, b):
    """a and b hold one row per member and one column per load case."""
    return min(correlation(a[:, k], b[:, k]) for k in range(a.shape[1]))


def rank_correlation(a, b):
    from scipy.stats import spearmanr
    return float(spearmanr(a, b)[0])


# ------------------------------------------------------------------------------------------------ damage
def joints_that_can_be_hit(lattice):
    """Every joint except the supported joints at the root."""
    return common.joint_ids(lattice.nodes, lattice.root)


def graph_estimate_of_every_joint_hit(lattice, loads):
    """The graph estimate of every joint hit. One FEM analysis of the intact design gives the stress correction and
    the buckling shapes, and the graph tools then estimate each joint hit. The result of a joint hit is the largest
    ratio of stress, frame buckling or tip deflection to its limit over the 183 load cases (above 1 means failure)."""
    t0 = time.perf_counter()
    g = scan.GraphScan(lattice.nodes, lattice.edges, lattice.areas, lattice.root, lattice.tip, loads.forces, E_MODULUS)
    joints = joints_that_can_be_hit(lattice)
    ratio = {}
    for j in joints:
        ratio[j] = g.state(damage.joint_hit(lattice.nodes, lattice.edges, lattice.root, j))["u"]
    return SimpleNamespace(joints=joints, ratio=ratio, flagged=[j for j in joints if ratio[j] > FLAG_THRESHOLD],
                           seconds=time.perf_counter() - t0)


def fem_analysis_of_joint_hits(lattice, loads, joints):
    """The reference: one FEM analysis (statics and frame buckling, 183 load cases) of the lattice after each joint hit."""
    t0 = time.perf_counter()
    model = fem.FrameModel(lattice.nodes, lattice.edges, lattice.areas, E_MODULUS, lattice.root, lattice.tip)
    ratio = {}
    for j in joints:
        ratio[j] = scan.fem_state(model, damage.joint_hit(lattice.nodes, lattice.edges, lattice.root, j), loads.forces)["u"]
        print(f"   FEM analysis of the hit at joint {j} done", flush=True)
    return SimpleNamespace(joints=list(joints), ratio=ratio, seconds=time.perf_counter() - t0)


def recorded_fem_of_every_joint_hit(family):
    """The FEM analysis of every joint hit from the saved results of the paper (results/04_damage_analysis)."""
    ratio = {}
    for path in sorted((RECORDS / "04_damage_analysis").glob(f"{family}__joints__*.json")):
        for row in json.loads(path.read_text())["rows"]:
            ratio[row["id"]] = row["u"]
    return SimpleNamespace(joints=sorted(ratio), ratio=ratio, failing=[j for j in sorted(ratio) if ratio[j] > 1.0])


# ------------------------------------------------------------------------------------------------ design
def optimize_with_gt_surrogate(lattice, loads):
    """Design for many load cases with the graph tools: the member areas are optimized with the GT surrogate FEM in
    every step, and one FEM analysis verifies the finished design against the stress, buckling and deflection limits."""
    r = design.optimize(lattice.nodes, lattice.edges, loads.forces, lattice.root, lattice.tip, E_MODULUS, backend="truss")
    return _design(lattice, r, seconds_graph_steps=r["wall"] - r["t_check"], seconds_fem_verification=r["t_check"])


def optimize_with_fem(lattice, loads):
    """The reference design: the same optimization with an FEM analysis in every step."""
    r = design.optimize(lattice.nodes, lattice.edges, loads.forces, lattice.root, lattice.tip, E_MODULUS, backend="beam")
    return _design(lattice, r)


def _design(lattice, r, **more):
    check = r["check"]
    return SimpleNamespace(areas=r["areas"], mass=design.mass_of(lattice.nodes, lattice.edges, r["areas"]), steps=r["n_iter"],
                           within_limits=bool(check["passed"]), largest_stress_mpa=check["sigma_mpa"],
                           buckling_load_fraction=check["asm"], tip_deflection_mm=check["tip_mm"], seconds=r["wall"], **more)


LIMITS = SimpleNamespace(stress_mpa=scan.SA, buckling_load_fraction=scan.BA, tip_deflection_mm=scan.TA)


# ------------------------------------------------------------------------------------------------ figures of the demos
OUTPUT = Path(__file__).resolve().parent / "output"
BLUE, ORANGE, GRAY = "#2a6fbb", "#d9662b", "#7a7a7a"


def _new_figure(n_panels, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, n_panels, figsize=(5.2 * n_panels, 4.4))
    fig.suptitle(title, fontsize=12)
    for ax in np.atleast_1d(axes):
        ax.spines[["top", "right"]].set_visible(False)
    return fig, np.atleast_1d(axes)


def _save(fig, name):
    OUTPUT.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUTPUT / name, dpi=150)
    print(f"\nFigure saved in demo/output/{name}")


def figure_graph_against_fem(fem, gt, current, stress):
    """Left, the member forces of the GT surrogate FEM against the frame FEM. Right, the current against the FEM stress."""
    fig, (a, b) = _new_figure(2, "Demo 1. Graph tools against the FEM, square lattice")
    x, y = fem.member_force.ravel() / 1e3, gt.member_force.ravel() / 1e3
    a.plot([x.min(), x.max()], [x.min(), x.max()], color=GRAY, lw=1)
    a.scatter(x, y, s=3, color=BLUE, alpha=0.3, linewidths=0)
    a.set_xlabel("Member force, frame FEM (kN)"); a.set_ylabel("Member force, GT surrogate FEM (kN)")
    a.set_title("Every member under every load case", fontsize=10)
    b.scatter(stress / 1e6, current.current / current.current.max(), s=10, color=ORANGE, alpha=0.7, linewidths=0)
    b.set_xlabel("Member stress, frame FEM (MPa)"); b.set_ylabel("Current through the member, share of the largest")
    b.set_title("Uniform members, 5 g maneuver", fontsize=10)
    _save(fig, "1_graph_against_fem.png")


def figure_joint_hits(estimate, records, sample_fem):
    """The graph estimate of every joint hit against the FEM: the saved results of the paper and the FEM analyses made now."""
    fig, (a,) = _new_figure(1, "Demo 2. Which joint hits make the wingbox fail, square lattice")
    x = [records.ratio[j] for j in records.joints]; y = [estimate.ratio[j] for j in records.joints]
    top = 1.05 * max(max(x), max(y))
    a.plot([0, top], [0, top], color=GRAY, lw=1)
    a.axvline(1.0, color=GRAY, lw=1, ls=":"); a.axhline(FLAG_THRESHOLD, color=GRAY, lw=1, ls="--")
    a.text(1.04, 0.5 * top, "fails in the FEM", color=GRAY, fontsize=9, rotation=90, va="center")
    a.text(0.99 * top, FLAG_THRESHOLD - 0.02 * top, "flagged by the graph estimate", color=GRAY, fontsize=9, ha="right", va="top")
    a.scatter(x, y, s=22, color=BLUE, alpha=0.75, linewidths=0, label="FEM from the saved results of the paper")
    a.scatter([sample_fem.ratio[j] for j in sample_fem.joints], [estimate.ratio[j] for j in sample_fem.joints], s=70,
              facecolors="none", edgecolors=ORANGE, linewidths=1.6, label="FEM analysis made now")
    for xi, yi in zip(x, y):                           # an estimate far above the FEM is flagged, so the FEM analyzes it
        if yi > 2.0 and yi > 1.5 * xi:
            a.annotate("estimate far above the FEM:\nflagged, so the FEM analyzes it", (xi, yi), xytext=(xi + 0.1 * top, yi - 0.06 * top),
                       fontsize=9, color=GRAY, arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.8))
    a.set_xlim(0, top); a.set_ylim(0, top)
    a.set_xlabel("FEM, largest ratio to a limit after the joint hit"); a.set_ylabel("Graph estimate of the same ratio")
    a.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.16), fontsize=9)
    _save(fig, "2_joint_hits.png")


def figure_design(graph, reference):
    """Left, the mass of the two designs. Right, the time of each part on a logarithmic scale."""
    fig, (a, b) = _new_figure(2, "Demo 3. Design for 183 load cases, square lattice")
    a.bar(["Graph tools", "FEM optimization"], [graph.mass, reference.mass], color=[ORANGE, BLUE], width=0.55)
    for i, m in enumerate((graph.mass, reference.mass)):
        a.text(i, m, f"{m:.2f} kg", ha="center", va="bottom", fontsize=10)
    a.set_ylabel("Mass of the design (kg)"); a.set_title("Both designs are within the limits", fontsize=10)
    names = ["Graph steps", "FEM analysis\nthat verifies", "FEM optimization"]
    times = [graph.seconds_graph_steps, graph.seconds_fem_verification, reference.seconds]
    b.bar(names, times, color=[ORANGE, ORANGE, BLUE], width=0.55)
    for i, t in enumerate(times):
        b.text(i, t, f"{t:.2f} s" if t < 1 else f"{t:.0f} s", ha="center", va="bottom", fontsize=10)
    b.set_yscale("log"); b.set_ylabel("Time (s)"); b.set_title("Time of each part", fontsize=10)
    _save(fig, "3_design.png")
