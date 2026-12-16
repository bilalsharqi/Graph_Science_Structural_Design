"""Demo 2. Which joint hits make the wingbox fail?

What it shows. A joint hit removes a joint and its members. The graph estimate ranks every joint hit by how close it
brings the damaged lattice to a limit, from one FEM analysis of the intact design, and flags the joint hits above 0.9.
The FEM then needs to analyze only the flagged joint hits.

The demo estimates all joint hits of the square lattice, checks a sample of them with FEM analyses made now, and
compares the flags with the FEM analysis of every joint hit in the saved results of the paper.

Run with    python demo/2_joint_hits.py    (a few minutes, almost all of it in the FEM analyses of the sample)
"""
from tools import (load_design, design_load_cases, graph_estimate_of_every_joint_hit, fem_analysis_of_joint_hits,
                   recorded_fem_of_every_joint_hit, rank_correlation, figure_joint_hits, FLAG_THRESHOLD)

# ---- 1. The structure and its loads
design = load_design("square")
loads = design_load_cases(design)

# ---- 2. Graph estimate of every joint hit
estimate = graph_estimate_of_every_joint_hit(design, loads)
print(f"Graph estimate of {len(estimate.joints)} joint hits in {estimate.seconds:.0f} s, "
      f"{len(estimate.flagged)} flagged (above {FLAG_THRESHOLD} of a limit)")

# ---- 3. FEM analysis of a sample of joint hits, made now
sample = estimate.joints[::10]
print(f"\nFEM analysis of {len(sample)} joint hits")
fem = fem_analysis_of_joint_hits(design, loads, sample)

print("\n  joint   graph estimate   FEM     flagged   fails in the FEM     (largest ratio to a limit, above 1 fails)")
for j in sample:
    print(f"  {j:5d}   {estimate.ratio[j]:14.2f}   {fem.ratio[j]:5.2f}   {'yes' if estimate.ratio[j] > FLAG_THRESHOLD else 'no ':7s}   "
          f"{'yes' if fem.ratio[j] > 1 else 'no'}")
seconds_per_fem = fem.seconds / len(sample)
seconds_per_estimate = estimate.seconds / len(estimate.joints)
print(f"\n  one FEM analysis of a joint hit   {seconds_per_fem:.1f} s")
print(f"  one graph estimate, with its share of the FEM analysis of the intact design   {seconds_per_estimate:.2f} s "
      f"({seconds_per_fem / seconds_per_estimate:.0f} times faster)")

# ---- 4. All joint hits against the saved results of the paper
records = recorded_fem_of_every_joint_hit("square")
found = [j for j in records.failing if j in estimate.flagged]
print(f"\nAll {len(records.joints)} joint hits against the FEM analyses in the saved results of the paper")
print(f"  joint hits that fail in the FEM                 {len(records.failing)}")
print(f"  of these, flagged by the graph estimate         {len(found)}")
print(f"  flagged joint hits that the FEM has to analyze  {len(estimate.flagged)} of {len(estimate.joints)}")
print(f"  rank correlation of graph estimate and FEM      "
      f"{rank_correlation([estimate.ratio[j] for j in records.joints], [records.ratio[j] for j in records.joints]):.2f}")

# ---- 5. A figure of the graph estimate against the FEM
figure_joint_hits(estimate, records, fem)
