"""Demo 3. Design a lattice for many load cases with the graph tools.

What it shows. The member areas of the square lattice are optimized for 183 load cases twice. The graph tools use the
GT surrogate FEM in every step and one FEM analysis at the end to verify the design. The reference uses an FEM
analysis in every step. Both designs end at nearly the same mass, and the graph steps take a fraction of the time.

Run with    python demo/3_design.py    (a few minutes, almost all of it in the reference design with the FEM)
"""
from tools import load_lattice, design_load_cases, optimize_with_gt_surrogate, optimize_with_fem, figure_design, LIMITS

# ---- 1. The structure and its loads
lattice = load_lattice("square")            # the square lattice wingbox, uniform members to start
loads = design_load_cases(lattice)          # 183 design load cases

# ---- 2. Design with the graph tools, verified by one FEM analysis
graph = optimize_with_gt_surrogate(lattice, loads)

print("Design with the graph tools")
print(f"  mass                                    {graph.mass:.2f} kg after {graph.steps} steps")
print(f"  within the limits in the FEM analysis   {'yes' if graph.within_limits else 'no'}")
print(f"    largest stress                        {graph.largest_stress_mpa:.0f} MPa (limit {LIMITS.stress_mpa:.0f})")
print(f"    frame buckling load fraction          {graph.buckling_load_fraction:.2f} (limit {LIMITS.buckling_load_fraction:.2f})")
print(f"    tip deflection                        {graph.tip_deflection_mm:.0f} mm (limit {LIMITS.tip_deflection_mm:.0f})")
print(f"  time of the graph steps                 {1e3 * graph.seconds_graph_steps:.0f} ms")
print(f"  time of the FEM analysis that verifies  {graph.seconds_fem_verification:.1f} s")

# ---- 3. The reference: the same optimization with the FEM in every step
print("\nReference design with the FEM in every step (running, a few minutes)")
reference = optimize_with_fem(lattice, loads)

print(f"  mass                                    {reference.mass:.2f} kg after {reference.steps} steps")
print(f"  time                                    {reference.seconds:.0f} s")

# ---- 4. Compare
print("\nGraph tools against the FEM optimization")
print(f"  difference in mass                      {100 * (graph.mass / reference.mass - 1):+.2f} %")
print(f"  speedup of the graph steps              about {float(f'{reference.seconds / graph.seconds_graph_steps:.1g}'):,.0f} times")
print(f"  speedup with the verifying FEM analysis {reference.seconds / graph.seconds:.1f} times")

# ---- 5. A figure of the masses and the times
figure_design(graph, reference)
