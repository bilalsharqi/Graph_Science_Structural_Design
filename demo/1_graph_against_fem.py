"""Demo 1. The graph tools against the FEM on one lattice.

What it shows. The GT surrogate FEM is a pin-jointed model built on the graph Laplacian. It gives nearly the
member forces of the frame FEM in a fraction of the time. The electrical current through the lattice, the simplest
graph tool, already shows which members carry the load.

Run with    python demo/1_graph_against_fem.py    (a few seconds)
"""
from tools import (load_design, load_lattice, design_load_cases, frame_fem, gt_surrogate_fem, electrical_current,
                   correlation, smallest_correlation_over_load_cases, figure_graph_against_fem)

# ---- 1. The structure and its loads
design = load_design("square")              # the square lattice wingbox with the member areas of the paper
loads = design_load_cases(design)           # 183 design load cases
print(f"Square lattice with {design.n_joints} joints, mass {design.mass:.2f} kg, {loads.n} load cases")

# ---- 2. The same statics with the frame FEM and with the GT surrogate FEM
fem = frame_fem(design, loads)
gt = gt_surrogate_fem(design, loads)

print("\nGT surrogate FEM against the frame FEM, all members and all load cases")
print(f"  correlation of the member forces        {smallest_correlation_over_load_cases(gt.member_force, fem.member_force):.4f}"
      " (the smallest over the load cases)")
print(f"  largest tip deflection, FEM             {1e3 * abs(fem.tip_deflection).max():.1f} mm")
print(f"  largest tip deflection, GT surrogate    {1e3 * abs(gt.tip_deflection).max():.1f} mm")
print(f"  time, FEM                               {1e3 * fem.seconds:.0f} ms")
print(f"  time, GT surrogate FEM                  {1e3 * gt.seconds:.0f} ms  ({fem.seconds / gt.seconds:.0f} times faster)")

# ---- 3. The electrical current on the lattice with uniform members, one load case (a 5 g maneuver)
uniform = load_lattice("square")
loads_uniform = design_load_cases(uniform)
current = electrical_current(uniform, loads_uniform, case="man+0|elliptic")
fem_uniform = frame_fem(uniform, loads_uniform)
stress = fem_uniform.stress[:, current.case_index]

print("\nElectrical current against the FEM stress, lattice with uniform members, 5 g maneuver")
print(f"  correlation of the current with the stress   {correlation(current.current, stress):.2f}")
print(f"  time of the current                          {1e3 * current.seconds:.0f} ms")

# ---- 4. A figure of both comparisons
figure_graph_against_fem(fem, gt, current, stress)
