# -*- coding: utf-8 -*-
"""Settings of the studies: the sample wingbox, the material, the design limits, the
joint hit and the three lattice families.

tests/test_package.py checks every value against saved reference values.
"""

# sample wingbox: half-span, root chord, depth (m), taper ratio, quarter-chord sweep (deg)
WING = dict(span=4.0, chord=1.0, depth=0.16, root_tol=1e-9, taper_ratio=0.5, sweep_deg=20.0,
            tip_region_span_fraction=0.98, tip_region_x_fraction=0.5)

# aluminum rods of solid circular section
E_MOD = 70e9            # Pa
NU = 0.33
RHO = 2700.0            # kg/m^3

# design limits and the area bounds of the optimization
SIGMA_ALLOW = 250e6     # Pa, member stress
SIGMA_TARGET = 200e6    # Pa, stress target of the area update and of the one-shot design
BUCK_ALLOW = 0.67       # largest frame buckling load fraction, and target of the member buckling load fraction (pinned ends)
BUCK_MEMBER_ALLOW = 1.0   # largest member buckling load fraction (pinned ends) of an intact design in the FEM analysis that verifies it
TIP_MAX = 0.25          # m, tip deflection
A_MIN, A_MAX, A_INIT = 2e-5, 5e-4, 1e-4     # m^2
MAX_RATIO = 4.0         # largest ratio of the member areas at a joint

# joint hit: every joint within this radius of the hit joint is removed with its members
HIT_RADIUS = 0.02       # m

FAMILIES = ("square", "graded_hex", "voronoi")
LABEL = {"square": "Square", "graded_hex": "Graded hexagonal", "voronoi": "Voronoi"}

# generator parameters of the three baseline lattices
LATTICES = {
    "square": dict(ny=14, nx=3, nz=2, root_cell_scale=1.0, tip_cell_scale=1.0, le_cell_scale=1.0,
                   te_cell_scale=1.0, add_xy_diagonals=True, add_yz_diagonals=True,
                   add_xz_diagonals=True, include_tip_station=True),
    "graded_hex": dict(ny=14, nx=3, root_cell_scale=0.5, tip_cell_scale=1.8, le_cell_scale=1.0,
                       te_cell_scale=1.0),
    "voronoi": dict(density_scale=1.0, root_density_scale=1.3, tip_density_scale=0.7,
                    use_random_seed=False, random_seed=7, min_edge_length=0.05,
                    add_perimeter_frame=True, add_verticals=True, add_web_diagonals=True,
                    allow_extra_random_connectors=False, extra_connector_k=2, voronoi_mode="wingbox",
                    graph_type="delaunay", chaos_level=0.0, baseline_seed_count=90),
}
