# -*- coding: utf-8 -*-
"""Lattices of the three families on the sample wingbox.

build() dispatches to the generators of the three families, with the standard parameters of
settings.LATTICES and any override (the screening and the generated lattices change the generator
parameters, a span profile included).
"""
from __future__ import annotations

import numpy as np

from .generators import (generate_graded_hex_wingbox_lattice, generate_square_wingbox_lattice,
                         generate_voronoi_wingbox_lattice)
from .settings import LATTICES
from .wing import wingbox


def parameters(family, **overrides):
    p = dict(LATTICES[family])
    p.update(overrides)
    return p


def build(family, **overrides):
    """(nodes (N, 3), edges (E, 2)) of a lattice of the family on the sample wingbox."""
    wing = wingbox()
    s = parameters(family, **overrides)
    if family == "square":
        lat = generate_square_wingbox_lattice(
            span=wing.span, chord=wing.chord, depth=wing.depth, ny=s["ny"], nx=s["nx"], nz=s["nz"],
            root_cell_scale=s["root_cell_scale"], tip_cell_scale=s["tip_cell_scale"],
            le_cell_scale=s.get("le_cell_scale", 1.0), te_cell_scale=s.get("te_cell_scale", 1.0),
            add_xy_diagonals=s["add_xy_diagonals"], add_yz_diagonals=s["add_yz_diagonals"],
            add_xz_diagonals=s["add_xz_diagonals"], taper_ratio=wing.taper_ratio, sweep_deg=wing.sweep_deg,
            span_weight_profile=s.get("span_weight_profile", None),
            chord_weight_profile=s.get("chord_weight_profile", None),
            include_tip_station=s.get("include_tip_station", False))
    elif family == "graded_hex":
        lat = generate_graded_hex_wingbox_lattice(
            span=wing.span, chord=wing.chord, depth=wing.depth, ny=s["ny"], nx=s["nx"],
            root_cell_scale=s["root_cell_scale"], tip_cell_scale=s["tip_cell_scale"],
            le_cell_scale=s.get("le_cell_scale", 1.0), te_cell_scale=s.get("te_cell_scale", 1.0),
            taper_ratio=wing.taper_ratio, sweep_deg=wing.sweep_deg,
            span_weight_profile=s.get("span_weight_profile", None))
    elif family == "voronoi":
        lat = generate_voronoi_wingbox_lattice(
            span=wing.span, chord=wing.chord, depth=wing.depth, density_scale=s["density_scale"],
            root_density_scale=s["root_density_scale"], tip_density_scale=s["tip_density_scale"],
            use_random_seed=s["use_random_seed"], random_seed=s["random_seed"],
            min_edge_length=s["min_edge_length"], add_perimeter_frame=s["add_perimeter_frame"],
            add_verticals=s["add_verticals"], add_web_diagonals=s["add_web_diagonals"],
            allow_extra_random_connectors=s["allow_extra_random_connectors"],
            extra_connector_k=s["extra_connector_k"], mode=s["voronoi_mode"], graph_type=s["graph_type"],
            chaos_level=s["chaos_level"], baseline_seed_count=s["baseline_seed_count"],
            taper_ratio=wing.taper_ratio, sweep_deg=wing.sweep_deg,
            span_density_profile=s.get("span_density_profile", None))
    else:
        raise ValueError(f"unknown lattice family {family}")
    return np.asarray(lat.nodes, float), np.asarray(lat.edges, int)
