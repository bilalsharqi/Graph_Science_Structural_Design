# -*- coding: utf-8 -*-
"""The sample wingbox: planform, root joints and the tip joint.
"""
from __future__ import annotations

import numpy as np

from .settings import WING


class WingBox:
    def __init__(self, span=4.0, chord=1.0, depth=0.16, root_tol=1e-6, taper_ratio=1.0, sweep_deg=0.0,
                 tip_region_span_fraction=0.98, tip_region_x_fraction=0.5):
        self.span = float(span)
        self.chord = float(chord)
        self.depth = float(depth)
        self.root_tol = float(root_tol)
        self.taper_ratio = float(taper_ratio)
        self.sweep_deg = float(sweep_deg)
        self.tip_region_span_fraction = float(tip_region_span_fraction)
        self.tip_region_x_fraction = float(tip_region_x_fraction)

    def root_mask(self, pts_xyz: np.ndarray) -> np.ndarray:
        return pts_xyz[:, 1] <= self.root_tol


def wingbox():
    """The sample wingbox of the studies."""
    return WingBox(**WING)


def planform_xle_and_chord(y, wing):
    """Leading edge x and chord at span positions y of the swept, tapered planform
    (quarter-chord sweep, linear taper)."""
    y = np.asarray(y, dtype=float)
    span = float(wing.span)
    root_chord = float(wing.chord)
    taper_ratio = float(getattr(wing, "taper_ratio", 1.0))
    sweep_deg = float(getattr(wing, "sweep_deg", 0.0))
    eta = np.clip(y / max(span, 1e-12), 0.0, 1.0)
    chord_y = root_chord * (1.0 - (1.0 - taper_ratio) * eta)
    x_qc = y * np.tan(np.deg2rad(sweep_deg))
    x_le = x_qc + 0.25 * root_chord - 0.25 * chord_y
    return x_le, chord_y


def planform_x(x_fraction, y, wing):
    x_le, chord_y = planform_xle_and_chord(y, wing)
    return x_le + float(x_fraction) * chord_y


def reference_node(nodes, wing, span_fraction=1.0, x_fraction=0.5, surface=None, surface_tol=1e-6):
    """The joint nearest to the point at span_fraction of the span and x_fraction of the local
    chord (on the top or bottom skin, or nearest to z = 0)."""
    nodes_arr = np.asarray(nodes, dtype=float)
    target_y = float(span_fraction) * float(wing.span)
    target_x = float(planform_x(x_fraction, target_y, wing))
    surf = (surface or "none").lower().strip()
    if surf == "top":
        z_target = float(np.max(nodes_arr[:, 2]))
        candidate_mask = np.abs(nodes_arr[:, 2] - z_target) < surface_tol
    elif surf == "bottom":
        z_target = float(np.min(nodes_arr[:, 2]))
        candidate_mask = np.abs(nodes_arr[:, 2] - z_target) < surface_tol
    else:
        z_target = 0.0
        candidate_mask = np.ones(nodes_arr.shape[0], dtype=bool)
    target = np.array([target_x, target_y, z_target], dtype=float)
    dists = np.linalg.norm(nodes_arr - target.reshape(1, 3), axis=1)
    dists[~candidate_mask] = np.inf
    return int(np.argmin(dists))


def supports(nodes, wing=None):
    """Root joints (clamped) and the tip joint whose deflection is limited."""
    wing = wing or wingbox()
    root = np.where(wing.root_mask(np.asarray(nodes, float)))[0]
    tip = reference_node(nodes, wing, span_fraction=wing.tip_region_span_fraction,
                         x_fraction=wing.tip_region_x_fraction)
    return root, tip
