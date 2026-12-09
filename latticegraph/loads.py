# -*- coding: utf-8 -*-
"""Wing design load cases for the sample wingbox. design_loads() at the end gives the 183 design load cases of the
paper, the flight conditions on the boundary of the flight envelope (envelope_conditions) with the three lift models.

Flight conditions follow the structure of the pre-2017 14 CFR Part 23 design
load rules, utility category (n1 = 5 >= 4.4, Sec. 23.337):
  symmetric manoeuvres (Sec. 23.333(b), 23.337): A (VA, n1), C (VC, n1), D (VD, n1),
      G (negative stall, n3), F (VC, n3), E (VD, -1.0), with n3 = -0.4 n1;
  gusts (Sec. 23.333(c), 23.341): +/- 50 ft/s at VC, +/- 25 ft/s at VD, Pratt
      formula with the gust alleviation factor, bounded by the stall lines;
  level flight at VC (n = 1);
  rolling (Sec. 23.349(b), 23.455): 2/3 n1 with the aileron deflected at VA
      (full deflection), VC (same roll rate) and VD (one third of the roll rate),
      aileron down and aileron up on this wing, with the torsion increment
      dCm = -0.01 delta over the aileron span.
Design speeds from Sec. 23.335: VA = VS sqrt(n1), VC >= 33 sqrt(W/S) kn,
VD >= max(1.25 VC, 1.50 VC_min).

Each flight condition is combined with three spanwise lift models (aero.py):
elliptic, Schrenk, vortex lattice. Chordwise: the lift acts with the thin-airfoil
flat-plate loading (resultant at c/4); the section pitching moment Cm q c^2
(NACA 2412 mean line, thin-airfoil theory) acts as the zero-lift camber loading;
the in-plane (chordwise) component follows from the angle of attack and drag,
c_c = c_d cos(a) - c_l sin(a), relative to c_n = c_l cos(a) + c_d sin(a).

Every lattice carries the same load: the planform is sampled on 800 x 100 cells
and each skin node takes the load of its nearest cells, half per skin.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, asdict, field

import numpy as np
from scipy.spatial import cKDTree

from . import aero

# ---------------------------------------------------------------------------
# Aircraft and aerodynamic data (the values of the paper, and assumed values where stated)
# ---------------------------------------------------------------------------
G0, RHO0 = 9.80665, 1.225
KN = 0.514444
FTS = 0.3048
AIRCRAFT = dict(
    mass_kg=100.0,              # paper: 100 kg aircraft, the half-wing carries half
    n1=5.0,                     # paper: limit manoeuvring load factor
    b_half=4.0, c_root=1.0, taper=0.5, sweep_qc_deg=20.0,   # paper planform
    cl_max=1.3, cl_min=-0.8,    # assumed wing values (light, high-aspect-ratio wing)
    cd0=0.02, oswald=0.8,       # assumed drag polar
    airfoil=(0.02, 0.4),        # NACA 2412 mean line (m, p)
    v_c=35.0,                   # assumed design cruise speed, EAS m/s (>= Part 23 minimum)
    aileron_span=(0.55, 0.95),  # assumed fraction of the half-span
    aileron_chord=0.25,         # assumed fraction of the local chord
    aileron_max_deg=20.0,       # assumed maximum deflection
)


def derived(ac=AIRCRAFT):
    """Design speeds, aerodynamic coefficients and gust data."""
    W = ac["mass_kg"] * G0
    b, cr, lam = ac["b_half"], ac["c_root"], ac["taper"]
    S = cr * (1 + lam) * b                       # both wings
    WS = W / S
    AR = (2 * b) ** 2 / S
    cbar = S / (2 * b)                           # mean geometric chord
    vl = aero.vlm_shapes(b, cr, lam, ac["sweep_qc_deg"], ac["aileron_span"], ac["aileron_chord"])
    a = vl["cl_alpha"]
    a0l, cm = aero.thin_airfoil_coefficients(*ac["airfoil"])
    n1 = ac["n1"]; n3 = -0.4 * n1
    vs = np.sqrt(2 * WS / (RHO0 * ac["cl_max"]))
    va = vs * np.sqrt(n1)
    ws_psf = WS / (G0 * 4.88243)                 # N/m^2 -> lbf/ft^2 (1 lbf/ft^2 = 47.88 N/m^2)
    vc_min = 33.0 * np.sqrt(ws_psf) * KN
    vc = max(ac["v_c"], vc_min)
    vd = max(1.25 * vc, 1.50 * vc_min)
    vg = np.sqrt(2 * abs(n3) * WS / (RHO0 * abs(ac["cl_min"])))
    mu = 2 * WS / (RHO0 * cbar * a * G0)
    kg = 0.88 * mu / (5.3 + mu)
    return dict(W=W, S=S, WS=WS, AR=AR, cbar=cbar, cl_alpha=a, alpha_l0=a0l, cm_ac=cm,
                n1=n1, n3=n3, vs=vs, va=va, vc_min=vc_min, vc=vc, vd=vd, vg=vg, mu=mu, kg=kg,
                vlm=vl)


@dataclass
class Condition:
    name: str
    group: str
    n: float
    v: float                    # EAS, m/s
    aileron_deg: float = 0.0    # + down on this wing, - up
    note: str = ""


def gust_n(d, v, u, sign):
    dn = RHO0 * d["kg"] * u * v * d["cl_alpha"] / (2 * d["WS"])
    n = 1.0 + sign * dn
    q = 0.5 * RHO0 * v ** 2
    lim_hi = AIRCRAFT["cl_max"] * q * d["S"] / d["W"]
    lim_lo = AIRCRAFT["cl_min"] * q * d["S"] / d["W"]
    return float(min(max(n, lim_lo), lim_hi)), float(1.0 + sign * dn)


def flight_conditions(d=None):
    d = d or derived()
    va, vc, vd, vg, n1, n3 = d["va"], d["vc"], d["vd"], d["vg"], d["n1"], d["n3"]
    dm = AIRCRAFT["aileron_max_deg"]
    out = [Condition("A", "manoeuvre", n1, va, note="positive stall corner"),
           Condition("C", "manoeuvre", n1, vc),
           Condition("D", "manoeuvre", n1, vd),
           Condition("G", "manoeuvre", n3, vg, note="negative stall corner"),
           Condition("F", "manoeuvre", n3, vc),
           Condition("E", "manoeuvre", -1.0, vd, note="utility: -1.0 at VD")]
    for tag, v, u in (("C", vc, 50 * FTS), ("D", vd, 25 * FTS)):
        for s, sg in ((+1, "+"), (-1, "-")):
            n, n_raw = gust_n(d, v, u, s)
            out.append(Condition(f"gust{sg}{tag}", "gust", n, v,
                                 note=f"Pratt n = {n_raw:.2f}" + (" (stall-limited)" if abs(n - n_raw) > 1e-9 else "")))
    out.append(Condition("level", "level", 1.0, vc))
    for tag, v, dd in (("A", va, dm), ("C", vc, min(dm, dm * va / vc)), ("D", vd, dm * va / (3 * vd))):
        out.append(Condition(f"roll{tag}-dn", "roll", 2.0 / 3.0 * n1, v, +dd))
        out.append(Condition(f"roll{tag}-up", "roll", 2.0 / 3.0 * n1, v, -dd))
    return out


def condition_aero(c: Condition, d):
    """CL, angle of attack, drag and the in-plane ratio of a condition."""
    q = 0.5 * RHO0 * c.v ** 2
    CL = c.n * d["W"] / (q * d["S"])
    alpha = CL / d["cl_alpha"] + d["alpha_l0"]
    CD = AIRCRAFT["cd0"] + CL ** 2 / (np.pi * AIRCRAFT["oswald"] * d["AR"])
    cn = CL * np.cos(alpha) + CD * np.sin(alpha)
    cc = CD * np.cos(alpha) - CL * np.sin(alpha)
    return dict(q=q, CL=CL, alpha_deg=float(np.degrees(alpha)), CD=CD, inplane_ratio=float(cc / cn))


MODELS = ("elliptic", "schrenk", "vlm")


@dataclass
class LoadCase:
    name: str
    condition: str
    group: str
    model: str
    n: float
    v: float
    aileron_deg: float
    CL: float
    alpha_deg: float
    inplane_ratio: float
    half_lift: float            # N, symmetric part on this half-wing
    aileron_dlift: float = 0.0  # N, aileron increment on this half-wing


def load_set(d=None, models=MODELS, conditions=None):
    d = d or derived()
    conds = conditions or flight_conditions(d)
    cases = []
    for c in conds:
        ae = condition_aero(c, d)
        for m in models:
            dl = 0.0
            if c.aileron_deg != 0.0:
                vl = d["vlm"]
                dl = float(ae["q"] * np.radians(c.aileron_deg) * np.sum(vl["dl_aileron_per_q_rad"] * vl["dy"]))
            cases.append(LoadCase(f"{c.name}|{m}", c.name, c.group, m, c.n, c.v, c.aileron_deg,
                                  ae["CL"], ae["alpha_deg"], ae["inplane_ratio"],
                                  c.n * d["W"] / 2.0, dl))
    return cases


# ---------------------------------------------------------------------------
# Mapping to nodes (the paper's nearest-planform-area rule)
# ---------------------------------------------------------------------------

class NodalLoads:
    """Precomputes the planform sampling and node assignment for one node set;
    builds the nodal force vector of any load case."""

    def __init__(self, nodes, d=None, ny=800, nx=100):
        self.d = d or derived()
        ac = AIRCRAFT
        b, cr, lam, sw = ac["b_half"], ac["c_root"], ac["taper"], ac["sweep_qc_deg"]
        nodes = np.asarray(nodes, dtype=float)
        self.n = len(nodes)
        self.ym = (np.arange(ny) + 0.5) * b / ny
        self.dy = b / ny
        x_le, c = aero.planform(self.ym, b, cr, lam, sw)
        self.c = c
        xe = np.linspace(0.0, 1.0, nx + 1)
        self.w_add, self.w_mom = aero.chordwise_bin_weights(xe)
        xm = 0.5 * (xe[1:] + xe[:-1])
        xs = x_le[:, None] + c[:, None] * xm[None, :]
        pts = np.c_[xs.ravel(), np.repeat(self.ym[:, None], nx, axis=1).ravel()]
        z = nodes[:, 2]
        tol = 1e-6 * max(1.0, float(np.ptp(z)))
        self.assign = []
        for skin in (np.abs(z - z.max()) < tol, np.abs(z - z.min()) < tol):
            idx = np.where(skin)[0]
            _, k = cKDTree(nodes[idx][:, :2]).query(pts)
            self.assign.append(idx[k])
        self.ny, self.nx = ny, nx
        vl = self.d["vlm"]
        self.vlm_y, self.vlm_shape = vl["y"], vl["shape_sym"]
        self.vlm_dl = vl["dl_aileron_per_q_rad"]
        ya, yb = ac["aileron_span"]
        self.ail = (self.ym >= ya * b) & (self.ym <= yb * b)

    def _shape(self, model):
        b = AIRCRAFT["b_half"]
        if model == "elliptic":
            s = aero.elliptic_shape(self.ym, b)
        elif model == "schrenk":
            s = aero.schrenk_shape(self.ym, b, AIRCRAFT["c_root"], AIRCRAFT["taper"], AIRCRAFT["sweep_qc_deg"])
        elif model == "vlm":
            yy = np.r_[0.0, self.vlm_y, b]
            ss = np.r_[self.vlm_shape[0], self.vlm_shape, 0.0]
            s = np.interp(self.ym, yy, ss)
        else:
            raise ValueError(model)
        return s / np.sum(s * self.dy)

    def _dl_aileron(self):
        b = AIRCRAFT["b_half"]
        yy = np.r_[0.0, self.vlm_y, b]
        ss = np.r_[self.vlm_dl[0], self.vlm_dl, 0.0]
        return np.interp(self.ym, yy, ss)                     # lift per unit span per (q rad)

    def vector(self, case: LoadCase, dof=6, parts=False):
        d = self.d
        q = 0.5 * RHO0 * case.v ** 2
        l_sym = case.half_lift * self._shape(case.model)        # N/m
        l_ail = np.zeros_like(l_sym)
        dcm = np.zeros_like(l_sym)
        if case.aileron_deg != 0.0:
            l_ail = q * np.radians(case.aileron_deg) * self._dl_aileron()
            dcm = np.where(self.ail, -0.01 * case.aileron_deg, 0.0)
        m_cm = q * self.c * (d["cm_ac"] + dcm)                  # per unit span: force on bin = q c Cm w_mom
        lift_cells = ((l_sym + l_ail) * self.dy)[:, None] * self.w_add[None, :]
        mom_cells = (m_cm * self.dy)[:, None] * self.w_mom[None, :]
        fz_lift = np.zeros(self.n); fz_mom = np.zeros(self.n)
        for a in self.assign:
            fz_lift += np.bincount(a, weights=0.5 * lift_cells.ravel(), minlength=self.n)
            fz_mom += np.bincount(a, weights=0.5 * mom_cells.ravel(), minlength=self.n)
        target = case.half_lift + case.aileron_dlift
        if abs(fz_lift.sum()) > 0:
            fz_lift *= target / fz_lift.sum()
        fx = case.inplane_ratio * fz_lift
        F = np.zeros((self.n, dof))
        F[:, 0] = fx
        F[:, 2] = fz_lift + fz_mom
        if parts:
            return F.ravel(), dict(fz_lift=fz_lift, fz_mom=fz_mom, fx=fx)
        return F.ravel()


def envelope_conditions(d=None, n_seg=10):
    """The flight envelope boundary sampled at n_seg speeds per segment (Part 23
    requires strength on and within the envelope, Sec. 23.333(a)): positive
    manoeuvre line VA..VD, negative line VG..VC (n3) and VC..VD (n3 to -1.0), gust
    lines between VC and VD with the gust velocity varying linearly from 50 to
    25 ft/s, rolling (2/3 n1) between VA and VD with the Sec. 23.455 deflection
    schedule (same roll rate up to VC, falling to one third at VD), and 1 g."""
    d = d or derived()
    va, vc, vd, vg, n1, n3 = d["va"], d["vc"], d["vd"], d["vg"], d["n1"], d["n3"]
    dm = AIRCRAFT["aileron_max_deg"]
    out = []
    for i, v in enumerate(np.linspace(va, vd, n_seg)):
        out.append(Condition(f"man+{i}", "manoeuvre", n1, float(v)))
    vs_neg = np.r_[np.linspace(vg, vc, n_seg // 2, endpoint=False), np.linspace(vc, vd, n_seg - n_seg // 2)]
    for i, v in enumerate(vs_neg):
        n = n3 if v <= vc else n3 + (-1.0 - n3) * (v - vc) / (vd - vc)
        out.append(Condition(f"man-{i}", "manoeuvre", float(n), float(v)))
    for i, v in enumerate(np.linspace(vc, vd, n_seg)):
        u = (50 + (25 - 50) * (v - vc) / (vd - vc)) * FTS
        for s, sg in ((+1, "+"), (-1, "-")):
            n, _ = gust_n(d, float(v), u, s)
            out.append(Condition(f"gust{sg}{i}", "gust", n, float(v)))
    for i, v in enumerate(np.linspace(va, vd, n_seg)):
        if v <= vc:
            dd = min(dm, dm * va / v)
        else:
            p = 1.0 - (2.0 / 3.0) * (v - vc) / (vd - vc)
            dd = dm * va * p / v
        out.append(Condition(f"roll{i}-dn", "roll", 2.0 / 3.0 * n1, float(v), float(dd)))
        out.append(Condition(f"roll{i}-up", "roll", 2.0 / 3.0 * n1, float(v), -float(dd)))
    out.append(Condition("level", "level", 1.0, vc))
    return out


# ---------------------------------------------------------------------------
# The load set of the paper
# ---------------------------------------------------------------------------

def design_cases(d=None):
    """The 183 design load cases: the 61 conditions of the flight envelope boundary
    (envelope_conditions) with the elliptic, Schrenk and vortex-lattice lift models."""
    d = d or derived()
    return load_set(d, conditions=envelope_conditions(d))


def design_loads(nodes, d=None):
    """(cases, F): the 183 cases and their nodal force vectors (6 DOFs per joint), one column each."""
    d = d or derived()
    cases = design_cases(d)
    NL = NodalLoads(nodes, d)
    return cases, np.column_stack([NL.vector(c) for c in cases])
