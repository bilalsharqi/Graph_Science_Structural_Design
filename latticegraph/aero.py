# -*- coding: utf-8 -*-
"""Wing aerodynamics for the load cases (classical, literature-backed methods).

* Thin-airfoil theory (Anderson, Fundamentals of Aerodynamics, Ch. 4):
  zero-lift angle and quarter-chord moment of a cambered mean line, the
  flat-plate ("additional") chordwise loading with its resultant at c/4, and
  the zero-lift ("basic") loading of a parabolic camber line, a pure moment.
* Flap / aileron effectiveness of a plain flap from thin-airfoil theory
  (Abbott & von Doenhoff, Theory of Wing Sections, Ch. 8).
* Spanwise lift: elliptic (Prandtl lifting line), Schrenk's approximation
  (NACA TM 948, 1940), and a vortex-lattice method with one chordwise row of
  horseshoe vortices on the swept, tapered planform (Katz & Plotkin,
  Low-Speed Aerodynamics, Ch. 12).
"""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Planform
# ---------------------------------------------------------------------------

def planform(y, b, c_root, taper, sweep_qc_deg):
    """Leading-edge x and chord at spanwise y (0 <= y <= b) of the half-wing."""
    y = np.asarray(y, dtype=float)
    eta = np.clip(np.abs(y) / b, 0.0, 1.0)
    c = c_root * (1.0 - (1.0 - taper) * eta)
    x_qc = np.abs(y) * np.tan(np.deg2rad(sweep_qc_deg)) + 0.25 * c_root
    return x_qc - 0.25 * c, c


# ---------------------------------------------------------------------------
# Thin-airfoil theory
# ---------------------------------------------------------------------------

def naca4_meanline_slope(xi, m, p):
    """dz/dx of the NACA 4-digit mean line (max camber m at p)."""
    xi = np.asarray(xi, dtype=float)
    return np.where(xi < p, 2.0 * m / p ** 2 * (p - xi), 2.0 * m / (1.0 - p) ** 2 * (p - xi))


def thin_airfoil_coefficients(m, p, n_theta=20000):
    """Zero-lift angle (rad) and quarter-chord moment coefficient of a NACA
    4-digit mean line from thin-airfoil theory (Anderson, Ch. 4):
      alpha_L0 = -(1/pi) int dz/dx (cos th - 1) dth,
      A_n = (2/pi) int dz/dx cos(n th) dth,  Cm_c/4 = (pi/4)(A2 - A1)."""
    th = (np.arange(n_theta) + 0.5) * np.pi / n_theta
    xi = 0.5 * (1.0 - np.cos(th))
    dz = naca4_meanline_slope(xi, m, p)
    dth = np.pi / n_theta
    a0l = -np.sum(dz * (np.cos(th) - 1.0)) * dth / np.pi
    A1 = 2.0 / np.pi * np.sum(dz * np.cos(th)) * dth
    A2 = 2.0 / np.pi * np.sum(dz * np.cos(2 * th)) * dth
    return float(a0l), float(np.pi / 4.0 * (A2 - A1))


def _F_add(xi):
    """Integral of sqrt((1 - xi)/xi): flat-plate loading (total pi/2)."""
    xi = np.clip(xi, 0.0, 1.0)
    return np.sqrt(xi * (1.0 - xi)) + np.arcsin(np.sqrt(xi))


def _G_ell(xi):
    """Integral of sqrt(xi (1 - xi)) (total pi/8)."""
    xi = np.clip(xi, 0.0, 1.0)
    return (2.0 * xi - 1.0) / 4.0 * np.sqrt(xi * (1.0 - xi)) + np.arcsin(2.0 * xi - 1.0) / 8.0


def chordwise_bin_weights(xe):
    """Chordwise weights on bins with edges xe (0..1).

    w_add : flat-plate additional loading, sum 1, resultant at c/4 (lift shape).
    w_mom : zero-lift loading of a parabolic camber line, sum 0, scaled to a
            nose-down moment of 1 about c/4 per unit (q c^2): the force on a bin is
            Cm * q c^2 * w_mom[k] / c with Cm the (negative) moment coefficient.
            From thin-airfoil theory the zero-lift loading of the camber line
            z = 4 h x(1 - x) is  dp/q = h [32 sqrt(x(1-x)) - 8 sqrt((1-x)/x)],
            with Cm_c/4 = -pi h.
    """
    xe = np.asarray(xe, dtype=float)
    w_add = np.diff(_F_add(xe)) / (0.5 * np.pi)
    basic = 32.0 * np.diff(_G_ell(xe)) - 8.0 * np.diff(_F_add(xe))      # per unit h, Cm = -pi
    w_mom = -basic / np.pi                                              # per unit Cm (Cm = +1 nose-up)
    return w_add, w_mom


def flap_effectiveness(cf_over_c):
    """Plain-flap thin-airfoil results (Abbott & von Doenhoff, Ch. 8):
    tau = d alpha_0 / d delta and dCm_c/4 / d delta (per rad)."""
    cos_th = 1.0 - 2.0 * (1.0 - cf_over_c)          # hinge at x/c = 1 - cf/c
    th = np.arccos(cos_th)
    tau = 1.0 - (th - np.sin(th)) / np.pi
    dcm = -0.5 * np.sin(th) * (1.0 - np.cos(th))
    return float(tau), float(dcm)


# ---------------------------------------------------------------------------
# Spanwise lift distributions (per unit span, half-wing, normalized)
# ---------------------------------------------------------------------------

def elliptic_shape(y, b):
    y = np.asarray(y, dtype=float)
    return (4.0 / (np.pi * b)) * np.sqrt(np.clip(1.0 - (y / b) ** 2, 0.0, None))


def schrenk_shape(y, b, c_root, taper, sweep_qc_deg):
    """Schrenk (NACA TM 948): mean of the chord and the elliptic chord of equal
    area; integrates to 1 over the half-span."""
    _, c = planform(y, b, c_root, taper, sweep_qc_deg)
    s_half = 0.5 * c_root * (1.0 + taper) * b
    c_e = 4.0 * s_half / (np.pi * b) * np.sqrt(np.clip(1.0 - (np.asarray(y) / b) ** 2, 0.0, None))
    return 0.5 * (c + c_e) / s_half


def _seg_velocity(P, A, B):
    """Velocity at points P induced by a unit-strength vortex segment A->B
    (Biot-Savart, Katz & Plotkin Eq. 10.115)."""
    r1 = P - A
    r2 = P - B
    r0 = B - A
    cr = np.cross(r1, r2)
    cr2 = np.sum(cr * cr, axis=-1)
    n1 = np.linalg.norm(r1, axis=-1)
    n2 = np.linalg.norm(r2, axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        k = (np.sum(r0 * r1, axis=-1) / n1 - np.sum(r0 * r2, axis=-1) / n2) / (4.0 * np.pi * cr2)
    k = np.where(cr2 < 1e-12, 0.0, k)
    return cr * k[..., None]


class VLM:
    """Horseshoe vortex lattice, one chordwise row, both wings (Katz & Plotkin,
    Ch. 12): bound vortex on the quarter-chord line, control points at the
    three-quarter chord, trailing legs to downstream infinity."""

    def __init__(self, b, c_root, taper, sweep_qc_deg, n_half=40):
        self.b, self.cr, self.lam, self.sw = b, c_root, taper, sweep_qc_deg
        t = np.linspace(0.0, np.pi, n_half + 1)
        yb = b * 0.5 * (1.0 - np.cos(t))                       # cosine spacing 0..b
        ye = np.concatenate([-yb[::-1], yb[1:]])                # -b..b
        self.ye = ye
        y0, y1 = ye[:-1], ye[1:]
        ym = 0.5 * (y0 + y1)
        self.ym, self.dy = ym, y1 - y0
        xq = lambda y: np.abs(y) * np.tan(np.deg2rad(sweep_qc_deg)) + 0.25 * c_root
        _, cm = planform(ym, b, c_root, taper, sweep_qc_deg)
        self.c = cm
        A = np.c_[xq(y0), y0, np.zeros_like(y0)]
        B = np.c_[xq(y1), y1, np.zeros_like(y1)]
        far = 1.0e4 * b
        Ainf = A + np.array([far, 0.0, 0.0])
        Binf = B + np.array([far, 0.0, 0.0])
        xle, _ = planform(ym, b, c_root, taper, sweep_qc_deg)
        P = np.c_[xle + 0.75 * cm, ym, np.zeros_like(ym)]
        Pm = P[:, None, :]
        w = (_seg_velocity(Pm, Ainf[None], A[None]) + _seg_velocity(Pm, A[None], B[None])
             + _seg_velocity(Pm, B[None], Binf[None]))[..., 2]
        self.AIC = w                                            # w_i per unit Gamma_j

    def solve(self, alpha_eff):
        """Gamma for local effective angle alpha_eff (rad, per panel), unit V."""
        return np.linalg.solve(self.AIC, -np.asarray(alpha_eff, dtype=float))

    def cl_alpha(self):
        g = self.solve(np.ones_like(self.ym))
        S = np.sum(self.c * self.dy)
        return float(2.0 * np.sum(g * self.dy) / S)              # CL per rad (q = 1/2, V = 1)

    def half_wing_shape(self, alpha_eff):
        """Normalized lift per unit span on y > 0 for the given loading, as
        (y_mid, l/L_half, L_half / (q S_half))."""
        g = self.solve(alpha_eff)
        m = self.ym > 0
        Lh = np.sum(g[m] * self.dy[m])
        S_half = np.sum(self.c[m] * self.dy[m])
        return self.ym[m], g[m] / Lh, float(2.0 * Lh / S_half)


def vlm_shapes(b, c_root, taper, sweep_qc_deg, aileron=(0.55, 0.95), cf_c=0.25, n_half=40):
    """VLM results used by the load cases: CL_alpha (per rad), the normalized
    symmetric lift shape, and the aileron increment per radian of deflection
    (aileron down on this wing, up on the other: antisymmetric), as lift per unit
    span divided by q, on the half-wing panels."""
    v = VLM(b, c_root, taper, sweep_qc_deg, n_half)
    a = v.cl_alpha()
    ys, shape_sym, _ = v.half_wing_shape(np.ones_like(v.ym))
    tau, _ = flap_effectiveness(cf_c)
    on = (np.abs(v.ym) >= aileron[0] * b) & (np.abs(v.ym) <= aileron[1] * b)
    alpha_a = np.where(on, tau * np.sign(v.ym), 0.0)            # +delta on y>0, -delta on y<0
    g = v.solve(alpha_a)
    m = v.ym > 0
    dl_per_q = 2.0 * g[m]                                       # l = rho V Gamma = 2 q Gamma (V=1 units)
    return dict(cl_alpha=a, y=ys, shape_sym=shape_sym, dl_aileron_per_q_rad=dl_per_q,
                dy=v.dy[m], vlm=v, tau=tau)
