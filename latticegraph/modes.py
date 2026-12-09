# -*- coding: utf-8 -*-
"""Natural frequencies and mode shapes of a design: the frame FEM with the consistent mass of the
Euler-Bernoulli element (the model MSC Nastran SOL 103 runs with PARAM,COUPMASS,1) and the
graph-theoretic (GT) surrogate FEM with the lumped mass (half of each member's mass at each of its joints),
both with the shift-invert Lanczos solver of SciPy for the lowest modes; the modes are paired by the
mass-weighted modal assurance criterion and named by their shape. nastran_modes() reads the
eigenvalue table of a SOL 103 .f06; deck() writes the SOL 103 deck of a design (one CBAR per member,
or each member split into several); ff_line and nas_real write Nastran free-field cards.
"""
from __future__ import annotations

import re
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from . import fem as FE
from . import gt_surrogate_fem as SU
from .settings import E_MOD, NU, RHO

N_MODES = 6           # computed


# ---------------------------------------------------------------- mass matrices
def consistent_mass_batch(rho, A, L):
    """(E, 12, 12) consistent mass of the 3D Euler-Bernoulli frame element in
    member axes, solid circular section: the matrix of
    modal_comparison._frame_local_consistent_mass (axial and torsion linear,
    bending cubic Hermite, theta_y = -dw/dx, no rotary inertia), in batch."""
    A = np.asarray(A, float); L = np.asarray(L, float)
    E = len(A)
    r = np.sqrt(A / np.pi)
    J = np.pi * r ** 4 / 2.0
    me = rho * A * L
    m = np.zeros((E, 12, 12))
    # axial (u1, u2) and torsion (tx1, tx2): linear shape functions
    for (i, j), c in (((0, 0), 2.0), ((0, 6), 1.0), ((6, 0), 1.0), ((6, 6), 2.0)):
        m[:, i, j] = c * me / 6.0
    rjl = rho * J * L
    for (i, j), c in (((3, 3), 1 / 3), ((3, 9), 1 / 6), ((9, 3), 1 / 6), ((9, 9), 1 / 3)):
        m[:, i, j] = c * rjl
    # bending, cubic Hermite: x-y plane (v, theta_z = +dv/dx), x-z plane (w, theta_y = -dw/dx)
    f = me / 420.0
    xy = np.array([[156.0, 22.0, 54.0, -13.0], [22.0, 4.0, 13.0, -3.0],
                   [54.0, 13.0, 156.0, -22.0], [-13.0, -3.0, -22.0, 4.0]])
    pw = np.array([[0, 1, 0, 1], [1, 2, 1, 2], [0, 1, 0, 1], [1, 2, 1, 2]])
    sgn_xz = np.outer([1.0, -1.0, 1.0, -1.0], [1.0, -1.0, 1.0, -1.0])    # rotation DOFs of opposite sign
    idx_xy, idx_xz = (1, 5, 7, 11), (2, 4, 8, 10)
    Lp = L[:, None, None] ** pw[None]
    bxy = f[:, None, None] * xy[None] * Lp
    bxz = f[:, None, None] * (xy * sgn_xz)[None] * Lp
    for a in range(4):
        for b in range(4):
            m[:, idx_xy[a], idx_xy[b]] += bxy[:, a, b]
            m[:, idx_xz[a], idx_xz[b]] += bxz[:, a, b]
    return m


def lumped_mass(nodes, edges, areas, rho=RHO):
    """Joint masses: half of each member's mass at each of its joints."""
    d = nodes[edges[:, 1]] - nodes[edges[:, 0]]
    L = np.linalg.norm(d, axis=1)
    m = np.zeros(len(nodes))
    half = 0.5 * rho * np.asarray(areas, float) * L
    np.add.at(m, edges[:, 0], half)
    np.add.at(m, edges[:, 1], half)
    return m


# ---------------------------------------------------------------- eigensolver
def lowest_modes(K, M, free, k, seed=0):
    """Lowest k eigenpairs of K phi = lambda M phi on the free DOFs (shift-invert
    Lanczos at sigma = 0, fixed start vector)."""
    Kff = K[free][:, free].tocsc()
    Mff = M[free][:, free].tocsc()
    rng = np.random.default_rng(seed)
    val, vec = spla.eigsh(Kff, k=k, M=Mff, sigma=0.0, which="LM", v0=rng.standard_normal(len(free)))
    o = np.argsort(val)
    return val[o], vec[:, o]


def fem_modes(nodes, edges, areas, root, E, k=N_MODES, nu=0.33, rho=RHO):
    """FEM modes: frame stiffness of the common solver, consistent mass.
    Returns f (Hz), U (n, 3, k) joint translations of the mode shapes, t (s)."""
    nodes = np.asarray(nodes, float); edges = np.asarray(edges, int); areas = np.asarray(areas, float).ravel()
    t0 = time.perf_counter()
    n = len(nodes)
    G = E / (2.0 * (1.0 + nu))
    L, _, T = FE.frame_transformations(nodes, edges)
    kloc = FE.frame_local_stiffness(E, G, areas, L, nu)
    didx = FE.dof_index(edges, 6)
    K = FE.assemble(FE.to_global(T, kloc), didx, 6 * n)
    M = FE.assemble(FE.to_global(T, consistent_mass_batch(rho, areas, L)), didx, 6 * n)
    fixed = FE.clamp_dofs(np.asarray(root, int), 6)
    free = np.setdiff1d(np.arange(6 * n), fixed)
    val, vec = lowest_modes(K, M, free, k)
    U = np.zeros((6 * n, k)); U[free] = vec
    t = time.perf_counter() - t0
    return dict(f=np.sqrt(np.maximum(val, 0.0)) / (2 * np.pi), U=U.reshape(n, 6, k)[:, :3, :],
                t=t, n_dof=int(len(free)), model="fem")


def gt_modes(nodes, edges, areas, root, E, k=N_MODES, rho=RHO):
    """GT surrogate FEM modes: its stiffness (pin-jointed graph), lumped mass."""
    nodes = np.asarray(nodes, float); edges = np.asarray(edges, int); areas = np.asarray(areas, float).ravel()
    t0 = time.perf_counter()
    n = len(nodes)
    B, L = SU.compatibility_matrix(nodes, edges)
    K = (B.T @ sp.diags(E * areas / L) @ B).tocsr()
    M = sp.diags(np.repeat(lumped_mass(nodes, edges, areas, rho), 3)).tocsr()
    fixed = FE.clamp_dofs(np.asarray(root, int), 3)
    free = np.setdiff1d(np.arange(3 * n), fixed)
    val, vec = lowest_modes(K, M, free, k)
    U = np.zeros((3 * n, k)); U[free] = vec
    t = time.perf_counter() - t0
    return dict(f=np.sqrt(np.maximum(val, 0.0)) / (2 * np.pi), U=U.reshape(n, 3, k), t=t,
                n_dof=int(len(free)), model="gt")


# ---------------------------------------------------------------- pairing and naming
def mac(U1, U2, w):
    """Mass-weighted MAC between the mode shapes U1 (n, 3, k1) and U2 (n, 3, k2):
    weights w (n,) on the joint translations."""
    a = (U1 * w[:, None, None]).reshape(-1, U1.shape[2])
    b = U2.reshape(-1, U2.shape[2])
    num = (a.T @ b) ** 2
    d1 = np.einsum("ik,ik->k", a, U1.reshape(-1, U1.shape[2]))
    d2 = np.einsum("ik,ik->k", (U2 * w[:, None, None]).reshape(-1, U2.shape[2]), b)
    return num / np.outer(d1, d2)


def pair(U_ref, U, w):
    """For each reference mode the best-matching mode of U (greedy on the MAC,
    each mode used once). Returns the indices and the MAC values."""
    m = mac(U_ref, U, w)
    idx = -np.ones(U_ref.shape[2], int); val = np.zeros(U_ref.shape[2])
    used = set()
    for i in range(U_ref.shape[2]):
        order = np.argsort(-m[i])
        j = next(j for j in order if j not in used)
        idx[i] = j; val[i] = m[i, j]; used.add(j)
    return idx, val


def _sign_changes(y, amp, floor=0.05):
    keep = np.abs(amp) >= floor * np.abs(amp).max()
    s = np.sign(y[keep])
    s = s[s != 0]
    return int(np.sum(s[1:] * s[:-1] < 0)) if len(s) > 1 else 0


def name_mode(nodes, u, w, n_bins=10):
    """Name of a mode shape u (n, 3) from the joint motion: out-of-plane bending
    (z), in-plane bending (x, chordwise), torsion (z motion of opposite sign
    across the chord), first or second from the spanwise profile."""
    y = nodes[:, 1]
    bins = np.minimum((n_bins * (y - y.min()) / max(np.ptp(y), 1e-12)).astype(int), n_bins - 1)
    e = w[:, None] * u ** 2
    tot = e.sum()
    fx, fz = e[:, 0].sum() / tot, e[:, 2].sum() / tot
    if fx >= max(fz, 0.4):
        prof = np.array([np.sum(w[bins == b] * u[bins == b, 0]) for b in range(n_bins)])
        amp = np.array([np.sum(w[bins == b] * np.abs(u[bins == b, 0])) for b in range(n_bins)])
        n = _sign_changes(prof, amp)
        return ("first", "second", "third")[min(n, 2)] + " in-plane bending"
    prof = np.array([np.sum(w[bins == b] * u[bins == b, 2]) for b in range(n_bins)])
    amp = np.array([np.sum(w[bins == b] * np.abs(u[bins == b, 2])) for b in range(n_bins)])
    outer = amp >= 0.2 * amp.max()
    ratio = np.abs(prof[outer]) / np.maximum(amp[outer], 1e-30)
    if np.median(ratio) < 0.5:
        return "first torsion" if _sign_changes(_torsion_profile(nodes, u, w, bins, n_bins), amp) == 0 else "second torsion"
    n = _sign_changes(prof, amp)
    return ("first", "second", "third")[min(n, 2)] + " out-of-plane bending"


def _torsion_profile(nodes, u, w, bins, n_bins):
    """Spanwise profile of the twist: mass-weighted z motion times the chordwise
    offset from the mean chord position of each station."""
    out = np.zeros(n_bins)
    for b in range(n_bins):
        s = bins == b
        if not np.any(s):
            continue
        xc = np.average(nodes[s, 0], weights=w[s])
        out[b] = np.sum(w[s] * u[s, 2] * (nodes[s, 0] - xc))
    return out


# ---------------------------------------------------------------- Nastran .f06
def nastran_modes(f06_path, n_nodes=None):
    """Frequencies (Hz) of the eigenvalue table of a SOL 103 .f06, and the joint
    translations of the eigenvectors (n, 3, k) when they were printed."""
    txt = open(f06_path, encoding="utf-8", errors="replace").read()
    freqs = []
    in_table = False
    for line in txt.splitlines():
        if "R E A L   E I G E N V A L U E S" in line:
            in_table = True; freqs = []
            continue
        if in_table:
            p = line.split()
            if "E I G E N V E C T O R" in line:
                in_table = False
            elif len(p) >= 7 and p[0].isdigit() and p[1].isdigit() and int(p[0]) == len(freqs) + 1:
                freqs.append(float(p[4]))                     # MODE NO., EXTRACTION ORDER, EIGENVALUE, RADIANS, CYCLES, ...
    U = None
    blocks = re.split(r"R E A L   E I G E N V E C T O R   N O \.\s+(\d+)", txt)
    if len(blocks) > 1 and n_nodes is not None:
        modes = [int(blocks[i]) for i in range(1, len(blocks), 2)]
        U = np.zeros((n_nodes, 3, max(modes)))
        for i, mode in enumerate(modes):
            for line in blocks[2 * i + 2].splitlines():
                p = line.split()
                if len(p) >= 8 and p[0].isdigit() and p[1] == "G":
                    g = int(p[0]) - 1
                    if 0 <= g < n_nodes:
                        U[g, :, mode - 1] = [float(p[2]), float(p[3]), float(p[4])]
    return np.array(freqs), U


# ---------------------------------------------------------------- Nastran SOL 103 deck
def nas_real(x):
    """Nastran free-field real: always with a decimal point, at most 16 characters."""
    x = float(x)
    if not np.isfinite(x):
        raise ValueError(f"non-finite value in a real field: {x}")
    if x == 0.0:
        return "0."
    for p in range(10, 3, -1):
        s = f"{x:.{p}g}"
        if "e" in s:
            m, e = s.split("e")
            if "." not in m:
                m += "."
            s = m + "e" + e
        elif "." not in s:
            s += "."
        if len(s) <= 16:
            return s
    raise ValueError(f"cannot fit {x} in 16 characters")


def ff_line(*fields):
    out = []
    for f in fields:
        if f is None:
            out.append("")
        elif isinstance(f, (int, np.integer)):
            out.append(str(int(f)))
        elif isinstance(f, str):
            out.append(f)
        else:
            out.append(nas_real(f))
    return ",".join(out) + "\n"


def deck(title, nodes, edges, areas, root, path, nd=10, elements=1):
    """MSC Nastran SOL 103 deck of a design: CBAR members with the FEM's local y axis as orientation
    vector, solid circular sections, consistent mass, root joints clamped, the lowest nd modes.
    elements > 1: every member split into that many CBARs (fem.split_members: the joints keep
    their grid numbers 1 to n, the interior points follow), the displacements of every grid printed
    and written, so that a post-processor draws the bowing of the members."""
    if elements > 1:
        with open(path, "w", encoding="utf-8") as f:
            f.write("SOL 103\nCEND\nECHO = NONE\n")
            f.write(f"TITLE = {title}\n")
            f.write("SPC = 1\nMETHOD = 10\nDISPLACEMENT = ALL\n")
            f.write("BEGIN BULK\n")
            f.write("PARAM,POST,-1\n")
            f.write("PARAM,COUPMASS,1\n")
            f.write(ff_line("EIGRL", 10, None, None, nd))
            _bulk_bars(f, nodes, edges, areas, root, elements)
            f.write("ENDDATA\n")
        return
    d = nodes[edges[:, 1]] - nodes[edges[:, 0]]
    L = np.linalg.norm(d, axis=1)
    vy = FE.local_axes(d / L[:, None])[:, 1, :]
    r = np.sqrt(areas / np.pi)
    I = np.pi * r ** 4 / 4.0
    J = np.pi * r ** 4 / 2.0
    with open(path, "w", encoding="utf-8") as f:
        f.write("SOL 103\nCEND\nECHO = NONE\n")
        f.write(f"TITLE = {title}\n")
        f.write("SPC = 1\nMETHOD = 10\nDISPLACEMENT = ALL\n")
        f.write("BEGIN BULK\n")
        f.write("PARAM,POST,-1\n")
        f.write("PARAM,COUPMASS,1\n")
        f.write(ff_line("EIGRL", 10, None, None, nd))
        f.write(ff_line("MAT1", 1, E_MOD, None, NU, RHO))
        for e in range(len(edges)):
            f.write(ff_line("PBAR", e + 1, 1, areas[e], I[e], I[e], J[e]))
        for i, p in enumerate(nodes):
            f.write(ff_line("GRID", i + 1, None, p[0], p[1], p[2]))
        for e, (a, b) in enumerate(edges):
            f.write(ff_line("CBAR", e + 1, e + 1, int(a) + 1, int(b) + 1, vy[e, 0], vy[e, 1], vy[e, 2]))
        ids = [int(i) + 1 for i in root]
        for k in range(0, len(ids), 8):
            f.write(ff_line("SPC1", 1, "123456", *ids[:8]) if k == 0 else ff_line("+", *ids[k:k + 8]))
        f.write("ENDDATA\n")


def _bulk_bars(f, nodes, edges, areas, root, elements):
    """MAT1, one PBAR per member, the grids (joints 1 to n, then the interior points of the members
    in the order of fem.split_members), the CBARs (member s: elements m s + 1 to m s + m, all with
    the PBAR and the orientation vector of the member) and the clamped root joints."""
    nodes = np.asarray(nodes, float); edges = np.asarray(edges, int); areas = np.asarray(areas, float)
    d = nodes[edges[:, 1]] - nodes[edges[:, 0]]
    L = np.linalg.norm(d, axis=1)
    vy = FE.local_axes(d / L[:, None])[:, 1, :]
    r = np.sqrt(areas / np.pi)
    I = np.pi * r ** 4 / 4.0
    J = np.pi * r ** 4 / 2.0
    pts, el, _ = FE.split_members(nodes, edges, elements) if elements > 1 else (nodes, edges, None)
    f.write(ff_line("MAT1", 1, E_MOD, None, NU, RHO))
    for e in range(len(edges)):
        f.write(ff_line("PBAR", e + 1, 1, areas[e], I[e], I[e], J[e]))
    for i, p in enumerate(pts):
        f.write(ff_line("GRID", i + 1, None, p[0], p[1], p[2]))
    for k, (a, b) in enumerate(el):
        s = k // elements
        f.write(ff_line("CBAR", k + 1, s + 1, int(a) + 1, int(b) + 1, vy[s, 0], vy[s, 1], vy[s, 2]))
    ids = [int(i) + 1 for i in root]
    for k in range(0, len(ids), 8):
        f.write(ff_line("SPC1", 1, "123456", *ids[:8]) if k == 0 else ff_line("+", *ids[k:k + 8]))
