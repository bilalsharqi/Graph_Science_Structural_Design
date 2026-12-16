# -*- coding: utf-8 -*-
"""Frame FEM of the studies, with the conventions of MSC Nastran (SOL 101 statics, SOL 105 linear
buckling).

* One Euler-Bernoulli 3D frame element per member, solid circular section, six unknowns per joint,
  standard assembly of the member matrices transformed to the global axes. The refined model splits
  every member into m equal elements (set_elements_per_member, 4 in the refined model), so that the
  frame buckling includes the bowing of the members between their joints; its results are given per
  member (the axial force, the largest stress over the elements of the member, the member buckling
  fraction with the length of the member).
* One symmetric sparse factorization per structure and support set (SuperLU, minimum degree on
  K + K^T, diagonal pivots), shared by every load case of the structure, as the subcases of one
  Nastran run with the same supports, with Nastran's conditioning check (MAXRATIO, limit 1e7).
* Frame buckling, (K + lambda K_G) phi = 0 with the consistent geometric stiffness of the element
  (Przemieniecki 1968), one eigen solve per load case and structure.
* Every damaged structure is a new model (new assembly, new factorization); joints cut off from the
  root are clamped.

Two eigen solvers give the same buckling load factor:
  "nastran"  six roots at full precision, the Lanczos iterations factorizing K again for every
             solve, as a SOL 105 subcase does. The FEM times of the studies use this solver.
  "records"  one root at full precision, the Lanczos iterations reusing the factorization of the
             structure. The design and damage studies use it to save time, and the damage analysis
             compares it with "nastran" on sampled damaged states (relative differences of order 1e-14).
Select with set_buckling_solver().

tests/test_package.py checks statics, stresses and buckling against saved reference outputs.
"""
from __future__ import annotations

import warnings

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.sparse.linalg import splu

from . import geometric as GM

MAXRATIO_LIMIT = 1.0e7          # Nastran's default PARAM,MAXRATIO
PERMC = "MMD_AT_PLUS_A"         # minimum degree ordering on K + K^T (symmetric)
N_DENSE_MAX = 350               # dense eigen solve up to this size
_SOLVER = {"buckling": "nastran", "elements": 1}


def set_buckling_solver(name):
    """"nastran" (six roots, a new factorization of K per solve) or "records" (one root on the
    factorization of the structure); both give the same buckling load factor."""
    if name not in ("nastran", "records"):
        raise ValueError(name)
    _SOLVER["buckling"] = name


def buckling_solver():
    return _SOLVER["buckling"]


def set_elements_per_member(m):
    """Beam elements per member of the frame models built afterwards: 1, or m equal elements per member (4 in
    the refined model)."""
    m = int(m)
    if m < 1:
        raise ValueError(m)
    _SOLVER["elements"] = m


def elements_per_member():
    return _SOLVER["elements"]


def split_members(nodes, edges, m):
    """Every member split into m equal elements. The joints keep their numbers and the m - 1
    interior points of member s follow them, in order from its first joint. Returns the points,
    the elements (member s owns the elements m s to m s + m - 1, in order from its first joint) and
    the chain of points of every member, (E, m + 1) from its first joint to its second."""
    nodes = np.asarray(nodes, dtype=float); edges = np.asarray(edges, dtype=int)
    n, n_edges = len(nodes), len(edges)
    t = np.arange(1, m) / m
    a, b = nodes[edges[:, 0]], nodes[edges[:, 1]]
    inner = a[:, None, :] + (b - a)[:, None, :] * t[None, :, None]
    pts = np.vstack([nodes, inner.reshape(-1, 3)])
    chain = np.empty((n_edges, m + 1), dtype=int)
    chain[:, 0] = edges[:, 0]; chain[:, m] = edges[:, 1]
    chain[:, 1:m] = n + (m - 1) * np.arange(n_edges)[:, None] + np.arange(m - 1)[None, :]
    elements = np.stack([chain[:, :-1], chain[:, 1:]], axis=2).reshape(-1, 2)
    return pts, elements, chain


# ---------------------------------------------------------------------------
# Decomposition and its conditioning check
# ---------------------------------------------------------------------------

class Decomposition:
    """Symmetric sparse decomposition of an SPD matrix A (free DOFs).

    lu       : SuperLU object (None when A is exactly singular)
    maxratio : largest A_ii / D_ii over the pivots, D the factor diagonal
               (inf when a factor diagonal term is not positive or A is singular)
    ok       : maxratio <= MAXRATIO_LIMIT
    """

    def __init__(self, A, limit=MAXRATIO_LIMIT):
        A = sp.csc_matrix(A)
        self.n = A.shape[0]
        self.limit = float(limit)
        try:
            self.lu = splu(A, permc_spec=PERMC, diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
        except RuntimeError:                       # exactly singular
            self.lu = None
            self.maxratio = np.inf
            self.ok = False
            return
        rows = np.empty(self.n, dtype=int); rows[self.lu.perm_r] = np.arange(self.n)
        d_fac = self.lu.U.diagonal()
        d_mat = A.diagonal()[rows]                 # diagonal pivots: row k of Pr A Pc is row rows[k]
        if np.all(d_fac > 0.0) and np.all(np.isfinite(d_fac)):
            self.maxratio = float(np.max(d_mat / d_fac)) if self.n else 0.0
        else:
            self.maxratio = np.inf
        self.ok = bool(self.maxratio <= self.limit)

    def solve(self, b):
        b = np.asarray(b, dtype=float)
        if self.lu is None:
            return np.full(b.shape, np.nan)
        return self.lu.solve(np.ascontiguousarray(b))


# ---------------------------------------------------------------------------
# Element matrices and assembly
# ---------------------------------------------------------------------------

def dof_index(edges, dpn):
    """(E, 2*dpn) global DOF numbers of every member, dpn DOFs per joint."""
    edges = np.asarray(edges, dtype=int)
    d = np.zeros((len(edges), 2 * dpn), dtype=int)
    for k in range(dpn):
        d[:, k] = dpn * edges[:, 0] + k
        d[:, dpn + k] = dpn * edges[:, 1] + k
    return d


def assemble(kglob, didx, ndof):
    """Add the member matrices (E, m, m) in global axes into the ndof x ndof matrix."""
    E, m, _ = kglob.shape
    r = np.broadcast_to(didx[:, :, None], (E, m, m))
    c = np.broadcast_to(didx[:, None, :], (E, m, m))
    return sp.coo_matrix((kglob.ravel(), (r.ravel(), c.ravel())), shape=(ndof, ndof)).tocsr()


def to_global(T, kloc):
    """T^T k T for every member (batched matrix products)."""
    return np.matmul(np.transpose(T, (0, 2, 1)), np.matmul(kloc, T))


def local_axes(ex_all):
    """(E, 3, 3) rotation matrices, rows [ex, ey, ez] in global coordinates, from the unit axial
    vectors ex_all (E, 3); the reference vector is z unless a member is nearly parallel to it."""
    ref_z = np.array([0.0, 0.0, 1.0])
    ref_x = np.array([1.0, 0.0, 0.0])
    near_z = np.abs(ex_all @ ref_z) > 0.95
    ref_all = np.where(near_z[:, None], ref_x, ref_z)
    ey_all = np.cross(ref_all, ex_all)
    ey_all /= np.linalg.norm(ey_all, axis=1, keepdims=True)
    ez_all = np.cross(ex_all, ey_all)
    ez_all /= np.linalg.norm(ez_all, axis=1, keepdims=True)
    return np.stack([ex_all, ey_all, ez_all], axis=1)


def frame_local_stiffness(E_mod, G, areas, lengths, nu=0.33):
    """(E, 12, 12) local stiffness of the Euler-Bernoulli frame members, solid circular section."""
    n_edges = len(areas)
    A = areas
    L = lengths
    r = np.sqrt(A / np.pi)
    Iy = np.pi * r ** 4 / 4.0
    J = np.pi * r ** 4 / 2.0
    EA_L = E_mod * A / L
    GJ_L = G * J / L
    EIy = E_mod * Iy
    EIz = EIy
    k = np.zeros((n_edges, 12, 12), dtype=float)
    k[:, 0, 0] = EA_L;  k[:, 0, 6] = -EA_L
    k[:, 6, 0] = -EA_L; k[:, 6, 6] = EA_L
    k[:, 3, 3] = GJ_L;  k[:, 3, 9] = -GJ_L
    k[:, 9, 3] = -GJ_L; k[:, 9, 9] = GJ_L
    c1z = 12.0 * EIz / L ** 3; c2z = 6.0 * EIz / L ** 2
    c3z = 4.0 * EIz / L;       c4z = 2.0 * EIz / L
    _xy = [(1, 1, c1z), (1, 5, c2z), (1, 7, -c1z), (1, 11, c2z),
           (5, 1, c2z), (5, 5, c3z), (5, 7, -c2z), (5, 11, c4z),
           (7, 1, -c1z), (7, 5, -c2z), (7, 7, c1z), (7, 11, -c2z),
           (11, 1, c2z), (11, 5, c4z), (11, 7, -c2z), (11, 11, c3z)]
    for ia, ib, v in _xy:
        k[:, ia, ib] += v
    c1y = 12.0 * EIy / L ** 3; c2y = 6.0 * EIy / L ** 2
    c3y = 4.0 * EIy / L;       c4y = 2.0 * EIy / L
    _xz = [(2, 2, c1y), (2, 4, -c2y), (2, 8, -c1y), (2, 10, -c2y),
           (4, 2, -c2y), (4, 4, c3y), (4, 8, c2y), (4, 10, c4y),
           (8, 2, -c1y), (8, 4, c2y), (8, 8, c1y), (8, 10, c2y),
           (10, 2, -c2y), (10, 4, c4y), (10, 8, c2y), (10, 10, c3y)]
    for ia, ib, v in _xz:
        k[:, ia, ib] += v
    return k


def frame_transformations(nodes, edges):
    """Lengths, unit directions and the 12 x 12 transformations of the members."""
    d = nodes[edges[:, 1]] - nodes[edges[:, 0]]
    L = np.linalg.norm(d, axis=1)
    if np.any(L < 1e-12):
        raise ValueError(f"Zero-length beam element at edges {np.where(L < 1e-12)[0]}")
    dirs = d / L[:, None]
    R = local_axes(dirs)
    T = np.zeros((len(edges), 12, 12))
    for b in range(4):
        T[:, 3 * b:3 * b + 3, 3 * b:3 * b + 3] = R
    return L, dirs, T


# Consistent geometric stiffness of the Euler-Bernoulli beam, bending in one plane, DOFs
# (v1, theta1, v2, theta2), axial force N (tension +):
#   K_G = N / (30 L) [[ 36,   3L,  -36,   3L ],
#                     [ 3L,  4L^2, -3L,  -L^2 ],
#                     [-36,  -3L,   36,  -3L ],
#                     [ 3L,  -L^2, -3L,  4L^2]]
# (Przemieniecki 1968, Ch. 15; McGuire, Gallagher & Ziemian 2000, Ch. 9).
_KG_C = np.array([[36.0, 3.0, -36.0, 3.0],
                  [3.0, 4.0, -3.0, -1.0],
                  [-36.0, -3.0, 36.0, -3.0],
                  [3.0, -1.0, -3.0, 4.0]])
_KG_P = np.array([[0, 1, 0, 1],
                  [1, 2, 1, 2],
                  [0, 1, 0, 1],
                  [1, 2, 1, 2]])
_PLANE_XY = (1, 5, 7, 11)
_PLANE_XZ = (2, 4, 8, 10)


def kg_local(N_signed, L):
    """(E, 12, 12) consistent geometric stiffness of the frame members in member axes (bending
    terms; the torsion and axial terms are not included)."""
    N = np.asarray(N_signed, dtype=float); L = np.asarray(L, dtype=float)
    kg = np.zeros((len(N), 12, 12))
    a = N / (30.0 * L)
    for dofs, sgn in ((_PLANE_XY, np.array([1.0, 1.0, 1.0, 1.0])),
                      (_PLANE_XZ, np.array([1.0, -1.0, 1.0, -1.0]))):
        S = np.outer(sgn, sgn)
        for i in range(4):
            for j in range(4):
                kg[:, dofs[i], dofs[j]] = a * _KG_C[i, j] * S[i, j] * L ** _KG_P[i, j]
    return kg


def orphans(edges, n_nodes, root_nodes, keep):
    """Joints cut off from the root after removing the members ~keep."""
    from scipy.sparse.csgraph import connected_components
    e = np.asarray(edges)[np.asarray(keep, bool)]
    A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n_nodes, n_nodes))
    _, lab = connected_components(A, directed=False)
    return np.where(~np.isin(lab, np.unique(lab[np.asarray(root_nodes, int)])))[0]


def clamp_dofs(nodes_idx, dpn):
    nodes_idx = np.asarray(nodes_idx, dtype=int)
    return np.unique((dpn * nodes_idx[:, None] + np.arange(dpn)[None, :]).ravel())


# ---------------------------------------------------------------------------
# Buckling eigen solves
# ---------------------------------------------------------------------------

def _lambda_from_gamma(gamma):
    gamma = np.asarray(gamma, dtype=float)
    gamma = gamma[np.isfinite(gamma)]
    pos = gamma[gamma > 1e-12]
    if pos.size == 0:
        return np.inf
    lam = 1.0 / float(np.max(pos))
    return lam if (np.isfinite(lam) and lam > 0.0) else np.inf


def linear_buckling_factor(Kff, KGff, n_dense_max=N_DENSE_MAX):
    """Smallest positive load multiplier of (K + lambda K_G) phi = 0, six roots ("nastran"):
    ARPACK on -K_G phi = gamma K phi, the iterations factorizing K. Returns (lambda, ok)."""
    n = Kff.shape[0]
    if n < 2:
        return np.inf, True
    kg_norm = float(abs(KGff).sum())
    if kg_norm <= 0.0 or not np.isfinite(kg_norm):
        return np.inf, True
    try:
        if n <= n_dense_max:
            gamma = sla.eigh((-KGff).toarray(), Kff.toarray(), eigvals_only=True)
        else:
            k = min(6, n - 2)
            v0 = np.random.default_rng(0).standard_normal(n)
            gamma = spla.eigsh(-KGff, k=k, M=Kff, which="LA", return_eigenvectors=False, v0=v0)
        return _lambda_from_gamma(gamma), True
    except Exception:
        try:
            gamma = sla.eigh((-KGff).toarray(), Kff.toarray(), eigvals_only=True)
            return _lambda_from_gamma(gamma), False
        except Exception:
            warnings.warn("the frame buckling solution failed with the sparse and the dense solver; "
                          "this load case is counted as having no buckling load", RuntimeWarning, stacklevel=2)
            return np.inf, False


def _minv(dec, n):
    return spla.LinearOperator((n, n), matvec=lambda x: dec.solve(np.asarray(x, float)), dtype=float)


def records_buckling_factor(Kff, KGff, dec, n_dense_max=N_DENSE_MAX):
    """The same load multiplier as linear_buckling_factor, one root at full precision with the
    Lanczos iterations reusing the factorization dec of K ("records")."""
    n = Kff.shape[0]
    if n < 2:
        return np.inf
    kg_norm = float(abs(KGff).sum())
    if kg_norm <= 0.0 or not np.isfinite(kg_norm):
        return np.inf
    try:
        if n <= n_dense_max:
            gamma = sla.eigh((-KGff).toarray(), Kff.toarray(), eigvals_only=True)
        else:
            v0 = np.random.default_rng(0).standard_normal(n)
            gamma = spla.eigsh(-KGff, k=1, M=Kff, Minv=_minv(dec, n), which="LA", return_eigenvectors=False,
                               v0=v0)
        return _lambda_from_gamma(gamma)
    except Exception:
        lam, _ = linear_buckling_factor(Kff, KGff, n_dense_max)
        return lam


# ---------------------------------------------------------------------------
# Frame model of one structure and support set
# ---------------------------------------------------------------------------

class _Frame:
    """Euler-Bernoulli 3D frame model of one structure and support set: assembled once,
    decomposed once. fixed_dofs: constrained DOFs (6 per joint numbering)."""

    dpn = 6

    def __init__(self, nodes, edges, areas, E, fixed_dofs, nu=0.33, regularization=0.0,
                 tip_node=None, maxratio_limit=MAXRATIO_LIMIT):
        self.nodes = np.asarray(nodes, dtype=float)
        self.edges = np.asarray(edges, dtype=int)
        self.areas = np.asarray(areas, dtype=float).ravel()
        self.E = float(E); self.nu = float(nu); self.G = self.E / (2.0 * (1.0 + self.nu))
        self.reg = float(regularization)
        self.n = len(self.nodes); self.ndof = 6 * self.n
        self.L, self.dirs, self.T = frame_transformations(self.nodes, self.edges)
        self.kloc = frame_local_stiffness(self.E, self.G, self.areas, self.L, self.nu)
        self.didx = dof_index(self.edges, 6)
        self.kglob = to_global(self.T, self.kloc)
        self.K = assemble(self.kglob, self.didx, self.ndof)
        if regularization > 0.0:
            self.K = (self.K + regularization * sp.eye(self.ndof, format="csr")).tocsr()
        self.fixed = np.unique(np.asarray(fixed_dofs, dtype=int))
        self.free = np.setdiff1d(np.arange(self.ndof), self.fixed)
        self.pos = -np.ones(self.ndof, dtype=int); self.pos[self.free] = np.arange(len(self.free))
        self.Kff = self.K[self.free][:, self.free].tocsr()
        self.dec = Decomposition(self.Kff, maxratio_limit)
        self.maxratio, self.ok = self.dec.maxratio, self.dec.ok
        self.tip = None if tip_node is None else int(tip_node)
        r = np.sqrt(self.areas / np.pi)
        self.r = r; self.Iy = np.pi * r ** 4 / 4.0; self.J = np.pi * r ** 4 / 2.0

    def solve(self, F):
        F = np.asarray(F, dtype=float)
        U = np.zeros(F.shape)
        U[self.free] = self.dec.solve(F[self.free])
        return U

    def kg(self, N_signed):
        """Geometric stiffness on the free DOFs for the member forces N_signed."""
        KG = assemble(to_global(self.T, kg_local(N_signed, self.L)), self.didx, self.ndof)
        return KG[self.free][:, self.free].tocsr()

    def buckling_factor(self, N_signed):
        """Smallest positive load factor lambda of (K + lambda K_G) phi = 0 (inf if none)."""
        if _SOLVER["buckling"] == "records":
            return float(records_buckling_factor(self.Kff, self.kg(N_signed), self.dec))
        lam, _ = linear_buckling_factor(self.Kff, self.kg(N_signed))
        return float(lam)

    def buckling_modes(self, N_signed, k=6):
        """The k smallest positive load factors and their modes (full DOF vectors)."""
        KGff = self.kg(N_signed)
        n = self.Kff.shape[0]
        if n <= N_DENSE_MAX:
            g, V = sla.eigh((-KGff).toarray(), self.Kff.toarray())
        else:
            v0 = np.random.default_rng(0).standard_normal(n)
            kw = dict(Minv=_minv(self.dec, n)) if _SOLVER["buckling"] == "records" else {}
            g, V = spla.eigsh(-KGff, k=min(k, n - 2), M=self.Kff, which="LA", v0=v0, **kw)
        pos = g > 1e-12
        g, V = g[pos], V[:, pos]
        o = np.argsort(-g)[:k]
        Phi = np.zeros((self.ndof, len(o))); Phi[self.free] = V[:, o]
        return 1.0 / g[o], Phi


class FrameModel:
    """Frame model of one design with the root joints clamped: assembled once, decomposed once.
    The interface of the studies: statics of many load cases, member results, frame buckling of
    the intact and of damaged structures (each damaged structure a new model).

    With m elements per member (set_elements_per_member, or `elements`), nodes, edges, areas, L and
    n refer to the joints and members of the design, and the matrices, unknowns and the arrays per
    element (didx, kloc, T, kglob, kg1g, Le, parent) to the elements; the member forces given to
    the buckling solves are those of the members, the same in each of their elements."""

    def __init__(self, nodes, edges, areas, E, root_nodes, tip_node, nu=0.33, fixed_dofs=None, elements=None):
        self.m = _SOLVER["elements"] if elements is None else int(elements)
        root = np.asarray(root_nodes, int)
        fixed = clamp_dofs(root, 6) if fixed_dofs is None else np.asarray(fixed_dofs, int)
        if self.m == 1:
            cs = _Frame(nodes, edges, areas, E, fixed, nu=nu, tip_node=tip_node)
        else:
            nodes = np.asarray(nodes, dtype=float); edges = np.asarray(edges, dtype=int)
            areas = np.asarray(areas, dtype=float).ravel()
            pts, elements, self.chain = split_members(nodes, edges, self.m)
            cs = _Frame(pts, elements, np.repeat(areas, self.m), E, fixed, nu=nu, tip_node=tip_node)
        cs.root = root
        self.cs = cs
        self.E, self.nu = cs.E, nu
        self.ndof = cs.ndof
        self.K, self.kloc, self.T, self.kglob = cs.K, cs.kloc, cs.T, cs.kglob
        self.root, self.fixed, self.free, self.pos = root, cs.fixed, cs.free, cs.pos
        self.Kff, self.lu = cs.Kff, cs.dec
        self.maxratio, self.ok = cs.maxratio, cs.ok
        self.didx = cs.didx
        self.tip = int(tip_node)
        if self.m == 1:
            self.nodes, self.edges, self.areas = cs.nodes, cs.edges, cs.areas
            self.n, self.L = cs.n, cs.L
            self.r, self.Iy, self.J = cs.r, cs.Iy, cs.J
            self.Le, self.parent = cs.L, np.arange(len(cs.edges))
        else:
            self.nodes, self.edges, self.areas = nodes, edges, areas
            self.n = len(nodes)
            self.L = np.linalg.norm(nodes[edges[:, 1]] - nodes[edges[:, 0]], axis=1)
            self.r = np.sqrt(areas / np.pi); self.Iy = np.pi * self.r ** 4 / 4.0; self.J = np.pi * self.r ** 4 / 2.0
            self.Le, self.parent = cs.L, np.repeat(np.arange(len(edges)), self.m)
        self._kg1g = None

    def element_forces(self, N_signed):
        """Member forces (E,) or (E, K) given to every element of the member."""
        N = np.asarray(N_signed, float)
        return N if self.m == 1 else np.repeat(N, self.m, axis=0)

    def element_keep(self, keep):
        keep = np.asarray(keep, bool)
        return keep if self.m == 1 else np.repeat(keep, self.m)

    @property
    def kg1g(self):
        """(elements, 12, 12) global geometric stiffness of every element under a unit axial force."""
        if self._kg1g is None:
            self._kg1g = GM.unit_kg_global(self.Le, self.T)
        return self._kg1g

    def kga(self, N_signed):
        """Geometric stiffness on the free DOFs (standard assembly) for the member forces."""
        return self.cs.kg(self.element_forces(N_signed))

    # ---------------- statics, many cases ----------------
    def solve(self, F):
        """F: (ndof,) or (ndof, K) -> U (ndof, K), one substitution per case. With m elements per
        member, F may hold the loads of the joints only (6 per joint); the interior points carry none."""
        F = np.asarray(F, float)
        Fm = F[:, None] if F.ndim == 1 else F
        if Fm.shape[0] != self.ndof:
            Fm = np.vstack([Fm, np.zeros((self.ndof - Fm.shape[0], Fm.shape[1]))])
        return self.cs.solve(Fm)

    def recover(self, U, areas=None, keep=None):
        """Member results for displacement columns U: von Mises stress at the outer surface,
        signed axial force, member buckling fraction (pinned ends), tip displacement norm."""
        if self.m > 1:
            return self._recover_split(U, areas, keep)
        areas = self.areas if areas is None else areas
        idx = np.arange(len(self.edges)) if keep is None else np.where(keep)[0]
        ue = U[self.didx[idx]]
        ul = np.matmul(self.T[idx], ue)
        fl = np.matmul(self.kloc[idx], ul)
        a = areas[idx][:, None]; L = self.L[idx][:, None]
        Ns = self.E * a * (ul[:, 6, :] - ul[:, 0, :]) / L
        N = np.abs(Ns)
        Tq = np.maximum(np.abs(fl[:, 3]), np.abs(fl[:, 9]))
        My = np.maximum(np.abs(fl[:, 4]), np.abs(fl[:, 10]))
        Mz = np.maximum(np.abs(fl[:, 5]), np.abs(fl[:, 11]))
        r = np.sqrt(a / np.pi); Iy = np.pi * r ** 4 / 4.0; J = np.pi * r ** 4 / 2.0
        s_ax = N / a; s_b = r * np.sqrt((My / Iy) ** 2 + (Mz / Iy) ** 2); tau = Tq * r / J
        vm = np.sqrt((s_ax + s_b) ** 2 + 3.0 * tau ** 2)
        Pcr = np.pi ** 2 * self.E * Iy / L ** 2
        ub = np.where(Ns < 0.0, N / np.maximum(Pcr, 1e-20), 0.0)
        tip = np.linalg.norm(U[6 * self.tip:6 * self.tip + 3], axis=0)
        return dict(vm=vm, N=Ns, ub=ub, tip=tip, idx=idx)

    def _recover_split(self, U, areas=None, keep=None):
        """recover() with m elements per member: the stress of every element as in recover(), the
        largest over the elements of each member; the axial force of the member (the same in its
        elements, their mean); the member buckling fraction with the length of the member."""
        m = self.m
        areas = self.areas if areas is None else np.asarray(areas, float)
        idx = np.arange(len(self.edges)) if keep is None else np.where(keep)[0]
        el = (idx[:, None] * m + np.arange(m)[None, :]).ravel()
        ue = U[self.didx[el]]
        ul = np.matmul(self.T[el], ue)
        fl = np.matmul(self.kloc[el], ul)
        a = np.repeat(areas[idx], m)[:, None]; Le = self.Le[el][:, None]
        Ns_e = self.E * a * (ul[:, 6, :] - ul[:, 0, :]) / Le
        Tq = np.maximum(np.abs(fl[:, 3]), np.abs(fl[:, 9]))
        My = np.maximum(np.abs(fl[:, 4]), np.abs(fl[:, 10]))
        Mz = np.maximum(np.abs(fl[:, 5]), np.abs(fl[:, 11]))
        r = np.sqrt(a / np.pi); Iy = np.pi * r ** 4 / 4.0; J = np.pi * r ** 4 / 2.0
        s_ax = np.abs(Ns_e) / a; s_b = r * np.sqrt((My / Iy) ** 2 + (Mz / Iy) ** 2); tau = Tq * r / J
        vm_e = np.sqrt((s_ax + s_b) ** 2 + 3.0 * tau ** 2)
        n_cases = U.shape[1]
        vm = vm_e.reshape(len(idx), m, n_cases).max(axis=1)
        Ns = Ns_e.reshape(len(idx), m, n_cases).mean(axis=1)
        N = np.abs(Ns)
        a_s = areas[idx][:, None]; I_s = a_s ** 2 / (4.0 * np.pi)
        Pcr = np.pi ** 2 * self.E * I_s / self.L[idx][:, None] ** 2
        ub = np.where(Ns < 0.0, N / np.maximum(Pcr, 1e-20), 0.0)
        tip = np.linalg.norm(U[6 * self.tip:6 * self.tip + 3], axis=0)
        return dict(vm=vm, N=Ns, ub=ub, tip=tip, idx=idx)

    # ---------------- frame buckling ----------------
    @staticmethod
    def _fraction(lam):
        return (1.0 / lam) if (np.isfinite(lam) and lam > 0) else 0.0

    def buckling_intact(self, N_signed, modes=False, k=6):
        """Frame buckling load fraction (1 / smallest positive load factor) of the intact
        structure for one case (member forces); with modes, also the k leading modes (columns on
        the free DOFs)."""
        Ne = self.element_forces(N_signed)
        if modes:
            lam, Phi = self.cs.buckling_modes(Ne, k=k)
            return (self._fraction(lam[0]) if len(lam) else 0.0), Phi[self.free]
        return self._fraction(self.cs.buckling_factor(Ne))

    # ---------------- damaged structure ----------------
    def orphans(self, keep):
        """Joints cut off from the root after removing members (clamped)."""
        return orphans(self.edges, self.n, self.root, keep)

    def damaged_model(self, keep, fixed_extra=None):
        """New model of the structure with the members ~keep removed; joints cut off from the
        root (or fixed_extra) clamped."""
        keep = np.asarray(keep, bool)
        cut = self.orphans(keep) if fixed_extra is None else np.asarray(fixed_extra, int)
        fixed = np.union1d(self.fixed, clamp_dofs(cut, 6)) if len(cut) else self.fixed
        if self.m == 1:
            dm = _Frame(self.nodes, self.edges[keep], self.areas[keep], self.E, fixed, nu=self.nu,
                        tip_node=self.tip)
        else:
            gone = self.chain[~keep, 1:-1].ravel()          # interior points of the removed members
            if len(gone):
                fixed = np.union1d(fixed, clamp_dofs(gone, 6))
            ke = self.element_keep(keep)
            dm = _Frame(self.cs.nodes, self.cs.edges[ke], self.cs.areas[ke], self.E, fixed, nu=self.nu,
                        tip_node=self.tip)
        dm.root = self.root
        return dm

    def analyze_damaged(self, keep, F, buckle=None, modes_above=None):
        """Analysis of the damaged structure as a new model: one assembly and decomposition,
        statics of every column of F, and the frame buckling load fraction of the cases in
        `buckle` (indices; None = all, [] = none), one eigen solve per case. modes_above: also
        return the modes (full DOF vectors) of every case whose load fraction exceeds this value:
        {case: [(load fraction, mode), ...]} over the six lowest modes."""
        keep = np.asarray(keep, bool)
        dm = self.damaged_model(keep)
        from .damage import transfer_loads                  # the rest of the lattice carries the loads of removed joints
        F = transfer_loads(self.nodes, self.edges, self.root, keep, np.asarray(F, float))
        F = np.asarray(F, float); Fm = F[:, None] if F.ndim == 1 else F
        if Fm.shape[0] != dm.ndof:                     # loads of the joints only, none at the interior points
            Fm = np.vstack([Fm, np.zeros((dm.ndof - Fm.shape[0], Fm.shape[1]))])
        U = dm.solve(Fm)
        r = self.recover(U, keep=keep)
        from .damage import tip_after_damage                # the tip deflection, when the damage removes the tip joint
        t = tip_after_damage(self.nodes, self.edges, self.root, self.tip, keep)
        if t != self.tip:
            r["tip"] = np.linalg.norm(U[6 * t:6 * t + 3], axis=0)
        Nf = np.zeros((len(self.edges), Fm.shape[1])); Nf[r["idx"]] = r["N"]
        ks = range(Fm.shape[1]) if buckle is None else buckle
        asm = np.full(Fm.shape[1], np.nan)
        modes = {}
        for k in ks:
            Ne = self.element_forces(Nf[keep, k])
            if modes_above is None:
                asm[k] = self._fraction(dm.buckling_factor(Ne))
            else:
                if _SOLVER["buckling"] == "records":
                    q0 = self._fraction(dm.buckling_factor(Ne))
                    if q0 <= modes_above:              # no mode above the limit: the same outcome
                        asm[k] = q0
                        continue
                lam, Phi = dm.buckling_modes(Ne, k=6)
                asm[k] = self._fraction(lam[0]) if len(lam) else 0.0
                for i in range(len(lam)):
                    q = self._fraction(lam[i])
                    if q > modes_above:
                        modes.setdefault(int(k), []).append((q, Phi[:, i]))
        if modes_above is None:
            return r, Nf, asm
        return r, Nf, asm, modes

    def mode_energy_set(self, phi, keep=None, frac=0.9):
        """Members that hold `frac` of the strain energy of a buckling mode."""
        ue = phi[self.didx]
        en = np.einsum('ei,eij,ej->e', ue, self.kglob, ue, optimize=True)
        if self.m > 1:
            en = en.reshape(-1, self.m).sum(axis=1)
        if keep is not None:
            en = np.where(keep, en, 0.0)
        en = np.maximum(en, 0.0)
        o = np.argsort(-en)
        c = np.cumsum(en[o]) / max(en.sum(), 1e-300)
        return o[: int(np.searchsorted(c, frac) + 1)]


def joint_ratio(edges, areas, n_nodes):
    """Largest ratio of the member areas at a joint."""
    edges = np.asarray(edges, dtype=int)
    areas = np.asarray(areas, dtype=float).reshape(-1)
    hi = np.zeros(n_nodes)
    lo = np.full(n_nodes, np.inf)
    for k in (0, 1):
        np.maximum.at(hi, edges[:, k], areas)
        np.minimum.at(lo, edges[:, k], areas)
    ok = np.isfinite(lo) & (lo > 0)
    return float(np.max(hi[ok] / lo[ok])) if np.any(ok) else 1.0
