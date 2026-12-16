# -*- coding: utf-8 -*-
"""Natural frequencies of the reference designs with three models of the same lattice (SI Fig. S3, SI Table S5).

Frame FEM          The frame FEM of the studies, four beam elements per member, consistent mass.
MSC Nastran        Solution 103 of the same model. This script writes the input decks to
                   results/09_natural_frequencies/nastran/. After the Nastran runs,
                   `python3 studies/09_natural_frequencies.py nastran` reads the frequencies from the .f06 output files
                   placed beside the decks.
GT surrogate FEM   The pin-jointed model, with half of the mass of each member at each of its joints.
A fourth model, the frame stiffness with the mass of the surrogate, separates the two differences between the
surrogate and the frame FEM, which are the mass model and the pin joints.

The comparison takes the four lowest global modes of the frame FEM (two out-of-plane bending modes, an in-plane
bending mode and a torsion mode). A mode is global when the members move with their joints. For each of them the
script records the name of its shape, the share of its strain energy that is axial, and for every other model the mode
that matches it best (largest modal assurance criterion at the joints) with its frequency.

Writes results/09_natural_frequencies/<family>.json and .npz (the mode shapes of the frame FEM at the joints) and
<family>__nastran.json.
Usage: python3 studies/09_natural_frequencies.py [nastran]"""
import hashlib
import re

from common import *  # noqa: F401,F403
from latticegraph import modes as MO

OUT = RES / "09_natural_frequencies"
NAS = OUT / "nastran"
N_PAIR = 12            # number of lowest modes of the other models that are searched for the matching mode
N_SEARCH = 30          # number of lowest modes of the frame FEM (and of Nastran) that are searched for the global modes
LOCAL_MAX = 0.5        # a mode is global when less than this share of its kinetic energy is inside the members
N_GLOBAL = 4           # number of global modes that are compared


def mesh(n, e, areas):
    """The mesh of the frame FEM: every member split into ELEMENTS beam elements, the joints first."""
    pts, el, _ = FE.split_members(n, e, ELEMENTS)
    return pts, el, np.repeat(np.asarray(areas, float), ELEMENTS)


def frame_modes(n, e, areas, root):
    """The N_GLOBAL lowest global modes of the frame FEM (consistent mass), below its lowest local mode:
    frequencies (Hz), translations at the joints U (n, 3, k), mode vectors at the joints (n, 6, k), axial
    share of the strain energy, and of the N_SEARCH lowest modes the local share, the global ones and the
    number of modes up to the last global one."""
    pts, el, chain = FE.split_members(n, e, ELEMENTS)
    ae = np.repeat(np.asarray(areas, float), ELEMENTS)
    nn = len(pts)
    G = E / (2.0 * (1.0 + ST.NU))
    L, _, T = FE.frame_transformations(pts, el)
    kglob = FE.to_global(T, FE.frame_local_stiffness(E, G, ae, L, ST.NU))
    didx = FE.dof_index(el, 6)
    K = FE.assemble(kglob, didx, 6 * nn)
    M = FE.assemble(FE.to_global(T, MO.consistent_mass_batch(ST.RHO, ae, L)), didx, 6 * nn)
    free = np.setdiff1d(np.arange(6 * nn), FE.clamp_dofs(np.asarray(root, int), 6))
    val, vec = MO.lowest_modes(K, M, free, N_SEARCH)
    U = np.zeros((6 * nn, N_SEARCH)); U[free] = vec
    tr = U.reshape(nn, 6, N_SEARCH)[:, :3, :]
    w = np.zeros(nn)                                               # element masses lumped at their nodes
    np.add.at(w, el[:, 0], 0.5 * ST.RHO * ae * L); np.add.at(w, el[:, 1], 0.5 * ST.RHO * ae * L)
    t = np.arange(1, ELEMENTS) / ELEMENTS
    ua, ub, ui = tr[chain[:, 0]], tr[chain[:, -1]], tr[chain[:, 1:-1]]
    dev = ui - (ua[:, None] * (1 - t)[None, :, None, None] + ub[:, None] * t[None, :, None, None])
    local = (w[chain[:, 1:-1]][..., None] * (dev ** 2).sum(axis=2)).sum(axis=(0, 1)) / (w[:, None] * (tr ** 2).sum(axis=1)).sum(axis=0)
    first_local = int(np.argmax(local >= LOCAL_MAX)) if np.any(local >= LOCAL_MAX) else N_SEARCH
    assert first_local >= N_GLOBAL, "fewer than N_GLOBAL global modes below the lowest local mode"
    glob = np.arange(N_GLOBAL)
    share = []
    for k in glob:
        ue = U[didx, k]
        ul = np.einsum("eij,ej->ei", T, ue)
        total = np.einsum("ei,eij,ej->e", ue, kglob, ue)
        axial = E * ae / L * (ul[:, 6] - ul[:, 0]) ** 2
        share.append(float(axial.sum() / total.sum()))
    f = np.sqrt(np.maximum(val, 0.0)) / (2 * np.pi)
    Uj = U[:6 * len(n), glob].reshape(len(n), 6, -1)
    return dict(f=f[glob], U=Uj[:, :3, :], U6=Uj, axial_share=share, local_share=local.tolist(), f_all=f.tolist(),
                glob=glob.tolist(), k_needed=int(glob[-1] + 1), n_dof=int(len(free)))


def frame_lumped_modes(n, e, areas, root, k=N_PAIR):
    """The frame stiffness of the frame FEM with the mass of the GT surrogate FEM (half of the mass of each member at
    each of its joints, none inside the members). The points inside the members carry 1e-9 of the mean joint mass to
    keep the mass matrix regular."""
    pts, el, ae = mesh(n, e, areas)
    nn = len(pts)
    G = E / (2.0 * (1.0 + ST.NU))
    L, _, T = FE.frame_transformations(pts, el)
    K = FE.assemble(FE.to_global(T, FE.frame_local_stiffness(E, G, ae, L, ST.NU)), FE.dof_index(el, 6), 6 * nn)
    m = np.full(nn, 1e-9 * MO.lumped_mass(n, e, areas).mean())
    m[:len(n)] = MO.lumped_mass(n, e, areas)
    d = np.zeros(6 * nn)
    for c in range(3):
        d[c::6] = m
        d[3 + c::6] = 1e-9 * m
    free = np.setdiff1d(np.arange(6 * nn), FE.clamp_dofs(np.asarray(root, int), 6))
    val, vec = MO.lowest_modes(K, MO.sp.diags(d).tocsr(), free, k)
    U = np.zeros((6 * nn, k)); U[free] = vec
    return dict(f=np.sqrt(np.maximum(val, 0.0)) / (2 * np.pi), U=U.reshape(nn, 6, k)[:len(n), :3, :], model="frame_lumped")


def paired(fe_U, other, w):
    """For each mode of the frame FEM, the best matching mode of another model: its index, frequency and modal
    assurance criterion."""
    idx, mac = MO.pair(fe_U, other["U"], w)
    return idx, other["f"][idx], mac


if len(sys.argv) > 1 and sys.argv[1] == "nastran":
    for family in FAMILIES:
        f06 = NAS / f"{family}__sol103.f06"
        if not f06.exists():
            print(family, "no .f06"); continue
        n, e, areas, root, tip = reference(family)
        fe = frame_modes(n, e, areas, root)
        w = MO.lumped_mass(n, e, areas)
        f, U = MO.nastran_modes(f06, n_nodes=len(n))
        idx, mac = MO.pair(fe["U"], U, w)
        txt = f06.read_text(encoding="utf-8", errors="replace")
        ver = re.search(r"Version\s+(\S+)", txt)
        run = re.search(r"([A-Z]+\s+\d{1,2},\s+\d{4})\s+MSC Nastran", txt)
        deck = NAS / f"{family}__sol103.bdf"
        rec = dict(family=family, listing=f06.name, listing_md5=hashlib.md5(f06.read_bytes()).hexdigest(),
                   deck=deck.name, deck_md5=hashlib.md5(deck.read_bytes()).hexdigest(),
                   nastran_version=ver.group(1) if ver else None,
                   run_date=" ".join(run.group(1).split()).title() if run else None,
                   f_nastran=f.tolist(), index=idx.tolist(), mac=mac.tolist(), f_nastran_paired=f[idx].tolist(),
                   f_fem=fe["f"].tolist(), d_fem_vs_nastran_pct=(100 * (fe["f"] / f[idx] - 1)).tolist())
        save("09_natural_frequencies", f"{family}__nastran", rec, __file__)
        print(family, "FEM against Nastran, %:", [f"{x:+.4f}" for x in rec["d_fem_vs_nastran_pct"]],
              "smallest MAC %.6f" % mac.min(), flush=True)
    raise SystemExit
NAS.mkdir(parents=True, exist_ok=True)
for family in FAMILIES:
    n, e, areas, root, tip = reference(family)
    fe = frame_modes(n, e, areas, root)
    axial = fe["axial_share"]
    w = MO.lumped_mass(n, e, areas)
    names = [MO.name_mode(n, fe["U"][:, :, k], w) for k in range(fe["U"].shape[2])]
    gt = MO.gt_modes(n, e, areas, root, E, k=N_PAIR)
    fl = frame_lumped_modes(n, e, areas, root)
    ig, f_gt, mac_gt = paired(fe["U"], gt, w)
    il, f_fl, mac_fl = paired(fe["U"], fl, w)
    rec = dict(family=family, n_modes=len(fe["f"]), n_pair=N_PAIR, names=names, axial_share=axial, f_fem=fe["f"].tolist(),
               f_gt_paired=f_gt.tolist(), d_gt_pct=(100 * (f_gt / fe["f"] - 1)).tolist(), mac=mac_gt.tolist(),
               gt_index=ig.tolist(), f_gt_all=gt["f"].tolist(),
               f_frame_lumped=f_fl.tolist(), d_frame_lumped_pct=(100 * (f_fl / fe["f"] - 1)).tolist(),
               mac_frame_lumped=mac_fl.tolist(), frame_lumped_index=il.tolist(),
               n_dof_fem=fe["n_dof"], n_dof_gt=gt["n_dof"], n_search=N_SEARCH, global_index=fe["glob"],
               k_needed=fe["k_needed"], local_share=fe["local_share"], f_fem_all=fe["f_all"])
    save("09_natural_frequencies", family, rec, __file__, arrays=dict(nodes=n, edges=e, areas=areas, U=fe["U6"]))
    MO.deck(f"Natural frequencies, {ST.LABEL[family]} reference design (183 load cases), {ELEMENTS} CBARs per member, SOL 103",
            n, e, areas, root, NAS / f"{family}__sol103.bdf", nd=N_SEARCH, elements=ELEMENTS)
    print(family, [f"{nm}: {a:.3f} Hz, axial {100 * s:.0f} %, surrogate {b:+.2f} % (MAC {m:.3f}), frame with lumped mass {c:+.2f} %"
                   for nm, a, s, b, m, c in zip(names, fe["f"], axial, rec["d_gt_pct"], mac_gt, rec["d_frame_lumped_pct"])],
          flush=True)
bat = ["@echo off", "REM MSC Nastran SOL 103 of the three reference designs. Set NASTRAN to your nastran.exe.",
       "set NASTRAN=nastran", "cd /d %~dp0"]
bat += [f"%NASTRAN% {t}__sol103.bdf scr=yes bat=no" for t in FAMILIES] + ["echo done.", "pause"]
(NAS / "run_nastran.bat").write_text("\r\n".join(bat) + "\r\n")
