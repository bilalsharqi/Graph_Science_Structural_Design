# -*- coding: utf-8 -*-
"""Shared set-up of the studies: paths, records, load cases and designs."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
PAPER_RES = HERE / "results"                                   # the saved results of the paper
RES = HERE / os.environ.get("RESULTS_DIR", "results")          # the records that this run reads and writes. Set the
                                                               # environment variable RESULTS_DIR to rerun the studies
                                                               # into another folder and keep the saved results of the paper.
CHECKPOINTS = HERE / "logs" / RES.name / "checkpoints"         # where a long study saves its work as it runs

from latticegraph import damage as DM, design as DE, fem as FE, generation as GEN, lattices as LA  # noqa: E402,F401
from latticegraph import loads as LD, network as NW, scan as SC, settings as ST, gt_surrogate_fem as SU, wing as WG  # noqa: E402,F401

FAMILIES = ST.FAMILIES
E = ST.E_MOD
ELEMENTS = 4                           # beam elements per member in every frame FEM of the studies. The GT surrogate
FE.set_elements_per_member(ELEMENTS)   # FEM has one pin-jointed bar per member.
ELECTRODE_CASE = "man+0|elliptic"      # the 5 g maneuver at V_A with elliptic lift. Its vertical loads feed the current
                                       # of Fig. 2A and the resistance.


def package_md5():
    """A checksum of the package, kept in every record."""
    h = hashlib.md5()
    for p in sorted((HERE / "latticegraph").rglob("*.py")):
        h.update(p.read_bytes())
    return h.hexdigest()


def provenance(script):
    """What a record keeps about its run: the script, the package, the date and the computer."""
    import scipy
    return dict(script=str(Path(script).relative_to(HERE)), script_md5=hashlib.md5(Path(script).read_bytes()).hexdigest(),
                package_md5=package_md5(), date=time.strftime("%Y-%m-%d %H:%M:%S"),
                computer=dict(node=platform.node(), system=platform.platform(), cpu=_cpu(), python=platform.python_version(),
                              numpy=np.__version__, scipy=scipy.__version__),
                buckling_solver=FE.buckling_solver(), elements_per_member=FE.elements_per_member())


def _cpu():
    p = Path("/proc/cpuinfo")
    if p.exists():
        for line in p.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor()


def save(study, name, obj, script=None, arrays=None):
    """Write the record results/<study>/<name>.json and, with arrays, <name>.npz."""
    d = RES / study
    d.mkdir(parents=True, exist_ok=True)
    if script is not None:
        obj = dict(obj, provenance=provenance(script))
    if arrays is not None:                             # the arrays first: the JSON record marks the study as done
        tmp = d / f".{name}.tmp.npz"
        np.savez_compressed(tmp, **arrays)
        tmp.replace(d / f"{name}.npz")
    tmp = d / f".{name}.json.tmp"
    tmp.write_text(json.dumps(obj, indent=1, default=_default))
    tmp.replace(d / f"{name}.json")


def _default(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.bool_,)):
        return bool(x)
    raise TypeError(type(x))


def load(study, name):
    return json.loads((RES / study / f"{name}.json").read_text())


def exists(study, name):
    return (RES / study / f"{name}.json").exists()


def loads_of(nodes):
    """(cases, F): the 183 design load cases and their nodal forces (6 DOFs per joint)."""
    return LD.design_loads(nodes)


def case_index(cases, name=ELECTRODE_CASE):
    return [c.name for c in cases].index(name)


def baseline(family):
    """The baseline lattice of the family: nodes, edges, root, tip. The lattice is read from the saved results of the paper,
    where latticegraph.lattices.build wrote it. A random lattice can come out slightly different on another processor,
    and the saved lattice makes every computer start from the same lattice."""
    z = np.load(PAPER_RES / "02_reference_designs" / f"{family}.npz")
    n, e = z["nodes"], z["edges"]
    root, tip = WG.supports(n)
    return n, e, root, tip


def reference(family):
    """The reference design (FEM optimization for the 183 cases): nodes, edges, areas, root, tip."""
    z = np.load(RES / "02_reference_designs" / f"{family}.npz")
    n, e = z["nodes"], z["edges"]
    root, tip = WG.supports(n)
    return n, e, z["areas"], root, tip


def joint_ids(nodes, root):
    """The joints that can be hit: every joint except the supported joints at the root."""
    rs = set(np.asarray(root).tolist())
    return [j for j in range(len(nodes)) if j not in rs]
