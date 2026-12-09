import numpy as np
from .base import Lattice


def _graded_chord_positions(n_nodes: int, le_scale: float = 1.0, te_scale: float = 1.0) -> np.ndarray:
    """Return *n_nodes* xi-positions in [0, 1] with graded cell spacing.

    le_scale < te_scale  → smaller (denser) cells near the leading edge.
    le_scale == te_scale == 1.0 → uniform (identical to linspace).
    """
    n_nodes = int(max(2, n_nodes))
    if le_scale == 1.0 and te_scale == 1.0:
        return np.linspace(0.0, 1.0, n_nodes)
    sizes = np.linspace(float(le_scale), float(te_scale), n_nodes - 1)
    coords = np.concatenate(([0.0], np.cumsum(sizes)))
    coords /= coords[-1]          # normalise so coords[-1] == 1.0 exactly
    return coords


def _graded_span_positions(span, ny, root_cell_scale=1.0, tip_cell_scale=1.0,
                           include_tip_station=False):
    """
    Spanwise station positions with graded bay sizes, smaller bays near the root if
    root_cell_scale < tip_cell_scale.

    ny bay weights give ny + 1 positions from 0 to span. With include_tip_station=True all of
    them are returned and the lattice ends exactly at the span. With include_tip_station=False
    the last position is dropped and ny positions are returned, so the outermost station sits
    at span*(ny-1)/ny for uniform bays.
    """
    ny = int(max(2, ny))
    t = np.linspace(0.0, 1.0, ny)
    weights = (1.0 - t) * float(root_cell_scale) + t * float(tip_cell_scale)
    s = np.concatenate(([0.0], np.cumsum(weights)))
    s /= s[-1]
    ys = float(span) * s
    if include_tip_station:
        return ys
    return ys[:-1] if len(ys) > ny else ys


def _positions_from_weights(total, weights):
    """Station positions from explicit bay-size weights.

    ``weights`` is a sequence of n-1 positive relative bay sizes for n
    stations; positions run from 0 to ``total`` with each bay's share
    proportional to its weight. This generalizes the linear grading from
    root to tip: the lattice generation derives the weights from the load
    profile.
    """
    w = np.asarray(weights, dtype=float).reshape(-1)
    if np.any(w <= 0.0) or not np.all(np.isfinite(w)):
        raise ValueError("weight profile must be positive and finite")
    s = np.concatenate(([0.0], np.cumsum(w)))
    return float(total) * s / s[-1]


def _planform_xle_and_chord(y, span, root_chord, taper_ratio=1.0, sweep_deg=0.0):
    """
    Quarter-chord swept tapered planform.

    Parameters
    ----------
    y : float or ndarray
        Spanwise coordinate from 0 at root to span at tip.
    span : float
        Semispan.
    root_chord : float
        Root chord length.
    taper_ratio : float
        Tip chord / root chord.
    sweep_deg : float
        Quarter-chord sweep angle in degrees. Positive => swept back.

    Returns
    -------
    x_le : float or ndarray
        Leading-edge x-location at span station y.
    chord_y : float or ndarray
        Local chord at span station y.
    """
    y = np.asarray(y, dtype=float)
    span = float(span)
    root_chord = float(root_chord)
    taper_ratio = float(taper_ratio)

    eta = np.clip(y / max(span, 1e-12), 0.0, 1.0)
    chord_y = root_chord * (1.0 - (1.0 - taper_ratio) * eta)
    x_qc = y * np.tan(np.deg2rad(float(sweep_deg)))
    x_le = x_qc + 0.25 * root_chord - 0.25 * chord_y
    return x_le, chord_y


def _map_xi_to_planform_x(xi, y, span, root_chord, taper_ratio=1.0, sweep_deg=0.0):
    """
    Map normalized chordwise coordinate xi in [0,1] to physical x
    for a tapered, quarter-chord-swept planform.
    """
    x_le, chord_y = _planform_xle_and_chord(
        y=y,
        span=span,
        root_chord=root_chord,
        taper_ratio=taper_ratio,
        sweep_deg=sweep_deg,
    )
    return x_le + np.asarray(xi, dtype=float) * chord_y


def generate_square_wingbox_lattice(
    span,
    chord,
    depth,
    ny=21,
    nx=7,
    nz=3,
    root_cell_scale=1.0,
    tip_cell_scale=1.0,
    le_cell_scale=1.0,
    te_cell_scale=1.0,
    add_xy_diagonals=True,
    add_yz_diagonals=False,
    add_xz_diagonals=False,
    taper_ratio=1.0,
    sweep_deg=0.0,
    span_weight_profile=None,
    chord_weight_profile=None,
    include_tip_station=False,
):
    """
    Generate a square wingbox lattice with optional taper and quarter-chord sweep.

    Axes:
      x = chordwise
      y = spanwise
      z = thickness / vertical

    ``span_weight_profile`` / ``chord_weight_profile`` (optional): relative
    bay sizes that replace the linear grading. The lattice generation
    derives them from the load profile, and a uniform profile gives the
    uniform lattice.

    ``include_tip_station`` (optional): keep the outermost spanwise station
    at y = span. ``ny`` is then the number of bays and the lattice has
    ny + 1 stations. Without it the lattice ends at span*(ny-1)/ny.
    """
    nx = int(max(2, nx))
    ny = int(max(2, ny))
    nz = int(max(2, nz))

    if chord_weight_profile is not None:
        xis = _positions_from_weights(1.0, chord_weight_profile)
        if len(xis) != nx:
            raise ValueError(f"chord_weight_profile needs {nx - 1} weights")
    else:
        xis = _graded_chord_positions(nx, le_cell_scale, te_cell_scale)
    if span_weight_profile is not None:
        # ny weights spread over [0, span] with the last station dropped, as in
        # _graded_span_positions without include_tip_station.
        w = np.asarray(span_weight_profile, dtype=float).reshape(-1)
        if len(w) != ny:
            raise ValueError(f"span_weight_profile needs {ny} weights")
        if np.any(w <= 0.0) or not np.all(np.isfinite(w)):
            raise ValueError("span_weight_profile must be positive/finite")
        s = np.concatenate(([0.0], np.cumsum(w)))
        s /= s[-1]
        ys = float(span) * s
        if not include_tip_station:
            ys = ys[:-1]
    else:
        ys = _graded_span_positions(float(span), ny, root_cell_scale,
                                    tip_cell_scale,
                                    include_tip_station=include_tip_station)
    ny = len(ys)          # stations actually built (ny + 1 with the tip)
    zs = np.linspace(-float(depth) / 2.0, float(depth) / 2.0, nz)

    nodes = []
    node_id = {}
    idx = 0
    for k, z in enumerate(zs):
        for j, y in enumerate(ys):
            xs = _map_xi_to_planform_x(
                xis, y=y, span=span, root_chord=chord,
                taper_ratio=taper_ratio, sweep_deg=sweep_deg
            )
            for i, x in enumerate(xs):
                nodes.append([x, y, z])
                node_id[(i, j, k)] = idx
                idx += 1

    nodes = np.asarray(nodes, dtype=float)
    edge_set = set()

    def add_edge(a, b):
        if a == b:
            return
        i, j = sorted((int(a), int(b)))
        edge_set.add((i, j))

    # Orthogonal grid members
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                n0 = node_id[(i, j, k)]
                if i + 1 < nx:
                    add_edge(n0, node_id[(i + 1, j, k)])  # local chordwise
                if j + 1 < ny:
                    add_edge(n0, node_id[(i, j + 1, k)])  # spanwise
                if k + 1 < nz:
                    add_edge(n0, node_id[(i, j, k + 1)])  # vertical

    # XY diagonals
    if add_xy_diagonals:
        for k in range(nz):
            for j in range(ny - 1):
                for i in range(nx - 1):
                    n00 = node_id[(i, j, k)]
                    n10 = node_id[(i + 1, j, k)]
                    n01 = node_id[(i, j + 1, k)]
                    n11 = node_id[(i + 1, j + 1, k)]
                    if (i + j + k) % 2 == 0:
                        add_edge(n00, n11)
                    else:
                        add_edge(n10, n01)

    # YZ diagonals
    if add_yz_diagonals:
        for i in range(nx):
            for k in range(nz - 1):
                for j in range(ny - 1):
                    n00 = node_id[(i, j, k)]
                    n10 = node_id[(i, j + 1, k)]
                    n01 = node_id[(i, j, k + 1)]
                    n11 = node_id[(i, j + 1, k + 1)]
                    if (i + j + k) % 2 == 0:
                        add_edge(n00, n11)
                    else:
                        add_edge(n10, n01)

    # XZ diagonals
    if add_xz_diagonals:
        for j in range(ny):
            for k in range(nz - 1):
                for i in range(nx - 1):
                    n00 = node_id[(i, j, k)]
                    n10 = node_id[(i + 1, j, k)]
                    n01 = node_id[(i, j, k + 1)]
                    n11 = node_id[(i + 1, j, k + 1)]
                    if (i + j + k) % 2 == 0:
                        add_edge(n00, n11)
                    else:
                        add_edge(n10, n01)

    edges = np.asarray(sorted(edge_set), dtype=int)
    return Lattice(nodes=nodes, edges=edges)
