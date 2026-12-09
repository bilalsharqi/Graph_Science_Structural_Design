import numpy as np
from .base import Lattice

try:
    from scipy.spatial import Delaunay
except Exception as err:
    raise ImportError(
        "generate_voronoi_wingbox_lattice.py requires scipy.spatial.Delaunay. "
        f"Import failed with: {err}"
    )


def _add_edge(edge_set, a, b):
    a = int(a)
    b = int(b)
    if a == b:
        return
    i, j = sorted((a, b))
    edge_set.add((i, j))


def _planform_xle_and_chord(y, span, root_chord, taper_ratio=1.0, sweep_deg=0.0):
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
    x_le, chord_y = _planform_xle_and_chord(
        y=y,
        span=span,
        root_chord=root_chord,
        taper_ratio=taper_ratio,
        sweep_deg=sweep_deg,
    )
    return x_le + np.asarray(xi, dtype=float) * chord_y


def _sample_y_graded(n_points, span, root_density_scale=1.3, tip_density_scale=0.7, rng=None, n_bins=3000,
                     density_profile=None):
    if rng is None:
        rng = np.random.default_rng(0)
    y = np.linspace(0.0, float(span), int(max(200, n_bins)))
    if density_profile is not None:
        # Seed density from a spanwise profile (used by the lattice generation): density samples on an
        # equally spaced grid over [0, span], interpolated onto the sampler grid. The linear grading
        # is the special case of a 2-point profile [root_density_scale, tip_density_scale].
        dp = np.asarray(density_profile, dtype=float).reshape(-1)
        yp = np.linspace(0.0, float(span), len(dp))
        density = np.interp(y, yp, dp)
    else:
        s = y / max(float(span), 1e-12)
        density = (1.0 - s) * float(root_density_scale) + s * float(tip_density_scale)
    density = np.clip(density, 1e-12, None)
    cdf = np.cumsum(density)
    cdf /= cdf[-1]
    u = rng.random(int(n_points))
    return np.interp(u, cdf, y)


def _generate_planform_seeds(
    n_seeds,
    root_chord,
    span,
    taper_ratio=1.0,
    sweep_deg=0.0,
    root_density_scale=1.3,
    tip_density_scale=0.7,
    rng=None,
    add_perimeter_frame=True,
    perimeter_nx=8,
    perimeter_ny=16,
    density_profile=None,
):
    if rng is None:
        rng = np.random.default_rng(0)

    xi = rng.random(int(n_seeds))
    y = _sample_y_graded(
        int(n_seeds),
        span=float(span),
        root_density_scale=root_density_scale,
        tip_density_scale=tip_density_scale,
        rng=rng,
        density_profile=density_profile,
    )
    x = _map_xi_to_planform_x(
        xi, y=y, span=span, root_chord=root_chord,
        taper_ratio=taper_ratio, sweep_deg=sweep_deg
    )
    pts = np.column_stack((x, y))

    if add_perimeter_frame:
        xis = np.linspace(0.0, 1.0, int(max(2, perimeter_nx)))
        ys = np.linspace(0.0, float(span), int(max(2, perimeter_ny)))
        perimeter = []

        for xx in xis:
            x_root = _map_xi_to_planform_x(xx, y=0.0, span=span, root_chord=root_chord,
                                           taper_ratio=taper_ratio, sweep_deg=sweep_deg)
            x_tip = _map_xi_to_planform_x(xx, y=float(span), span=span, root_chord=root_chord,
                                          taper_ratio=taper_ratio, sweep_deg=sweep_deg)
            perimeter.append([float(x_root), 0.0])
            perimeter.append([float(x_tip), float(span)])

        for yy in ys:
            x_le = _map_xi_to_planform_x(0.0, y=yy, span=span, root_chord=root_chord,
                                         taper_ratio=taper_ratio, sweep_deg=sweep_deg)
            x_te = _map_xi_to_planform_x(1.0, y=yy, span=span, root_chord=root_chord,
                                         taper_ratio=taper_ratio, sweep_deg=sweep_deg)
            perimeter.append([float(x_le), float(yy)])
            perimeter.append([float(x_te), float(yy)])

        pts = np.vstack((pts, np.asarray(perimeter, dtype=float)))

    pts_round = np.round(pts / 1e-10) * 1e-10
    _, idx = np.unique(pts_round, axis=0, return_index=True)
    idx = np.sort(idx)
    return pts[idx]


def _delaunay_edges_2d(points_xy):
    points_xy = np.asarray(points_xy, dtype=float)
    if points_xy.shape[0] < 3:
        return np.zeros((0, 2), dtype=int)

    tri = Delaunay(points_xy)
    edge_set = set()
    for simplex in tri.simplices:
        simplex = list(map(int, simplex))
        for i in range(len(simplex)):
            for j in range(i + 1, len(simplex)):
                _add_edge(edge_set, simplex[i], simplex[j])

    return np.asarray(sorted(edge_set), dtype=int)


def _delaunay_edges_3d(points_xyz):
    points_xyz = np.asarray(points_xyz, dtype=float)
    if points_xyz.shape[0] < 4:
        return np.zeros((0, 2), dtype=int)

    tri = Delaunay(points_xyz)
    edge_set = set()
    for simplex in tri.simplices:
        simplex = list(map(int, simplex))
        for i in range(len(simplex)):
            for j in range(i + 1, len(simplex)):
                _add_edge(edge_set, simplex[i], simplex[j])

    return np.asarray(sorted(edge_set), dtype=int)


def _filter_short_edges(nodes, edges, min_edge_length):
    if len(edges) == 0:
        return edges
    p = nodes[edges[:, 0]]
    q = nodes[edges[:, 1]]
    L = np.linalg.norm(q - p, axis=1)
    keep = L >= float(min_edge_length)
    return edges[keep]


def _nearest_neighbors_xy(points_xy, k=3):
    pts = np.asarray(points_xy, dtype=float)
    n = pts.shape[0]
    if n == 0:
        return [[] for _ in range(0)]
    dist2 = np.sum((pts[:, None, :] - pts[None, :, :]) ** 2, axis=2)
    nbrs = []
    for i in range(n):
        order = np.argsort(dist2[i])
        nbrs.append([int(j) for j in order[1:1 + int(max(0, k))]])
    return nbrs


def generate_voronoi_wingbox_lattice(
    span,
    chord,
    depth,
    density_scale=1.0,
    root_density_scale=1.3,
    tip_density_scale=0.7,
    use_random_seed=False,
    random_seed=7,
    min_edge_length=0.03,
    add_perimeter_frame=True,
    add_verticals=True,
    add_web_diagonals=True,
    allow_extra_random_connectors=False,
    extra_connector_k=2,
    mode="wingbox",
    graph_type="delaunay",
    chaos_level=0.0,
    baseline_seed_count=90,
    taper_ratio=1.0,
    sweep_deg=0.0,
    span_density_profile=None,
):
    if graph_type.lower() != "delaunay":
        raise ValueError("First implementation supports graph_type='delaunay' only.")

    if use_random_seed:
        rng = np.random.default_rng()
    else:
        rng = np.random.default_rng(int(random_seed))

    mode = mode.lower().strip()
    chaos_level = float(max(0.0, chaos_level))
    n_base = int(max(12, round(float(baseline_seed_count) * float(density_scale))))

    if mode == "wingbox":
        pts_xy = _generate_planform_seeds(
            n_base,
            root_chord=float(chord),
            span=float(span),
            taper_ratio=float(taper_ratio),
            sweep_deg=float(sweep_deg),
            root_density_scale=float(root_density_scale),
            tip_density_scale=float(tip_density_scale),
            rng=rng,
            add_perimeter_frame=bool(add_perimeter_frame),
            perimeter_nx=max(6, int(round(8 * max(1.0, density_scale)))),
            perimeter_ny=max(10, int(round(16 * max(1.0, density_scale)))),
            density_profile=span_density_profile,
        )

        if chaos_level > 0.0:
            jitter_x = 0.03 * float(chord) * chaos_level
            jitter_y = 0.03 * float(span) * chaos_level
            jitter = np.column_stack((
                rng.normal(scale=jitter_x, size=pts_xy.shape[0]),
                rng.normal(scale=jitter_y, size=pts_xy.shape[0]),
            ))
            pts_xy = pts_xy + jitter

        skin_edges = _delaunay_edges_2d(pts_xy)

        top_nodes = np.column_stack((pts_xy[:, 0], pts_xy[:, 1], +0.5 * float(depth) * np.ones(len(pts_xy))))
        bot_nodes = np.column_stack((pts_xy[:, 0], pts_xy[:, 1], -0.5 * float(depth) * np.ones(len(pts_xy))))
        nodes = np.vstack((top_nodes, bot_nodes))
        n_skin = pts_xy.shape[0]

        edge_set = set()

        for i, j in skin_edges:
            _add_edge(edge_set, i, j)
            _add_edge(edge_set, i + n_skin, j + n_skin)

        if add_verticals:
            for i in range(n_skin):
                _add_edge(edge_set, i, i + n_skin)

        if add_web_diagonals:
            nbrs = _nearest_neighbors_xy(pts_xy, k=max(int(extra_connector_k), int(3 + round(2 * chaos_level))))
            for i in range(n_skin):
                for j in nbrs[i]:
                    _add_edge(edge_set, i, j + n_skin)
                    _add_edge(edge_set, i + n_skin, j)

        if allow_extra_random_connectors:
            n_extra = int(round((1.0 + 2.0 * chaos_level) * 0.15 * n_skin))
            for _ in range(max(0, n_extra)):
                i = int(rng.integers(0, n_skin))
                j = int(rng.integers(0, n_skin))
                if i == j:
                    continue
                a = i if rng.random() < 0.5 else i + n_skin
                b = j if rng.random() < 0.5 else j + n_skin
                _add_edge(edge_set, a, b)

        edges = np.asarray(sorted(edge_set), dtype=int)
        edges = _filter_short_edges(nodes, edges, float(min_edge_length))
        return Lattice(nodes=nodes, edges=edges)

    elif mode == "3d_stochastic":
        xi = rng.random(n_base)
        y = _sample_y_graded(
            n_base,
            span=float(span),
            root_density_scale=float(root_density_scale),
            tip_density_scale=float(tip_density_scale),
            rng=rng,
        )
        x = _map_xi_to_planform_x(
            xi, y=y, span=span, root_chord=chord,
            taper_ratio=taper_ratio, sweep_deg=sweep_deg
        )
        z = (rng.random(n_base) - 0.5) * float(depth)
        pts = np.column_stack((x, y, z))

        if add_perimeter_frame:
            xis = np.linspace(0.0, 1.0, 5)
            ys = np.linspace(0.0, float(span), 9)
            zs = np.array([-0.5 * float(depth), +0.5 * float(depth)])
            frame = []
            for xx in xis:
                x_root = _map_xi_to_planform_x(xx, y=0.0, span=span, root_chord=chord,
                                               taper_ratio=taper_ratio, sweep_deg=sweep_deg)
                x_tip = _map_xi_to_planform_x(xx, y=float(span), span=span, root_chord=chord,
                                              taper_ratio=taper_ratio, sweep_deg=sweep_deg)
                for zz in zs:
                    frame.append([float(x_root), 0.0, zz])
                    frame.append([float(x_tip), float(span), zz])
            for yy in ys:
                xle = _map_xi_to_planform_x(0.0, y=yy, span=span, root_chord=chord,
                                            taper_ratio=taper_ratio, sweep_deg=sweep_deg)
                xte = _map_xi_to_planform_x(1.0, y=yy, span=span, root_chord=chord,
                                            taper_ratio=taper_ratio, sweep_deg=sweep_deg)
                for zz in zs:
                    frame.append([float(xle), yy, zz])
                    frame.append([float(xte), yy, zz])
            pts = np.vstack((pts, np.asarray(frame, dtype=float)))

        if chaos_level > 0.0:
            pts[:, 0] += rng.normal(scale=0.03 * float(chord) * chaos_level, size=pts.shape[0])
            pts[:, 1] += rng.normal(scale=0.03 * float(span) * chaos_level, size=pts.shape[0])
            pts[:, 2] += rng.normal(scale=0.03 * float(depth) * chaos_level, size=pts.shape[0])

        nodes = pts
        edges = _delaunay_edges_3d(nodes)
        edges = _filter_short_edges(nodes, edges, float(min_edge_length))
        return Lattice(nodes=nodes, edges=edges)

    else:
        raise ValueError("mode must be 'wingbox' or '3d_stochastic'")
