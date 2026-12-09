"""base.py — Canonical Lattice data container shared by all generators."""

from dataclasses import dataclass, field
import numpy as np


@dataclass
class Lattice:
    """Minimal representation of a lattice structure.

    Attributes
    ----------
    nodes : (N, 3) float64 ndarray
        Node coordinates in (x, y, z) order. y-axis is spanwise.
    edges : (E, 2) int64 ndarray
        Pairs of node indices defining each member.
    name : str
        Short identifier for this lattice instance (e.g. lattice_type string).
    """

    nodes: np.ndarray
    edges: np.ndarray
    name: str = field(default="")

    def __post_init__(self):
        self.nodes = np.asarray(self.nodes, dtype=float)
        self.edges = np.asarray(self.edges, dtype=int)
        if self.nodes.ndim != 2 or self.nodes.shape[1] != 3:
            raise ValueError(
                f"nodes must be (N, 3), got shape {self.nodes.shape}"
            )
        if self.edges.ndim != 2 or self.edges.shape[1] != 2:
            raise ValueError(
                f"edges must be (E, 2), got shape {self.edges.shape}"
            )

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    @property
    def n_edges(self) -> int:
        return len(self.edges)
