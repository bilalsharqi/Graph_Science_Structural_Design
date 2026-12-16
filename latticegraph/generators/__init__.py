"""Lattice generators of the three families of the studies."""
from .base import Lattice
from .square import generate_square_wingbox_lattice
from .graded_hex import generate_graded_hex_wingbox_lattice
from .voronoi import generate_voronoi_wingbox_lattice
