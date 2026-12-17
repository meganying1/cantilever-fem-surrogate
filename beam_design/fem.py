"""Finite element discretization of a 1D Euler-Bernoulli beam."""

import numpy as np
from skfem import Basis, ElementLineHermite, MeshLine, MeshLine1

from ._validation import require_positive_integer
from .geometry import Beam


def make_mesh(beam: Beam, n_elements: int) -> MeshLine1:
    """Divide the span from 0 to beam.length (meters) into equal elements."""
    require_positive_integer("n_elements", n_elements)
    return MeshLine(np.linspace(0, beam.length, int(n_elements) + 1))


def make_basis(mesh: MeshLine1) -> Basis:
    """Build a cubic Hermite basis for transverse displacement and slope."""
    return Basis(mesh, ElementLineHermite())
