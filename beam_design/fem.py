"""Finite element discretization of a 1D Euler-Bernoulli beam."""

from skfem import Basis, MeshLine1

from .geometry import Beam


def make_mesh(beam: Beam, n_elements: int) -> MeshLine1:
    """Divide the span from 0 to beam.length (meters) into equal elements."""
    # TODO: Validate the element count, then explore numpy.linspace and MeshLine.
    raise NotImplementedError


def make_basis(mesh: MeshLine1) -> Basis:
    """Build a cubic Hermite basis for transverse displacement and slope."""
    # TODO: Explore ElementLineHermite and inspect how adjacent elements share DOFs.
    raise NotImplementedError
