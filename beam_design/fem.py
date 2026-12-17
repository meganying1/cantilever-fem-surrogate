"""Finite element discretization of a 1D Euler-Bernoulli beam."""

import numpy as np
from scipy.sparse import csr_matrix
from skfem import (
    Basis,
    BilinearForm,
    ElementLineHermite,
    MeshLine,
    MeshLine1,
    asm,
)
from skfem.helpers import dd, ddot

from ._validation import require_positive_integer
from .geometry import Beam
from .material import Material


@BilinearForm
def stiffness(u, v, w):
    return w.EI * ddot(dd(u), dd(v))


def make_mesh(beam: Beam, n_elements: int) -> MeshLine1:
    """Divide the span from 0 to beam.length (meters) into equal elements."""
    require_positive_integer("n_elements", n_elements)
    return MeshLine(np.linspace(0, beam.length, int(n_elements) + 1))


def make_basis(mesh: MeshLine1) -> Basis:
    """Build a cubic Hermite basis for transverse displacement and slope."""
    return Basis(mesh, ElementLineHermite())


def make_assembly(
    mesh: MeshLine1, beam: Beam, material: Material, force_n: float
) -> tuple[csr_matrix, np.ndarray]:
    """Assemble the unconstrained system for a tip force in newtons, positive downward."""
    EI = material.youngs_modulus * beam.cross_section.inertia
    basis = make_basis(mesh)
    K = asm(stiffness, basis, EI=EI)

    f = np.zeros(basis.N)
    tip_node = np.argmax(mesh.p[0])
    tip_displacement_dof = basis.nodal_dofs[0, tip_node]
    f[tip_displacement_dof] = force_n
    return K, f
