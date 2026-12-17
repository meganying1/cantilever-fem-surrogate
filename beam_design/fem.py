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
    # The trial displacement u must satisfy equilibrium for every virtual
    # displacement v allowed by the supports. At the clamp, v(0) = v'(0) = 0.
    # Integrating by parts twice shifts two derivatives onto v and exposes
    # end shear and moment. In 1D, dd gives curvature and w carries EI from asm.
    return w.EI * ddot(dd(u), dd(v))


def make_mesh(beam: Beam, n_elements: int) -> MeshLine1:
    """Divide the span from 0 to beam.length (meters) into equal elements."""
    require_positive_integer("n_elements", n_elements)
    return MeshLine(np.linspace(0, beam.length, int(n_elements) + 1))


def make_basis(mesh: MeshLine1) -> Basis:
    """Build a cubic Hermite basis for transverse displacement and slope."""
    # Each shape function sets one of [u₁, θ₁, u₂, θ₂] to 1 and the rest to 0.
    # These four conditions require at least a cubic. Sharing displacement
    # and slope gives C¹ continuity, avoiding kinks where u″ would be singular.
    return Basis(mesh, ElementLineHermite())


def make_assembly(
    mesh: MeshLine1, beam: Beam, material: Material, force_n: float
) -> tuple[csr_matrix, np.ndarray]:
    """Assemble the unconstrained system for a tip force in newtons, positive downward."""
    EI = material.youngs_modulus * beam.cross_section.inertia
    basis = make_basis(mesh)

    # B = [N₁″, …, N₄″]. For each test Nᵢ (row) and trial Nⱼ (column),
    # asm integrates (Bᵀ EI B)ᵢⱼ = EI Nᵢ″ Nⱼ″ and sums contributions at shared DOFs.
    K = asm(stiffness, basis, EI=EI)

    # With q = 0, the tip force gives f[i] = F Nᵢ(L). Only the tip displacement
    # DOF receives F. A load on the slope DOF would apply a moment.
    # K couples the nodes, so solving Ku = f after clamping the left end
    # gives displacements and rotations along the entire beam.
    f = np.zeros(basis.N)
    tip_node = np.argmax(mesh.p[0])
    tip_displacement_dof = basis.nodal_dofs[0, tip_node]
    f[tip_displacement_dof] = force_n
    return K, f
