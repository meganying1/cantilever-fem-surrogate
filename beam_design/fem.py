"""Finite element discretization of a 1D Euler-Bernoulli beam."""

import numpy as np
from scipy.sparse import csr_matrix
from skfem import (
    Basis,
    BilinearForm,
    ElementLineHermite,
    LinearForm,
    MeshLine,
    MeshLine1,
    asm,
    condense,
    solve,
)
from skfem.helpers import dd, ddot

from ._validation import require_position, require_positive_integer
from .geometry import Beam, TaperedBeam
from .loads import DistributedLoad, Load, TipLoad
from .material import Material


@BilinearForm
def stiffness(u, v, w):
    # The trial displacement u must satisfy equilibrium for every virtual
    # displacement v allowed by the supports. At the clamp, v(0) = v'(0) = 0.
    # Integrating by parts twice shifts two derivatives onto v and exposes
    # end shear and moment. In 1D, dd gives curvature and w carries EI from asm.
    return w.EI * ddot(dd(u), dd(v))


@LinearForm
def line_load(v, w):
    # Work done by a load of w.q N/m through the virtual displacement v. Each
    # element gets nodal forces and also moments from the slope shape functions.
    return w.q * v


def make_mesh(beam: Beam | TaperedBeam, n_elements: int) -> MeshLine1:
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
    mesh: MeshLine1, beam: Beam | TaperedBeam, material: Material, load: Load
) -> tuple[csr_matrix, np.ndarray]:
    """Assemble the unconstrained system for a load, positive downward."""
    basis = make_basis(mesh)
    # EI varies along a tapered beam, so evaluate it at every quadrature point.
    x = basis.global_coordinates().value[0]
    inertia = np.vectorize(lambda s: beam.section_at(s).inertia)(x)
    EI = material.youngs_modulus * inertia

    # B = [N₁″, …, N₄″]. For each test Nᵢ (row) and trial Nⱼ (column),
    # asm integrates (Bᵀ EI B)ᵢⱼ = EI Nᵢ″ Nⱼ″ and sums contributions at shared DOFs.
    K = asm(stiffness, basis, EI=EI)

    # K couples the nodes, so solving Ku = f after clamping the left end
    # gives displacements and rotations along the entire beam.
    if isinstance(load, TipLoad):
        # f[i] = F Nᵢ(L), so only the tip displacement DOF receives F. A load on
        # the slope DOF would apply a moment.
        f = np.zeros(basis.N)
        tip_node = np.argmax(mesh.p[0])
        f[basis.nodal_dofs[0, tip_node]] = load.force_n
    elif isinstance(load, DistributedLoad):
        f = asm(line_load, basis, q=load.force_n_per_m)
    else:
        raise TypeError(f"unsupported load: {load!r}")
    return K, f


def solve_cantilever(
    beam: Beam | TaperedBeam, material: Material, load: Load, n_elements: int
) -> np.ndarray:
    """Return the full Hermite vector of displacements (m) and slopes (rad)."""
    mesh = make_mesh(beam, n_elements)
    basis = make_basis(mesh)
    K, f = make_assembly(mesh, beam, material, load)

    wall_node = np.argmin(mesh.p[0])
    # The wall node's column holds two indices: displacement in row 0 and slope
    # in row 1. A clamp fixes both corresponding solution values at zero.
    clamp_dofs = basis.nodal_dofs[:, wall_node]
    # condense fixes the wall values at zero and keeps the equations for the
    # free degrees of freedom, including tip displacement and slope.
    condensed = condense(K, f, D=clamp_dofs)
    # solve computes the free values, then uses the indices and wall zeros
    # returned by condense to reconstruct the full nodal solution.
    return solve(*condensed)


def bending_stress(
    beam: Beam | TaperedBeam,
    material: Material,
    solution: np.ndarray,
    n_elements: int,
    x: float,
) -> float:
    """Return peak bending stress in Pa at x, positive in tension.

    The peak is at the fiber farthest from the neutral axis.

    The solution is the Hermite vector from solve_cantilever on n_elements.
    """
    require_position(x, beam.length)
    basis = make_basis(make_mesh(beam, n_elements))

    # Find the element containing x, map x to reference coordinates, and sum each
    # shape function's u″.
    element = basis.mesh.element_finder(mapping=basis.mapping)(np.array([x]))
    reference_x = basis.mapping.invF(np.array([[[x]]]), tind=element)
    curvature = 0.0
    for i in range(basis.Nbfun):
        shape = basis.elem.gbasis(basis.mapping, reference_x, i, tind=element)[0]
        curvature += (
            solution[basis.element_dofs[i, element[0]]] * shape.hess[0, 0, 0, 0]
        )
    # With displacement positive downward, positive u″ stretches fibers above the
    # neutral axis, so stress at height y above it is E * u″ * y.
    return float(
        material.youngs_modulus * curvature * beam.section_at(x).extreme_fiber_offset
    )
