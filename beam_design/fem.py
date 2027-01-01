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
from skfem.assembly.form.form import FormExtraParams
from skfem.element import DiscreteField
from skfem.helpers import dd, ddot

from ._validation import require_position, require_positive_integer
from .geometry import Beam, TaperedBeam
from .loads import DistributedLoad, Load, TipLoad
from .material import Material


@BilinearForm
def stiffness(u: DiscreteField, v: DiscreteField, w: FormExtraParams) -> np.ndarray:
    # The trial displacement u must satisfy equilibrium for every virtual
    # displacement v allowed by the supports. At the clamp, v(0) = v'(0) = 0.
    # Integrating by parts twice shifts two derivatives onto v and exposes
    # end shear and moment. In 1D, dd gives curvature and w carries EI from asm.
    return w.EI * ddot(dd(u), dd(v))


@LinearForm
def line_load(v: DiscreteField, w: FormExtraParams) -> np.ndarray:
    # Work done by a load of w.q N/m through the virtual displacement v. Each
    # element gets nodal forces and also moments from the slope shape functions.
    return w.q * v


def make_mesh(beam: Beam | TaperedBeam, n_elements: int | np.integer) -> MeshLine1:
    """Divide the span from 0 to beam.length (meters) into equal elements."""
    require_positive_integer("n_elements", n_elements)
    return MeshLine(np.linspace(0, beam.length, int(n_elements) + 1))


def make_basis(mesh: MeshLine1) -> Basis:
    """Build a cubic Hermite basis for transverse displacement and slope."""
    # Each shape function sets one of [u₁, θ₁, u₂, θ₂] to 1 and the rest to 0.
    # These four conditions require at least a cubic. Sharing displacement
    # and slope gives C¹ continuity, avoiding kinks where u″ would be singular.
    return Basis(mesh, ElementLineHermite())


def _assemble(
    basis: Basis, beam: Beam | TaperedBeam, material: Material, load: Load
) -> tuple[csr_matrix, np.ndarray]:
    # EI varies along a tapered beam, so evaluate it at every quadrature point.
    x = basis.global_coordinates()[0]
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
        tip_node = np.argmax(basis.mesh.p[0])
        f[basis.nodal_dofs[0, tip_node]] = load.force_n
    elif isinstance(load, DistributedLoad):
        f = asm(line_load, basis, q=load.force_n_per_m)
    else:
        raise TypeError(f"unsupported load: {load!r}")
    return K, f


def _solve(
    beam: Beam | TaperedBeam,
    material: Material,
    load: Load,
    n_elements: int | np.integer,
) -> tuple[Basis, np.ndarray]:
    mesh = make_mesh(beam, n_elements)
    basis = make_basis(mesh)
    K, f = _assemble(basis, beam, material, load)

    wall_node = np.argmin(mesh.p[0])
    # The wall node's column holds two indices: displacement in row 0 and slope
    # in row 1. A clamp fixes both corresponding solution values at zero.
    clamp_dofs = basis.nodal_dofs[:, wall_node]
    # condense fixes the wall values at zero and keeps the equations for the
    # free degrees of freedom, including tip displacement and slope.
    condensed = condense(K, f, D=clamp_dofs)
    # solve computes the free values, then uses the indices and wall zeros
    # returned by condense to reconstruct the full nodal solution.
    if not isinstance(condensed, tuple) or len(condensed) != 4:
        raise RuntimeError("Expected the condensed system and expansion data.")
    solution = solve(*condensed)
    if not isinstance(solution, np.ndarray):
        raise RuntimeError("Expected a displacement vector from the linear solve.")
    return basis, solution


def solve_cantilever(
    beam: Beam | TaperedBeam,
    material: Material,
    load: Load,
    n_elements: int | np.integer,
) -> np.ndarray:
    """Return the full Hermite vector of displacements (m) and slopes (rad)."""
    _, solution = _solve(beam, material, load, n_elements)
    return solution


def tip_displacement(
    beam: Beam | TaperedBeam, solution: np.ndarray, n_elements: int | np.integer
) -> float:
    """Return tip displacement in meters from a solve_cantilever solution vector."""
    basis = make_basis(make_mesh(beam, n_elements))
    if np.shape(solution) != (basis.N,):
        raise ValueError(
            f"Expected a solution of shape ({basis.N},) for {n_elements} elements."
        )
    tip_node = np.argmax(basis.mesh.p[0])
    return float(solution[basis.nodal_dofs[0, tip_node]])


def tip_deflection(
    beam: Beam | TaperedBeam,
    material: Material,
    load: Load,
    n_elements: int | np.integer,
) -> float:
    """Solve the cantilever and return tip displacement in meters, positive downward."""
    basis, solution = _solve(beam, material, load, n_elements)
    tip_node = np.argmax(basis.mesh.p[0])
    return float(solution[basis.nodal_dofs[0, tip_node]])


def bending_stress(
    beam: Beam | TaperedBeam,
    material: Material,
    solution: np.ndarray,
    n_elements: int | np.integer,
    x: float,
) -> float:
    """Return peak bending stress in Pa at x, positive in tension.

    The peak is at the fiber farthest from the neutral axis.

    The solution is the Hermite vector from solve_cantilever on n_elements.
    """
    require_position(x, beam.length)
    return float(stress_profile(beam, material, solution, n_elements, np.array([x]))[0])


def stress_profile(
    beam: Beam | TaperedBeam,
    material: Material,
    solution: np.ndarray,
    n_elements: int | np.integer,
    positions: np.ndarray | list[float],
) -> np.ndarray:
    """Recover signed extreme-fiber stresses in Pa at the requested positions."""
    x = np.asarray(positions, dtype=float)
    if x.ndim != 1 or not x.size or not ((x >= 0) & (x <= beam.length)).all():
        raise ValueError("Expected a nonempty vector of positions along the beam.")
    basis = make_basis(make_mesh(beam, n_elements))
    if np.shape(solution) != (basis.N,):
        raise ValueError(
            f"Expected a solution of shape ({basis.N},) for {n_elements} elements."
        )

    # At interior nodes, use the element on the tip side. Curvature can jump.
    elements = basis.mesh.element_finder(mapping=basis.mapping)(x)
    reference = basis.mapping.invF(x[None, :, None], tind=elements)
    curvature = np.zeros_like(x)
    for i in range(basis.Nbfun):
        shape = basis.elem.gbasis(basis.mapping, reference, i, tind=elements)[0]
        if shape.hess is None:
            raise RuntimeError("Hermite stress recovery requires second derivatives.")
        curvature += solution[basis.element_dofs[i, elements]] * shape.hess[0, 0, :, 0]
    offsets = np.array([beam.section_at(s).extreme_fiber_offset for s in x])
    return material.youngs_modulus * curvature * offsets
