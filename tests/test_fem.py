import math
import unittest
from itertools import pairwise

import numpy as np

from beam_design import analytical, fem
from beam_design.analytical import tip_deflection
from beam_design.fem import (
    bending_stress,
    make_basis,
    make_mesh,
    solve_cantilever,
    stress_profile,
    tip_displacement,
)
from beam_design.geometry import Beam, Rectangle, TaperedBeam, TSection
from beam_design.loads import DistributedLoad, TipLoad
from beam_design.material import Material


class MeshTests(unittest.TestCase):
    def test_uniform_span(self):
        for length, count in [(0.30, 1), (0.36, 4), (1.20, 12)]:
            with self.subTest(length=length, count=count):
                mesh = make_mesh(Beam(length, Rectangle(0.1, 0.01)), count)
                self.assertEqual(mesh.nelements, count)
                self.assertEqual(mesh.nvertices, count + 1)
                x = mesh.p[0]
                self.assertAlmostEqual(x[0], 0.0)
                self.assertAlmostEqual(x[-1], length)
                np.testing.assert_allclose(np.diff(x), length / count)

    def test_connectivity(self):
        mesh = make_mesh(Beam(0.36, Rectangle(0.1, 0.01)), 4)
        np.testing.assert_array_equal(mesh.t, [[0, 1, 2, 3], [1, 2, 3, 4]])

    def test_numpy_integer_element_count(self):
        beam = Beam(0.30, Rectangle(0.1, 0.01))
        for count in (np.int64(4), np.uint64(4), np.int8(127)):
            with self.subTest(count=count):
                mesh = make_mesh(beam, count)
                self.assertEqual(mesh.nvertices, int(count) + 1)

    def test_nonpositive_element_count(self):
        beam = Beam(0.30, Rectangle(0.1, 0.01))
        for count in (0, -1, np.int64(-1)):
            with (
                self.subTest(count=count),
                self.assertRaisesRegex(ValueError, "n_elements"),
            ):
                make_mesh(beam, count)

    def test_noninteger_element_count(self):
        beam = Beam(0.30, Rectangle(0.1, 0.01))
        for count in (True, False, np.bool_(True), 2.5, 4.0, math.inf, math.nan, "4"):
            with (
                self.subTest(count=count),
                self.assertRaisesRegex(TypeError, "n_elements"),
            ):
                make_mesh(beam, count)  # ty: ignore[invalid-argument-type]


class HermiteBasisTests(unittest.TestCase):
    def setUp(self):
        self.mesh = make_mesh(Beam(0.36, Rectangle(0.1, 0.01)), 4)
        self.basis = make_basis(self.mesh)

    def test_two_dofs_per_node(self):
        self.assertEqual(self.basis.N, 10)
        self.assertEqual(self.basis.nodal_dofs.shape, (2, 5))
        self.assertEqual(self.basis.element_dofs.shape, (4, 4))

    def test_adjacent_elements_share_displacement_and_slope(self):
        for node in range(1, self.mesh.nvertices - 1):
            with self.subTest(node=node):
                left = set(self.basis.element_dofs[:, node - 1])
                right = set(self.basis.element_dofs[:, node])
                self.assertEqual(left & right, set(self.basis.nodal_dofs[:, node]))

    def test_cubic_interpolation(self):
        # Prescribe v(x) = x³ and its physical slope at each node.
        x = self.mesh.p[0]
        displacement, slope = self.basis.nodal_dofs
        coefficients = np.zeros(self.basis.N)
        coefficients[displacement] = x**3
        coefficients[slope] = 3 * x**2

        # Sample away from nodes to check shape functions and element scaling.
        points = x[:-1] + 0.25 * np.diff(x)
        actual = self.basis.probes(points[None, :]) @ coefficients
        np.testing.assert_allclose(actual, points**3, rtol=1e-10, atol=1e-13)


class CantileverTests(unittest.TestCase):
    def test_clamp_and_tip_deflection(self):
        beam = Beam(0.30, Rectangle(0.10, 0.010))
        material = Material(70e9)
        force_n = 10.0
        expected_tip = tip_deflection(beam, material, TipLoad(force_n))

        for n_elements in (1, 4):
            with self.subTest(n_elements=n_elements):
                basis = make_basis(make_mesh(beam, n_elements))
                solution = solve_cantilever(
                    beam, material, TipLoad(force_n), n_elements
                )

                self.assertEqual(solution.shape, (basis.N,))
                np.testing.assert_array_equal(solution[basis.nodal_dofs[:, 0]], 0.0)
                np.testing.assert_allclose(
                    solution[basis.nodal_dofs[0, -1]], expected_tip, rtol=1e-10, atol=0
                )


class BendingStressTests(unittest.TestCase):
    def setUp(self):
        self.beam = Beam(0.30, Rectangle(0.10, 0.010))
        self.material = Material(70e9)
        self.force_n = 10.0

    def test_rejects_incompatible_solution_shape(self):
        solution = solve_cantilever(self.beam, self.material, TipLoad(self.force_n), 4)
        for count, values in ((2, solution), (8, solution), (4, solution[:, None])):
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, "shape"):
                bending_stress(self.beam, self.material, values, count, 0.15)

    def test_stress_profile_preserves_position_order_and_endpoints(self):
        load = TipLoad(self.force_n)
        solution = solve_cantilever(self.beam, self.material, load, 4)
        positions = np.array([0.3, 0.075, 0.0, 0.075, 0.13])
        original = positions.copy()
        stresses = stress_profile(self.beam, self.material, solution, 4, positions)
        expected = [analytical.bending_stress(self.beam, load, x) for x in original]
        np.testing.assert_allclose(stresses, expected, rtol=1e-9, atol=1e-6)
        np.testing.assert_array_equal(positions, original)

    def test_matches_analytical_along_span(self):
        # With 4 elements, these points hit the clamp, element midpoints,
        # interior nodes, and the tip.
        for n_elements in (1, 4):
            solution = solve_cantilever(
                self.beam, self.material, TipLoad(self.force_n), n_elements
            )
            for x in np.linspace(0, self.beam.length, 9):
                with self.subTest(n_elements=n_elements, x=x):
                    expected = analytical.bending_stress(
                        self.beam, TipLoad(self.force_n), x
                    )
                    actual = bending_stress(
                        self.beam, self.material, solution, n_elements, x
                    )
                    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-6)

    def test_t_section_uses_offset_neutral_axis(self):
        beam = Beam(0.30, TSection(0.10, 0.020, 0.002, 0.004))
        section = beam.cross_section
        solution = solve_cantilever(beam, self.material, TipLoad(self.force_n), 1)
        actual = bending_stress(beam, self.material, solution, 1, 0)
        moment = self.force_n * beam.length
        expected = moment * section.extreme_fiber_offset / section.inertia
        # The bottom of the web, in compression, is farthest from the neutral axis.
        self.assertLess(expected, 0)
        np.testing.assert_allclose(actual, expected, rtol=1e-10)
        np.testing.assert_allclose(
            actual,
            analytical.bending_stress(beam, TipLoad(self.force_n), 0),
            rtol=1e-10,
        )

    def test_position_outside_span(self):
        solution = solve_cantilever(self.beam, self.material, TipLoad(self.force_n), 1)
        for x in (-0.01, 0.31):
            with self.subTest(x=x), self.assertRaisesRegex(ValueError, "x must be"):
                bending_stress(self.beam, self.material, solution, 1, x)

    def test_stress_profile_rejects_invalid_positions_and_solution(self):
        solution = solve_cantilever(self.beam, self.material, TipLoad(self.force_n), 2)
        for bad_positions in (
            [],
            np.array([[0.0, 0.1]]),
            [-0.01, 0.1],
            [0.1, self.beam.length + 0.01],
            [math.nan],
        ):
            with self.subTest(positions=bad_positions), self.assertRaises(ValueError):
                stress_profile(self.beam, self.material, solution, 2, bad_positions)
        with self.assertRaises(ValueError):
            stress_profile(self.beam, self.material, solution, 1, [0.0])


class TaperedBeamTests(unittest.TestCase):
    def setUp(self):
        self.beam = TaperedBeam(0.30, Rectangle(0.020, 0.040), Rectangle(0.020, 0.010))
        self.material = Material(70e9)

    def tip_error(self, n_elements):
        tip = fem.tip_deflection(self.beam, self.material, TipLoad(10), n_elements)
        return abs(tip / tip_deflection(self.beam, self.material, TipLoad(10)) - 1)

    def test_tip_deflection_converges(self):
        # Hermite elements are no longer exact once EI varies, but the tip error
        # falls about 16 times per halving of the element size.
        coarse, fine = self.tip_error(8), self.tip_error(32)
        self.assertLess(fine, coarse / 100)
        self.assertLess(fine, 1e-5)

    def test_stress_converges(self):
        # u″ is only linear within each element, so stress converges more slowly
        # than deflection.
        solution = solve_cantilever(self.beam, self.material, TipLoad(10), 64)
        for x in (0, 0.1, 0.2):
            with self.subTest(x=x):
                np.testing.assert_allclose(
                    bending_stress(self.beam, self.material, solution, 64, x),
                    analytical.bending_stress(self.beam, TipLoad(10), x),
                    rtol=1e-4,
                )


class DistributedLoadTests(unittest.TestCase):
    def setUp(self):
        self.material = Material(youngs_modulus=70e9)
        self.beam = Beam(0.30, Rectangle(width=0.020, height=0.040))
        self.load = DistributedLoad(100)

    def test_nodal_deflection_matches_analytical(self):
        # The exact deflection is quartic and the elements are cubic, but Hermite
        # nodal values are still exact for uniform EI.
        n_elements = 4
        solution = solve_cantilever(self.beam, self.material, self.load, n_elements)
        basis = make_basis(make_mesh(self.beam, n_elements))
        tip = analytical.tip_deflection(self.beam, self.material, self.load)
        for node, x in enumerate(basis.mesh.p[0]):
            with self.subTest(x=x):
                expected = analytical.deflection(self.beam, self.material, self.load, x)
                actual = solution[basis.nodal_dofs[0, node]]
                self.assertAlmostEqual(actual / tip, expected / tip, delta=1e-12)

    def test_nodal_stress_error_is_w_h_squared_over_12(self):
        # The exact moment is quadratic but u'' is linear in each element. At the
        # nodes the FEM moment is low by w h**2 / 12, so stress converges as h**2.
        section = self.beam.cross_section
        stress_per_moment = section.extreme_fiber_offset / section.inertia
        for n_elements in (4, 8, 16):
            solution = solve_cantilever(self.beam, self.material, self.load, n_elements)
            h = self.beam.length / n_elements
            offset = self.load.force_n_per_m * h**2 / 12 * stress_per_moment
            for x in (0, 0.15, 0.30):
                with self.subTest(n_elements=n_elements, x=x):
                    actual = bending_stress(
                        self.beam, self.material, solution, n_elements, x
                    )
                    error = actual - analytical.bending_stress(self.beam, self.load, x)
                    self.assertAlmostEqual(error / offset, -1, delta=1e-6)

    def test_tapered_tip_converges(self):
        beam = TaperedBeam(0.30, Rectangle(0.020, 0.040), Rectangle(0.020, 0.010))
        expected = analytical.tip_deflection(beam, self.material, self.load)
        errors = []
        for n_elements in (8, 16, 32):
            tip = fem.tip_deflection(beam, self.material, self.load, n_elements)
            errors.append(abs(tip / expected - 1))
        for coarse, fine in pairwise(errors):
            self.assertGreater(coarse / fine, 6)
        self.assertLess(errors[-1], 1e-6)

    def test_tip_displacement_rejects_mismatched_solution(self):
        solution = solve_cantilever(self.beam, self.material, self.load, 4)
        with self.assertRaises(ValueError):
            tip_displacement(self.beam, solution, 2)

    def test_rejects_scalar_force(self):
        with self.assertRaises(TypeError):
            solve_cantilever(self.beam, self.material, 10, 4)  # ty: ignore[invalid-argument-type]
