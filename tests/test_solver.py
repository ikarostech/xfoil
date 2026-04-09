from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from xfoil import Airfoil, XFoil
from xfoil.pure import PureXFoil, PureXFoilConfig
from xfoil.solver import _pressure_coefficients, _solve_linear_system


class AirfoilTests(unittest.TestCase):
    def test_naca0012_thickness(self) -> None:
        airfoil = Airfoil.naca4("0012", panels=80)
        self.assertGreater(airfoil.thickness_ratio(), 0.11)
        self.assertLess(airfoil.thickness_ratio(), 0.13)

    def test_dat_like_shape_is_normalized(self) -> None:
        airfoil = Airfoil.naca4("2412", panels=80)
        xs = [point[0] for point in airfoil.coordinates]
        self.assertAlmostEqual(min(xs), 0.0, places=6)
        self.assertAlmostEqual(max(xs), 1.0, places=6)


class SolverTests(unittest.TestCase):
    def test_lu_solver_matches_known_solution(self) -> None:
        matrix = [[3.0, -1.0, 2.0], [2.0, 5.0, -3.0], [1.0, 1.0, 4.0]]
        rhs = [7.0, 1.0, 9.0]
        solution = _solve_linear_system(
            matrix,
            rhs,
        )
        for row, expected in zip(matrix, rhs):
            actual = sum(value * coefficient for value, coefficient in zip(solution, row))
            self.assertAlmostEqual(actual, expected, places=12)

    def test_cp_compressibility_matches_karman_tsien_style_formula(self) -> None:
        cp = _pressure_coefficients([1.2], velocity=1.0, mach=0.3)[0]
        beta = (1.0 - 0.3**2) ** 0.5
        cp_inc = 1.0 - 1.2**2
        expected = cp_inc / (beta + (0.5 * 0.3**2 / (1.0 + beta)) * cp_inc)
        self.assertAlmostEqual(cp, expected, places=12)

    def test_symmetric_airfoil_zero_alpha_near_zero_lift(self) -> None:
        airfoil = Airfoil.naca4("0012", panels=80)
        solver = XFoil(airfoil)
        result = solver.analyze(0.0)
        self.assertAlmostEqual(result.cl, 0.0, delta=0.08)

    def test_lift_increases_with_alpha(self) -> None:
        airfoil = Airfoil.naca4("0012", panels=80)
        solver = XFoil(airfoil)
        low = solver.analyze(0.0)
        high = solver.analyze(4.0)
        self.assertGreater(high.cl, low.cl + 0.25)
        self.assertLess(high.cl, 0.8)

    def test_reynolds_adds_positive_drag(self) -> None:
        airfoil = Airfoil.naca4("2412", panels=80)
        solver = XFoil(airfoil, reynolds=1_000_000.0)
        result = solver.analyze(4.0)
        self.assertGreater(result.cd, 0.0)
        self.assertGreater(result.cdf, 0.0)

    def test_mach_changes_cp_distribution(self) -> None:
        airfoil = Airfoil.naca4("2412", panels=80)
        incompressible = XFoil(airfoil, mach=0.0).analyze(4.0)
        compressible = XFoil(airfoil, mach=0.3).analyze(4.0)
        self.assertEqual(len(incompressible.cp), len(compressible.cp))
        self.assertNotEqual(incompressible.cp[10], compressible.cp[10])

    def test_polar_returns_requested_points(self) -> None:
        airfoil = Airfoil.naca4("2412", panels=80)
        solver = XFoil(airfoil, reynolds=500_000.0)
        results = solver.polar(-2.0, 4.0, 2.0)
        self.assertEqual(len(results), 4)
        self.assertLess(results[0].alpha_deg, results[-1].alpha_deg)

    def test_xfoil_matches_pure_backend_for_loaded_dat_geometry(self) -> None:
        airfoil = Airfoil.naca4("2412", panels=160)
        with tempfile.TemporaryDirectory() as tempdir:
            dat_path = Path(tempdir) / "naca2412.dat"
            dat_path.write_text(
                "NACA 2412\n"
                + "\n".join(f"{x:.10f} {y:.10f}" for x, y in airfoil.coordinates)
                + "\n",
                encoding="utf-8",
            )
            loaded = Airfoil.from_dat(dat_path, panels=160)
            solver = XFoil(loaded, reynolds=1_000_000.0, mach=0.1)
            pure = PureXFoil(PureXFoilConfig(airfoil_dat=str(dat_path), reynolds=1_000_000.0, mach=0.1))
            result = solver.analyze(4.0)
            baseline = pure.analyze_alpha(4.0)

        self.assertAlmostEqual(result.cl, baseline.cl, places=6)
        self.assertAlmostEqual(result.cd, baseline.cd, places=6)
        self.assertAlmostEqual(result.cm, baseline.cm, places=6)
        self.assertEqual(len(result.cp), len(baseline.cp))


if __name__ == "__main__":
    unittest.main()
