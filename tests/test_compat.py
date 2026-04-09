from __future__ import annotations

import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from xfoil.compat import (
    approximate_boundary_layer,
    PanelingParameters,
    VendorXFoil,
    VendorXFoilConfig,
    XFoilDimensions,
    XFoilState,
    apcalc,
    build_inviscid_state,
    default_vendor_cases,
    ggcalc,
    ibl_arrays,
    naca4_buffer,
    parse_bl_dump_text,
    parse_cp_text,
    parse_polar_text,
    pangen,
    qiset,
    qiset_full,
    qwcalc,
    uicalc,
    xywake,
)
from xfoil.compat.harness import vendor_executable
from xfoil.pure import PureXFoil, PureXFoilConfig


class CompatStateTests(unittest.TestCase):
    def test_dimensions_match_upstream_include(self) -> None:
        dimensions = XFoilDimensions()
        self.assertEqual(dimensions.iwx, 47)
        self.assertEqual(dimensions.ibx, 1440)
        self.assertEqual(dimensions.izx, 407)
        self.assertEqual(dimensions.ivx, 277)
        self.assertEqual(dimensions.ntx, 2880)

    def test_state_allocates_expected_array_sizes(self) -> None:
        state = XFoilState()
        self.assertEqual(len(state.geometry.x), state.dimensions.izx)
        self.assertEqual(len(state.geometry.gamma), state.dimensions.iqx)
        self.assertEqual(len(state.boundary_layer.lower.xssi), state.dimensions.ivx)
        self.assertEqual(len(state.polars.alpha), state.dimensions.nax)

    def test_default_vendor_cases_are_quit_terminated(self) -> None:
        cases = default_vendor_cases()
        self.assertGreaterEqual(len(cases), 2)
        for case in cases:
            self.assertEqual(case.script_lines()[-1], "QUIT")
            self.assertNotIn("QUIT", case.commands)

    def test_polar_baseline_files_parse(self) -> None:
        base = Path(__file__).resolve().parent / "data" / "vendor_baselines"
        for path in sorted(base.glob("*.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            polar = parse_polar_text(
                "\n".join(
                    [
                        "       XFOIL         Version 6.97",
                        f" Calculated polar for: {payload['polar']['name']}",
                        " xtrf =   1.000 (top)        1.000 (bottom)",
                        f" Mach =   {payload['polar']['mach']:.3f}     Re =     1.000 e 6     Ncrit =   {payload['polar']['ncrit']:.3f}",
                        "   alpha    CL        CD       CDp       CM     Top_Xtr  Bot_Xtr",
                        "  ------ -------- --------- --------- -------- -------- --------",
                        *[
                            f"{point['alpha']:8.3f} {point['cl']:8.4f} {point['cd']:9.5f} {point['cdp']:9.5f} {point['cm']:8.4f} {point['top_xtr']:8.4f} {point['bot_xtr']:8.4f}"
                            for point in payload["polar"]["points"]
                        ],
                    ]
                )
            )
            self.assertEqual(len(polar.points), len(payload["polar"]["points"]))

    def test_python_pangen_matches_vendor_current_airfoil_for_naca2412(self) -> None:
        executable = vendor_executable()
        if not executable.exists():
            self.skipTest("vendored xfoil executable is not built")

        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1] / "build") as tempdir:
            script = "PLOP\nG\n\nNACA 2412\nPANE\nPSAV current.dat\nQUIT\n"
            result = subprocess.run(
                [str(executable)],
                cwd=tempdir,
                input=script,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, msg=result.stderr or result.stdout)
            rows = Path(tempdir, "current.dat").read_text(encoding="utf-8").splitlines()
            vendor_points = [tuple(map(float, row.split())) for row in rows if row.strip()]

        current = pangen(naca4_buffer("2412"), PanelingParameters())
        self.assertEqual(len(vendor_points), len(current.x))

        max_dx = 0.0
        max_dy = 0.0
        for (vx, vy), px, py in zip(vendor_points, current.x, current.y):
            max_dx = max(max_dx, abs(vx - px))
            max_dy = max(max_dy, abs(vy - py))

        self.assertLess(max_dx, 5.0e-4)
        self.assertLess(max_dy, 5.0e-4)

    def test_vendor_api_matches_alpha4_baseline(self) -> None:
        executable = vendor_executable()
        if not executable.exists():
            self.skipTest("vendored xfoil executable is not built")
        solver = VendorXFoil(VendorXFoilConfig(naca="2412", reynolds=1_000_000.0))
        point = solver.analyze_alpha(4.0)
        self.assertAlmostEqual(point.cl, 0.7146, places=4)
        self.assertAlmostEqual(point.cd, 0.00693, places=5)
        self.assertAlmostEqual(point.cm, -0.0573, places=4)

    def test_vendor_api_matches_aseq_baseline(self) -> None:
        executable = vendor_executable()
        if not executable.exists():
            self.skipTest("vendored xfoil executable is not built")
        solver = VendorXFoil(VendorXFoilConfig(naca="2412", reynolds=1_000_000.0))
        polar = solver.polar_aseq(0.0, 6.0, 2.0)
        self.assertEqual(len(polar.points), 4)
        self.assertAlmostEqual(polar.points[0].cl, 0.2371, places=4)
        self.assertAlmostEqual(polar.points[2].cd, 0.00693, places=5)
        self.assertAlmostEqual(polar.points[3].cm, -0.0505, places=4)

    def test_pure_backend_uses_vendor_style_geometry(self) -> None:
        pure = PureXFoil(PureXFoilConfig(naca="2412", reynolds=1_000_000.0))
        self.assertEqual(len(pure.airfoil.coordinates), 160)
        self.assertAlmostEqual(pure.airfoil.coordinates[0][0], 1.0, places=6)

    def test_pure_backend_uses_python_port_for_dat_input(self) -> None:
        source = PureXFoil(PureXFoilConfig(naca="2412", reynolds=1_000_000.0))

        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1] / "build") as tempdir:
            dat_path = Path(tempdir) / "naca2412.dat"
            dat_path.write_text(
                "NACA 2412\n"
                + "\n".join(f"{x:.10f} {y:.10f}" for x, y in source.airfoil.coordinates)
                + "\n",
                encoding="utf-8",
            )
            pure = PureXFoil(PureXFoilConfig(airfoil_dat=str(dat_path), reynolds=1_000_000.0))
            point = pure.analyze_alpha(4.0)

        self.assertIsNotNone(pure.current)
        baseline = source.analyze_alpha(4.0)
        self.assertAlmostEqual(point.cl, baseline.cl, delta=1.0e-3)
        self.assertAlmostEqual(point.cd, baseline.cd, delta=1.0e-3)
        self.assertAlmostEqual(point.cm, baseline.cm, delta=1.0e-3)

    def test_pure_backend_matches_vendor_inviscid_surface_solution(self) -> None:
        executable = vendor_executable()
        if not executable.exists():
            self.skipTest("vendored xfoil executable is not built")

        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1] / "build") as tempdir:
            script = "PLOP\nG\n\nNACA 2412\nPANE\nOPER\nALFA 4.0\nCPWR cp.txt\nPACC\npolar.txt\n\nALFA 4.0\n\nQUIT\n"
            result = subprocess.run(
                [str(executable)],
                cwd=tempdir,
                input=script,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, msg=result.stderr or result.stdout)
            vendor_cp = parse_cp_text(Path(tempdir, "cp.txt").read_text(encoding="utf-8"))
            vendor_point = parse_polar_text(Path(tempdir, "polar.txt").read_text(encoding="utf-8")).points[-1]

        pure = PureXFoil(PureXFoilConfig(naca="2412"))
        point = pure.analyze_alpha(4.0)
        self.assertAlmostEqual(point.cl, vendor_point.cl, delta=5.0e-4)
        self.assertAlmostEqual(point.cm, vendor_point.cm, delta=5.0e-4)

        cp_rms = sum((sample.cp - cp) ** 2 for sample, cp in zip(vendor_cp.points, point.cp)) / len(point.cp)
        self.assertLess(cp_rms**0.5, 1.0e-3)

    def test_inviscid_state_builds_from_geometry(self) -> None:
        current = pangen(naca4_buffer("2412"), PanelingParameters())
        gamma = [0.1] * 70 + [-0.1] * 90
        state = build_inviscid_state(current, gamma)
        self.assertEqual(len(state.apanel), 160)
        self.assertGreater(state.nw, 2)
        self.assertGreater(state.sst, 0.0)
        self.assertEqual(state.ist, 69)

    def test_cp_dump_parse(self) -> None:
        sample = "#      x          Cp\n     1.00000    0.41761\n     0.99180    0.21950\n"
        cp = parse_cp_text(sample)
        self.assertEqual(len(cp.points), 2)
        self.assertAlmostEqual(cp.points[0].x, 1.0, places=5)
        self.assertAlmostEqual(cp.points[1].cp, 0.21950, places=5)

    def test_bl_dump_parse(self) -> None:
        sample = (
            "#    s        x        y     Ue/Vinf    Dstar     Theta      Cf       H\n"
            "   0.00000  1.00000  0.00126  0.91093  0.007149  0.003923  0.001183     1.822\n"
        )
        dump = parse_bl_dump_text(sample)
        self.assertEqual(len(dump.points), 1)
        self.assertAlmostEqual(dump.points[0].ue, 0.91093, places=5)
        self.assertAlmostEqual(dump.points[0].theta, 0.003923, places=6)

    def test_pure_wake_and_bl_arrays_build(self) -> None:
        current = pangen(naca4_buffer("2412"), PanelingParameters())
        solution = ggcalc(current)
        qinv, _ = qiset(solution, 4.0)
        wake = xywake(current, qinv, alpha_deg=4.0)
        arrays = ibl_arrays(current, qinv, wake)

        self.assertGreater(len(wake.x), 4)
        self.assertEqual(len(wake.x), len(wake.s))
        self.assertEqual(len(wake.x), len(wake.nx))
        self.assertGreater(wake.s[-1], wake.s[0])
        self.assertGreater(wake.x[-1], 1.0)

        self.assertGreater(len(arrays.ipan_top), 10)
        self.assertGreater(len(arrays.ipan_bottom), len(arrays.ipan_top))
        self.assertEqual(len(arrays.ipan_top), len(arrays.vti_top))
        self.assertEqual(len(arrays.ipan_bottom), len(arrays.vti_bottom))
        self.assertEqual(len(arrays.ipan_top), len(arrays.xssi_top))
        self.assertEqual(len(arrays.ipan_bottom), len(arrays.xssi_bottom))

    def test_wake_velocity_and_uinv_build(self) -> None:
        current = pangen(naca4_buffer("2412"), PanelingParameters())
        solution = ggcalc(current)
        qinv, _ = qiset(solution, 4.0)
        wake = xywake(current, qinv, alpha_deg=4.0)
        wake_solution = qwcalc(current, wake, solution)
        qinv_full, qinv_a_full = qiset_full(solution, wake_solution, 4.0)
        arrays = ibl_arrays(current, qinv, wake)
        uinv = uicalc(arrays, qinv_full, qinv_a_full)

        self.assertEqual(len(qinv_full), len(current.x) + len(wake.x))
        self.assertEqual(len(qinv_a_full), len(qinv_full))
        self.assertEqual(len(wake_solution.qinvu_u), len(wake.x))
        self.assertEqual(len(wake_solution.qinvu_v), len(wake.x))
        self.assertEqual(len(uinv.uinv_top), len(arrays.ipan_top))
        self.assertEqual(len(uinv.uinv_bottom), len(arrays.ipan_bottom))
        self.assertAlmostEqual(uinv.uinv_top[0], 0.0, places=12)
        self.assertAlmostEqual(uinv.uinv_bottom[0], 0.0, places=12)

    def test_approximate_boundary_layer_builds_profile(self) -> None:
        current = pangen(naca4_buffer("2412"), PanelingParameters())
        solution = ggcalc(current)
        qinv, _ = qiset(solution, 4.0)
        wake = xywake(current, qinv, alpha_deg=4.0)
        wake_solution = qwcalc(current, wake, solution)
        qinv_full, qinv_a_full = qiset_full(solution, wake_solution, 4.0)
        arrays = ibl_arrays(current, qinv, wake)
        uinv = uicalc(arrays, qinv_full, qinv_a_full)
        profile = approximate_boundary_layer(current, wake, arrays, uinv, alpha_deg=4.0, reynolds=1_000_000.0)

        self.assertEqual(len(profile.airfoil_points), len(current.x))
        self.assertEqual(len(profile.wake_points), len(wake.x))
        self.assertGreater(profile.cdf, 0.0)
        self.assertGreater(profile.airfoil_points[10].ue, 0.5)
        self.assertGreaterEqual(profile.airfoil_points[10].cf, 0.0)

    def test_pure_bl_profile_matches_vendor_ue_reasonably(self) -> None:
        executable = vendor_executable()
        if not executable.exists():
            self.skipTest("vendored xfoil executable is not built")

        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1] / "build") as tempdir:
            script = "PLOP\nG\n\nNACA 2412\nPANE\nOPER\nVISC 1000000\nITER 80\nALFA 4.0\nDUMP dump.txt\nQUIT\n"
            result = subprocess.run(
                [str(executable)],
                cwd=tempdir,
                input=script,
                text=True,
                capture_output=True,
                check=False,
            )
            vendor_dump = parse_bl_dump_text(Path(tempdir, "dump.txt").read_text(encoding="utf-8"))
            self.assertGreater(len(vendor_dump.points), 10)

        pure = PureXFoil(PureXFoilConfig(naca="2412", reynolds=1_000_000.0))
        pure.analyze_alpha(4.0)
        profile = pure.last_bl_profile
        self.assertIsNotNone(profile)
        ue_rms = (
            sum((vp.ue - pp.ue) ** 2 for vp, pp in zip(vendor_dump.points[: len(profile.airfoil_points)], profile.airfoil_points))
            / len(profile.airfoil_points)
        ) ** 0.5
        self.assertLess(ue_rms, 0.05)

    def test_pure_cp_dump_round_trips(self) -> None:
        pure = PureXFoil(PureXFoilConfig(naca="2412"))
        cp = parse_cp_text(pure.cp_dump_text(4.0))
        self.assertEqual(len(cp.points), 160)
        self.assertAlmostEqual(cp.points[0].x, 1.0, places=5)

    def test_pure_bl_dump_round_trips(self) -> None:
        pure = PureXFoil(PureXFoilConfig(naca="2412", reynolds=1_000_000.0))
        dump = parse_bl_dump_text(pure.bl_dump_text(4.0))
        self.assertGreater(len(dump.points), 160)
        self.assertGreater(dump.points[10].ue, 0.5)

    def test_pure_polar_uses_pure_analysis_path(self) -> None:
        pure = PureXFoil(PureXFoilConfig(naca="2412", reynolds=1_000_000.0))
        polar = pure.polar_aseq(0.0, 6.0, 2.0)
        self.assertEqual(len(polar), 4)
        self.assertAlmostEqual(polar[2].cl, pure.analyze_alpha(4.0).cl, places=6)
        self.assertAlmostEqual(polar[2].cm, pure.analyze_alpha(4.0).cm, places=6)
        self.assertGreater(polar[3].cl, polar[2].cl)


if __name__ == "__main__":
    unittest.main()
