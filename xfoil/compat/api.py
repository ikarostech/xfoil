from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tempfile

from .parse import OperPoint, PolarData, parse_last_oper_point, parse_polar_text
from .harness import VendorRunError, build_vendor_xfoil, vendor_executable

import subprocess


@dataclass(frozen=True)
class VendorXFoilConfig:
    airfoil_dat: str | None = None
    naca: str | None = None
    reynolds: float | None = None
    mach: float | None = None
    iterations: int = 80


class VendorXFoil:
    def __init__(self, config: VendorXFoilConfig) -> None:
        if not config.naca and not config.airfoil_dat:
            raise ValueError("either naca or airfoil_dat must be specified")
        self.config = config

    def _common_commands(self) -> list[str]:
        commands = ["PLOP", "G", ""]
        if self.config.naca:
            commands.append(f"NACA {self.config.naca}")
        else:
            commands.append(f"LOAD {Path(self.config.airfoil_dat).resolve()}")
        commands.extend(["PANE", "OPER"])
        if self.config.reynolds:
            commands.append(f"VISC {self.config.reynolds:g}")
        if self.config.mach is not None:
            commands.append(f"MACH {self.config.mach:g}")
        commands.append(f"ITER {self.config.iterations}")
        return commands

    def _run(self, commands: list[str]) -> tuple[subprocess.CompletedProcess[str], Path]:
        executable = vendor_executable()
        if not executable.exists():
            executable = build_vendor_xfoil()
        build_dir = Path(__file__).resolve().parents[2] / "build"
        tempdir = Path(tempfile.mkdtemp(prefix="vendor_session_", dir=build_dir))
        script = "\n".join(commands + ["QUIT", ""])
        result = subprocess.run(
            [str(executable)],
            cwd=tempdir,
            input=script,
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            raise VendorRunError(result.stderr or result.stdout)
        return result, tempdir

    def analyze_alpha(self, alpha_deg: float) -> OperPoint:
        commands = self._common_commands() + ["PACC", "polar.txt", "", f"ALFA {alpha_deg:g}", ""]
        result, tempdir = self._run(commands)
        polar_path = tempdir / "polar.txt"
        if not polar_path.exists():
            raise VendorRunError(result.stdout)
        return parse_last_oper_point(result.stdout)

    def polar_aseq(self, alpha_start: float, alpha_stop: float, alpha_step: float) -> PolarData:
        commands = self._common_commands() + [
            "PACC",
            "polar.txt",
            "",
            f"ASEQ {alpha_start:g} {alpha_stop:g} {alpha_step:g}",
            "",
        ]
        _, tempdir = self._run(commands)
        return parse_polar_text((tempdir / "polar.txt").read_text(encoding="utf-8"))
