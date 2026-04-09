from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class VendorCase:
    name: str
    commands: tuple[str, ...]
    expected_outputs: tuple[str, ...] = ()
    polar_filename: str | None = None

    def script_lines(self) -> list[str]:
        return list(self.commands) + ["QUIT"]


def default_vendor_cases() -> list[VendorCase]:
    return [
        VendorCase(
            name="naca2412_viscous_alpha4",
            commands=(
                "PLOP",
                "G",
                "",
                "NACA 2412",
                "PANE",
                "OPER",
                "VISC 1000000",
                "ITER 80",
                "PACC",
                "polar.txt",
                "",
                "ALFA 4.0",
                "",
            ),
            expected_outputs=("polar", "stdout"),
            polar_filename="polar.txt",
        ),
        VendorCase(
            name="naca2412_viscous_aseq",
            commands=(
                "PLOP",
                "G",
                "",
                "NACA 2412",
                "PANE",
                "OPER",
                "VISC 1000000",
                "ITER 80",
                "PACC",
                "polar.txt",
                "",
                "ASEQ 0 6 2",
                "",
            ),
            expected_outputs=("polar", "stdout"),
            polar_filename="polar.txt",
        ),
    ]
