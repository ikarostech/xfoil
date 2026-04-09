from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .airfoil import Airfoil
from .compat.boundary_layer import BoundaryLayerProfile, approximate_boundary_layer
from .compat.geometry import CurrentAirfoil, PanelingParameters, current_from_airfoil, naca4_buffer, pangen
from .compat.inviscid import (
    BoundaryLayerArrays,
    BoundaryLayerVelocity,
    UnitVorticitySolution,
    WakeTrajectory,
    WakeVelocitySolution,
    ggcalc,
    ibl_arrays,
    inviscid_operating_point,
    qiset,
    qiset_full,
    qwcalc,
    uicalc,
    xywake,
)
from .solver import AnalysisResult, PolarPoint


def current_airfoil_to_airfoil(current: CurrentAirfoil) -> Airfoil:
    coordinates = tuple(zip(current.x, current.y))
    return Airfoil(name=current.name, coordinates=coordinates)


@dataclass(frozen=True)
class PureXFoilConfig:
    naca: str | None = None
    airfoil_dat: str | None = None
    panels: int = 160
    reynolds: float | None = None
    mach: float = 0.0


class PureXFoil:
    def __init__(self, config: PureXFoilConfig) -> None:
        if not config.naca and not config.airfoil_dat:
            raise ValueError("either naca or airfoil_dat must be specified")
        self.config = config
        self.current: CurrentAirfoil | None = None
        self.inviscid_solution: UnitVorticitySolution | None = None
        self.last_wake_solution: WakeVelocitySolution | None = None
        self.last_wake: WakeTrajectory | None = None
        self.last_bl_arrays: BoundaryLayerArrays | None = None
        self.last_bl_velocity: BoundaryLayerVelocity | None = None
        self.last_bl_profile: BoundaryLayerProfile | None = None
        self.airfoil = self._build_airfoil()
        if self.current is None:
            raise ValueError("failed to construct current-airfoil state")
        self.inviscid_solution = ggcalc(self.current)

    def _build_airfoil(self) -> Airfoil:
        if self.config.naca:
            current = pangen(
                naca4_buffer(self.config.naca, nside=120),
                PanelingParameters(npan=self.config.panels),
            )
            self.current = current
            return current_airfoil_to_airfoil(current)
        airfoil = Airfoil.from_dat(Path(self.config.airfoil_dat), panels=self.config.panels)
        current = current_from_airfoil(airfoil)
        self.current = current
        return current_airfoil_to_airfoil(current)

    def analyze_alpha(self, alpha_deg: float) -> AnalysisResult:
        qinv, _ = qiset(self.inviscid_solution, alpha_deg)
        self.last_wake = xywake(self.current, qinv, alpha_deg=alpha_deg)
        self.last_wake_solution = qwcalc(self.current, self.last_wake, self.inviscid_solution)
        qinv_full, qinv_a_full = qiset_full(self.inviscid_solution, self.last_wake_solution, alpha_deg)
        self.last_bl_arrays = ibl_arrays(self.current, qinv, self.last_wake)
        self.last_bl_velocity = uicalc(self.last_bl_arrays, qinv_full, qinv_a_full)
        self.last_bl_profile = None
        oper = inviscid_operating_point(
            self.current,
            self.inviscid_solution,
            alpha_deg=alpha_deg,
            mach=self.config.mach,
        )
        if self.config.reynolds:
            self.last_bl_profile = approximate_boundary_layer(
                self.current,
                self.last_wake,
                self.last_bl_arrays,
                self.last_bl_velocity,
                alpha_deg=alpha_deg,
                reynolds=self.config.reynolds,
            )
            cdf = self.last_bl_profile.cdf
        else:
            cdf = 0.0
        return AnalysisResult(
            alpha_deg=alpha_deg,
            cl=oper.cl,
            cd=oper.cdp + cdf,
            cdp=oper.cdp,
            cdf=cdf,
            cm=oper.cm,
            cp=oper.cp,
            x=self.current.x,
            y=self.current.y,
            vt=oper.qinv,
        )

    def polar_aseq(self, alpha_start: float, alpha_stop: float, alpha_step: float) -> list[PolarPoint]:
        if alpha_step == 0.0:
            raise ValueError("alpha_step must be non-zero")

        direction = 1.0 if alpha_step > 0.0 else -1.0
        alpha = alpha_start
        results: list[PolarPoint] = []
        while direction * (alpha - alpha_stop) <= 1.0e-12:
            point = self.analyze_alpha(alpha)
            results.append(PolarPoint(alpha_deg=alpha, cl=point.cl, cd=point.cd, cm=point.cm))
            alpha += alpha_step
        return results

    def cp_dump_text(self, alpha_deg: float) -> str:
        result = self.analyze_alpha(alpha_deg)
        lines = ["#      x          Cp"]
        for x, cp in zip(result.x, result.cp):
            lines.append(f" {x:11.5f} {cp:11.5f}")
        return "\n".join(lines) + "\n"

    def bl_dump_text(self, alpha_deg: float) -> str:
        self.analyze_alpha(alpha_deg)
        if self.last_bl_profile is None:
            raise ValueError("boundary-layer profile is not available without Reynolds number")
        return self.last_bl_profile.to_dump_text()
