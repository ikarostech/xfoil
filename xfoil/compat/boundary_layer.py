from __future__ import annotations

from dataclasses import dataclass
import math

from .geometry import CurrentAirfoil
from .inviscid import BoundaryLayerArrays, BoundaryLayerVelocity, WakeTrajectory


@dataclass(frozen=True)
class BoundaryLayerPoint:
    s: float
    x: float
    y: float
    ue: float
    dstar: float
    theta: float
    cf: float
    h: float


@dataclass(frozen=True)
class BoundaryLayerProfile:
    airfoil_points: tuple[BoundaryLayerPoint, ...]
    wake_points: tuple[BoundaryLayerPoint, ...]
    cdf: float

    @property
    def all_points(self) -> tuple[BoundaryLayerPoint, ...]:
        return self.airfoil_points + self.wake_points

    def to_dump_text(self) -> str:
        lines = ["#    s        x        y     Ue/Vinf    Dstar     Theta      Cf       H"]
        for point in self.all_points:
            lines.append(
                f" {point.s:9.5f} {point.x:8.5f} {point.y:8.5f} {point.ue:8.5f} {point.dstar:10.6f} {point.theta:10.6f} {point.cf:10.6f} {point.h:9.3f}"
            )
        return "\n".join(lines) + "\n"


def _flat_plate_laminar(x: float, reynolds_x: float) -> tuple[float, float, float, float]:
    sqrt_re = math.sqrt(max(reynolds_x, 1.0))
    theta = 0.664 * x / sqrt_re
    dstar = 1.721 * x / sqrt_re
    cf = 0.664 / sqrt_re
    return theta, dstar, cf, dstar / max(theta, 1.0e-12)


def _flat_plate_turbulent(x: float, reynolds_x: float) -> tuple[float, float, float, float]:
    re_pow = max(reynolds_x, 1.0) ** 0.2
    theta = 0.036 * x / re_pow
    dstar = 0.046 * x / re_pow
    cf = 0.0592 / re_pow
    return theta, dstar, cf, dstar / max(theta, 1.0e-12)


def _side_profiles(
    xssi: tuple[float, ...],
    uinv: tuple[float, ...],
    reynolds: float,
    transition_rex: float = 5.0e5,
) -> tuple[list[float], list[float], list[float], list[float]]:
    theta = [0.0]
    dstar = [0.0]
    cf = [0.0]
    h = [1.0]
    if len(xssi) <= 1:
        return theta, dstar, cf, h

    for i in range(1, len(xssi)):
        x = max(xssi[i], 1.0e-8)
        ue = abs(uinv[i])
        rex = max(reynolds * ue * x, 1.0)
        if rex < transition_rex:
            th, ds, skin, hh = _flat_plate_laminar(x, rex)
        else:
            th, ds, skin, hh = _flat_plate_turbulent(x, rex)
        theta.append(th)
        dstar.append(ds)
        cf.append(skin)
        h.append(hh)
    return theta, dstar, cf, h


def _integrate_cdf(
    alpha_deg: float,
    x: list[float],
    y: list[float],
    cf: list[float],
) -> float:
    alpha = math.radians(alpha_deg)
    ca = math.cos(alpha)
    sa = math.sin(alpha)
    total = 0.0
    for i in range(1, len(x)):
        dx = (x[i] - x[i - 1]) * ca + (y[i] - y[i - 1]) * sa
        total += 0.5 * (cf[i] + cf[i - 1]) * max(dx, 0.0)
    return total


def approximate_boundary_layer(
    current: CurrentAirfoil,
    wake: WakeTrajectory,
    arrays: BoundaryLayerArrays,
    velocity: BoundaryLayerVelocity,
    alpha_deg: float,
    reynolds: float,
) -> BoundaryLayerProfile:
    if reynolds <= 0.0:
        raise ValueError("reynolds must be positive")

    top_theta, top_dstar, top_cf, top_h = _side_profiles(arrays.xssi_top, velocity.uinv_top, reynolds)
    bottom_theta, bottom_dstar, bottom_cf, bottom_h = _side_profiles(arrays.xssi_bottom, velocity.uinv_bottom, reynolds)

    airfoil_points: list[BoundaryLayerPoint] = []
    top_by_node: dict[int, BoundaryLayerPoint] = {}
    for offset, node in enumerate(arrays.ipan_top[1:], start=1):
        top_by_node[node] = BoundaryLayerPoint(
            s=current.s[node],
            x=current.x[node],
            y=current.y[node],
            ue=abs(velocity.uinv_top[offset]),
            dstar=top_dstar[offset],
            theta=top_theta[offset],
            cf=top_cf[offset],
            h=top_h[offset],
        )

    bottom_by_node: dict[int, BoundaryLayerPoint] = {}
    bottom_airfoil_count = len(current.x) - arrays.ipan_bottom[0]
    for offset, node in enumerate(arrays.ipan_bottom[1 : bottom_airfoil_count], start=1):
        bottom_by_node[node] = BoundaryLayerPoint(
            s=current.s[node],
            x=current.x[node],
            y=current.y[node],
            ue=-abs(velocity.uinv_bottom[offset]),
            dstar=bottom_dstar[offset],
            theta=bottom_theta[offset],
            cf=bottom_cf[offset],
            h=bottom_h[offset],
        )

    for node in range(len(current.x)):
        if node in top_by_node:
            airfoil_points.append(top_by_node[node])
        elif node in bottom_by_node:
            airfoil_points.append(bottom_by_node[node])
        else:
            airfoil_points.append(
                BoundaryLayerPoint(
                    s=current.s[node],
                    x=current.x[node],
                    y=current.y[node],
                    ue=0.0,
                    dstar=0.0,
                    theta=0.0,
                    cf=0.0,
                    h=1.0,
                )
            )

    wake_points: list[BoundaryLayerPoint] = []
    wake_start = bottom_airfoil_count
    theta_tail = bottom_theta[wake_start - 1]
    dstar_tail = bottom_dstar[wake_start - 1]
    for iw in range(len(wake.x)):
        if iw == 0:
            theta = theta_tail
            dstar = dstar_tail
        else:
            dx = math.hypot(wake.x[iw] - wake.x[iw - 1], wake.y[iw] - wake.y[iw - 1])
            theta = theta_tail + 0.0025 * dx
            dstar = dstar_tail + 0.0035 * dx
            theta_tail = theta
            dstar_tail = dstar
        h = dstar / max(theta, 1.0e-12)
        wake_points.append(
            BoundaryLayerPoint(
                s=wake.s[iw],
                x=wake.x[iw],
                y=wake.y[iw],
                ue=abs(velocity.uinv_bottom[wake_start + iw]),
                dstar=dstar,
                theta=theta,
                cf=0.0,
                h=h,
            )
        )

    top_x = [current.x[idx] for idx in arrays.ipan_top[1:]]
    top_y = [current.y[idx] for idx in arrays.ipan_top[1:]]
    bottom_x = [current.x[idx] for idx in arrays.ipan_bottom[1:bottom_airfoil_count]]
    bottom_y = [current.y[idx] for idx in arrays.ipan_bottom[1:bottom_airfoil_count]]
    cdf = _integrate_cdf(alpha_deg, top_x, top_y, top_cf) + _integrate_cdf(alpha_deg, bottom_x, bottom_y, bottom_cf)

    return BoundaryLayerProfile(airfoil_points=tuple(airfoil_points), wake_points=tuple(wake_points), cdf=cdf)
