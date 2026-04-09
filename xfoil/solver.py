from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from .airfoil import Airfoil


GAUSS_ABSCISSAE = (
    -0.9602898564975363,
    -0.7966664774136267,
    -0.5255324099163290,
    -0.1834346424956498,
    0.1834346424956498,
    0.5255324099163290,
    0.7966664774136267,
    0.9602898564975363,
)

GAUSS_WEIGHTS = (
    0.1012285362903763,
    0.2223810344533745,
    0.3137066458778873,
    0.3626837833783620,
    0.3626837833783620,
    0.3137066458778873,
    0.2223810344533745,
    0.1012285362903763,
)


@dataclass(frozen=True)
class Panel:
    xa: float
    ya: float
    xb: float
    yb: float
    xc: float
    yc: float
    length: float
    tx: float
    ty: float
    nx: float
    ny: float


@dataclass(frozen=True)
class AnalysisResult:
    alpha_deg: float
    cl: float
    cd: float
    cdp: float
    cdf: float
    cm: float
    cp: tuple[float, ...]
    x: tuple[float, ...]
    y: tuple[float, ...]
    vt: tuple[float, ...]


@dataclass(frozen=True)
class PolarPoint:
    alpha_deg: float
    cl: float
    cd: float
    cm: float


def _build_panels(airfoil: Airfoil) -> list[Panel]:
    panels: list[Panel] = []
    points = list(airfoil.coordinates)
    for (xa, ya), (xb, yb) in zip(points, points[1:]):
        dx = xb - xa
        dy = yb - ya
        length = math.hypot(dx, dy)
        if length <= 1e-12:
            continue
        tx = dx / length
        ty = dy / length
        nx = ty
        ny = -tx
        panels.append(
            Panel(
                xa=xa,
                ya=ya,
                xb=xb,
                yb=yb,
                xc=0.5 * (xa + xb),
                yc=0.5 * (ya + yb),
                length=length,
                tx=tx,
                ty=ty,
                nx=nx,
                ny=ny,
            )
        )
    return panels


def _dot(ax: float, ay: float, bx: float, by: float) -> float:
    return ax * bx + ay * by


def _integrate_panel(
    panel: Panel,
    px: float,
    py: float,
    direction_x: float,
    direction_y: float,
    vortex: bool,
) -> float:
    half = 0.5 * panel.length
    total = 0.0
    for abscissa, weight in zip(GAUSS_ABSCISSAE, GAUSS_WEIGHTS):
        s = half * (abscissa + 1.0)
        xs = panel.xa + panel.tx * s
        ys = panel.ya + panel.ty * s
        rx = px - xs
        ry = py - ys
        radius_sq = rx * rx + ry * ry
        radius_sq = max(radius_sq, 1e-14)
        if vortex:
            velocity_x = -ry / radius_sq
            velocity_y = rx / radius_sq
        else:
            velocity_x = rx / radius_sq
            velocity_y = ry / radius_sq
        total += weight * _dot(velocity_x, velocity_y, direction_x, direction_y)
    return total * half / (2.0 * math.pi)


def _solve_linear_system(matrix: list[list[float]], rhs: list[float]) -> list[float]:
    coefficients = np.asarray(matrix, dtype=float)
    values = np.asarray(rhs, dtype=float)
    try:
        solution = np.linalg.solve(coefficients, values)
    except np.linalg.LinAlgError as exc:
        raise ValueError("singular system encountered in panel solve") from exc
    return solution.tolist()


def _pressure_coefficients(tangential_velocity: list[float], velocity: float, mach: float = 0.0) -> list[float]:
    if velocity <= 0.0:
        raise ValueError("velocity must be positive")
    if mach < 0.0 or mach >= 1.0:
        raise ValueError("mach must satisfy 0 <= mach < 1")

    beta = math.sqrt(1.0 - mach * mach)
    bfac = 0.5 * mach * mach / (1.0 + beta)
    cp_values: list[float] = []
    for surface_speed in tangential_velocity:
        cp_incompressible = 1.0 - (surface_speed / velocity) ** 2
        denominator = beta + bfac * cp_incompressible
        cp_values.append(cp_incompressible / denominator)
    return cp_values


def _integrate_pressure_coefficients(
    panels: list[Panel],
    cp_values: list[float],
    alpha_deg: float,
    xref: float = 0.25,
    yref: float = 0.0,
) -> tuple[float, float, float]:
    alpha = math.radians(alpha_deg)
    sa = math.sin(alpha)
    ca = math.cos(alpha)

    cx = 0.0
    cy = 0.0
    cm = 0.0
    for panel, cp in zip(panels, cp_values):
        dx = panel.xb - panel.xa
        dy = panel.yb - panel.ya
        dfx = cp * dy
        dfy = -cp * dx
        cx += dfx
        cy += dfy
        arm_x = panel.xc - xref
        arm_y = panel.yc - yref
        cm += arm_x * dfy - arm_y * dfx

    cl = cy * ca - cx * sa
    cdp = cx * ca + cy * sa
    return cl, cdp, cm


def _estimate_viscous_drag(airfoil: Airfoil, reynolds: float, alpha_deg: float, cl: float) -> float:
    if reynolds <= 0.0:
        return 0.0

    thickness_ratio = airfoil.thickness_ratio()
    form_factor = 1.0 + 2.0 * thickness_ratio + 60.0 * thickness_ratio**4
    wetted_length = airfoil.surface_length()

    log_re = math.log10(max(reynolds, 1.0e4))
    cf_laminar = 1.328 / math.sqrt(max(reynolds, 1.0))
    cf_turbulent = 0.455 / (log_re**2.58)

    transition = min(0.85, max(0.2, 0.55 - 0.04 * abs(alpha_deg) - 0.03 * abs(cl)))
    cf_average = transition * cf_laminar + (1.0 - transition) * cf_turbulent
    separation_penalty = 0.0015 * max(0.0, abs(alpha_deg) - 10.0) ** 2
    lift_penalty = 0.0040 * max(0.0, abs(cl) - 1.15) ** 2
    return form_factor * cf_average * wetted_length + separation_penalty + lift_penalty


def _thin_airfoil_coefficients(airfoil: Airfoil, alpha_deg: float) -> tuple[float, float]:
    camber = airfoil.camber_line(stations=400)
    x_values = [point[0] for point in camber]
    z_values = [point[1] for point in camber]
    slopes: list[float] = []
    for index, x_value in enumerate(x_values):
        if index == 0:
            dx = x_values[1] - x_value
            dz = z_values[1] - z_values[0]
        elif index == len(x_values) - 1:
            dx = x_value - x_values[index - 1]
            dz = z_values[index] - z_values[index - 1]
        else:
            dx = x_values[index + 1] - x_values[index - 1]
            dz = z_values[index + 1] - z_values[index - 1]
        slopes.append(dz / max(dx, 1e-12))

    theta_values = [math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * x))) for x in x_values]

    def trapz(values: list[float]) -> float:
        total = 0.0
        for index in range(len(values) - 1):
            dtheta = theta_values[index + 1] - theta_values[index]
            total += 0.5 * (values[index] + values[index + 1]) * dtheta
        return total

    alpha = math.radians(alpha_deg)
    a0 = alpha - trapz(slopes) / math.pi
    a1 = 2.0 * trapz([slope * math.cos(theta) for slope, theta in zip(slopes, theta_values)]) / math.pi
    a2 = 2.0 * trapz([slope * math.cos(2.0 * theta) for slope, theta in zip(slopes, theta_values)]) / math.pi
    cl = 2.0 * math.pi * (a0 + 0.5 * a1)
    cm_c4 = math.pi * (a2 - a1) / 4.0
    return cl, cm_c4


class XFoil:
    def __init__(
        self,
        airfoil: Airfoil,
        reynolds: float | None = None,
        velocity: float = 1.0,
        mach: float = 0.0,
    ) -> None:
        self.airfoil = airfoil
        self.reynolds = reynolds
        self.velocity = velocity
        self.mach = mach
        if len(self.airfoil.coordinates) < 21:
            raise ValueError("the airfoil requires more surface panels")

        from .compat.geometry import current_from_airfoil
        from .compat.inviscid import ggcalc

        self.current = current_from_airfoil(airfoil)
        self.inviscid_solution = ggcalc(self.current)
        self.last_wake = None
        self.last_wake_solution = None
        self.last_bl_arrays = None
        self.last_bl_velocity = None
        self.last_bl_profile = None

    def analyze(self, alpha_deg: float) -> AnalysisResult:
        from .compat.boundary_layer import approximate_boundary_layer
        from .compat.inviscid import ibl_arrays, inviscid_operating_point, qiset, qiset_full, qwcalc, uicalc, xywake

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
            mach=self.mach,
        )
        if self.reynolds:
            self.last_bl_profile = approximate_boundary_layer(
                self.current,
                self.last_wake,
                self.last_bl_arrays,
                self.last_bl_velocity,
                alpha_deg=alpha_deg,
                reynolds=self.reynolds,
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
            vt=tuple(value * self.velocity for value in oper.qinv),
        )

    def polar(self, alpha_start: float, alpha_stop: float, alpha_step: float) -> list[PolarPoint]:
        if alpha_step == 0.0:
            raise ValueError("alpha_step must be non-zero")

        direction = 1.0 if alpha_step > 0.0 else -1.0
        alpha = alpha_start
        results: list[PolarPoint] = []
        while direction * (alpha - alpha_stop) <= 1e-12:
            point = self.analyze(alpha)
            results.append(PolarPoint(alpha_deg=alpha, cl=point.cl, cd=point.cd, cm=point.cm))
            alpha += alpha_step
        return results
