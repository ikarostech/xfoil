from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
import numpy as np

from ..solver import GAUSS_ABSCISSAE, GAUSS_WEIGHTS
from .geometry import CurrentAirfoil


QOPI = 0.25 / math.pi
HOPI = 0.5 / math.pi


@dataclass(frozen=True)
class InviscidState:
    apanel: tuple[float, ...]
    nw: int
    ist: int
    sst: float
    ipan_top: tuple[int, ...]
    ipan_bottom: tuple[int, ...]
    xssi_top: tuple[float, ...]
    xssi_bottom: tuple[float, ...]


@dataclass(frozen=True)
class TrailingEdgeGeometry:
    sharp: bool
    ante: float
    aste: float
    dste: float
    scs: float
    sds: float


@dataclass(frozen=True)
class UnitVorticitySolution:
    gamu_u: tuple[float, ...]
    gamu_v: tuple[float, ...]
    psio_u: float
    psio_v: float


@dataclass(frozen=True)
class InviscidOperatingPoint:
    alpha_deg: float
    cl: float
    cm: float
    cdp: float
    cp: tuple[float, ...]
    qinv: tuple[float, ...]
    qinv_a: tuple[float, ...]


@dataclass(frozen=True)
class WakeTrajectory:
    x: tuple[float, ...]
    y: tuple[float, ...]
    s: tuple[float, ...]
    nx: tuple[float, ...]
    ny: tuple[float, ...]


@dataclass(frozen=True)
class BoundaryLayerArrays:
    ipan_top: tuple[int, ...]
    ipan_bottom: tuple[int, ...]
    vti_top: tuple[float, ...]
    vti_bottom: tuple[float, ...]
    xssi_top: tuple[float, ...]
    xssi_bottom: tuple[float, ...]


@dataclass(frozen=True)
class WakeVelocitySolution:
    qinvu_u: tuple[float, ...]
    qinvu_v: tuple[float, ...]


@dataclass(frozen=True)
class BoundaryLayerVelocity:
    uinv_top: tuple[float, ...]
    uinv_bottom: tuple[float, ...]
    uinv_a_top: tuple[float, ...]
    uinv_a_bottom: tuple[float, ...]


@dataclass(frozen=True)
class PanelInfluenceCache:
    sample_x: np.ndarray
    sample_y: np.ndarray
    weighted_scale: np.ndarray
    panel_mask: np.ndarray


@lru_cache(maxsize=None)
def _panel_influence_cache(current: CurrentAirfoil) -> PanelInfluenceCache:
    x = np.asarray(current.x, dtype=float)
    y = np.asarray(current.y, dtype=float)
    xa = x[:-1]
    ya = y[:-1]
    xb = x[1:]
    yb = y[1:]
    dx = xb - xa
    dy = yb - ya
    length = np.hypot(dx, dy)
    panel_mask = length > 1.0e-12
    if not np.any(panel_mask):
        raise ValueError("airfoil does not contain any valid panels")

    xa = xa[panel_mask]
    ya = ya[panel_mask]
    dx = dx[panel_mask]
    dy = dy[panel_mask]
    length = length[panel_mask]

    half = 0.5 * length
    tx = dx / length
    ty = dy / length
    abscissae = np.asarray(GAUSS_ABSCISSAE, dtype=float)
    weights = np.asarray(GAUSS_WEIGHTS, dtype=float)
    s = half[:, None] * (abscissae[None, :] + 1.0)
    sample_x = xa[:, None] + tx[:, None] * s
    sample_y = ya[:, None] + ty[:, None] * s
    weighted_scale = half[:, None] * weights[None, :] / (2.0 * math.pi)
    return PanelInfluenceCache(
        sample_x=sample_x,
        sample_y=sample_y,
        weighted_scale=weighted_scale,
        panel_mask=panel_mask,
    )


def _panel_strengths(gamma: tuple[float, ...], panel_mask: np.ndarray) -> np.ndarray:
    gamma_values = np.asarray(gamma, dtype=float)
    strengths = 0.5 * (gamma_values[:-1] + gamma_values[1:])
    return strengths[panel_mask]


def _panel_influence_matrices(
    cache: PanelInfluenceCache,
    x: tuple[float, ...] | list[float] | np.ndarray,
    y: tuple[float, ...] | list[float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    x_values = np.atleast_1d(np.asarray(x, dtype=float))
    y_values = np.atleast_1d(np.asarray(y, dtype=float))
    if x_values.shape != y_values.shape:
        raise ValueError("x and y inputs must have matching shapes")

    rx = x_values[:, None, None] - cache.sample_x[None, :, :]
    ry = y_values[:, None, None] - cache.sample_y[None, :, :]
    radius_sq = np.maximum(rx * rx + ry * ry, 1.0e-14)
    influence_x = np.sum((-ry / radius_sq) * cache.weighted_scale[None, :, :], axis=2)
    influence_y = np.sum((rx / radius_sq) * cache.weighted_scale[None, :, :], axis=2)
    return influence_x, influence_y


def _velocity_from_strengths_batch(
    cache: PanelInfluenceCache,
    strengths: np.ndarray,
    x: tuple[float, ...] | list[float] | np.ndarray,
    y: tuple[float, ...] | list[float] | np.ndarray,
    alpha_deg: float,
    qinf: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    influence_x, influence_y = _panel_influence_matrices(cache, x, y)
    alpha = math.radians(alpha_deg)
    ux = qinf * math.cos(alpha) + influence_x @ strengths
    uy = qinf * math.sin(alpha) + influence_y @ strengths
    return ux, uy


def _velocity_from_strengths(
    cache: PanelInfluenceCache,
    strengths: np.ndarray,
    x: float,
    y: float,
    alpha_deg: float,
    qinf: float = 1.0,
) -> tuple[float, float]:
    ux, uy = _velocity_from_strengths_batch(cache, strengths, (x,), (y,), alpha_deg=alpha_deg, qinf=qinf)
    return float(ux[0]), float(uy[0])


def apcalc(current: CurrentAirfoil, sharp: bool = False) -> tuple[float, ...]:
    x = current.x
    y = current.y
    nx = current.nx
    ny = current.ny
    n = len(x)
    apanel = [0.0] * n
    for i in range(n - 1):
        sx = x[i + 1] - x[i]
        sy = y[i + 1] - y[i]
        if sx == 0.0 and sy == 0.0:
            apanel[i] = math.atan2(-ny[i], -nx[i])
        else:
            apanel[i] = math.atan2(sx, -sy)
    if sharp:
        apanel[-1] = math.pi
    else:
        sx = x[0] - x[-1]
        sy = y[0] - y[-1]
        apanel[-1] = math.atan2(-sx, sy) + math.pi
    return tuple(apanel)


def tecalc(current: CurrentAirfoil) -> TrailingEdgeGeometry:
    dxte = current.x[0] - current.x[-1]
    dyte = current.y[0] - current.y[-1]
    dxs = 0.5 * (-current.xp[0] + current.xp[-1])
    dys = 0.5 * (-current.yp[0] + current.yp[-1])

    ante = dxs * dyte - dys * dxte
    aste = dxs * dxte + dys * dyte
    dste = math.hypot(dxte, dyte)
    sharp = dste < 1.0e-4 * current.chord
    if sharp:
        return TrailingEdgeGeometry(sharp=True, ante=ante, aste=aste, dste=dste, scs=1.0, sds=0.0)
    return TrailingEdgeGeometry(sharp=False, ante=ante, aste=aste, dste=dste, scs=ante / dste, sds=aste / dste)


def _psilin_vortex_only_dzdg(
    current: CurrentAirfoil,
    apanel: tuple[float, ...],
    node_index: int,
    te: TrailingEdgeGeometry,
) -> tuple[list[float], float]:
    x = current.x
    y = current.y
    xi = x[node_index]
    yi = y[node_index]
    n = len(x)
    dzdg = [0.0] * n

    qtan1 = 0.0
    qtan2 = 0.0
    last_state: tuple[float, float, float, float, float, float, float, float] | None = None

    for jo in range(n):
        jp = 0 if jo == n - 1 else jo + 1
        dso = math.hypot(x[jo] - x[jp], y[jo] - y[jp])
        if dso == 0.0:
            continue

        dsio = 1.0 / dso
        apan = apanel[jo]
        rx1 = xi - x[jo]
        ry1 = yi - y[jo]
        rx2 = xi - x[jp]
        ry2 = yi - y[jp]

        sx = (x[jp] - x[jo]) * dsio
        sy = (y[jp] - y[jo]) * dsio
        x1 = sx * rx1 + sy * ry1
        x2 = sx * rx2 + sy * ry2
        yy = sx * ry1 - sy * rx1
        rs1 = rx1 * rx1 + ry1 * ry1
        rs2 = rx2 * rx2 + ry2 * ry2
        sgn = 1.0

        if node_index != jo and rs1 > 0.0:
            g1 = math.log(rs1)
            t1 = math.atan2(sgn * x1, sgn * yy) + (0.5 - 0.5 * sgn) * math.pi
        else:
            g1 = 0.0
            t1 = 0.0

        if node_index != jp and rs2 > 0.0:
            g2 = math.log(rs2)
            t2 = math.atan2(sgn * x2, sgn * yy) + (0.5 - 0.5 * sgn) * math.pi
        else:
            g2 = 0.0
            t2 = 0.0

        last_state = (x1, x2, yy, g1, g2, t1, t2, apan)
        if jo == n - 1:
            break

        dxinv = 1.0 / (x1 - x2)
        psis = 0.5 * x1 * g1 - 0.5 * x2 * g2 + x2 - x1 + yy * (t1 - t2)
        psid = ((x1 + x2) * psis + 0.5 * (rs2 * g2 - rs1 * g1 + x1 * x1 - x2 * x2)) * dxinv

        dzdg[jo] += QOPI * (psis - psid)
        dzdg[jp] += QOPI * (psis + psid)

    if last_state is None:
        raise ValueError("could not evaluate panel influence")

    x1, x2, yy, g1, g2, t1, t2, apan = last_state
    psig = 0.5 * yy * (g1 - g2) + x2 * (t2 - apan) - x1 * (t1 - apan)
    pgam = 0.5 * x1 * g1 - 0.5 * x2 * g2 + x2 - x1 + yy * (t1 - t2)

    dzdg[-1] -= HOPI * psig * te.scs * 0.5
    dzdg[0] += HOPI * psig * te.scs * 0.5
    dzdg[-1] += HOPI * pgam * te.sds * 0.5
    dzdg[0] -= HOPI * pgam * te.sds * 0.5

    qtan1 += current.ny[node_index]
    qtan2 -= current.nx[node_index]
    return dzdg, qtan1, qtan2


def ggcalc(current: CurrentAirfoil) -> UnitVorticitySolution:
    n = len(current.x)
    apanel = apcalc(current)
    te = tecalc(current)

    aij = np.zeros((n + 1, n + 1), dtype=float)
    rhs_u = np.zeros(n + 1, dtype=float)
    rhs_v = np.zeros(n + 1, dtype=float)

    for i in range(n):
        dzdg, _, _ = _psilin_vortex_only_dzdg(current, apanel, i, te)
        aij[i, :n] = dzdg
        aij[i, n] = -1.0
        rhs_u[i] = -current.y[i]
        rhs_v[i] = current.x[i]

    aij[n, 0] = 1.0
    aij[n, n - 1] = 1.0

    from ..solver import _solve_linear_system

    gamu_u = _solve_linear_system(aij, rhs_u)
    gamu_v = _solve_linear_system(aij, rhs_v)
    return UnitVorticitySolution(
        gamu_u=tuple(gamu_u[:n]),
        gamu_v=tuple(gamu_v[:n]),
        psio_u=gamu_u[n],
        psio_v=gamu_v[n],
    )


def cpcalc(q: tuple[float, ...], qinf: float = 1.0, minf: float = 0.0) -> tuple[float, ...]:
    beta = math.sqrt(1.0 - minf * minf)
    bfac = 0.5 * minf * minf / (1.0 + beta)
    cp: list[float] = []
    for value in q:
        cpinc = 1.0 - (value / qinf) ** 2
        cp.append(cpinc / (beta + bfac * cpinc))
    return tuple(cp)


def setexp(ds1: float, smax: float, nn: int) -> tuple[float, ...]:
    sigma = smax / ds1
    nex = nn - 1
    rnex = float(nex)
    rni = 1.0 / rnex

    aaa = rnex * (rnex - 1.0) * (rnex - 2.0) / 6.0
    bbb = rnex * (rnex - 1.0) / 2.0
    ccc = rnex - sigma

    disc = max(0.0, bbb * bbb - 4.0 * aaa * ccc)
    if nex <= 1:
        raise ValueError("nn must be at least 3")
    if nex == 2:
        ratio = -ccc / bbb + 1.0
    else:
        ratio = (-bbb + math.sqrt(disc)) / (2.0 * aaa) + 1.0

    if ratio != 1.0:
        for _ in range(100):
            sigman = (ratio**nex - 1.0) / (ratio - 1.0)
            residual = sigman**rni - sigma**rni
            derivative = rni * sigman**rni * (rnex * ratio ** (nex - 1) - sigman) / (ratio**nex - 1.0)
            dratio = -residual / derivative
            ratio += dratio
            if abs(dratio) < 1.0e-5:
                break

    values = [0.0] * nn
    ds = ds1
    for i in range(1, nn):
        values[i] = values[i - 1] + ds
        ds *= ratio
    return tuple(values)


def _velocity_from_gamma_distribution(
    current: CurrentAirfoil,
    gamma: tuple[float, ...],
    x: float,
    y: float,
    alpha_deg: float,
    qinf: float = 1.0,
) -> tuple[float, float]:
    cache = _panel_influence_cache(current)
    strengths = _panel_strengths(gamma, cache.panel_mask)
    return _velocity_from_strengths(cache, strengths, x, y, alpha_deg=alpha_deg, qinf=qinf)


def xywake(
    current: CurrentAirfoil,
    gamma: tuple[float, ...],
    alpha_deg: float,
    wakelen: float = 1.0,
    nw: int | None = None,
) -> WakeTrajectory:
    if nw is None:
        nw = len(current.x) // 8 + 2

    cache = _panel_influence_cache(current)
    strengths = _panel_strengths(gamma, cache.panel_mask)
    ds1 = 0.5 * ((current.s[1] - current.s[0]) + (current.s[-1] - current.s[-2]))
    snew = setexp(ds1, wakelen * current.chord, nw)

    xte = 0.5 * (current.x[0] + current.x[-1])
    yte = 0.5 * (current.y[0] + current.y[-1])
    sx = 0.5 * (current.yp[-1] - current.yp[0])
    sy = 0.5 * (current.xp[0] - current.xp[-1])
    smod = math.hypot(sx, sy)
    nx = [sx / smod]
    ny = [sy / smod]
    x = [xte - 1.0e-4 * ny[0]]
    y = [yte + 1.0e-4 * nx[0]]
    s = [current.s[-1]]

    ux, uy = _velocity_from_strengths(cache, strengths, x[0], y[0], alpha_deg=alpha_deg)
    umod = math.hypot(ux, uy)
    if umod <= 1.0e-12:
        raise ValueError("wake velocity collapsed at trailing edge")
    nx.append(uy / umod)
    ny.append(-ux / umod)

    for iw in range(1, nw):
        ds = snew[iw] - snew[iw - 1]
        x.append(x[-1] - ds * ny[iw])
        y.append(y[-1] + ds * nx[iw])
        s.append(s[-1] + ds)
        if iw == nw - 1:
            continue
        ux, uy = _velocity_from_strengths(cache, strengths, x[iw], y[iw], alpha_deg=alpha_deg)
        umod = math.hypot(ux, uy)
        nx.append(uy / umod)
        ny.append(-ux / umod)

    return WakeTrajectory(x=tuple(x), y=tuple(y), s=tuple(s), nx=tuple(nx[:nw]), ny=tuple(ny[:nw]))


def qiset(solution: UnitVorticitySolution, alpha_deg: float) -> tuple[tuple[float, ...], tuple[float, ...]]:
    alpha = math.radians(alpha_deg)
    cosa = math.cos(alpha)
    sina = math.sin(alpha)
    qinv = tuple(cosa * qu + sina * qv for qu, qv in zip(solution.gamu_u, solution.gamu_v))
    qinv_a = tuple(-sina * qu + cosa * qv for qu, qv in zip(solution.gamu_u, solution.gamu_v))
    return qinv, qinv_a


def qwcalc(current: CurrentAirfoil, wake: WakeTrajectory, solution: UnitVorticitySolution) -> WakeVelocitySolution:
    qinvu_u = [solution.gamu_u[-1]]
    qinvu_v = [solution.gamu_v[-1]]
    if len(wake.x) > 1:
        cache = _panel_influence_cache(current)
        strengths_u = _panel_strengths(solution.gamu_u, cache.panel_mask)
        strengths_v = _panel_strengths(solution.gamu_v, cache.panel_mask)
        tangential_x = -np.asarray(wake.ny[1:], dtype=float)
        tangential_y = np.asarray(wake.nx[1:], dtype=float)
        ux_u, uy_u = _velocity_from_strengths_batch(cache, strengths_u, wake.x[1:], wake.y[1:], alpha_deg=0.0)
        ux_v, uy_v = _velocity_from_strengths_batch(cache, strengths_v, wake.x[1:], wake.y[1:], alpha_deg=90.0)
        qinvu_u.extend((ux_u * tangential_x + uy_u * tangential_y).tolist())
        qinvu_v.extend((ux_v * tangential_x + uy_v * tangential_y).tolist())
    return WakeVelocitySolution(qinvu_u=tuple(qinvu_u), qinvu_v=tuple(qinvu_v))


def qiset_full(
    solution: UnitVorticitySolution,
    wake_solution: WakeVelocitySolution,
    alpha_deg: float,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    surface_qinv, surface_qinv_a = qiset(solution, alpha_deg)
    alpha = math.radians(alpha_deg)
    cosa = math.cos(alpha)
    sina = math.sin(alpha)
    wake_qinv = tuple(cosa * qu + sina * qv for qu, qv in zip(wake_solution.qinvu_u, wake_solution.qinvu_v))
    wake_qinv_a = tuple(-sina * qu + cosa * qv for qu, qv in zip(wake_solution.qinvu_u, wake_solution.qinvu_v))
    return surface_qinv + wake_qinv, surface_qinv_a + wake_qinv_a


def ibl_arrays(current: CurrentAirfoil, gamma: tuple[float, ...], wake: WakeTrajectory) -> BoundaryLayerArrays:
    ist, sst = stfind(list(gamma), current.s)

    ipan_top = [ist]
    vti_top = [1.0]
    for i in range(ist, -1, -1):
        ipan_top.append(i)
        vti_top.append(1.0)

    ipan_bottom = [ist]
    vti_bottom = [-1.0]
    for i in range(ist + 1, len(current.x)):
        ipan_bottom.append(i)
        vti_bottom.append(-1.0)
    for iw in range(len(wake.x)):
        ipan_bottom.append(len(current.x) + iw)
        vti_bottom.append(-1.0)

    xeps = 1.0e-7 * (current.s[-1] - current.s[0])
    xssi_top = [0.0]
    for idx in ipan_top[1:]:
        xssi_top.append(max(sst - current.s[idx], xeps))

    xssi_bottom = [0.0]
    for idx in ipan_bottom[1 : len(current.x) - ist]:
        xssi_bottom.append(max(current.s[idx] - sst, xeps))
    if len(wake.x) > 0:
        xssi_bottom.append(xssi_bottom[-1])
        for iw in range(1, len(wake.x)):
            dx = math.hypot(wake.x[iw] - wake.x[iw - 1], wake.y[iw] - wake.y[iw - 1])
            xssi_bottom.append(xssi_bottom[-1] + dx)

    return BoundaryLayerArrays(
        ipan_top=tuple(ipan_top),
        ipan_bottom=tuple(ipan_bottom),
        vti_top=tuple(vti_top),
        vti_bottom=tuple(vti_bottom),
        xssi_top=tuple(xssi_top),
        xssi_bottom=tuple(xssi_bottom),
    )


def uicalc(arrays: BoundaryLayerArrays, qinv: tuple[float, ...], qinv_a: tuple[float, ...]) -> BoundaryLayerVelocity:
    uinv_top = [0.0]
    uinv_a_top = [0.0]
    for idx, vti in zip(arrays.ipan_top[1:], arrays.vti_top[1:]):
        uinv_top.append(vti * qinv[idx])
        uinv_a_top.append(vti * qinv_a[idx])

    uinv_bottom = [0.0]
    uinv_a_bottom = [0.0]
    for idx, vti in zip(arrays.ipan_bottom[1:], arrays.vti_bottom[1:]):
        uinv_bottom.append(vti * qinv[idx])
        uinv_a_bottom.append(vti * qinv_a[idx])

    return BoundaryLayerVelocity(
        uinv_top=tuple(uinv_top),
        uinv_bottom=tuple(uinv_bottom),
        uinv_a_top=tuple(uinv_a_top),
        uinv_a_bottom=tuple(uinv_a_bottom),
    )


def clcalc(
    current: CurrentAirfoil,
    gam: tuple[float, ...],
    gam_a: tuple[float, ...],
    alpha_deg: float,
    minf: float = 0.0,
    qinf: float = 1.0,
    xref: float = 0.25,
    yref: float = 0.0,
) -> tuple[float, float, float]:
    sa = math.sin(math.radians(alpha_deg))
    ca = math.cos(math.radians(alpha_deg))
    beta = math.sqrt(1.0 - minf * minf)
    beta_msq = -0.5 / beta if beta != 0.0 else 0.0
    bfac = 0.5 * minf * minf / (1.0 + beta)
    bfac_msq = 0.5 / (1.0 + beta) - bfac / (1.0 + beta) * beta_msq

    cl = 0.0
    cm = 0.0
    cdp = 0.0

    cgi = 1.0 - (gam[0] / qinf) ** 2
    cpg1 = cgi / (beta + bfac * cgi)
    cpg1_msq = -cpg1 / (beta + bfac * cgi) * (beta_msq + bfac_msq * cgi)
    cpi_gam = -2.0 * gam[0] / (qinf * qinf)
    cpc_cpi = (1.0 - bfac * cpg1) / (beta + bfac * cgi)
    cpg1_alf = cpc_cpi * cpi_gam * gam_a[0]

    for i in range(len(gam)):
        ip = 0 if i == len(gam) - 1 else i + 1
        cgi = 1.0 - (gam[ip] / qinf) ** 2
        cpg2 = cgi / (beta + bfac * cgi)
        cpg2_msq = -cpg2 / (beta + bfac * cgi) * (beta_msq + bfac_msq * cgi)

        cpi_gam = -2.0 * gam[ip] / (qinf * qinf)
        cpc_cpi = (1.0 - bfac * cpg2) / (beta + bfac * cgi)
        cpg2_alf = cpc_cpi * cpi_gam * gam_a[ip]

        dx = (current.x[ip] - current.x[i]) * ca + (current.y[ip] - current.y[i]) * sa
        dy = (current.y[ip] - current.y[i]) * ca - (current.x[ip] - current.x[i]) * sa
        dg = cpg2 - cpg1

        ax = (0.5 * (current.x[ip] + current.x[i]) - xref) * ca + (0.5 * (current.y[ip] + current.y[i]) - yref) * sa
        ay = (0.5 * (current.y[ip] + current.y[i]) - yref) * ca - (0.5 * (current.x[ip] + current.x[i]) - xref) * sa
        ag = 0.5 * (cpg2 + cpg1)

        cl += dx * ag
        cdp -= dy * ag
        cm += -dx * (ag * ax + dg * dx / 12.0) - dy * (ag * ay + dg * dy / 12.0)

        cpg1 = cpg2
        cpg1_alf = cpg2_alf
        cpg1_msq = cpg2_msq

    return cl, cm, cdp


def inviscid_operating_point(
    current: CurrentAirfoil,
    solution: UnitVorticitySolution,
    alpha_deg: float,
    mach: float = 0.0,
    qinf: float = 1.0,
) -> InviscidOperatingPoint:
    alpha = math.radians(alpha_deg)
    cosa = math.cos(alpha)
    sina = math.sin(alpha)
    gam = tuple(cosa * gu + sina * gv for gu, gv in zip(solution.gamu_u, solution.gamu_v))
    gam_a = tuple(-sina * gu + cosa * gv for gu, gv in zip(solution.gamu_u, solution.gamu_v))
    cp = cpcalc(gam, qinf=qinf, minf=mach)
    cl, cm, cdp = clcalc(current, gam, gam_a, alpha_deg=alpha_deg, minf=mach, qinf=qinf)
    return InviscidOperatingPoint(alpha_deg=alpha_deg, cl=cl, cm=cm, cdp=cdp, cp=cp, qinv=gam, qinv_a=gam_a)


def stfind(gamma: list[float], s: tuple[float, ...]) -> tuple[int, float]:
    ist = len(gamma) // 2
    for i in range(len(gamma) - 1):
        if gamma[i] >= 0.0 and gamma[i + 1] < 0.0:
            ist = i
            break
    dgam = gamma[ist + 1] - gamma[ist]
    ds = s[ist + 1] - s[ist]
    if gamma[ist] < -gamma[ist + 1]:
        sst = s[ist] - ds * (gamma[ist] / dgam)
    else:
        sst = s[ist + 1] - ds * (gamma[ist + 1] / dgam)
    if sst <= s[ist]:
        sst = s[ist] + 1.0e-7
    if sst >= s[ist + 1]:
        sst = s[ist + 1] - 1.0e-7
    return ist, sst


def iblpan(current: CurrentAirfoil, ist: int, nw: int) -> tuple[list[int], list[int]]:
    n = len(current.x)
    top = [ist]
    for i in range(ist, -1, -1):
        top.append(i)
    bottom = [ist]
    for i in range(ist + 1, n):
        bottom.append(i)
    for iw in range(nw):
        wake_index = n + iw
        bottom.append(wake_index)
    return top, bottom


def xicalc(current: CurrentAirfoil, ist: int, sst: float, nw: int) -> tuple[list[float], list[float]]:
    s = current.s
    xfeps = 1.0e-7
    xeps = xfeps * (s[-1] - s[0])

    top = [0.0]
    for i in range(ist, -1, -1):
        top.append(max(sst - s[i], xeps))

    bottom = [0.0]
    for i in range(ist + 1, len(s)):
        bottom.append(max(s[i] - sst, xeps))

    for _ in range(nw):
        if len(bottom) == 1:
            bottom.append(bottom[-1] + xeps)
        else:
            bottom.append(bottom[-1] + (bottom[-1] - bottom[-2]))
    return top, bottom


def build_inviscid_state(current: CurrentAirfoil, gamma: list[float], sharp: bool = False) -> InviscidState:
    nw = len(current.x) // 8 + 2
    ist, sst = stfind(gamma, current.s)
    ipan_top, ipan_bottom = iblpan(current, ist, nw)
    xssi_top, xssi_bottom = xicalc(current, ist, sst, nw)
    return InviscidState(
        apanel=apcalc(current, sharp=sharp),
        nw=nw,
        ist=ist,
        sst=sst,
        ipan_top=tuple(ipan_top),
        ipan_bottom=tuple(ipan_bottom),
        xssi_top=tuple(xssi_top),
        xssi_bottom=tuple(xssi_bottom),
    )
