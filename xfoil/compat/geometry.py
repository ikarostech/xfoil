from __future__ import annotations

from dataclasses import dataclass
import math

from ..airfoil import Airfoil


@dataclass(frozen=True)
class PanelingParameters:
    npan: int = 160
    cvpar: float = 1.0
    cterat: float = 0.15
    ctrrat: float = 0.2
    xsref1: float = 1.0
    xsref2: float = 1.0
    xpref1: float = 1.0
    xpref2: float = 1.0


@dataclass(frozen=True)
class BufferAirfoil:
    name: str
    x: tuple[float, ...]
    y: tuple[float, ...]


@dataclass(frozen=True)
class CurrentAirfoil:
    name: str
    x: tuple[float, ...]
    y: tuple[float, ...]
    s: tuple[float, ...]
    xp: tuple[float, ...]
    yp: tuple[float, ...]
    sle: float
    xle: float
    yle: float
    xte: float
    yte: float
    chord: float
    nx: tuple[float, ...]
    ny: tuple[float, ...]


def buffer_airfoil(airfoil: Airfoil) -> BufferAirfoil:
    return BufferAirfoil(
        name=airfoil.name,
        x=tuple(point[0] for point in airfoil.coordinates),
        y=tuple(point[1] for point in airfoil.coordinates),
    )


def current_from_airfoil(airfoil: Airfoil, panels: int | None = None) -> CurrentAirfoil:
    source = airfoil.repanel(panels) if panels else airfoil
    if len(source.coordinates) < 20:
        raise ValueError("airfoil geometry must contain at least 20 points")

    ordered = list(reversed(source.coordinates))
    x = [point[0] for point in ordered]
    y = [point[1] for point in ordered]
    s = scalc(x, y)
    xp = segspl(x, s)
    yp = segspl(y, s)
    sle = lefinding(x, xp, y, yp, s)
    xle = seval(sle, x, xp, s)
    yle = seval(sle, y, yp, s)
    xte = 0.5 * (x[0] + x[-1])
    yte = 0.5 * (y[0] + y[-1])
    chord = math.hypot(xte - xle, yte - yle)
    nx, ny = ncalc(x, y, s)
    return CurrentAirfoil(
        name=source.name,
        x=tuple(x),
        y=tuple(y),
        s=tuple(s),
        xp=tuple(xp),
        yp=tuple(yp),
        sle=sle,
        xle=xle,
        yle=yle,
        xte=xte,
        yte=yte,
        chord=chord,
        nx=tuple(nx),
        ny=tuple(ny),
    )


def _trisol(a: list[float], b: list[float], c: list[float], d: list[float]) -> list[float]:
    kk = len(d)
    a = a[:]
    b = b[:]
    c = c[:]
    d = d[:]
    for k in range(1, kk):
        km = k - 1
        c[km] = c[km] / a[km]
        d[km] = d[km] / a[km]
        a[k] = a[k] - b[k] * c[km]
        d[k] = d[k] - b[k] * d[km]
    d[-1] = d[-1] / a[-1]
    for k in range(kk - 2, -1, -1):
        d[k] = d[k] - c[k] * d[k + 1]
    return d


def scalc(x: list[float], y: list[float]) -> list[float]:
    s = [0.0] * len(x)
    for i in range(1, len(x)):
        s[i] = s[i - 1] + math.hypot(x[i] - x[i - 1], y[i] - y[i - 1])
    return s


def splind(x: list[float], s: list[float], xs1: float, xs2: float) -> list[float]:
    n = len(x)
    a = [0.0] * n
    b = [0.0] * n
    c = [0.0] * n
    xs = [0.0] * n

    for i in range(1, n - 1):
        dsm = s[i] - s[i - 1]
        dsp = s[i + 1] - s[i]
        b[i] = dsp
        a[i] = 2.0 * (dsm + dsp)
        c[i] = dsm
        xs[i] = 3.0 * ((x[i + 1] - x[i]) * dsm / dsp + (x[i] - x[i - 1]) * dsp / dsm)

    if xs1 == 999.0:
        a[0] = 2.0
        c[0] = 1.0
        xs[0] = 3.0 * (x[1] - x[0]) / (s[1] - s[0])
    elif xs1 == -999.0:
        a[0] = 1.0
        c[0] = 1.0
        xs[0] = 2.0 * (x[1] - x[0]) / (s[1] - s[0])
    else:
        a[0] = 1.0
        c[0] = 0.0
        xs[0] = xs1

    if xs2 == 999.0:
        b[-1] = 1.0
        a[-1] = 2.0
        xs[-1] = 3.0 * (x[-1] - x[-2]) / (s[-1] - s[-2])
    elif xs2 == -999.0:
        b[-1] = 1.0
        a[-1] = 1.0
        xs[-1] = 2.0 * (x[-1] - x[-2]) / (s[-1] - s[-2])
    else:
        a[-1] = 1.0
        b[-1] = 0.0
        xs[-1] = xs2

    if n == 2 and xs1 == -999.0 and xs2 == -999.0:
        b[-1] = 1.0
        a[-1] = 2.0
        xs[-1] = 3.0 * (x[-1] - x[-2]) / (s[-1] - s[-2])
    return _trisol(a, b, c, xs)


def segspl(x: list[float], s: list[float]) -> list[float]:
    if s[0] == s[1] or s[-1] == s[-2]:
        raise ValueError("endpoint duplication is not supported")

    xs = [0.0] * len(x)
    start = 0
    for iseg in range(1, len(x) - 2):
        if s[iseg] == s[iseg + 1]:
            end = iseg + 1
            xs[start:end] = splind(x[start:end], s[start:end], -999.0, -999.0)
            start = iseg + 1
    xs[start:] = splind(x[start:], s[start:], -999.0, -999.0)
    return xs


def _interval_index(ss: float, s: list[float]) -> int:
    ilow = 0
    ihigh = len(s) - 1
    while ihigh - ilow > 1:
        imid = (ihigh + ilow) // 2
        if ss < s[imid]:
            ihigh = imid
        else:
            ilow = imid
    return ihigh


def seval(ss: float, x: list[float], xs: list[float], s: list[float]) -> float:
    i = _interval_index(ss, s)
    ds = s[i] - s[i - 1]
    t = (ss - s[i - 1]) / ds
    cx1 = ds * xs[i - 1] - x[i] + x[i - 1]
    cx2 = ds * xs[i] - x[i] + x[i - 1]
    return t * x[i] + (1.0 - t) * x[i - 1] + (t - t * t) * ((1.0 - t) * cx1 - t * cx2)


def deval(ss: float, x: list[float], xs: list[float], s: list[float]) -> float:
    i = _interval_index(ss, s)
    ds = s[i] - s[i - 1]
    t = (ss - s[i - 1]) / ds
    cx1 = ds * xs[i - 1] - x[i] + x[i - 1]
    cx2 = ds * xs[i] - x[i] + x[i - 1]
    value = x[i] - x[i - 1] + (1.0 - 4.0 * t + 3.0 * t * t) * cx1 + t * (3.0 * t - 2.0) * cx2
    return value / ds


def d2val(ss: float, x: list[float], xs: list[float], s: list[float]) -> float:
    i = _interval_index(ss, s)
    ds = s[i] - s[i - 1]
    t = (ss - s[i - 1]) / ds
    cx1 = ds * xs[i - 1] - x[i] + x[i - 1]
    cx2 = ds * xs[i] - x[i] + x[i - 1]
    value = (6.0 * t - 4.0) * cx1 + (6.0 * t - 2.0) * cx2
    return value / (ds * ds)


def curv(ss: float, x: list[float], xp: list[float], y: list[float], yp: list[float], s: list[float]) -> float:
    i = _interval_index(ss, s)
    ds = s[i] - s[i - 1]
    t = (ss - s[i - 1]) / ds

    cx1 = ds * xp[i - 1] - x[i] + x[i - 1]
    cx2 = ds * xp[i] - x[i] + x[i - 1]
    xd = x[i] - x[i - 1] + (1.0 - 4.0 * t + 3.0 * t * t) * cx1 + t * (3.0 * t - 2.0) * cx2
    xdd = (6.0 * t - 4.0) * cx1 + (6.0 * t - 2.0) * cx2

    cy1 = ds * yp[i - 1] - y[i] + y[i - 1]
    cy2 = ds * yp[i] - y[i] + y[i - 1]
    yd = y[i] - y[i - 1] + (1.0 - 4.0 * t + 3.0 * t * t) * cy1 + t * (3.0 * t - 2.0) * cy2
    ydd = (6.0 * t - 4.0) * cy1 + (6.0 * t - 2.0) * cy2

    sd = math.sqrt(xd * xd + yd * yd)
    sd = max(sd, 0.001 * ds)
    return (xd * ydd - yd * xdd) / (sd**3)


def lefinding(x: list[float], xp: list[float], y: list[float], yp: list[float], s: list[float]) -> float:
    dseps = (s[-1] - s[0]) * 1.0e-5
    xte = 0.5 * (x[0] + x[-1])
    yte = 0.5 * (y[0] + y[-1])

    i_guess = len(s) - 3
    for i in range(2, len(s) - 2):
        dxte = x[i] - xte
        dyte = y[i] - yte
        dx = x[i + 1] - x[i]
        dy = y[i + 1] - y[i]
        if dxte * dx + dyte * dy < 0.0:
            i_guess = i
            break
    sle = s[i_guess]

    if s[i_guess] == s[i_guess - 1]:
        return sle

    for _ in range(50):
        xle = seval(sle, x, xp, s)
        yle = seval(sle, y, yp, s)
        dxds = deval(sle, x, xp, s)
        dyds = deval(sle, y, yp, s)
        dxdd = d2val(sle, x, xp, s)
        dydd = d2val(sle, y, yp, s)

        xchord = xle - xte
        ychord = yle - yte
        res = xchord * dxds + ychord * dyds
        ress = dxds * dxds + dyds * dyds + xchord * dxdd + ychord * dydd
        dsle = -res / ress
        limit = 0.02 * abs(xchord + ychord)
        dsle = max(dsle, -limit)
        dsle = min(dsle, limit)
        sle = sle + dsle
        if abs(dsle) < dseps:
            return sle
    return s[i_guess]


def ncalc(x: list[float], y: list[float], s: list[float]) -> tuple[list[float], list[float]]:
    xn = segspl(x, s)
    yn = segspl(y, s)
    for i in range(len(x)):
        sx = yn[i]
        sy = -xn[i]
        smod = math.hypot(sx, sy)
        xn[i] = sx / smod
        yn[i] = sy / smod
    for i in range(len(x) - 1):
        if s[i] == s[i + 1]:
            sx = 0.5 * (xn[i] + xn[i + 1])
            sy = 0.5 * (yn[i] + yn[i + 1])
            smod = math.hypot(sx, sy)
            xn[i] = sx / smod
            yn[i] = sy / smod
            xn[i + 1] = sx / smod
            yn[i + 1] = sy / smod
    return xn, yn


def naca4_buffer(code: str, nside: int = 120) -> BufferAirfoil:
    if len(code) != 4 or not code.isdigit():
        raise ValueError("NACA code must be 4 digits")
    n4, n3, n2, n1 = map(int, code)
    m = n4 / 100.0
    p = n3 / 10.0
    t = (10 * n2 + n1) / 100.0
    an = 1.5
    anp = an + 1.0

    xx = [0.0] * nside
    yt = [0.0] * nside
    yc = [0.0] * nside

    for i in range(nside):
        frac = i / float(nside - 1)
        if i == nside - 1:
            xx[i] = 1.0
        else:
            xx[i] = 1.0 - anp * frac * (1.0 - frac) ** an - (1.0 - frac) ** anp
        yt[i] = (
            0.29690 * math.sqrt(xx[i])
            - 0.12600 * xx[i]
            - 0.35160 * xx[i] ** 2
            + 0.28430 * xx[i] ** 3
            - 0.10150 * xx[i] ** 4
        ) * t / 0.20
        if xx[i] < p:
            yc[i] = m / (p**2) * (2.0 * p * xx[i] - xx[i] ** 2)
        else:
            yc[i] = m / ((1.0 - p) ** 2) * ((1.0 - 2.0 * p) + 2.0 * p * xx[i] - xx[i] ** 2)

    xb: list[float] = []
    yb: list[float] = []
    for i in range(nside - 1, -1, -1):
        xb.append(xx[i])
        yb.append(yc[i] + yt[i])
    for i in range(1, nside):
        xb.append(xx[i])
        yb.append(yc[i] - yt[i])
    return BufferAirfoil(name=f"NACA {code}", x=tuple(xb), y=tuple(yb))


def pangen(buffer_airfoil: BufferAirfoil, parameters: PanelingParameters = PanelingParameters()) -> CurrentAirfoil:
    xb = list(buffer_airfoil.x)
    yb = list(buffer_airfoil.y)
    nb = len(xb)
    n = parameters.npan

    sb = scalc(xb, yb)
    xbp = segspl(xb, sb)
    ybp = segspl(yb, sb)
    sbref = 0.5 * (sb[-1] - sb[0])

    w5 = [abs(curv(sb[i], xb, xbp, yb, ybp, sb)) * sbref for i in range(nb)]
    sble = lefinding(xb, xbp, yb, ybp, sb)
    cvle = abs(curv(sble, xb, xbp, yb, ybp, sb)) * sbref

    ible = -1
    for i in range(nb - 1):
        if sble == sb[i] and sble == sb[i + 1]:
            ible = i
            break

    xble = seval(sble, xb, xbp, sb)
    yble = seval(sble, yb, ybp, sb)
    xbte = 0.5 * (xb[0] + xb[-1])
    ybte = 0.5 * (yb[0] + yb[-1])
    chbsq = (xbte - xble) ** 2 + (ybte - yble) ** 2

    nk = 3
    cvsum = 0.0
    for k in range(-nk, nk + 1):
        frac = float(k) / float(nk)
        sbk = sble + frac * sbref / max(cvle, 20.0)
        cvsum += abs(curv(sbk, xb, xbp, yb, ybp, sb)) * sbref
    cvavg = cvsum / float(2 * nk + 1)
    if ible != -1:
        cvavg = 10.0

    cc = 6.0 * parameters.cvpar
    cvte = cvavg * parameters.cterat
    w5[0] = cvte
    w5[-1] = cvte

    smool = max(1.0 / max(cvavg, 20.0), 0.25 / float(parameters.npan // 2))
    smoosq = (smool * sbref) ** 2

    w1 = [0.0] * nb
    w2 = [0.0] * nb
    w3 = [0.0] * nb
    w2[0] = 1.0
    w3[0] = 0.0
    for i in range(1, nb - 1):
        dsm = sb[i] - sb[i - 1]
        dsp = sb[i + 1] - sb[i]
        dso = 0.5 * (sb[i + 1] - sb[i - 1])
        if dsm == 0.0 or dsp == 0.0:
            w1[i] = 0.0
            w2[i] = 1.0
            w3[i] = 0.0
        else:
            w1[i] = smoosq * (-1.0 / dsm) / dso
            w2[i] = smoosq * (1.0 / dsp + 1.0 / dsm) / dso + 1.0
            w3[i] = smoosq * (-1.0 / dsp) / dso
    w1[-1] = 0.0
    w2[-1] = 1.0

    for i in range(1, nb - 1):
        if sb[i] == sble or i == ible or i == ible + 1:
            w1[i] = 0.0
            w2[i] = 1.0
            w3[i] = 0.0
            w5[i] = cvle
        elif sb[i - 1] < sble and sb[i] > sble:
            dsm = sb[i - 1] - sb[i - 2]
            dsp = sble - sb[i - 1]
            dso = 0.5 * (sble - sb[i - 2])
            w1[i - 1] = smoosq * (-1.0 / dsm) / dso
            w2[i - 1] = smoosq * (1.0 / dsp + 1.0 / dsm) / dso + 1.0
            w3[i - 1] = 0.0
            w5[i - 1] = w5[i - 1] + smoosq * cvle / (dsp * dso)

            dsm = sb[i] - sble
            dsp = sb[i + 1] - sb[i]
            dso = 0.5 * (sb[i + 1] - sble)
            w1[i] = 0.0
            w2[i] = smoosq * (1.0 / dsp + 1.0 / dsm) / dso + 1.0
            w3[i] = smoosq * (-1.0 / dsp) / dso
            w5[i] = w5[i] + smoosq * cvle / (dsm * dso)
            break

    for i in range(1, nb - 1):
        xoc = ((xb[i] - xble) * (xbte - xble) + (yb[i] - yble) * (ybte - yble)) / chbsq
        if sb[i] < sble:
            if parameters.xsref1 < xoc < parameters.xsref2:
                w1[i] = 0.0
                w2[i] = 1.0
                w3[i] = 0.0
                w5[i] = cvle * parameters.ctrrat
        else:
            if parameters.xpref1 < xoc < parameters.xpref2:
                w1[i] = 0.0
                w2[i] = 1.0
                w3[i] = 0.0
                w5[i] = cvle * parameters.ctrrat

    if ible == -1:
        w5 = _trisol(w2, w1, w3, w5)
    else:
        left = _trisol(w2[: ible + 1], w1[: ible + 1], w3[: ible + 1], w5[: ible + 1])
        right = _trisol(w2[ible + 1 :], w1[ible + 1 :], w3[ible + 1 :], w5[ible + 1 :])
        w5 = left + right

    cvmax = max(abs(value) for value in w5)
    w5 = [value / cvmax for value in w5]
    w6 = segspl(w5, sb)

    ipfac = 5
    nn = ipfac * (n - 1) + 1
    rdste = 0.667
    rtf = (rdste - 1.0) * 2.0 + 1.0

    snew = [0.0] * nn
    if ible == -1:
        dsavg = (sb[-1] - sb[0]) / (float(nn - 3) + 2.0 * rtf)
        snew[0] = sb[0]
        for i in range(1, nn - 1):
            snew[i] = sb[0] + dsavg * (float(i - 1) + rtf)
        snew[-1] = sb[-1]
    else:
        raise NotImplementedError("sharp leading-edge paneling is not yet implemented")

    for _ in range(20):
        cv1 = seval(snew[0], w5, w6, sb)
        cv2 = seval(snew[1], w5, w6, sb)
        cvs1 = deval(snew[0], w5, w6, sb)
        cvs2 = deval(snew[1], w5, w6, sb)
        cavm = math.sqrt(cv1 * cv1 + cv2 * cv2)
        if cavm == 0.0:
            cavm_s1 = 0.0
            cavm_s2 = 0.0
        else:
            cavm_s1 = cvs1 * cv1 / cavm
            cavm_s2 = cvs2 * cv2 / cavm

        tw1 = [0.0] * nn
        tw2 = [0.0] * nn
        tw3 = [0.0] * nn
        tw4 = [0.0] * nn

        for i in range(1, nn - 1):
            dsm = snew[i] - snew[i - 1]
            dsp = snew[i] - snew[i + 1]
            cv3 = seval(snew[i + 1], w5, w6, sb)
            cvs3 = deval(snew[i + 1], w5, w6, sb)
            cavp = math.sqrt(cv3 * cv3 + cv2 * cv2)
            if cavp == 0.0:
                cavp_s2 = 0.0
                cavp_s3 = 0.0
            else:
                cavp_s2 = cvs2 * cv2 / cavp
                cavp_s3 = cvs3 * cv3 / cavp
            fm = cc * cavm + 1.0
            fp = cc * cavp + 1.0
            rez = dsp * fp + dsm * fm
            tw1[i] = -fm + cc * dsm * cavm_s1
            tw2[i] = fp + fm + cc * (dsp * cavp_s2 + dsm * cavm_s2)
            tw3[i] = -fp + cc * dsp * cavp_s3
            tw4[i] = -rez
            cv1 = cv2
            cv2 = cv3
            cvs1 = cvs2
            cvs2 = cvs3
            cavm = cavp
            cavm_s1 = cavp_s2
            cavm_s2 = cavp_s3

        tw2[0] = 1.0
        tw3[0] = 0.0
        tw4[0] = 0.0
        tw1[-1] = 0.0
        tw2[-1] = 1.0
        tw4[-1] = 0.0

        if rtf != 1.0:
            i = 1
            tw4[i] = -((snew[i] - snew[i - 1]) + rtf * (snew[i] - snew[i + 1]))
            tw1[i] = -1.0
            tw2[i] = 1.0 + rtf
            tw3[i] = -rtf

            i = nn - 2
            tw4[i] = -((snew[i] - snew[i + 1]) + rtf * (snew[i] - snew[i - 1]))
            tw3[i] = -1.0
            tw2[i] = 1.0 + rtf
            tw1[i] = -rtf

        delta = _trisol(tw2, tw1, tw3, tw4)
        rlx = 1.0
        dmax = 0.0
        for i in range(nn - 1):
            ds = snew[i + 1] - snew[i]
            dds = delta[i + 1] - delta[i]
            dsrat = 1.0 + rlx * dds / ds
            if dsrat > 4.0:
                rlx = (4.0 - 1.0) * ds / dds
            if dsrat < 0.2:
                rlx = (0.2 - 1.0) * ds / dds
            dmax = max(abs(delta[i]), dmax)
        for i in range(1, nn - 1):
            snew[i] = snew[i] + rlx * delta[i]
        if abs(dmax) < 1.0e-3:
            break

    x = [0.0] * n
    y = [0.0] * n
    s = [0.0] * n
    for i in range(n):
        ind = ipfac * i
        s[i] = snew[ind]
        x[i] = seval(snew[ind], xb, xbp, sb)
        y[i] = seval(snew[ind], yb, ybp, sb)

    s = scalc(x, y)
    xp = segspl(x, s)
    yp = segspl(y, s)
    sle = lefinding(x, xp, y, yp, s)
    xle = seval(sle, x, xp, s)
    yle = seval(sle, y, yp, s)
    xte = 0.5 * (x[0] + x[-1])
    yte = 0.5 * (y[0] + y[-1])
    chord = math.hypot(xte - xle, yte - yle)
    nx, ny = ncalc(x, y, s)
    return CurrentAirfoil(
        name=buffer_airfoil.name,
        x=tuple(x),
        y=tuple(y),
        s=tuple(s),
        xp=tuple(xp),
        yp=tuple(yp),
        sle=sle,
        xle=xle,
        yle=yle,
        xte=xte,
        yte=yte,
        chord=chord,
        nx=tuple(nx),
        ny=tuple(ny),
    )
