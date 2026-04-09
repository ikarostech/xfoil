from __future__ import annotations

from dataclasses import asdict, dataclass
import re


@dataclass(frozen=True)
class PolarPoint:
    alpha: float
    cl: float
    cd: float
    cdp: float
    cm: float
    top_xtr: float
    bot_xtr: float


@dataclass(frozen=True)
class PolarData:
    name: str
    mach: float
    reynolds: float
    ncrit: float
    points: tuple[PolarPoint, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "mach": self.mach,
            "reynolds": self.reynolds,
            "ncrit": self.ncrit,
            "points": [asdict(point) for point in self.points],
        }


@dataclass(frozen=True)
class OperPoint:
    alpha: float
    cl: float
    cm: float
    cd: float
    cdf: float
    cdp: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class CpSample:
    x: float
    cp: float


@dataclass(frozen=True)
class CpData:
    points: tuple[CpSample, ...]

    def to_dict(self) -> dict[str, object]:
        return {"points": [asdict(point) for point in self.points]}


@dataclass(frozen=True)
class BoundaryLayerSample:
    s: float
    x: float
    y: float
    ue: float
    dstar: float
    theta: float
    cf: float
    h: float


@dataclass(frozen=True)
class BoundaryLayerData:
    points: tuple[BoundaryLayerSample, ...]

    def to_dict(self) -> dict[str, object]:
        return {"points": [asdict(point) for point in self.points]}


_POLAR_HEADER_RE = re.compile(r"Calculated polar for:\s*(.+?)\s*$", re.MULTILINE)
_POLAR_META_RE = re.compile(r"Mach =\s*([0-9.]+)\s+Re =\s*([0-9.]+)\s*e\s*([0-9+-]+)\s+Ncrit =\s*([0-9.]+)")
_POLAR_ROW_RE = re.compile(
    r"^\s*([-+]?\d+\.\d+)\s+([-+]?\d+\.\d+)\s+([-+]?\d+\.\d+)\s+([-+]?\d+\.\d+)\s+([-+]?\d+\.\d+)\s+([-+]?\d+\.\d+)\s+([-+]?\d+\.\d+)\s*$",
    re.MULTILINE,
)
_OPER_POINT_RE = re.compile(
    r"a =\s*([-0-9.]+)\s+CL =\s*([-0-9.]+)\s+.*?Cm =\s*([-0-9.]+)\s+CD =\s*([-0-9.]+)\s+=>\s+CDf =\s*([-0-9.]+)\s+CDp =\s*([-0-9.]+)",
    re.DOTALL,
)
_CP_ROW_RE = re.compile(r"^\s*([-+]?\d+\.\d+)\s+([-+]?\d+\.\d+)\s*$", re.MULTILINE)
_BL_ROW_RE = re.compile(
    r"^\s*([-+]?\d+\.\d+)\s+([-+]?\d+\.\d+)\s+([-+]?\d+\.\d+)\s+([-+]?\d+\.\d+)\s+([-+]?\d+\.\d+)\s+([-+]?\d+\.\d+)\s+([-+]?\d+\.\d+)\s+([-+]?\d+\.\d+)\s*$",
    re.MULTILINE,
)


def parse_polar_text(text: str) -> PolarData:
    header_match = _POLAR_HEADER_RE.search(text)
    if not header_match:
        raise ValueError("could not locate polar header")
    meta_match = _POLAR_META_RE.search(text)
    if not meta_match:
        raise ValueError("could not locate polar metadata")

    name = header_match.group(1).strip()
    mach = float(meta_match.group(1))
    reynolds = float(meta_match.group(2)) * (10 ** int(meta_match.group(3)))
    ncrit = float(meta_match.group(4))

    points = tuple(
        PolarPoint(
            alpha=float(match.group(1)),
            cl=float(match.group(2)),
            cd=float(match.group(3)),
            cdp=float(match.group(4)),
            cm=float(match.group(5)),
            top_xtr=float(match.group(6)),
            bot_xtr=float(match.group(7)),
        )
        for match in _POLAR_ROW_RE.finditer(text)
    )
    if not points:
        raise ValueError("could not locate polar rows")

    return PolarData(name=name, mach=mach, reynolds=reynolds, ncrit=ncrit, points=points)


def parse_last_oper_point(stdout: str) -> OperPoint:
    matches = list(_OPER_POINT_RE.finditer(stdout))
    if not matches:
        raise ValueError("could not locate OPER point summary")
    match = matches[-1]
    return OperPoint(
        alpha=float(match.group(1)),
        cl=float(match.group(2)),
        cm=float(match.group(3)),
        cd=float(match.group(4)),
        cdf=float(match.group(5)),
        cdp=float(match.group(6)),
    )


def parse_cp_text(text: str) -> CpData:
    points = tuple(CpSample(x=float(match.group(1)), cp=float(match.group(2))) for match in _CP_ROW_RE.finditer(text))
    if not points:
        raise ValueError("could not locate Cp rows")
    return CpData(points=points)


def parse_bl_dump_text(text: str) -> BoundaryLayerData:
    points = tuple(
        BoundaryLayerSample(
            s=float(match.group(1)),
            x=float(match.group(2)),
            y=float(match.group(3)),
            ue=float(match.group(4)),
            dstar=float(match.group(5)),
            theta=float(match.group(6)),
            cf=float(match.group(7)),
            h=float(match.group(8)),
        )
        for match in _BL_ROW_RE.finditer(text)
    )
    if not points:
        raise ValueError("could not locate BL dump rows")
    return BoundaryLayerData(points=points)
