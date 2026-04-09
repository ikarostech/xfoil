from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class XFoilDimensions:
    iqx: int = 360
    ipx: int = 5
    isx: int = 2

    @property
    def iwx(self) -> int:
        return self.iqx // 8 + 2

    @property
    def ibx(self) -> int:
        return 4 * self.iqx

    @property
    def izx(self) -> int:
        return self.iqx + self.iwx

    @property
    def ivx(self) -> int:
        return self.iqx // 2 + self.iwx + 50

    @property
    def nax(self) -> int:
        return 800

    @property
    def npx(self) -> int:
        return 12

    @property
    def nfx(self) -> int:
        return 128

    @property
    def ntx(self) -> int:
        return 2 * self.ibx


@dataclass
class GeometryState:
    x: list[float]
    y: list[float]
    xp: list[float]
    yp: list[float]
    s: list[float]
    gamma: list[float]
    sigma: list[float]
    nx: list[float]
    ny: list[float]

    @classmethod
    def allocate(cls, dimensions: XFoilDimensions) -> "GeometryState":
        return cls(
            x=[0.0] * dimensions.izx,
            y=[0.0] * dimensions.izx,
            xp=[0.0] * dimensions.izx,
            yp=[0.0] * dimensions.izx,
            s=[0.0] * dimensions.izx,
            gamma=[0.0] * dimensions.iqx,
            sigma=[0.0] * dimensions.izx,
            nx=[0.0] * dimensions.izx,
            ny=[0.0] * dimensions.izx,
        )


@dataclass
class BoundaryLayerSideState:
    xssi: list[float]
    uedg: list[float]
    uinv: list[float]
    mass: list[float]
    thet: list[float]
    dstr: list[float]
    ctau: list[float]
    delt: list[float]
    tstr: list[float]
    tau: list[float]
    dis: list[float]
    ctq: list[float]
    vti: list[float]

    @classmethod
    def allocate(cls, dimensions: XFoilDimensions) -> "BoundaryLayerSideState":
        return cls(
            xssi=[0.0] * dimensions.ivx,
            uedg=[0.0] * dimensions.ivx,
            uinv=[0.0] * dimensions.ivx,
            mass=[0.0] * dimensions.ivx,
            thet=[0.0] * dimensions.ivx,
            dstr=[0.0] * dimensions.ivx,
            ctau=[0.0] * dimensions.ivx,
            delt=[0.0] * dimensions.ivx,
            tstr=[0.0] * dimensions.ivx,
            tau=[0.0] * dimensions.ivx,
            dis=[0.0] * dimensions.ivx,
            ctq=[0.0] * dimensions.ivx,
            vti=[0.0] * dimensions.ivx,
        )


@dataclass
class BoundaryLayerState:
    lower: BoundaryLayerSideState
    upper: BoundaryLayerSideState
    reynolds: float = 0.0
    mach: float = 0.0
    n_crit: float = 9.0

    @classmethod
    def allocate(cls, dimensions: XFoilDimensions) -> "BoundaryLayerState":
        return cls(
            lower=BoundaryLayerSideState.allocate(dimensions),
            upper=BoundaryLayerSideState.allocate(dimensions),
        )


@dataclass
class PolarState:
    alpha: list[float]
    cl: list[float]
    cd: list[float]
    cm: list[float]

    @classmethod
    def allocate(cls, dimensions: XFoilDimensions) -> "PolarState":
        return cls(
            alpha=[0.0] * dimensions.nax,
            cl=[0.0] * dimensions.nax,
            cd=[0.0] * dimensions.nax,
            cm=[0.0] * dimensions.nax,
        )


@dataclass
class XFoilState:
    dimensions: XFoilDimensions = field(default_factory=XFoilDimensions)
    geometry: GeometryState = field(init=False)
    boundary_layer: BoundaryLayerState = field(init=False)
    polars: PolarState = field(init=False)

    def __post_init__(self) -> None:
        self.geometry = GeometryState.allocate(self.dimensions)
        self.boundary_layer = BoundaryLayerState.allocate(self.dimensions)
        self.polars = PolarState.allocate(self.dimensions)
