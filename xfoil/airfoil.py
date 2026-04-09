from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path


Point = tuple[float, float]


def _signed_area(points: list[Point]) -> float:
    total = 0.0
    for index, (x0, y0) in enumerate(points):
        x1, y1 = points[(index + 1) % len(points)]
        total += x0 * y1 - x1 * y0
    return 0.5 * total


def _strip_duplicate_neighbors(points: list[Point], tolerance: float = 1e-12) -> list[Point]:
    cleaned: list[Point] = []
    for point in points:
        if not cleaned:
            cleaned.append(point)
            continue
        if abs(point[0] - cleaned[-1][0]) > tolerance or abs(point[1] - cleaned[-1][1]) > tolerance:
            cleaned.append(point)
    if len(cleaned) > 1:
        first = cleaned[0]
        last = cleaned[-1]
        if abs(first[0] - last[0]) < tolerance and abs(first[1] - last[1]) < tolerance:
            cleaned.pop()
    return cleaned


def _interp_surface(points: list[Point], x_targets: list[float]) -> list[Point]:
    ordered = sorted(points, key=lambda item: item[0])
    result: list[Point] = []
    for x_target in x_targets:
        if x_target <= ordered[0][0]:
            result.append((x_target, ordered[0][1]))
            continue
        if x_target >= ordered[-1][0]:
            result.append((x_target, ordered[-1][1]))
            continue

        xa, ya = ordered[0]
        xb, yb = ordered[1]
        for left, right in zip(ordered, ordered[1:]):
            if left[0] <= x_target <= right[0]:
                xa, ya = left
                xb, yb = right
                break
        if abs(xb - xa) < 1e-12:
            result.append((x_target, 0.5 * (ya + yb)))
            continue
        fraction = (x_target - xa) / (xb - xa)
        result.append((x_target, ya + fraction * (yb - ya)))
    return result


def _mean_y(points: list[Point]) -> float:
    return sum(point[1] for point in points) / len(points)


@dataclass(frozen=True)
class Airfoil:
    name: str
    coordinates: tuple[Point, ...]

    def __post_init__(self) -> None:
        points = _strip_duplicate_neighbors(list(self.coordinates))
        if len(points) < 8:
            raise ValueError("an airfoil requires at least eight unique points")

        min_x = min(point[0] for point in points)
        max_x = max(point[0] for point in points)
        chord = max_x - min_x
        if chord <= 0.0:
            raise ValueError("invalid airfoil chord")

        trailing_edge_candidates = [point for point in points if abs(point[0] - max_x) <= chord * 1e-6]
        te_center = sum(point[1] for point in trailing_edge_candidates) / max(1, len(trailing_edge_candidates))

        normalized = [((x - min_x) / chord, (y - te_center) / chord) for x, y in points]
        if _signed_area(normalized) > 0.0:
            normalized.reverse()
        object.__setattr__(self, "coordinates", tuple(normalized))

    @classmethod
    def from_dat(cls, path: str | Path, panels: int | None = 80) -> "Airfoil":
        file_path = Path(path)
        text = file_path.read_text(encoding="utf-8")
        rows = [line.strip() for line in text.splitlines() if line.strip()]
        if len(rows) < 3:
            raise ValueError(f"{path} does not look like an airfoil coordinate file")

        name = rows[0]
        points: list[Point] = []
        for row in rows[1:]:
            pieces = row.replace(",", " ").split()
            if len(pieces) < 2:
                continue
            try:
                points.append((float(pieces[0]), float(pieces[1])))
            except ValueError:
                continue

        airfoil = cls(name=name, coordinates=tuple(points))
        return airfoil.repanel(panels) if panels else airfoil

    @classmethod
    def naca4(cls, code: str, panels: int = 80) -> "Airfoil":
        if len(code) != 4 or not code.isdigit():
            raise ValueError("NACA code must be a 4-digit string such as '2412'")

        m = int(code[0]) / 100.0
        p = int(code[1]) / 10.0
        t = int(code[2:]) / 100.0
        surface_points = max(12, panels // 2)

        beta_values = [index * math.pi / (surface_points - 1) for index in range(surface_points)]
        x_values = [0.5 * (1.0 - math.cos(beta)) for beta in beta_values]

        upper: list[Point] = []
        lower: list[Point] = []
        for x in x_values:
            yt = 5.0 * t * (
                0.2969 * math.sqrt(max(x, 0.0))
                - 0.1260 * x
                - 0.3516 * x * x
                + 0.2843 * x * x * x
                - 0.1015 * x * x * x * x
            )

            if p == 0.0:
                yc = 0.0
                dyc_dx = 0.0
            elif x < p:
                yc = m / (p * p) * (2.0 * p * x - x * x)
                dyc_dx = 2.0 * m / (p * p) * (p - x)
            else:
                yc = m / ((1.0 - p) * (1.0 - p)) * ((1.0 - 2.0 * p) + 2.0 * p * x - x * x)
                dyc_dx = 2.0 * m / ((1.0 - p) * (1.0 - p)) * (p - x)

            theta = math.atan(dyc_dx)
            xu = x - yt * math.sin(theta)
            yu = yc + yt * math.cos(theta)
            xl = x + yt * math.sin(theta)
            yl = yc - yt * math.cos(theta)
            upper.append((xu, yu))
            lower.append((xl, yl))

        coordinates = list(reversed(upper)) + lower[1:]
        return cls(name=f"NACA {code}", coordinates=tuple(coordinates)).repanel(panels)

    def repanel(self, panels: int = 80) -> "Airfoil":
        if panels < 20 or panels % 2 != 0:
            raise ValueError("panel count must be an even integer >= 20")

        points = list(self.coordinates)
        le_index = min(range(len(points)), key=lambda index: points[index][0])
        upper = points[: le_index + 1]
        lower = points[le_index:]
        if len(upper) < 2 or len(lower) < 2:
            raise ValueError("could not split airfoil surfaces")

        per_side = panels // 2 + 1
        beta_values = [index * math.pi / (per_side - 1) for index in range(per_side)]
        x_upper = [0.5 * (1.0 + math.cos(beta)) for beta in beta_values]
        x_lower = [0.5 * (1.0 - math.cos(beta)) for beta in beta_values]

        upper_interp = _interp_surface(upper, x_upper)
        lower_interp = _interp_surface(lower, x_lower)
        coordinates = upper_interp + lower_interp[1:]
        return Airfoil(name=self.name, coordinates=tuple(coordinates))

    @property
    def chord(self) -> float:
        return 1.0

    def upper_lower_surfaces(self) -> tuple[list[Point], list[Point]]:
        points = list(self.coordinates)
        le_index = min(range(len(points)), key=lambda index: points[index][0])
        first = points[: le_index + 1]
        second = points[le_index:]
        if _mean_y(first) >= _mean_y(second):
            upper, lower = first, second
        else:
            upper, lower = second, first
        return upper, lower

    def thickness_ratio(self, stations: int = 200) -> float:
        upper, lower = self.upper_lower_surfaces()
        x_values = [index / (stations - 1) for index in range(stations)]
        upper_values = _interp_surface(upper, x_values)
        lower_values = _interp_surface(lower, x_values)
        return max(yu - yl for (_, yu), (_, yl) in zip(upper_values, lower_values))

    def camber_line(self, stations: int = 200) -> list[Point]:
        upper, lower = self.upper_lower_surfaces()
        x_values = [index / (stations - 1) for index in range(stations)]
        upper_values = _interp_surface(upper, x_values)
        lower_values = _interp_surface(lower, x_values)
        return [(x, 0.5 * (yu + yl)) for (x, yu), (_, yl) in zip(upper_values, lower_values)]

    def surface_length(self) -> float:
        total = 0.0
        points = list(self.coordinates)
        for (x0, y0), (x1, y1) in zip(points, points[1:]):
            total += math.hypot(x1 - x0, y1 - y0)
        return total
