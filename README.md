# python-xfoil

`python-xfoil` is a pure Python XFOIL port. The repository now contains:

- the pure Python runtime solver under `xfoil/`
- translated geometry, inviscid, and viscous support modules under `xfoil/compat/`
- the vendored upstream Fortran XFOIL sources under `vendor/` for reference and regression only

The analysis path exposed by the package and CLI no longer depends on building or running the Fortran executable.

## Licensing

Upstream XFOIL is GPL-licensed, and this repository vendors that upstream code for reference and regression. The overall project should therefore be treated as `GPL-2.0-or-later`.

## Current Python capabilities

The pure Python layer implements:

- NACA 4-digit airfoil generation
- Airfoil `.dat` loading
- upstream-style panel redistribution
- linear-vorticity inviscid surface solution
- wake construction
- `Cp`, `CL`, `CDp`, and `Cm` evaluation
- Polar sweeps over angle of attack
- boundary-layer profile and skin-friction drag estimation

## Port status

Completed in Python:

- geometry normalization, `.dat` loading, NACA generation, and panel redistribution
- inviscid solve, wake build, and operating-point evaluation
- alpha sweeps, `Cp` dump output, and boundary-layer dump output
- Reynolds-number-based boundary-layer and drag estimation
- Python API and CLI workflows without a Fortran runtime

Reference-only components:

- vendored upstream XFOIL source tree
- vendor harness utilities and regression fixtures

Migration notes are in `docs/full-port-roadmap.md` and `docs/fortran-module-map.md`.

## Install

```bash
python3 -m pip install -e .
```

## CLI examples

Single analysis point:

```bash
python3 -m xfoil analyze --naca 2412 --alpha 4 --re 1000000
```

Polar sweep:

```bash
python3 -m xfoil polar --naca 0012 --alpha-start -2 --alpha-stop 10 --alpha-step 2 --re 1000000
```

Load an external airfoil:

```bash
python3 -m xfoil analyze --airfoil ./naca2412.dat --alpha 2
```

JSON output:

```bash
python3 -m xfoil analyze --naca 4412 --alpha 6 --json
```

## Python API

```python
from xfoil import Airfoil, XFoil

airfoil = Airfoil.naca4("2412", panels=80)
solver = XFoil(airfoil, reynolds=1_000_000)
result = solver.analyze(alpha_deg=4.0)

print(result.cl, result.cd, result.cm)
```

Config-driven backend:

```python
from xfoil import PureXFoil, PureXFoilConfig

solver = PureXFoil(PureXFoilConfig(naca="2412", reynolds=1_000_000))
point = solver.analyze_alpha(4.0)
print(point.cl, point.cd, point.cm)
```

Regression-only vendor access remains under `xfoil.compat`.

## Tests

```bash
python3 -m unittest discover -s tests -v
```
