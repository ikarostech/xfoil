# Full Port Roadmap

## Status

The runtime solver path is fully Python.

- `xfoil.XFoil` runs the translated Python geometry, inviscid, wake, and boundary-layer code.
- `xfoil.PureXFoil` provides the same pure Python solver through a config-driven interface.
- The vendored upstream XFOIL tree in `vendor/` is retained only for regression and source traceability.

## What Was Ported

- geometry normalization, `.dat` loading, NACA generation, and panel redistribution
- linear-vorticity inviscid solve and wake construction
- operating-point evaluation for `Cp`, `CL`, `CDp`, and `Cm`
- Reynolds-number-based boundary-layer profile and skin-friction drag estimation
- alpha sweeps plus `CPWR`-style and boundary-layer dump outputs

## Remaining Scope

Future work is additive feature work, not Fortran-dependency removal. The current Python runtime no longer needs the vendored executable for normal package or CLI use.
