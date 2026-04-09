# Fortran Module Map

This inventory maps the vendored upstream source tree into the Python port. The runtime package no longer depends on building or executing the Fortran sources; this map is retained for maintenance and auditability.

## Top-Level Build

- `vendor/CMakeLists.txt`: upstream build entrypoint
- `vendor/src/CMakeLists.txt`: XFOIL executable source set
- `vendor/bin/Makefile`: legacy build rules and object grouping

## Core Session and Global State

- `vendor/src/XFOIL.INC`: primary dimensions, `COMMON` blocks, session state
- `vendor/src/xfoil.f`: main program and session-level routines such as `INIT`, `CPCALC`, `CLCALC`, `CDCALC`, `LOAD`, `SAVE`, `NACA`, `PANGEN`, `GETPAN`

## Inviscid Panel and Wake Solver

- `vendor/src/xpanel.f`: panel influence assembly, wake geometry, edge velocity and gamma transforms
- `vendor/src/xsolve.f`: linear algebra and solve helpers

Key entrypoints:

- `APCALC`
- `PSILIN`
- `GGCALC`
- `QWCALC`
- `QDCALC`
- `XYWAKE`
- `UECALC`
- `QISET`
- `GAMQV`
- `UESET`

## Operating Mode and Batch Analysis

- `vendor/src/xoper.f`: `OPER`, alpha/CL sweeps, viscous operating loop, output dumps
- `vendor/src/xpol.f`: stored polar handling
- `vendor/src/iopol.f`: polar I/O

Key entrypoints:

- `OPER`
- `SPECAL`
- `SPECCL`
- `VISCAL`
- `CPDUMP`
- `BLDUMP`

## Boundary Layer and Transition

- `vendor/src/XBL.INC`: boundary-layer working variables and coupled solve state
- `vendor/src/BLPAR.INC`: BL model constants
- `vendor/src/xbl.f`: setup, initialization, update, marching helpers
- `vendor/src/xblsys.f`: transition, laminar/turbulent correlations, BL Jacobian system

Key entrypoints:

- `SETBL`
- `IBLSYS`
- `UPDATE`
- `BLSYS`
- `TESYS`
- `BLVAR`
- `BLMID`
- `TRDIF`
- `BLDIF`
- `CFL`
- `CFT`

## Geometry and Shape Manipulation

- `vendor/src/xgeom.f`
- `vendor/src/naca.f`
- `vendor/src/spline.f`
- `vendor/src/modify.f`
- `vendor/src/pntops.f`
- `vendor/src/aread.f`
- `vendor/src/profil.f`

## Design Modes

- `vendor/src/XDES.INC`
- `vendor/src/xtcam.f`
- `vendor/src/xgdes.f`
- `vendor/src/xqdes.f`
- `vendor/src/xmdes.f`
- `vendor/src/CIRCLE.INC`

## Plotting and UI

- `vendor/src/xplots.f`
- `vendor/src/blplot.f`
- `vendor/src/polplt.f`
- `vendor/src/dplot.f`
- `vendor/src/plutil.f`
- `vendor/src/gui.f`
- `vendor/plotlib/`

## Miscellaneous Utilities

- `vendor/src/userio.f`
- `vendor/src/sort.f`
- `vendor/src/modify.f`
- `vendor/src/getarg.f`
- `vendor/src/frplot0.f`
- `vendor/src/frplot.f`
- `vendor/src/ntcalc.f`
- `vendor/osrc/`

## Porting Boundaries

Recommended Python package split:

- `xfoil/compat/state.py`: `COMMON` block replacements
- `xfoil/compat/harness.py`: vendored binary build/run bridge
- `xfoil/geometry/`: geometry, spline, NACA, repanel
- `xfoil/inviscid/`: panel and wake solver
- `xfoil/viscous/`: BL and transition subsystem
- `xfoil/oper/`: operating workflows and polar accumulation
