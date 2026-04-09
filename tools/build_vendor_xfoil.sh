#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENDOR_DIR="${ROOT_DIR}/vendor"
BUILD_DIR="${ROOT_DIR}/build/vendor"

if ! command -v cmake >/dev/null 2>&1; then
  echo "cmake is required to build vendored XFOIL" >&2
  exit 1
fi

if ! command -v gfortran >/dev/null 2>&1; then
  echo "gfortran is required to build vendored XFOIL" >&2
  exit 1
fi

cmake -S "${VENDOR_DIR}" -B "${BUILD_DIR}" -DCMAKE_Fortran_COMPILER=gfortran
cmake --build "${BUILD_DIR}" --target xfoil
