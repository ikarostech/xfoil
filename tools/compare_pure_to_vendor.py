#!/usr/bin/env python3
from __future__ import annotations

import math
import subprocess
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from xfoil.compat.harness import vendor_executable
from xfoil.compat.parse import parse_cp_text, parse_polar_text
from xfoil.pure import PureXFoil, PureXFoilConfig


def main() -> None:
    exe = vendor_executable()
    if not exe.exists():
        raise SystemExit("vendored xfoil executable is not built")

    with tempfile.TemporaryDirectory(dir=ROOT / "build") as tempdir:
        script = "PLOP\nG\n\nNACA 2412\nPANE\nOPER\nALFA 4.0\nCPWR cp.txt\nPACC\npolar.txt\n\nALFA 4.0\n\nQUIT\n"
        result = subprocess.run([str(exe)], cwd=tempdir, input=script, text=True, capture_output=True, check=False)
        if result.returncode != 0:
            raise SystemExit(result.stderr or result.stdout)
        vendor_cp = parse_cp_text(Path(tempdir, "cp.txt").read_text(encoding="utf-8"))
        vendor_polar = parse_polar_text(Path(tempdir, "polar.txt").read_text(encoding="utf-8"))

    pure = PureXFoil(PureXFoilConfig(naca="2412", reynolds=1_000_000.0))
    pure_point = pure.analyze_alpha(4.0)
    vendor_point = vendor_polar.points[-1]

    cp_pairs = zip(vendor_cp.points[: len(pure_point.cp)], pure_point.cp)
    cp_rms = math.sqrt(sum((sample.cp - cp) ** 2 for sample, cp in cp_pairs) / min(len(vendor_cp.points), len(pure_point.cp)))

    print(f"vendor CL={vendor_point.cl:.4f} CD={vendor_point.cd:.5f} CM={vendor_point.cm:.4f}")
    print(f"pure   CL={pure_point.cl:.4f} CD={pure_point.cd:.5f} CM={pure_point.cm:.4f}")
    print(f"Cp RMS difference ~ {cp_rms:.5f}")


if __name__ == "__main__":
    main()
