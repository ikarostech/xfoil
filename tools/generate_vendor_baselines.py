#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from xfoil.compat import default_vendor_cases
from xfoil.compat.harness import run_vendor_case_in_tempdir
from xfoil.compat.parse import parse_cp_text, parse_last_oper_point, parse_polar_text


def main() -> None:
    output_dir = ROOT / "tests" / "data" / "vendor_baselines"
    output_dir.mkdir(parents=True, exist_ok=True)

    for case in default_vendor_cases():
        result, tempdir = run_vendor_case_in_tempdir(case)
        payload: dict[str, object] = {"case": case.name}
        if "stdout" in case.expected_outputs:
            payload["oper_point"] = parse_last_oper_point(result.stdout).to_dict()
        if case.polar_filename:
            polar_path = tempdir / case.polar_filename
            payload["polar"] = parse_polar_text(polar_path.read_text(encoding="utf-8")).to_dict()
        cp_path = tempdir / "cp.txt"
        if cp_path.exists():
            payload["cp"] = parse_cp_text(cp_path.read_text(encoding="utf-8")).to_dict()
        (output_dir / f"{case.name}.json").write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


if __name__ == "__main__":
    main()
