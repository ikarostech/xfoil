from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import tempfile

from .cases import VendorCase
from .parse import OperPoint, PolarData, parse_last_oper_point, parse_polar_text


class VendorBuildError(RuntimeError):
    pass


class VendorRunError(RuntimeError):
    pass


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def vendor_root() -> Path:
    return _repo_root() / "vendor"


def vendor_build_dir() -> Path:
    return _repo_root() / "build" / "vendor"


def vendor_executable() -> Path:
    return vendor_build_dir() / "src" / "xfoil"


def build_vendor_xfoil() -> Path:
    if shutil.which("cmake") is None:
        raise VendorBuildError("cmake is required to build vendored XFOIL")
    if shutil.which("gfortran") is None:
        raise VendorBuildError("gfortran is required to build vendored XFOIL")

    build_dir = vendor_build_dir()
    build_dir.mkdir(parents=True, exist_ok=True)

    configure = subprocess.run(
        ["cmake", "-S", str(vendor_root()), "-B", str(build_dir), "-DCMAKE_Fortran_COMPILER=gfortran"],
        capture_output=True,
        text=True,
        check=False,
    )
    if configure.returncode != 0:
        raise VendorBuildError(configure.stderr or configure.stdout)

    build = subprocess.run(
        ["cmake", "--build", str(build_dir), "--target", "xfoil"],
        capture_output=True,
        text=True,
        check=False,
    )
    if build.returncode != 0:
        raise VendorBuildError(build.stderr or build.stdout)

    executable = vendor_executable()
    if not executable.exists():
        raise VendorBuildError(f"vendored executable was not created at {executable}")
    return executable


def run_vendor_xfoil(commands: list[str], timeout: float = 30.0) -> subprocess.CompletedProcess[str]:
    executable = vendor_executable()
    if not executable.exists():
        executable = build_vendor_xfoil()

    script = "\n".join(commands + ["QUIT", ""]) 
    result = subprocess.run(
        [str(executable)],
        input=script,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if result.returncode != 0:
        raise VendorRunError(result.stderr or result.stdout)
    return result


def run_vendor_case(case: VendorCase, timeout: float = 30.0) -> subprocess.CompletedProcess[str]:
    return run_vendor_xfoil(case.script_lines()[:-1], timeout=timeout)


def run_vendor_case_in_tempdir(case: VendorCase, timeout: float = 30.0) -> tuple[subprocess.CompletedProcess[str], Path]:
    executable = vendor_executable()
    if not executable.exists():
        executable = build_vendor_xfoil()

    tempdir = Path(tempfile.mkdtemp(prefix=f"{case.name}_", dir=_repo_root() / "build"))
    script = "\n".join(case.script_lines() + [""])
    result = subprocess.run(
        [str(executable)],
        cwd=tempdir,
        input=script,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if result.returncode != 0:
        raise VendorRunError(result.stderr or result.stdout)
    return result, tempdir


def run_vendor_case_with_parsed_outputs(case: VendorCase, timeout: float = 30.0) -> tuple[OperPoint | None, PolarData | None]:
    result, tempdir = run_vendor_case_in_tempdir(case, timeout=timeout)
    oper_point = parse_last_oper_point(result.stdout) if "stdout" in case.expected_outputs else None
    polar_data = None
    if case.polar_filename:
        polar_path = tempdir / case.polar_filename
        polar_data = parse_polar_text(polar_path.read_text(encoding="utf-8"))
    return oper_point, polar_data
