from __future__ import annotations

import argparse
import json

from .airfoil import Airfoil
from .compat import VendorXFoil, VendorXFoilConfig
from .solver import XFoil


def _build_airfoil(args: argparse.Namespace) -> Airfoil:
    if args.naca:
        return Airfoil.naca4(args.naca, panels=args.panels)
    if args.airfoil:
        return Airfoil.from_dat(args.airfoil, panels=args.panels)
    raise ValueError("either --naca or --airfoil is required")


def _print_point(result, as_json: bool) -> None:
    payload = {
        "alpha_deg": result.alpha_deg,
        "cl": result.cl,
        "cd": result.cd,
        "cdp": result.cdp,
        "cdf": result.cdf,
        "cm": result.cm,
    }
    if as_json:
        print(json.dumps(payload, indent=2, sort_keys=True))
        return

    print(f"alpha = {result.alpha_deg:7.3f} deg")
    print(f"CL    = {result.cl:7.4f}")
    print(f"CD    = {result.cd:7.5f}")
    print(f"CDp   = {result.cdp:7.5f}")
    print(f"CDf   = {result.cdf:7.5f}")
    print(f"Cm_c/4= {result.cm:7.4f}")


def _print_polar(results, as_json: bool) -> None:
    if as_json:
        payload = [
            {"alpha_deg": point.alpha_deg, "cl": point.cl, "cd": point.cd, "cm": point.cm}
            for point in results
        ]
        print(json.dumps(payload, indent=2, sort_keys=True))
        return

    print(" alpha      CL        CD        Cm")
    for point in results:
        print(f"{point.alpha_deg:6.2f}  {point.cl:8.4f}  {point.cd:8.5f}  {point.cm:8.4f}")


def _print_vendor_polar(result, as_json: bool) -> None:
    if as_json:
        print(json.dumps(result.to_dict(), indent=2, sort_keys=True))
        return
    print(" alpha      CL        CD       CDp        Cm    Top_Xtr  Bot_Xtr")
    for point in result.points:
        print(
            f"{point.alpha:6.2f}  {point.cl:8.4f}  {point.cd:8.5f}  {point.cdp:8.5f}  {point.cm:8.4f}  {point.top_xtr:8.4f}  {point.bot_xtr:8.4f}"
        )


def _common_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--naca", help="NACA 4-digit airfoil, for example 2412")
    parser.add_argument("--airfoil", help="path to a .dat airfoil file")
    parser.add_argument("--panels", type=int, default=160, help="number of surface panels")
    parser.add_argument("--re", type=float, default=None, help="Reynolds number for drag estimate")
    parser.add_argument("--mach", type=float, default=0.0, help="freestream Mach number")
    parser.add_argument("--json", action="store_true", help="print JSON")
    parser.add_argument("--backend", choices=["pure", "vendor"], default="pure", help="solver backend")


def main() -> None:
    parser = argparse.ArgumentParser(prog="xfoil", description="Pure Python XFOIL-style airfoil analysis")
    subparsers = parser.add_subparsers(dest="command", required=True)

    analyze_parser = subparsers.add_parser("analyze", help="solve one alpha point")
    _common_parser(analyze_parser)
    analyze_parser.add_argument("--alpha", type=float, required=True, help="angle of attack in degrees")

    polar_parser = subparsers.add_parser("polar", help="generate an alpha sweep")
    _common_parser(polar_parser)
    polar_parser.add_argument("--alpha-start", type=float, required=True)
    polar_parser.add_argument("--alpha-stop", type=float, required=True)
    polar_parser.add_argument("--alpha-step", type=float, required=True)

    args = parser.parse_args()
    if args.backend == "vendor":
        vendor = VendorXFoil(
            VendorXFoilConfig(
                naca=args.naca,
                airfoil_dat=args.airfoil,
                reynolds=args.re,
                mach=args.mach,
            )
        )
        if args.command == "analyze":
            result = vendor.analyze_alpha(args.alpha)
            payload = {
                "alpha_deg": result.alpha,
                "cl": result.cl,
                "cd": result.cd,
                "cdp": result.cdp,
                "cdf": result.cdf,
                "cm": result.cm,
            }
            if args.json:
                print(json.dumps(payload, indent=2, sort_keys=True))
            else:
                print(f"alpha = {result.alpha:7.3f} deg")
                print(f"CL    = {result.cl:7.4f}")
                print(f"CD    = {result.cd:7.5f}")
                print(f"CDp   = {result.cdp:7.5f}")
                print(f"CDf   = {result.cdf:7.5f}")
                print(f"Cm_c/4= {result.cm:7.4f}")
            return

        result = vendor.polar_aseq(args.alpha_start, args.alpha_stop, args.alpha_step)
        _print_vendor_polar(result, args.json)
        return

    airfoil = _build_airfoil(args)
    solver = XFoil(airfoil, reynolds=args.re, mach=args.mach)

    if args.command == "analyze":
        result = solver.analyze(args.alpha)
        _print_point(result, args.json)
        return

    results = solver.polar(args.alpha_start, args.alpha_stop, args.alpha_step)
    _print_polar(results, args.json)
