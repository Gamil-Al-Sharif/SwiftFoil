"""
==============================================================================
FILE: cli.py
PROJECT: SwiftFoil — High-Performance Coupled Aerodynamic Solver
DEVELOPER: Gamil Abdullah Al-Sharif & Yahya Abdullah Al-Wazer
DEPARTMENT: Mechanical Engineering, Sana'a, Yemen
CONTACT: mely104haja@gmail.com
==============================================================================
MIT License
Copyright (c) 2022-2026 Gamil Abdullah Al-Sharif & Yahya Abdullah Al-Wazir
==============================================================================
DESCRIPTION:
    Comprehensive Command Line Interface (CLI) for the SwiftFoil Aerodynamic Engine.

    SwiftFoil is a high-performance subsonic airfoil analysis tool. It tightly couples
    a higher-order Panel Method (for inviscid outer flow) with an Interactive
    Boundary Layer (IBL) formulation (for viscous effects, boundary layer growth,
    and wake displacement).

    This CLI exposes the full power of the Python/Numba core to the terminal,
    allowing automated scripting, massive data generation, and rapid prototyping.

    Capabilities:
    - Single-point analysis (fixed angle of attack or target Cl)
    - Multi-point sweeps (Alpha, Cl, Mach, or Reynolds)
    - Multiple Geometry Sources (NACA, Custom .dat files, CST Weights)
    - Forced Transition (e^N method, Tu/ks Mack sync) and boundary layer tripping
    - Adaptive Mesh Refinement based on curvature and pressure gradients
    - Physics-Guided Continuation, Center-Outward Sweeps, & AeroMoE_Net Hybrid Controls
    (--no-smart, --no-amn, --no-amn-fallback, --full-amn, --amn-tier, --amn-variant)
    - Newton Solver Overrides (--relax, --rtol, --no-gmres, --solver-verb)
    - Flap kinematics and hinge moment extraction
    - Full data export (CSV/JSON/Polars/Summary) and Matplotlib visualization
==============================================================================
"""
import argparse
import sys
import os
import csv
import json
import time
import numpy as np
from typing import Any, Dict, List, Optional, Tuple

# ==============================================================================
# TERMINAL UI & COLORAMA SETUP
# ==============================================================================
# We attempt to load colorama to provide rich, color-coded terminal outputs.
# If unavailable, we gracefully fallback to standard ASCII text.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

try:
    from colorama import init, Fore, Style

    init(autoreset=True)
    COLORAMA_AVAILABLE = True
except ImportError:
    COLORAMA_AVAILABLE = False

    class Fore:
        BLUE = CYAN = GREEN = YELLOW = RED = WHITE = LIGHTBLACK_EX = ""
        RESET = ""

    class Style:
        BRIGHT = RESET_ALL = ""


from .core import SwiftFoil
from .postprocess import get_offbody_velocity
from .geometry import analyze_geometry


def print_header(text: str, char: str = "=", width: int = 88) -> None:
    """Prints a mathematically aligned and centered terminal header."""
    print(f"\n{Fore.LIGHTBLACK_EX}{char * width}{Style.RESET_ALL}")
    print(f"{Style.BRIGHT}{text.center(width)}{Style.RESET_ALL}")
    print(f"{Fore.LIGHTBLACK_EX}{char * width}{Style.RESET_ALL}\n")


def print_swiftfoil_banner() -> None:
    """
    Renders the signature SwiftFoil ASCII banner.
    If Colorama is active, applies a 2D diagonal thermal gradient (Cyan -> Orange).
    """
    raw_logo = r"""
  ███████╗██╗    ██╗██╗███████╗████████╗███████╗ ██████╗ ██╗██╗     
  ██╔════╝██║    ██║██║██╔════╝╚══██╔══╝██╔════╝██╔═══██╗██║██║     
  ███████╗██║ █╗ ██║██║█████╗     ██║   █████╗  ██║   ██║██║██║     
  ╚════██║██║███╗██║██║██╔══╝     ██║   ██╔══╝  ██║   ██║██║██║     
  ███████║╚███╔███╔╝██║██║        ██║   ██║     ╚██████╔╝██║███████╗
  ╚══════╝ ╚══╝╚══╝ ╚═╝╚═╝        ╚═╝   ╚═╝      ╚═════╝ ╚═╝╚══════╝"""

    if COLORAMA_AVAILABLE:
        # Thermal aerodynamics gradient palette
        palette = [(0, 191, 255), (0, 255, 128), (255, 255, 0), (255, 100, 0)]

        def blend(c1, c2, factor):
            return (
                int(c1[0] + (c2[0] - c1[0]) * factor),
                int(c1[1] + (c2[1] - c1[1]) * factor),
                int(c1[2] + (c2[2] - c1[2]) * factor),
            )

        lines = raw_logo.strip("\n").split("\n")
        max_y = len(lines) - 1
        max_x = max(len(l) for l in lines) - 1
        num_segments = len(palette) - 1

        gradient_logo = ""
        for y, line in enumerate(lines):
            for x, char in enumerate(line):
                if char == " ":
                    gradient_logo += char
                    continue
                # Calculate 2D gradient scalar
                t = (
                    (x / max_x if max_x > 0 else 0) + (y / max_y if max_y > 0 else 0)
                ) / 2.0
                scaled_t = t * num_segments
                seg_idx = min(int(scaled_t), num_segments - 1)
                local_t = scaled_t - seg_idx
                r, g, b = blend(palette[seg_idx], palette[seg_idx + 1], local_t)
                gradient_logo += f"\033[38;2;{r};{g};{b}m{char}"
            gradient_logo += "\n"

        border = Fore.LIGHTBLACK_EX
        try:
            print(f"{border}{'=' * 88}")
            print(gradient_logo, end="")
            print(f"{border}{'=' * 88}")
        except UnicodeEncodeError:
            # Full ASCII Fallback for restricted terminals (e.g. legacy Windows CMD)
            print("=" * 88)
            print("                      SWIFTFOIL AERODYNAMIC SOLVER")
            print("=" * 88)

        print(
            f"{Fore.WHITE}{Style.BRIGHT}                      SwiftFoil v1.0 | IBL | Coupled | Numba"
        )
        print(f"{Fore.WHITE}                High-Performance Airfoil Analysis Suite")
        print(
            f"{Fore.WHITE}                 Department of Mechanical Engineering, Sana'a University"
        )
        print(f"{border}{'=' * 88}{Style.RESET_ALL}")
    else:
        print("=" * 88)
        print(raw_logo)
        print("=" * 88)
        print("                      SwiftFoil v1.0 | IBL | Coupled | Numba")
        print("                High-Performance Airfoil Analysis Suite")
        print(
            "                 Department of Mechanical Engineering, Sana'a University"
        )
        print("=" * 88)


def color_text(text: str, color: str) -> str:
    return f"{color}{text}{Style.RESET_ALL}" if COLORAMA_AVAILABLE else text


def print_success(msg: str) -> None:
    print(color_text(f"[OK] {msg}", Fore.GREEN))


def print_warning(msg: str) -> None:
    print(color_text(f"[!] {msg}", Fore.YELLOW))


def print_error(msg: str) -> None:
    print(color_text(f"[ERROR] {msg}", Fore.RED))


def print_info(msg: str) -> None:
    print(color_text(f"[*] {msg}", Fore.CYAN))


# ==============================================================================
#  FILE I/O & EXPORT UTILITIES
# ==============================================================================


def load_coordinate_file(filepath: str) -> np.ndarray:
    """
    Safely loads airfoil coordinates from raw .dat/.txt files (Selig, Lednicer, or MSES).
    """
    from .geometry import parse_coordinate_text

    try:
        with open(filepath, "r", encoding="utf-8", errors="replace") as f:
            coords = parse_coordinate_text(f.read())
        if coords is None:
            raise ValueError("No valid coordinate points found.")
        return coords
    except Exception as e:
        print_error(f"Failed to load coordinate file '{filepath}': {e}")
        sys.exit(1)


def write_polar_csv(filepath: str, foil_name: str, results: List[dict]) -> None:
    """Writes accumulated sweep matrices into a professional CFD-grade Polar CSV."""
    if not results:
        print_warning("No converged results available to write to polar.")
        return
    try:
        parent = os.path.dirname(os.path.abspath(filepath))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(filepath, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["# SWIFTFOIL AERODYNAMIC POLAR"])
            writer.writerow([f"# Airfoil: {foil_name}"])
            writer.writerow([])
            headers = list(results[0].keys())
            writer.writerow(headers)
            for r in results:
                writer.writerow([r.get(h, "") for h in headers])
        print_success(f"Polar generated successfully: {os.path.abspath(filepath)}")
    except Exception as e:
        print_error(f"Failed to write polar file: {e}")


def write_polar_json(filepath: str, foil_name: str, results: List[dict]) -> None:
    """Write accumulated sweep results into a structured JSON Polar file."""
    if not results:
        print_warning("No converged results available to write to JSON polar.")
        return
    try:
        parent = os.path.dirname(os.path.abspath(filepath))
        if parent:
            os.makedirs(parent, exist_ok=True)
        payload = {"airfoil": foil_name, "count": len(results), "points": results}
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print_success(f"JSON Polar generated successfully: {os.path.abspath(filepath)}")
    except Exception as e:
        print_error(f"Failed to write JSON polar file: {e}")


def _print_sweep_summary(results: List[dict], total_points: int, elapsed_s: float) -> None:
    """Print a compact one-line convergence and timing breakdown for sweeps."""
    n_ibl = sum(1 for r in results if r.get("solver") == "IBL")
    n_iblnn = sum(1 for r in results if r.get("solver") == "IBL+NN")
    n_amn = sum(1 for r in results if r.get("solver") == "AeroMoE")
    n_other = sum(1 for r in results if r.get("solver") not in ("IBL", "IBL+NN", "AeroMoE"))
    n_failed = max(0, int(total_points) - len(results))
    extra = f" | Other: {n_other}" if n_other else ""
    print(
        f"{Fore.CYAN}[Summary] Total: {int(total_points)} | IBL: {n_ibl} | IBL+NN: {n_iblnn} "
        f"| AeroMoE: {n_amn}{extra} | Failed: {n_failed} | Time: {elapsed_s:.2f}s{Style.RESET_ALL}"
    )


def _configure_foil_controls(foil: "SwiftFoil", args: Any) -> None:
    """Apply AMN model selection and Newton/continuation control overrides to a SwiftFoil instance."""
    amn_tier = getattr(args, "amn_tier", None)
    amn_variant = getattr(args, "amn_variant", None)
    if amn_tier is not None or amn_variant is not None:
        from .neural_init import set_model_tier, set_model_variant

        if amn_tier is not None:
            set_model_tier(str(amn_tier))
        if amn_variant is not None:
            set_model_variant(str(amn_variant))

    foil.oper.allow_amn = not bool(getattr(args, "no_amn", False))
    foil.oper.allow_amn_fallback = not bool(getattr(args, "no_amn_fallback", False))
    foil.oper.full_amn = bool(getattr(args, "full_amn", False))

    relax = getattr(args, "relax", None)
    if relax is not None:
        foil.param.relax = float(relax)
    rtol = getattr(args, "rtol", None)
    if rtol is not None:
        foil.param.rtol = float(rtol)
    if bool(getattr(args, "no_gmres", False)):
        foil.param.use_gmres = False


# ==============================================================================
#  ARGUMENT PARSING ENGINE
# ==============================================================================


def create_parser() -> argparse.ArgumentParser:
    """
    Constructs the CLI argument parser with deep, professional descriptions
    suitable for an aerospace software manual.
    """
    parser = argparse.ArgumentParser(
        description="SwiftFoil: High-Performance Subsonic Airfoil Analysis Engine",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
SOLVER MODES & ATTRIBUTION:
  -------------------------------------------------------------------------
  IBL       Pure coupled panel + integral boundary-layer Newton-Raphson solution
  IBL+NN    Coupled IBL solution warm-started with AeroMoE_Net BL initialization
  AeroMoE   Fast surrogate evaluation via AeroMoE_Net (8e3<=Re<=3.5e7, Ma<=0.80)

PROFESSIONAL USAGE EXAMPLES:
  -------------------------------------------------------------------------
  1. Launch the Interactive Web Dashboard (No other args required):
     %(prog)s --gui

  2. Standard Viscous Analysis (NACA 2412, Re=3M, Alpha=5 deg):
     %(prog)s -n 2412 -a 5 -r 3e6 -v

  3. Custom Airfoil Alpha Sweep with Summary & CSV/JSON Polar Exports:
     %(prog)s -f my_airfoil.dat --aseq -4 15 1 -r 5e5 --polar polar.csv --json-polar polar.json --summary

  4. Strict Coupled Physics (Allow IBL+NN Init, Forbid Surrogate Fallback):
     %(prog)s -n 8412 --aseq -16 18 1 -r 3e6 --no-amn-fallback --rearrange --summary

  5. Strict Pure IBL Without Neural Assistance or Smart Continuation:
     %(prog)s -n 2412 -a 8 -r 1e6 --no-amn --no-smart --relax 0.7 --rtol 1e-5

  6. High-Speed Pure AeroMoE_Net Sweep (Select Tier & Checkpoint Variant):
     %(prog)s -n 4412 --aseq -8 16 0.5 -r 2e6 --full-amn --amn-tier 128 --amn-variant best --summary

  7. Multi-Dimensional Grid Sweep (Mach x Reynolds x Target Cl):
     %(prog)s -n 2412 --mseq 0.0 0.4 0.2 --rseq 1e6 3e6 2e6 --cseq 0.0 1.0 0.5 --cores 4

  8. CST Airfoil Generation, Flap Deployment & Adaptive Refinement:
     %(prog)s --cst 0.1 0.2 0.2 0.1 -0.1 -0.2 -0.2 -0.1 --flap 0.75 10 -a 4 -r 1e6 --adapt 2 --plot

  9. Coupled Adjoint Sensitivities (Alpha, Re, Mach, and CST Shape Gradients):
     %(prog)s --cst 0.18 0.22 0.18 0.12 -0.18 -0.22 -0.18 -0.12 -a 4 -r 1e6 --sensitivities -e adj.json
  -------------------------------------------------------------------------
        """,
    )

    # ---------------------------------------------------------
    # GLOBAL MODE
    # ---------------------------------------------------------
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Launch the visually rich, interactive Streamlit Web Dashboard.",
    )

    # ---------------------------------------------------------
    # GEOMETRY DEFINITION
    # ---------------------------------------------------------
    geom_group = parser.add_argument_group("📐 Geometry Definition")
    geom_src = geom_group.add_mutually_exclusive_group()
    geom_src.add_argument(
        "-n",
        "--naca",
        type=str,
        help="Generate a standard NACA 4 or 5-digit profile (e.g., '2412' or '23012').",
    )
    geom_src.add_argument(
        "-f",
        "--file",
        type=str,
        help="Path to a custom airfoil coordinate file (.dat or .txt).",
    )
    geom_src.add_argument(
        "--cst",
        nargs=8,
        type=float,
        metavar=("U0", "U1", "U2", "U3", "L0", "L1", "L2", "L3"),
        help="Generate airfoil using 8 Class Shape Transformation (CST) weights.",
    )

    geom_group.add_argument(
        "-p",
        "--panels",
        type=int,
        default=160,
        help="Number of initial surface panels. Recommended: 160 (Default) to 300.",
    )
    geom_group.add_argument(
        "--flap",
        nargs=2,
        metavar=("X_HINGE", "DEF_DEG"),
        type=float,
        help="Deploy a trailing edge flap. Provide Hinge X/c (0 to 1) and Deflection in degrees.",
    )
    geom_group.add_argument(
        "--adapt",
        type=int,
        metavar="CYCLES",
        default=0,
        help="Enable Adaptive Mesh Refinement. Provide number of cycles (e.g., 2). Clusters panels at pressure gradients.",
    )

    # ---------------------------------------------------------
    # AERODYNAMIC STATE
    # ---------------------------------------------------------
    oper_group = parser.add_argument_group("🎯 Operating Target (Choose One)")
    oper_mode = oper_group.add_mutually_exclusive_group()
    oper_mode.add_argument(
        "-a", "--alpha", type=float, help="Target Angle of Attack (Alpha) in degrees."
    )
    oper_mode.add_argument(
        "-c",
        "--cl",
        type=float,
        help="Target Lift Coefficient (Cl). Solver adjusts Alpha iteratively to match.",
    )

    # ---------------------------------------------------------
    # AUTOMATED SWEEPS
    # ---------------------------------------------------------
    sweep_group = parser.add_argument_group("📈 Parametric Sweeps (Combine Any for Multi-Dimensional Grids)")
    sweep_group.add_argument(
        "--aseq",
        nargs=3,
        metavar=("START", "END", "STEP"),
        type=float,
        help="Execute an Alpha Sweep (Angle of Attack).",
    )
    sweep_group.add_argument(
        "--cseq",
        nargs=3,
        metavar=("START", "END", "STEP"),
        type=float,
        help="Execute a Cl Sweep (Target Lift Coefficient).",
    )
    sweep_group.add_argument(
        "--mseq",
        nargs=3,
        metavar=("START", "END", "STEP"),
        type=float,
        help="Execute a Mach Number Compressibility Sweep.",
    )
    sweep_group.add_argument(
        "--rseq",
        nargs=3,
        metavar=("START", "END", "STEP"),
        type=float,
        help="Execute a Reynolds Number Sweep.",
    )

    # ---------------------------------------------------------
    # FLOW PHYSICS & BOUNDARY LAYER
    # ---------------------------------------------------------
    phys_group = parser.add_argument_group("🌊 Flow Physics & Environment")
    phys_group.add_argument(
        "-r",
        "--re",
        type=float,
        default=0.0,
        help="Chord-based Reynolds Number. Setting this > 0 automatically enables Viscous mode (AeroMoE domain: 8e3 - 3.5e7).",
    )
    phys_group.add_argument(
        "-m",
        "--mach",
        type=float,
        default=0.0,
        help="Freestream Mach number for Karman-Tsien compressibility correction (Solver: [0.0, 1.0); AeroMoE domain: [0.0, 0.80]).",
    )
    phys_group.add_argument(
        "-v",
        "--viscous",
        action="store_true",
        help="Force Viscous Interactive Boundary Layer equations on (Defaults to Re=1e5 if -r omitted).",
    )
    phys_group.add_argument(
        "--ncrit",
        type=float,
        default=9.0,
        help="Freestream Turbulence parameter (e^N method). Typical: 9.0 (Clean wind tunnel), 4.0 (Dirty air).",
    )
    phys_group.add_argument(
        "-Tu", "--turbulence",
        type=float,
        default=0.0,
        help="Free-stream turbulence intensity (e.g. 0.05 for 5%%). Overrides --ncrit dynamically using Mack's relation.",
    )
    phys_group.add_argument(
        "-ks", "--roughness",
        type=float,
        default=0.0,
        help="Equivalent sand-grain roughness height (e.g. 0.001) to simulate bug-strikes or manufacturing defects.",
    )
    phys_group.add_argument(
        "--xtr",
        nargs=2,
        metavar=("TOP", "BOTTOM"),
        type=float,
        default=[1.0, 1.0],
        help="Forced transition trip wire locations (x/c). Default: 1.0 1.0 (Free Transition everywhere).",
    )

    # ---------------------------------------------------------
    # SOLVER CONTROLS
    # ---------------------------------------------------------
    solver_group = parser.add_argument_group("⚙️ Solver Optimization")
    solver_group.add_argument(
        "-i",
        "--iter",
        type=int,
        default=150,
        help="Maximum global Newton-Raphson iterations per step (Default: 150).",
    )
    solver_group.add_argument(
        "--timeout",
        type=float,
        default=180,
        help="Maximum execution time (in seconds) allowed per operating point before aborting.",
    )
    solver_group.add_argument(
        "--cores",
        type=int,
        default=1,
        help="Number of CPU cores to use. Enables parallel matrix assembly and multiprocessing sweeps.",
    )
    solver_group.add_argument(
        "--no-smart",
        action="store_true",
        help="Disable smart stepping/continuation for convergence (still allows AeroMoE_Net unless --no-amn is set).",
    )
    solver_group.add_argument(
        "--no-amn",
        action="store_true",
        help="Disable AeroMoE_Net completely (no neural BL initialization and no pure neural fallback).",
    )
    solver_group.add_argument(
        "--no-amn-fallback",
        action="store_true",
        help="Allow AeroMoE_Net BL initialization (IBL+NN) but forbid pure AeroMoE surrogate fallback.",
    )
    solver_group.add_argument(
        "--full-amn",
        action="store_true",
        help="Compute all viscous aerodynamic solutions directly from AeroMoE_Net for maximum speed.",
    )
    solver_group.add_argument(
        "--amn-tier",
        type=str,
        choices=["128", "256", "512", "ensemble"],
        default=None,
        help="Select AeroMoE_Net model capacity tier (default: 512).",
    )
    solver_group.add_argument(
        "--amn-variant",
        type=str,
        choices=["swa", "npz", "best"],
        default=None,
        help="Select AeroMoE_Net checkpoint variant (default: swa).",
    )
    solver_group.add_argument(
        "--sweep-order",
        type=str,
        choices=["auto", "sequential", "center-outward"],
        default="auto",
        help="Sweep ordering strategy: auto (center-outward unless --no-smart), sequential, or center-outward.",
    )
    solver_group.add_argument(
        "--no-pass2",
        action="store_true",
        help="Disable Pass-2 neighbor warm-start recovery on sweeps.",
    )
    solver_group.add_argument(
        "--relax",
        type=float,
        default=None,
        help="Override Newton under-relaxation factor (0.0 < relax <= 2.0).",
    )
    solver_group.add_argument(
        "--rtol",
        type=float,
        default=None,
        help="Override Newton residual convergence tolerance (> 0).",
    )
    solver_group.add_argument(
        "--no-gmres",
        action="store_true",
        help="Disable GMRES linear-solver fallback inside Newton updates.",
    )
    solver_group.add_argument(
        "--solver-verb",
        type=int,
        choices=[0, 1, 2, 3],
        default=None,
        help="Set internal Newton solver verbosity (0=silent, 1=normal, 2=iter, 3=debug).",
    )
    solver_group.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress all non-essential terminal outputs and matrices.",
    )

    # ---------------------------------------------------------
    # DATA EXPORT & VISUALIZATION
    # ---------------------------------------------------------
    output_group = parser.add_argument_group("💾 Output & Export")
    output_group.add_argument(
        "--vel",
        nargs=2,
        metavar=("X", "Z"),
        type=float,
        help="Calculate induced Off-Body Velocity [Vx, Vz] at a specific spatial coordinate.",
    )
    output_group.add_argument(
        "--sensitivities",
        action="store_true",
        help="Compute discrete coupled adjoint gradients d(Cl, Cd, Cm, L/D)/d(alpha, Re, Mach, CST) on single-point solves.",
    )
    output_group.add_argument(
        "--plot",
        action="store_true",
        help="Display High-Res Matplotlib figures: Cp curves, Airfoil Geometry, and Boundary Layer thickness.",
    )
    output_group.add_argument(
        "-o",
        "--output",
        type=str,
        metavar="FILENAME",
        help="Save the Matplotlib plot quietly to a file (e.g., 'result.png' or 'result.pdf').",
    )
    output_group.add_argument(
        "-e",
        "--export",
        type=str,
        metavar="FILENAME",
        help="Export exact Nodal Distributions (Cp, Cf, Theta, Hk) to a CSV or JSON file.",
    )
    output_group.add_argument(
        "--polar",
        type=str,
        metavar="FILENAME",
        help="Export the results of a Parametric Sweep into a structured CSV Polar file.",
    )
    output_group.add_argument(
        "--json-polar",
        type=str,
        metavar="FILENAME",
        help="Export the results of a Parametric Sweep into a structured JSON Polar file.",
    )
    output_group.add_argument(
        "--rearrange",
        action="store_true",
        help="Reprint the full polar table in exact input sequence order after center-outward solving (Default: off).",
    )
    output_group.add_argument(
        "--summary",
        action="store_true",
        help="Print a compact one-line solver breakdown and timing summary after sweeps.",
    )

    return parser


# ==============================================================================
#  SWEEP EXECUTION ENGINE
# ==============================================================================


def _sweep_header(has_flap: bool, visc_flag: bool, multi: bool = False) -> str:
    """Build aligned table header for single-axis and multi-dimensional sweeps."""
    if multi:
        header = f" {'Re':>9} | {'Mach':>5} | {'Alpha':>7} | {'Cl':>8} | {'Cd':>8} | {'Cm':>8}"
    else:
        header = f"{'Iter':>6} | {'Alpha':>7} | {'Cl':>8} | {'Cd':>8} | {'Cm':>8}"
    if has_flap:
        header += f" | {'Ch':>8}"
    if visc_flag:
        header += f" | {'L/D':>7} | {'Xt_Up':>6} | {'Xt_Lo':>6}"
    header += f" | {'Solver':>8}"
    return header


def _format_sweep_row(r: dict, has_flap: bool, visc_flag: bool, multi: bool = False) -> str:
    """Format one sweep result row with always-numeric columns and Solver tag."""
    if multi:
        row = f" {r['re']:9.2e} | {r['mach']:5.3f} | {r['alpha']:7.3f} | "
    else:
        row = f" {r['sweep_var']:6.3f} | {r['alpha']:7.3f} | "
    row += f"{r['cl']:8.4f} | {r['cd']:8.5f} | {r['cm']:8.4f}"
    if has_flap and "ch" in r:
        row += f" | {r['ch']:8.4f}"
    if visc_flag:
        row += f" | {r['l_d']:7.2f} | {r['xt_up']:6.3f} | {r['xt_lo']:6.3f}"
    row += f" | {r.get('solver', 'IBL'):>8}"
    return row


def _build_sweep_result(
    foil: SwiftFoil,
    display_val: float,
    sweep_mode: str,
    val: float,
    visc_flag: bool,
    re_val: Optional[float] = None,
    mach_val: Optional[float] = None,
) -> Optional[dict]:
    """Validate convergence/adherence and build a uniform sweep result dict."""
    is_neural = bool(getattr(foil.post, "is_neural_result", False))
    is_valid = bool(foil.glob.conv) and (not is_neural)
    if is_valid and sweep_mode == "alpha" and abs(foil.oper.alpha - float(val)) > 0.1:
        is_valid = False
    if is_valid and sweep_mode == "cl" and abs(foil.post.cl - float(val)) > 0.01:
        is_valid = False

    if not (is_valid or (foil.glob.conv and is_neural)):
        return None

    print_alpha = (
        display_val
        if is_valid and sweep_mode == "alpha" and abs(foil.oper.alpha - float(val)) < 0.1
        else float(foil.oper.alpha)
    )
    print_cl = (
        display_val
        if is_valid and sweep_mode == "cl" and abs(foil.post.cl - float(val)) < 0.01
        else float(foil.post.cl)
    )
    cd_val = float(foil.post.cd if visc_flag else foil.post.cdpi)
    solver_name = getattr(
        foil.post,
        "solver_source",
        "AeroMoE" if is_neural else ("IBL" if visc_flag else "Inviscid"),
    )

    if re_val is not None and mach_val is not None:
        res = {
            "re": float(re_val),
            "mach": float(mach_val),
            "alpha": float(print_alpha),
            "cl": float(print_cl),
            "cd": cd_val,
            "cm": float(foil.post.cm),
        }
    else:
        res = {
            "sweep_var": float(display_val),
            "alpha": float(print_alpha),
            "cl": float(print_cl),
            "cd": cd_val,
            "cm": float(foil.post.cm),
        }

    if foil.geom.xzhinge is not None:
        res["ch"] = float(getattr(foil.post, "ch", 0.0))

    if visc_flag:
        ld = print_cl / cd_val if cd_val > 0 else 0.0
        xt_up = float(getattr(foil.post, "xtr_upper", foil.vsol.Xt[1, 1])) if is_neural else float(foil.vsol.Xt[1, 1])
        xt_lo = float(getattr(foil.post, "xtr_lower", foil.vsol.Xt[0, 1])) if is_neural else float(foil.vsol.Xt[0, 1])
        res.update({"l_d": float(ld), "xt_up": xt_up, "xt_lo": xt_lo})

    res["solver"] = solver_name
    return res


def _preseed_neural_polar(
    foil: SwiftFoil,
    vals: np.ndarray,
    mode: str,
    re_val: float,
    mach_val: float,
    args: argparse.Namespace,
) -> Optional[dict]:
    """Batch-evaluate AeroMoE_Net across sweep targets, mapping Cl -> lowest-drag alpha."""
    if mode not in ("alpha", "cl") or bool(getattr(args, "no_amn", False)):
        return None
    from .core import compute_effective_ncrit
    from .neural_init import is_neural_domain, run_neural_inference

    if not is_neural_domain(float(re_val), float(mach_val)):
        return None

    eff_ncrit = compute_effective_ncrit(
        args.ncrit,
        getattr(args, "turbulence", 0.0),
        getattr(args, "roughness", 0.0),
    )

    try:
        target_alphas = np.asarray(vals, dtype=float)
        if mode == "cl":
            ref_alphas = np.linspace(-18.0, 22.0, 81)
            ref_res = run_neural_inference(
                ref_alphas,
                float(re_val),
                float(mach_val),
                eff_ncrit,
                args.xtr[0],
                args.xtr[1],
                foil.foil.x[0, :],
                foil.foil.x[1, :],
                force_fallback=True,
                _geo_cache=foil._neural_geo_cache,
            )
            if ref_res is None:
                return None
            ref_cls = np.asarray(ref_res["CL"], dtype=float)
            ref_cds = np.asarray(ref_res["CD"], dtype=float)
            mapped = []
            for tcl in target_alphas:
                diff = ref_cls - float(tcl)
                brackets = []
                for k in range(len(ref_alphas) - 1):
                    if diff[k] * diff[k + 1] <= 0.0:
                        avg_cd = 0.5 * (ref_cds[k] + ref_cds[k + 1])
                        ak = (
                            np.interp(0.0, [diff[k], diff[k + 1]], [ref_alphas[k], ref_alphas[k + 1]])
                            if diff[k] != diff[k + 1]
                            else ref_alphas[k]
                        )
                        brackets.append((avg_cd, float(ak)))
                if brackets:
                    brackets.sort(key=lambda item: item[0])
                    mapped.append(brackets[0][1])
                else:
                    mapped.append(float(ref_alphas[int(np.argmin(np.abs(diff)))]))
            target_alphas = np.asarray(mapped, dtype=float)

        nres = run_neural_inference(
            target_alphas,
            float(re_val),
            float(mach_val),
            eff_ncrit,
            args.xtr[0],
            args.xtr[1],
            foil.foil.x[0, :],
            foil.foil.x[1, :],
            force_fallback=True,
            _geo_cache=foil._neural_geo_cache,
        )
        if nres is None:
            return None
        nres["target_alphas"] = target_alphas
        return nres
    except Exception:
        return None


def _retry_with_neural_init(foil: SwiftFoil, mode: str, nres: Optional[dict], idx: int) -> None:
    """Retry a failed direct solve using neural BL initialization inside solve_viscous."""
    from .neural_init import is_neural_domain

    if not getattr(foil.oper, "allow_amn", True) or not is_neural_domain(foil.oper.Re, foil.oper.Ma):
        return
    try:
        if mode == "cl" and nres is not None and "target_alphas" in nres:
            foil.oper.alpha = float(nres["target_alphas"][idx])
        foil.oper.initbl = True
        foil.oper.use_neural = True
        foil.solve(smart_step=False)
    except Exception:
        pass
    finally:
        foil.oper.use_neural = False


def _resolve_sweep_targets(
    val: float,
    sweep_mode: str,
    base_alpha: float,
    base_cl: Optional[float],
    base_re: float,
    base_ma: float,
) -> Tuple[Optional[float], Optional[float], float, float]:
    """Resolve (alpha, cl, Re, Mach) operating targets for one sweep point."""
    if base_cl is not None:
        run_a, run_c, run_r, run_m = None, float(base_cl), base_re, base_ma
    else:
        run_a, run_c, run_r, run_m = float(base_alpha), None, base_re, base_ma

    if sweep_mode == "alpha":
        run_a, run_c = float(val), None
    elif sweep_mode == "cl":
        run_a, run_c = None, float(val)
    elif sweep_mode == "re":
        run_r = float(val)
    elif sweep_mode == "mach":
        run_m = float(val)

    return run_a, run_c, run_r, run_m


def _solve_sweep_point(
    foil: SwiftFoil,
    *,
    val: float,
    sweep_mode: str,
    run_a: Optional[float],
    run_c: Optional[float],
    run_r: float,
    run_m: float,
    visc_flag: bool,
    nres: Optional[dict],
    idx: int,
    prev_physics: bool,
    no_smart: bool,
    re_val: Optional[float] = None,
    mach_val: Optional[float] = None,
) -> Tuple[Optional[dict], bool]:
    """Solve one sweep point using warm continuation strictly from converged physics states."""
    if no_smart:
        prev_physics = False
    foil.oper.initbl = not prev_physics
    foil.oper.redowake = prev_physics

    saved_state = None
    if (
        prev_physics
        and visc_flag
        and not no_smart
        and sweep_mode == "alpha"
        and foil.glob.U.ndim == 2
        and foil.glob.U.shape[1] == (foil.foil.N + foil.wake.N)
    ):
        saved_state = (
            foil.glob.U.copy(),
            foil.vsol.turb.copy(),
            foil.vsol.Xt.copy(),
            foil.vsol.ueinv_prev.copy() if hasattr(foil.vsol, "ueinv_prev") else None,
            getattr(foil, "_last_conv_alpha", None),
            getattr(foil, "_last_conv_cond", None),
        )

    if run_a == 0.0 and run_c is None:
        run_a = 0.001
    if run_c == 0.0 and run_a is None:
        run_c = 0.0001

    if run_c is not None:
        if sweep_mode == "cl" and foil.oper.initbl and nres is not None and "target_alphas" in nres:
            foil.oper.alpha = float(nres["target_alphas"][idx])
        foil.setoper(cl=run_c, Re=run_r, Ma=run_m, visc=visc_flag)
    else:
        foil.setoper(alpha=run_a, Re=run_r, Ma=run_m, visc=visc_flag)

    if visc_flag and not no_smart:
        if saved_state is not None:
            # Fast path: single warm continuation attempt before smart_step recovery
            try:
                foil.solve(smart_step=False)
            except Exception:
                foil.glob.conv = False
            if not foil.glob.conv:
                (
                    foil.glob.U,
                    foil.vsol.turb,
                    foil.vsol.Xt,
                    saved_ueinv,
                    foil._last_conv_alpha,
                    foil._last_conv_cond,
                ) = (
                    saved_state[0].copy(),
                    saved_state[1].copy(),
                    saved_state[2].copy(),
                    saved_state[3],
                    saved_state[4],
                    saved_state[5],
                )
                if saved_ueinv is not None:
                    foil.vsol.ueinv_prev = saved_ueinv.copy()
                foil.glob.conv = True
                foil.post.is_neural_result = False
                try:
                    foil.solve(smart_step=True)
                except Exception:
                    foil.glob.conv = False
        else:
            # No warm physics state (e.g., first point or after AeroMoE fallback):
            # go straight to smart_step=True to avoid duplicating cold pure/NN solves.
            try:
                foil.solve(smart_step=True)
            except Exception:
                foil.glob.conv = False
    else:
        try:
            foil.solve(smart_step=False)
        except Exception:
            foil.glob.conv = False

        if not foil.glob.conv and visc_flag and sweep_mode in ("alpha", "cl"):
            _retry_with_neural_init(foil, sweep_mode, nres, idx)

        if not foil.glob.conv and visc_flag and no_smart:
            foil.solve_pure_amn()

    display_val = 0.0 if abs(float(val)) < 1e-4 else float(val)
    res = _build_sweep_result(
        foil, display_val, sweep_mode, val, visc_flag, re_val=re_val, mach_val=mach_val
    )
    is_physics = bool(
        res is not None
        and foil.glob.conv
        and not getattr(foil.post, "is_neural_result", False)
    )
    return res, is_physics


def _sweep_worker(
    chunk: np.ndarray,
    foil_kwargs: dict,
    sweep_mode: str,
    base_args: argparse.Namespace,
    visc_flag: bool,
    nres_chunk: dict = None,
):
    """Worker process for parallel sweeps to avoid pickling complex Numba objects."""
    import numba

    numba.set_num_threads(1)  # Prevent oversubscription inside workers

    # Reconstruct foil
    if "cst_u" in foil_kwargs:
        foil = SwiftFoil(
            cst_u=foil_kwargs["cst_u"],
            cst_l=foil_kwargs["cst_l"],
            npanel=foil_kwargs["npanel"],
        )
    elif "coords" in foil_kwargs:
        foil = SwiftFoil(coords=foil_kwargs["coords"], npanel=foil_kwargs["npanel"])
    else:
        foil = SwiftFoil(naca=foil_kwargs["naca"], npanel=foil_kwargs["npanel"])

    if getattr(base_args, "flap", None):
        foil.geom_flap(np.array([base_args.flap[0], 0.0]), base_args.flap[1])

    sv = getattr(base_args, "solver_verb", None)
    foil.param.verb = int(sv) if (sv is not None and int(sv) >= 2 and not bool(getattr(base_args, "quiet", False))) else 0
    foil.param.doplot = False
    foil.param.niglob = base_args.iter
    foil.param.ncrit = base_args.ncrit
    foil.param.Tu = base_args.turbulence
    foil.param.ks = base_args.roughness
    foil.param.xtr_upper, foil.param.xtr_lower = base_args.xtr[0], base_args.xtr[1]
    foil.param.timeout = base_args.timeout
    _configure_foil_controls(foil, base_args)

    base_alpha = base_args.alpha if base_args.alpha is not None else 0.0
    base_cl = base_args.cl
    base_re = base_args.re if base_args.re > 0 else 1e5
    base_ma = base_args.mach
    no_smart = bool(getattr(base_args, "no_smart", False))

    results = []
    prev_physics = False
    for i, val in enumerate(chunk):
        run_a, run_c, run_r, run_m = _resolve_sweep_targets(
            float(val), sweep_mode, base_alpha, base_cl, base_re, base_ma
        )
        res, prev_physics = _solve_sweep_point(
            foil,
            val=float(val),
            sweep_mode=sweep_mode,
            run_a=run_a,
            run_c=run_c,
            run_r=run_r,
            run_m=run_m,
            visc_flag=visc_flag,
            nres=nres_chunk,
            idx=i,
            prev_physics=prev_physics,
            no_smart=no_smart,
        )
        if res is not None:
            results.append(res)

    return results


def _print_sweep_row(res: Optional[dict], val: float, sweep_mode: str, has_flap: bool, visc_flag: bool) -> None:
    """Print one formatted sweep result row or failure line."""
    if res is not None:
        row = _format_sweep_row(res, has_flap, visc_flag, multi=False)
        if res.get("solver") == "AeroMoE":
            print(f"{Fore.YELLOW}{row}{Style.RESET_ALL}")
        else:
            print(row)
    elif sweep_mode == "cl":
        print(f"{Fore.RED} {val:6.3f} |    ---  | {val:8.4f} | -- FAILED TO CONVERGE --{Style.RESET_ALL}")
    else:
        print(f"{Fore.RED} {val:6.3f} |  -- FAILED TO CONVERGE --{Style.RESET_ALL}")


def run_sweep(
    foil: SwiftFoil,
    sweep_mode: str,
    sweep_vals: np.ndarray,
    base_args: argparse.Namespace,
    visc_flag: bool,
) -> List[dict]:
    """
    Executes a multi-point aerodynamic sweep.
    For alpha/cl sweeps, marches center-outward (0+a -> K, then 0 -> -D),
    runs a Pass-2 neighbor warm-start recovery for any gaps/fallback points,
    and reprints the final table in the exact user-requested input order.
    """
    base_alpha = base_args.alpha if base_args.alpha is not None else 0.0
    base_cl = base_args.cl
    base_re = base_args.re if base_args.re > 0 else 1e5
    base_ma = base_args.mach
    no_smart = bool(getattr(base_args, "no_smart", False))

    has_flap = foil.geom.xzhinge is not None
    header = _sweep_header(has_flap, visc_flag, multi=False)
    print(header)
    print("-" * len(header))

    orig_verb, orig_doplot = foil.param.verb, foil.param.doplot
    if orig_verb < 2:
        foil.param.verb = 0
    foil.param.doplot = False

    nres = _preseed_neural_polar(foil, sweep_vals, sweep_mode, base_re, base_ma, base_args) if visc_flag else None

    n_pts = len(sweep_vals)
    natural_order = list(range(n_pts))
    full_amn = bool(getattr(base_args, "full_amn", False))
    order_mode = str(getattr(base_args, "sweep_order", "auto") or "auto")
    no_pass2 = bool(getattr(base_args, "no_pass2", False))
    use_center_outward = sweep_mode in ("alpha", "cl") and not full_amn and (
        (order_mode == "center-outward" and n_pts >= 2)
        or (order_mode == "auto" and n_pts >= 3 and not no_smart)
    )
    if use_center_outward:
        nonneg_idxs = sorted(
            [i for i in natural_order if float(sweep_vals[i]) >= -1e-9],
            key=lambda i: abs(float(sweep_vals[i])),
        )
        neg_idxs = sorted(
            [i for i in natural_order if float(sweep_vals[i]) < -1e-9],
            key=lambda i: abs(float(sweep_vals[i])),
        )
        branch_order = nonneg_idxs + neg_idxs
        neg_start_pos = len(nonneg_idxs)
        anchor_idx = nonneg_idxs[0] if nonneg_idxs else neg_idxs[0]
    else:
        branch_order = natural_order
        neg_start_pos = n_pts
        anchor_idx = 0

    results_by_idx: Dict[int, Optional[dict]] = {}
    physics_ckpts: Dict[int, Any] = {}
    tried_pass2_pairs = set()
    prev_physics = False
    prev_phys_idx: Optional[int] = None

    for step_k, idx in enumerate(branch_order):
        if step_k == neg_start_pos and 0 < neg_start_pos < n_pts:
            if anchor_idx in physics_ckpts:
                foil._restore_viscous_state(physics_ckpts[anchor_idx])
                foil.glob.conv = True
                foil.post.is_neural_result = False
                prev_physics = True
                prev_phys_idx = anchor_idx
            else:
                prev_physics = False
                prev_phys_idx = None

        val = float(sweep_vals[idx])
        run_a, run_c, run_r, run_m = _resolve_sweep_targets(
            val, sweep_mode, base_alpha, base_cl, base_re, base_ma
        )
        warm_from_idx = prev_phys_idx if prev_physics else None
        res, prev_physics = _solve_sweep_point(
            foil,
            val=val,
            sweep_mode=sweep_mode,
            run_a=run_a,
            run_c=run_c,
            run_r=run_r,
            run_m=run_m,
            visc_flag=visc_flag,
            nres=nres,
            idx=idx,
            prev_physics=prev_physics,
            no_smart=no_smart,
        )
        results_by_idx[idx] = res
        if prev_physics:
            physics_ckpts[idx] = foil._snapshot_viscous_state()
            prev_phys_idx = idx
        else:
            if warm_from_idx is not None:
                tried_pass2_pairs.add((idx, warm_from_idx))
            prev_phys_idx = None
        _print_sweep_row(res, val, sweep_mode, has_flap, visc_flag)

    pass2_improved = False
    if visc_flag and not no_smart and not full_amn and not no_pass2 and n_pts >= 2 and physics_ckpts:
        for _ in range(2):
            round_improved = False
            for idx in branch_order:
                cur_res = results_by_idx.get(idx)
                if cur_res is not None and cur_res.get("solver") != "AeroMoE":
                    continue
                nbrs = [j for j in physics_ckpts if abs(j - idx) == 1 and (idx, j) not in tried_pass2_pairs]
                if not nbrs:
                    nbrs = [j for j in physics_ckpts if abs(j - idx) == 2 and (idx, j) not in tried_pass2_pairs]
                nbrs.sort(key=lambda j: abs(float(sweep_vals[j]) - float(sweep_vals[idx])))
                for j in nbrs[:2]:
                    tried_pass2_pairs.add((idx, j))
                    foil._restore_viscous_state(physics_ckpts[j])
                    foil.glob.conv = True
                    foil.post.is_neural_result = False
                    val = float(sweep_vals[idx])
                    run_a, run_c, run_r, run_m = _resolve_sweep_targets(
                        val, sweep_mode, base_alpha, base_cl, base_re, base_ma
                    )
                    res2, ok_phys = _solve_sweep_point(
                        foil,
                        val=val,
                        sweep_mode=sweep_mode,
                        run_a=run_a,
                        run_c=run_c,
                        run_r=run_r,
                        run_m=run_m,
                        visc_flag=visc_flag,
                        nres=nres,
                        idx=idx,
                        prev_physics=True,
                        no_smart=False,
                    )
                    if res2 is not None and res2.get("solver") != "AeroMoE":
                        results_by_idx[idx] = res2
                        if ok_phys:
                            physics_ckpts[idx] = foil._snapshot_viscous_state()
                        round_improved = True
                        pass2_improved = True
                        if not bool(getattr(base_args, "rearrange", False)):
                            _print_sweep_row(res2, val, sweep_mode, has_flap, visc_flag)
                        break
            if not round_improved:
                break

    if bool(getattr(base_args, "rearrange", False)) and (branch_order != natural_order or pass2_improved):
        print(f"\n[*] Re-arranged Polar Output ({sweep_vals[0]:.3f} -> {sweep_vals[-1]:.3f}):")
        print(header)
        print("-" * len(header))
        for idx in natural_order:
            _print_sweep_row(results_by_idx.get(idx), float(sweep_vals[idx]), sweep_mode, has_flap, visc_flag)

    foil.param.verb = orig_verb
    foil.param.doplot = orig_doplot
    return [results_by_idx[idx] for idx in natural_order if results_by_idx.get(idx) is not None]


def run_parallel_sweep(
    foil_kwargs: dict,
    sweep_mode: str,
    sweep_vals: np.ndarray,
    base_args: argparse.Namespace,
    visc_flag: bool,
    cores: int,
) -> List[dict]:
    import multiprocessing

    # --------------------------------------------------------------------------
    # VECTORIZED SWEEP PRE-SEEDING (Parallelized)
    # --------------------------------------------------------------------------
    nres = None
    if visc_flag and (sweep_mode == "alpha" or sweep_mode == "cl"):
        from .core import SwiftFoil

        if "cst_u" in foil_kwargs:
            temp_foil = SwiftFoil(
                cst_u=foil_kwargs["cst_u"],
                cst_l=foil_kwargs["cst_l"],
                npanel=foil_kwargs["npanel"],
            )
        elif "coords" in foil_kwargs:
            temp_foil = SwiftFoil(
                coords=foil_kwargs["coords"], npanel=foil_kwargs["npanel"]
            )
        else:
            temp_foil = SwiftFoil(
                naca=foil_kwargs["naca"], npanel=foil_kwargs["npanel"]
            )
        if getattr(base_args, "flap", None):
            temp_foil.geom_flap(np.array([base_args.flap[0], 0.0]), base_args.flap[1])
        _configure_foil_controls(temp_foil, base_args)
        re_val = base_args.re if base_args.re > 0 else 1e5
        nres = _preseed_neural_polar(
            temp_foil, sweep_vals, sweep_mode, re_val, base_args.mach, base_args
        )

    order_mode = str(getattr(base_args, "sweep_order", "auto") or "auto")
    if order_mode == "sequential":
        n_chunks = min(max(1, cores), max(1, len(sweep_vals)))
        chunks = list(np.array_split(sweep_vals, n_chunks)) if len(sweep_vals) > 0 else []
    else:
        # Center-Outward Branching Strategy
        # To maintain contiguous boundary layer memory, we split the sweep into
        # continuous sequences marching away from zero.
        zero_idx = np.argmin(np.abs(sweep_vals))

        pos_branch = sweep_vals[zero_idx:]
        neg_branch = sweep_vals[:zero_idx][::-1]

        # Distribute pos_branch into chunks (maintaining outward order)
        pos_chunks = [pos_branch] if len(pos_branch) > 0 else []
        neg_chunks = [neg_branch] if len(neg_branch) > 0 else []

        # If we have many cores, we can subdivide further, but for BL continuity
        # it's best to stick to 2 threads (Pos/Neg) unless the sweep is huge.
        if cores > 2:
            if len(pos_branch) > 10:
                pos_chunks = np.array_split(pos_branch, max(1, cores // 2))
            if len(neg_branch) > 10:
                neg_chunks = np.array_split(neg_branch, max(1, cores // 2))

        chunks = pos_chunks + neg_chunks

    # Align nres dictionary with the new chunked and reordered sweep_vals
    nres_chunks = []
    if nres is not None:
        n_sweep = len(sweep_vals)
        for chunk in chunks:
            if len(chunk) == 0:
                nres_chunks.append(None)
                continue
            idxs = [int(np.argmin(np.abs(sweep_vals - val))) for val in chunk]
            chunk_dict = {}
            for key, arr in nres.items():
                if key == "xn" or not hasattr(arr, "__len__") or len(arr) != n_sweep:
                    chunk_dict[key] = arr
                else:
                    chunk_dict[key] = np.asarray([arr[i] for i in idxs])
            nres_chunks.append(chunk_dict)
    else:
        nres_chunks = [None] * len(chunks)

    pool_args = [
        (chunk, foil_kwargs, sweep_mode, base_args, visc_flag, nres_c)
        for chunk, nres_c in zip(chunks, nres_chunks)
        if len(chunk) > 0
    ]

    header = f"{'Parallel Execution':>18} | {'Using ' + str(len(pool_args)) + ' Cores':>15}"
    print(header)
    print("-" * len(header))

    import sys

    if sys.platform == "win32":
        try:
            from .core import SwiftFoil

            dummy = SwiftFoil(naca="0012", npanel=20)
            dummy.param.niglob = 1
            dummy.param.verb = 0
            dummy.param.doplot = False
            dummy.solve(smart_step=False)
        except:
            pass

    results = []
    with multiprocessing.Pool(processes=cores) as pool:
        for chunk_results in pool.starmap(_sweep_worker, pool_args):
            results.extend(chunk_results)

    # Sort results by the sweep variable to maintain order
    results.sort(key=lambda x: x["sweep_var"])
    return results


def _format_multi_row(r: dict, has_flap: bool, visc_flag: bool) -> str:
    return _format_sweep_row(r, has_flap, visc_flag, multi=True)


def _run_multi_polar_pair(
    foil: SwiftFoil,
    mach_val: float,
    re_val: float,
    inner_mode: str,
    inner_vals: np.ndarray,
    base_args: argparse.Namespace,
    visc_flag: bool,
    live_print: bool = True,
) -> List[dict]:
    """Run an inner alpha/cl sequence for a single (Mach, Re) condition."""
    results = []
    nres = (
        _preseed_neural_polar(foil, inner_vals, inner_mode, re_val, mach_val, base_args)
        if visc_flag
        else None
    )

    has_flap = foil.geom.xzhinge is not None
    no_smart = bool(getattr(base_args, "no_smart", False))
    prev_physics = False
    for i, val in enumerate(inner_vals):
        run_a, run_c = (None, float(val)) if inner_mode == "cl" else (float(val), None)
        res, prev_physics = _solve_sweep_point(
            foil,
            val=float(val),
            sweep_mode=inner_mode,
            run_a=run_a,
            run_c=run_c,
            run_r=float(re_val),
            run_m=float(mach_val),
            visc_flag=visc_flag,
            nres=nres,
            idx=i,
            prev_physics=prev_physics,
            no_smart=no_smart,
            re_val=float(re_val),
            mach_val=float(mach_val),
        )
        if res is not None:
            if live_print:
                row = _format_sweep_row(res, has_flap, visc_flag, multi=True)
                if res.get("solver") == "AeroMoE":
                    print(f"{Fore.YELLOW}{row}{Style.RESET_ALL}")
                else:
                    print(row)
            results.append(res)
        elif live_print:
            display_val = 0.0 if abs(float(val)) < 1e-4 else float(val)
            if inner_mode == "cl":
                print(f"{Fore.RED} {re_val:9.2e} | {mach_val:5.3f} |    ---  | {display_val:8.4f} | -- FAILED TO CONVERGE --{Style.RESET_ALL}")
            else:
                print(f"{Fore.RED} {re_val:9.2e} | {mach_val:5.3f} | {display_val:7.3f} |  -- FAILED TO CONVERGE --{Style.RESET_ALL}")

    return results


def _multi_sweep_worker(
    pairs_chunk: List[tuple],
    foil_kwargs: dict,
    inner_mode: str,
    inner_vals: np.ndarray,
    base_args: argparse.Namespace,
    visc_flag: bool,
) -> List[dict]:
    import numba
    numba.set_num_threads(1)

    if "cst_u" in foil_kwargs:
        foil = SwiftFoil(cst_u=foil_kwargs["cst_u"], cst_l=foil_kwargs["cst_l"], npanel=foil_kwargs["npanel"])
    elif "coords" in foil_kwargs:
        foil = SwiftFoil(coords=foil_kwargs["coords"], npanel=foil_kwargs["npanel"])
    else:
        foil = SwiftFoil(naca=foil_kwargs["naca"], npanel=foil_kwargs["npanel"])

    if getattr(base_args, "flap", None):
        foil.geom_flap(np.array([base_args.flap[0], 0.0]), base_args.flap[1])

    sv = getattr(base_args, "solver_verb", None)
    foil.param.verb = int(sv) if (sv is not None and int(sv) >= 2 and not bool(getattr(base_args, "quiet", False))) else 0
    foil.param.doplot = False
    foil.param.niglob = base_args.iter
    foil.param.ncrit = base_args.ncrit
    foil.param.Tu = base_args.turbulence
    foil.param.ks = base_args.roughness
    foil.param.xtr_upper, foil.param.xtr_lower = base_args.xtr[0], base_args.xtr[1]
    foil.param.timeout = base_args.timeout
    _configure_foil_controls(foil, base_args)

    out = []
    for pair_idx, mach_val, re_val in pairs_chunk:
        pair_res = _run_multi_polar_pair(
            foil, mach_val, re_val, inner_mode, inner_vals, base_args, visc_flag, live_print=False
        )
        for r in pair_res:
            r["_order"] = pair_idx
        out.extend(pair_res)
    return out


def run_multi_sweep(
    foil: SwiftFoil,
    foil_kwargs: dict,
    inner_mode: str,
    inner_vals: np.ndarray,
    r_vals: np.ndarray,
    m_vals: np.ndarray,
    base_args: argparse.Namespace,
    visc_flag: bool,
    cores: int,
) -> List[dict]:
    """Execute a combined multi-dimensional sweep over Mach x Re x (Alpha or Cl)."""
    import multiprocessing

    has_flap = foil.geom.xzhinge is not None
    header = _sweep_header(has_flap, visc_flag, multi=True)

    pairs = [
        (idx, float(m), float(r))
        for idx, (m, r) in enumerate((m, r) for m in m_vals for r in r_vals)
    ]

    if cores > 1 and len(pairs) > 1:
        n_workers = min(cores, len(pairs))
        print(f"Parallel Multi-Sweep | {len(pairs)} (Mach, Re) conditions x {len(inner_vals)} points | {n_workers} Cores")
        print(header)
        print("-" * len(header))

        if sys.platform == "win32":
            try:
                dummy = SwiftFoil(naca="0012", npanel=20)
                dummy.param.niglob = 1
                dummy.param.verb = 0
                dummy.param.doplot = False
                dummy.solve(smart_step=False)
            except Exception:
                pass

        slices = [pairs[i::n_workers] for i in range(n_workers)]
        pool_args = [
            (sl, foil_kwargs, inner_mode, inner_vals, base_args, visc_flag)
            for sl in slices if sl
        ]
        results = []
        with multiprocessing.Pool(processes=n_workers) as pool:
            for chunk_res in pool.starmap(_multi_sweep_worker, pool_args):
                results.extend(chunk_res)
        results.sort(key=lambda r: (r.pop("_order", 0), r["alpha"] if inner_mode == "alpha" else r["cl"]))
        for r in results:
            row = _format_sweep_row(r, has_flap, visc_flag, multi=True)
            if r.get("solver") == "AeroMoE":
                print(f"{Fore.YELLOW}{row}{Style.RESET_ALL}")
            else:
                print(row)
        return results

    print(header)
    print("-" * len(header))
    orig_verb, orig_doplot = foil.param.verb, foil.param.doplot
    foil.param.verb = 0
    foil.param.doplot = False
    results = []
    for _, mach_val, re_val in pairs:
        results.extend(
            _run_multi_polar_pair(
                foil, mach_val, re_val, inner_mode, inner_vals, base_args, visc_flag, live_print=True
            )
        )
    foil.param.verb = orig_verb
    foil.param.doplot = orig_doplot
    return results


# ==============================================================================
#  MAIN ROUTING SEQUENCE
# ==============================================================================


def main() -> None:
    """Master entry point for SwiftFoil CLI."""
    parser = create_parser()
    args = parser.parse_args()

    # --------------------------------------------------------------------------
    # 1. Web GUI Dispatch
    # --------------------------------------------------------------------------
    if args.gui:
        import subprocess

        print_swiftfoil_banner()
        print("\n🚀 Initializing SwiftFoil Streamlit Web Engine...")
        app_path = os.path.join(os.getcwd(), "app.py")
        if not os.path.exists(app_path):
            app_path = os.path.join(os.path.dirname(__file__), "app.py")
        if not os.path.exists(app_path):
            print_error(
                "Fatal: Cannot locate app.py. Ensure you are in the SwiftFoil package directory."
            )
            sys.exit(1)
        subprocess.run(["streamlit", "run", app_path])
        sys.exit(0)

    # --------------------------------------------------------------------------
    # 2. Input Validation
    # --------------------------------------------------------------------------
    if not args.naca and not args.file and not args.cst:
        parser.error(
            "CLI Mode requires Geometry. Please specify --naca, --file, or --cst. (Use --gui for dashboard)."
        )

    from .geometry import validate_naca_code
    from .utils import generate_sweep_values

    if args.naca:
        try:
            args.naca = validate_naca_code(args.naca)
        except ValueError as exc:
            parser.error(str(exc))
    if args.panels < 4:
        parser.error("--panels must be >= 4.")
    if args.flap and not (0.0 <= float(args.flap[0]) <= 1.0):
        parser.error("--flap X_HINGE must lie within [0.0, 1.0].")
    if args.adapt < 0:
        parser.error("--adapt cycles must be >= 0.")
    if args.cores < 1:
        parser.error("--cores must be >= 1.")
    if args.iter < 1:
        parser.error("--iter must be >= 1.")
    if args.timeout <= 0:
        parser.error("--timeout must be > 0.")
    if not (0.0 <= float(args.mach) < 1.0):
        parser.error(f"--mach must lie in subsonic range [0.0, 1.0) (got {args.mach}).")
    if args.re < 0.0:
        parser.error("--re must be >= 0.")
    if args.ncrit <= 0.0:
        parser.error("--ncrit must be > 0.")
    if args.turbulence < 0.0 or args.roughness < 0.0:
        parser.error("--turbulence (-Tu) and --roughness (-ks) must be >= 0.")
    if not (0.0 <= float(args.xtr[0]) <= 1.0 and 0.0 <= float(args.xtr[1]) <= 1.0):
        parser.error("--xtr TOP BOTTOM must lie within [0.0, 1.0].")
    if args.no_amn and args.full_amn:
        parser.error("--no-amn and --full-amn cannot be used together.")
    if args.no_amn_fallback and args.full_amn:
        parser.error("--no-amn-fallback and --full-amn cannot be used together.")
    if args.relax is not None and not (0.0 < float(args.relax) <= 2.0):
        parser.error("--relax must lie within (0.0, 2.0].")
    if args.rtol is not None and float(args.rtol) <= 0.0:
        parser.error("--rtol must be strictly > 0.")

    if not args.quiet:
        print_swiftfoil_banner()

    import numba

    numba.set_num_threads(args.cores)
    if not args.quiet:
        print_info(f"Numba LLVM Threading configured for {args.cores} cores.")

    # --------------------------------------------------------------------------
    # 3. Core Geometry Instantiation
    # --------------------------------------------------------------------------
    foil_kwargs = {"npanel": args.panels}
    if args.cst:
        cst_u, cst_l = args.cst[:4], args.cst[4:]
        foil_kwargs.update({"cst_u": cst_u, "cst_l": cst_l})
        foil = SwiftFoil(**foil_kwargs)
    elif args.file:
        coords = load_coordinate_file(args.file)
        foil_kwargs.update({"coords": coords})
        foil = SwiftFoil(**foil_kwargs)
        foil.geom.name = f"Custom ({os.path.basename(args.file)})"
    else:
        foil_kwargs.update({"naca": args.naca})
        foil = SwiftFoil(**foil_kwargs)

    # Apply Kinematics
    if args.flap:
        hinge = np.array([args.flap[0], 0.0])
        foil.geom_flap(hinge, args.flap[1])
        if not args.quiet:
            print_info(
                f"Kinematics: TE Flap deployed. Hinge X/c = {args.flap[0]}, Deflection = {args.flap[1]}°"
            )

    # --------------------------------------------------------------------------
    # 4. Engine Parameter Configuration
    # --------------------------------------------------------------------------
    foil.param.verb = 0 if args.quiet else (args.solver_verb if args.solver_verb is not None else 1)
    foil.param.niglob = args.iter
    foil.param.ncrit = args.ncrit
    foil.param.Tu = args.turbulence
    foil.param.ks = args.roughness
    foil.param.xtr_upper, foil.param.xtr_lower = args.xtr[0], args.xtr[1]
    foil.param.timeout = args.timeout
    _configure_foil_controls(foil, args)
    foil.param.doplot = args.plot or (args.output is not None)
    if args.output:
        foil.post.rfile = args.output

    has_pos_rseq = args.rseq is not None and max(args.rseq[0], args.rseq[1]) > 0
    visc_flag = args.viscous or args.full_amn or (args.re > 0) or has_pos_rseq
    if visc_flag and args.re == 0 and not has_pos_rseq:
        args.re = 1e5  # Default initialization

    if visc_flag and not args.no_amn:
        from .neural_init import get_aeromoe_unavailable_message, is_aeromoe_available

        if not is_aeromoe_available():
            missing_msg = get_aeromoe_unavailable_message()
            if args.full_amn:
                parser.error(missing_msg)
            elif not args.quiet:
                print_warning(missing_msg)

    # Calculate and Display PROFOIL Exact Geometric Diagnostics
    if not args.quiet:
        geo = analyze_geometry(foil)
        print(
            f"\n{Fore.CYAN}[*] Loaded Geometry: {foil.geom.name} | Total Panels: {args.panels}"
        )
        print(
            f"[*] Thickness: {geo['t_max'] * 100:.2f}% at {geo['x_t_max'] * 100:.1f}% c"
        )
        print(
            f"[*] Camber:    {geo['c_max'] * 100:.2f}% at {geo['x_c_max'] * 100:.1f}% c"
        )
        print(f"[*] LE Radius: {geo['le_radius']:.5f}{Style.RESET_ALL}")
        if visc_flag or args.mseq is not None:
            from .core import compute_effective_ncrit

            re_disp = f"[{args.rseq[0]:.2e}..{args.rseq[1]:.2e}]" if args.rseq is not None else f"{args.re:.2e}"
            ma_disp = f"[{args.mseq[0]:.3f}..{args.mseq[1]:.3f}]" if args.mseq is not None else f"{args.mach:.3f}"
            eff_ncrit = compute_effective_ncrit(args.ncrit, args.turbulence, args.roughness)
            env_parts = []
            if args.turbulence > 0.0:
                env_parts.append(f"Tu={args.turbulence:g}")
            if args.roughness > 0.0:
                env_parts.append(f"ks={args.roughness:g}")
            ncrit_disp = f"{eff_ncrit:.2f} ({', '.join(env_parts)})" if env_parts else f"{eff_ncrit}"
            print(
                f"{Fore.CYAN}[*] Aerodynamics: Re = {re_disp} | Mach = {ma_disp} | Ncrit = {ncrit_disp}{Style.RESET_ALL}\n"
            )

    # --------------------------------------------------------------------------
    # 5. Routing: Sweep vs Single Point Analysis
    # --------------------------------------------------------------------------
    if args.aseq and args.cseq:
        parser.error("argument --cseq: not allowed with argument --aseq")

    def generate_sweep(seq):
        try:
            return generate_sweep_values(seq[0], seq[1], seq[2], max_points=5000)
        except ValueError as exc:
            parser.error(str(exc))

    active_seqs = [
        name for name, flag in [("alpha", args.aseq), ("cl", args.cseq), ("mach", args.mseq), ("re", args.rseq)]
        if flag is not None
    ]

    if args.mseq is not None:
        m_chk = generate_sweep(args.mseq)
        if np.any(m_chk < 0.0) or np.any(m_chk >= 1.0):
            parser.error("--mseq values must lie in subsonic range [0.0, 1.0).")
    if args.rseq is not None:
        r_chk = generate_sweep(args.rseq)
        if np.any(r_chk <= 0.0):
            parser.error("--rseq values must be strictly > 0.")

    if len(active_seqs) == 1:
        sweep_mode = active_seqs[0]
        seq_map = {"alpha": args.aseq, "cl": args.cseq, "mach": args.mseq, "re": args.rseq}
        sweep_vals = generate_sweep(seq_map[sweep_mode])

        if not args.quiet:
            print_header(
                f"Executing Parametric {sweep_mode.upper()} Sweep ({len(sweep_vals)} points)"
            )

        active_cores = args.cores
        if active_cores == 1 and len(sweep_vals) > 100 and not args.full_amn:
            active_cores = max(1, os.cpu_count() // 2)

        t_sweep = time.perf_counter()
        if active_cores > 1:
            polar_results = run_parallel_sweep(
                foil_kwargs, sweep_mode, sweep_vals, args, visc_flag, active_cores
            )
            has_flap = foil.geom.xzhinge is not None
            header = _sweep_header(has_flap, visc_flag, multi=False)
            print(header)
            print("-" * len(header))
            for r in polar_results:
                row = _format_sweep_row(r, has_flap, visc_flag, multi=False)
                if r.get("solver") == "AeroMoE":
                    print(f"{Fore.YELLOW}{row}{Style.RESET_ALL}")
                else:
                    print(row)
        else:
            polar_results = run_sweep(foil, sweep_mode, sweep_vals, args, visc_flag)
        elapsed_sweep = time.perf_counter() - t_sweep

        if args.sensitivities:
            print_warning("--sensitivities is currently supported for single-point analysis (-a / -c) only.")
        if args.summary:
            _print_sweep_summary(polar_results, len(sweep_vals), elapsed_sweep)
        if args.polar:
            write_polar_csv(args.polar, foil.geom.name, polar_results)
        if args.json_polar:
            write_polar_json(args.json_polar, foil.geom.name, polar_results)
        if (args.plot or args.output) and polar_results:
            from .postprocess import plot_polar

            plot_polar(polar_results, foil_name=foil.geom.name, rfile=args.output)

    elif len(active_seqs) >= 2:
        inner_mode = "cl" if (args.cseq is not None or (args.aseq is None and args.cl is not None)) else "alpha"
        if args.cseq is not None:
            inner_vals = generate_sweep(args.cseq)
        elif args.aseq is not None:
            inner_vals = generate_sweep(args.aseq)
        elif args.cl is not None:
            inner_vals = np.array([float(args.cl)])
        else:
            inner_vals = np.array([args.alpha if args.alpha is not None else 0.0])

        r_vals = generate_sweep(args.rseq) if args.rseq is not None else np.array([args.re if args.re > 0 else 1e5])
        m_vals = generate_sweep(args.mseq) if args.mseq is not None else np.array([args.mach])
        total_pts = len(inner_vals) * len(r_vals) * len(m_vals)

        if not args.quiet:
            print_header(
                f"Executing Multi-Dimensional Sweep ({len(m_vals)} Mach x {len(r_vals)} Re x {len(inner_vals)} {inner_mode.upper()} = {total_pts} points)"
            )

        active_cores = args.cores
        if active_cores == 1 and total_pts > 100 and not args.full_amn:
            active_cores = max(1, os.cpu_count() // 2)

        t_sweep = time.perf_counter()
        polar_results = run_multi_sweep(
            foil, foil_kwargs, inner_mode, inner_vals, r_vals, m_vals, args, visc_flag, active_cores
        )
        elapsed_sweep = time.perf_counter() - t_sweep

        if args.sensitivities:
            print_warning("--sensitivities is currently supported for single-point analysis (-a / -c) only.")
        if args.summary:
            _print_sweep_summary(polar_results, total_pts, elapsed_sweep)
        if args.polar:
            write_polar_csv(args.polar, foil.geom.name, polar_results)
        if args.json_polar:
            write_polar_json(args.json_polar, foil.geom.name, polar_results)
        if (args.plot or args.output) and polar_results:
            from .postprocess import plot_polar

            plot_polar(polar_results, foil_name=foil.geom.name, rfile=args.output)

    else:
        # --------------------------------------------------------------------------
        # 5. Single Point Analysis Execution
        # --------------------------------------------------------------------------
        if args.alpha is None and args.cl is None:
            print_error(
                "Aero-state undefined. Please specify --alpha or --cl for single-point analysis."
            )
            sys.exit(1)

        req_a = args.alpha if args.alpha is not None else 0.0
        req_c = args.cl

        # Mathematical Stagnation Singularity Bypass
        if req_a == 0.0 and req_c is None:
            req_a = 0.001
        if req_c == 0.0 and args.alpha is None:
            req_c = 0.0001

        # Execute Solver (Smart Stepping handles deep stall & Cl-targeting automatically)
        if req_c is not None:
            foil.setoper(cl=req_c, Re=args.re, Ma=args.mach, visc=visc_flag)
        else:
            foil.setoper(alpha=req_a, Re=args.re, Ma=args.mach, visc=visc_flag)

        try:
            # Smart-stepping is enabled by default to ensure maximum convergence stability
            foil.solve(smart_step=not args.no_smart)
            if args.no_smart and visc_flag and not args.full_amn and not foil.glob.conv and foil._neural_enabled():
                foil.oper.initbl = True
                foil.oper.use_neural = True
                try:
                    foil.solve(smart_step=False)
                except Exception:
                    foil.glob.conv = False
                finally:
                    foil.oper.use_neural = False
                if not foil.glob.conv:
                    foil.solve_pure_amn()
        except Exception as e:
            print(f"{Fore.RED}[✗] Fatal Engine Crash: {e}{Style.RESET_ALL}")
            sys.exit(1)

        # --------------------------------------------------------------------------
        # 6. Adaptive Mesh Refinement (Triggered by --adapt)
        # --------------------------------------------------------------------------
        if foil.glob.conv and args.adapt > 0 and not args.full_amn:
            print(
                f"\n{Fore.MAGENTA}[>>] Activating Adaptive Curvature & Pressure-Gradient Mesh Refinement ({args.adapt} cycles)...{Style.RESET_ALL}"
            )
            foil.param.verb = 0  # Silence intermediate solver steps
            foil.refine_panels_adaptive(
                max_cycles=args.adapt, tol=1e-3, use_pressure_gradient=True
            )

        if not foil.glob.conv:
            print_error(
                "Solver diverged. The airfoil has likely experienced massive flow separation (Deep Stall)."
            )
            sys.exit(1)

        # --------------------------------------------------------------------------
        # Check Final Adherence
        # --------------------------------------------------------------------------
        if args.alpha is not None and abs(foil.oper.alpha - args.alpha) > 0.05:
            print_error(
                f"Solver stabilized at {foil.oper.alpha:.3f}°, but failed to reach target alpha {args.alpha}°."
            )
            sys.exit(1)

        if args.cl is not None and abs(foil.post.cl - args.cl) > 0.005:
            print_error(
                f"Solver stabilized at Cl {foil.post.cl:.4f}, but failed to reach target Cl {args.cl}."
            )
            sys.exit(1)

        # --------------------------------------------------------------------------
        # 7. Final Results Formatting
        # --------------------------------------------------------------------------
        print_header("AERODYNAMIC INTEGRATION RESULTS", char="-")
        solver_used = getattr(foil.post, "solver_source", "IBL" if visc_flag else "Inviscid")
        print(f"  Solver:       {solver_used}")
        print(f"  Alpha:        {foil.oper.alpha:8.4f} deg")
        print(f"  Cl:           {foil.post.cl:8.4f}")
        print(f"  Cm:           {foil.post.cm:8.4f}")
        if foil.geom.xzhinge is not None:
            print(f"  Ch (Flap):    {foil.post.ch:8.4f}")

        if visc_flag:
            print(f"  Cd (total):   {foil.post.cd:8.5f}")
            print(f"  Cd_pressure:  {foil.post.cdp:8.5f}")
            print(f"  Cd_friction:  {foil.post.cdf:8.5f}")
            ld = foil.post.cl / foil.post.cd if foil.post.cd > 0 else 0.0
            print(f"  L/D:          {ld:8.2f}")
            print(f"  Xtr_upper:    {foil.vsol.Xt[1, 1]:8.4f} (x/c)")
            print(f"  Xtr_lower:    {foil.vsol.Xt[0, 1]:8.4f} (x/c)")
        else:
            print(f"  Cd (inviscid):{foil.post.cdpi:8.5f}")

        # Biot-Savart Off-Body Velocity
        if args.vel:
            try:
                Vx, Vz = get_offbody_velocity(foil, args.vel[0], args.vel[1])
                Vmag = np.sqrt(Vx**2 + Vz**2)
                print(
                    f"\n  Induced Off-Body Velocity at ({args.vel[0]}, {args.vel[1]}):"
                )
                print(f"    Vx = {Vx:.6f}, Vz = {Vz:.6f}, |V| = {Vmag:.6f}")
            except Exception as e:
                print_warning(f"Could not compute off-body velocity: {e}")

        # Coupled Discrete Adjoint Sensitivities
        if args.sensitivities:
            if args.full_amn or getattr(foil.post, "is_neural_result", False):
                print_warning(
                    "Adjoint sensitivities require a converged physics IBL/Inviscid solution (unavailable for AeroMoE surrogate)."
                )
            else:
                try:
                    sens = foil.compute_sensitivities(include_flow=visc_flag)
                    print_header("COUPLED ADJOINT SENSITIVITIES", char="-")
                    ga = sens["alpha"]
                    if visc_flag:
                        print(
                            f"  d/dAlpha (/deg): dCl={ga['cl']:+.6f} | dCd={ga['cd']:+.6f} | dCm={ga['cm']:+.6f}"
                            + (f" | d(L/D)={ga['l_d']:+.4f}" if "l_d" in ga else "")
                        )
                        gre = sens["re"]
                        gma = sens["mach"]
                        print(
                            f"  d/dRe:           dCl={gre['cl']:+.3e} | dCd={gre['cd']:+.3e} | dCm={gre['cm']:+.3e}"
                        )
                        print(
                            f"  d/dMach:         dCl={gma['cl']:+.6f} | dCd={gma['cd']:+.6f} | dCm={gma['cm']:+.6f}"
                        )
                    else:
                        print(
                            f"  d/dAlpha (/deg): dCl={ga['cl']:+.6f} | dCm={ga['cm']:+.6f}"
                        )
                    if "cst_u" in sens and "cst_l" in sens:
                        print("  CST Shape Gradients (w0..w3):")
                        for label, blk in (("Upper", sens["cst_u"]), ("Lower", sens["cst_l"])):
                            cl_s = ", ".join(f"{v:+.4f}" for v in blk["cl"])
                            cd_s = ", ".join(f"{v:+.5f}" for v in blk["cd"])
                            cm_s = ", ".join(f"{v:+.4f}" for v in blk["cm"])
                            print(f"    {label} dCl/dw: [{cl_s}]")
                            print(f"    {label} dCd/dw: [{cd_s}]")
                            print(f"    {label} dCm/dw: [{cm_s}]")
                except Exception as e:
                    print_warning(f"Could not compute adjoint sensitivities: {e}")

        # Data Export & Plotting
        if args.export:
            foil.export_results(args.export)
        if args.plot or args.output:
            from .postprocess import plot_results

            plot_results(foil)

    if not args.quiet:
        print_success("SwiftFoil analysis stream terminated normally.")


if __name__ == "__main__":
    main()
