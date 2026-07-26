"""
================================================================================
FILE: cli.py
PROJECT: SwiftFoil / AeroForgeX
================================================================================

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
  - Forced Transition (e^N method) and boundary layer tripping
  - Adaptive Mesh Refinement based on curvature and pressure gradients
  - Deep Stall Continuation (Fidkowski's robust convergence strategy)
  - Flap kinematics and hinge moment extraction
  - Full data export (CSV/JSON/Polars) and Matplotlib visualization

Author: SwiftFoil Team
Version: 1.1.0
================================================================================
"""

import argparse
import sys
import os
import csv
import json
import numpy as np
from typing import List, Optional

# ==============================================================================
# TERMINAL UI & COLORAMA SETUP
# ==============================================================================
# We attempt to load colorama to provide rich, color-coded terminal outputs.
# If unavailable, we gracefully fallback to standard ASCII text.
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
    Safely loads airfoil coordinates from raw .dat/.txt files.
    The Geometry engine later processes these to remove Selig/Lednicer anomalies.
    """
    coords = []
    try:
        with open(filepath, "r") as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) >= 2:
                    try:
                        coords.append([float(parts[0]), float(parts[1])])
                    except ValueError:
                        print_warning(f"Skipping non-numeric line {line_num}: {line}")
        if not coords:
            raise ValueError("No valid coordinates found.")
        return np.array(coords).T
    except Exception as e:
        print_error(f"Failed to load coordinate file '{filepath}': {e}")
        sys.exit(1)


def write_polar_csv(filepath: str, foil_name: str, results: List[dict]) -> None:
    """Writes accumulated sweep matrices into a professional CFD-grade Polar CSV."""
    if not results:
        print_warning("No converged results available to write to polar.")
        return
    try:
        with open(filepath, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["# SWIFTFOIL AERODYNAMIC POLAR"])
            writer.writerow([f"# Airfoil: {foil_name}"])
            writer.writerow([])
            headers = list(results[0].keys())
            writer.writerow(headers)
            for r in results:
                writer.writerow([r[h] for h in headers])
        print_success(f"Polar generated successfully: {os.path.abspath(filepath)}")
    except Exception as e:
        print_error(f"Failed to write polar file: {e}")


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
PROFESSIONAL USAGE EXAMPLES:
  -------------------------------------------------------------------------
  1. Launch the Interactive Web Dashboard (No other args required):
     %(prog)s --gui

  2. Standard Viscous Analysis (NACA 2412, Re=3M, Alpha=5 deg):
     %(prog)s -n 2412 -a 5 -r 3e6 -v

  3. Custom Airfoil Alpha Sweep (Save Polar to CSV):
     %(prog)s -f my_airfoil.dat --aseq -4 15 1 -r 5e5 --polar ah93_polar.csv

  4. CST Airfoil Generation & Adaptive Refinement:
     %(prog)s --cst 0.1 0.2 0.2 0.1 -0.1 -0.2 -0.2 -0.1 -a 4 -r 1e6 --adapt 2

  5. Flap Deflection Analysis (Hinge at 0.75 chord, 10 deg Down):
     %(prog)s -n 0012 --flap 0.75 10 -a 2 -r 1e6 --plot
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
    sweep_group = parser.add_argument_group("📈 Parametric Sweeps (Choose One)")
    sweep_mode = sweep_group.add_mutually_exclusive_group()
    sweep_mode.add_argument(
        "--aseq",
        nargs=3,
        metavar=("START", "END", "STEP"),
        type=float,
        help="Execute an Alpha Sweep (Angle of Attack).",
    )
    sweep_mode.add_argument(
        "--cseq",
        nargs=3,
        metavar=("START", "END", "STEP"),
        type=float,
        help="Execute a Cl Sweep (Target Lift Coefficient).",
    )
    sweep_mode.add_argument(
        "--mseq",
        nargs=3,
        metavar=("START", "END", "STEP"),
        type=float,
        help="Execute a Mach Number Compressibility Sweep.",
    )
    sweep_mode.add_argument(
        "--rseq",
        nargs=3,
        metavar=("START", "END", "STEP"),
        type=float,
        help="Execute a Reynolds Number Sweep (Logarithmic or Linear).",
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
        help="Chord-based Reynolds Number. Setting this > 0 automatically enables Viscous mode.",
    )
    phys_group.add_argument(
        "-m",
        "--mach",
        type=float,
        default=0.0,
        help="Freestream Mach number for Karman-Tsien compressibility correction (Valid: 0.0 - ~0.8).",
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
        help="Disable Deep Stall Continuation and Smart-Stepping. Forces raw direct solve.",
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

    return parser


# ==============================================================================
#  SWEEP EXECUTION ENGINE
# ==============================================================================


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
    from .neural_init import apply_neural_overlay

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

    foil.param.verb = 0
    foil.param.doplot = False
    foil.param.niglob = base_args.iter
    foil.param.ncrit = base_args.ncrit
    foil.param.xtr_upper, foil.param.xtr_lower = base_args.xtr[0], base_args.xtr[1]

    base_alpha = base_args.alpha if base_args.alpha is not None else 0.0
    base_cl = base_args.cl
    base_re = base_args.re if base_args.re > 0 else 1e5
    base_ma = base_args.mach

    results = []
    prev_conv = False
    for i, val in enumerate(chunk):
        foil.oper.initbl = (i == 0) or (not prev_conv)
        foil.oper.redowake = not foil.oper.initbl

        run_a, run_c, run_r, run_m = base_alpha, base_cl, base_re, base_ma
        if sweep_mode == "alpha":
            run_a, run_c = val, None
        elif sweep_mode == "cl":
            run_a, run_c = 0.0, val
        elif sweep_mode == "re":
            run_r = val
        elif sweep_mode == "mach":
            run_m = val

        if run_a == 0.0 and run_c is None:
            run_a = 0.001
        if run_c == 0.0 and run_a is None:
            run_c = 0.0001

        if run_c is not None:
            foil.setoper(cl=run_c, Re=run_r, Ma=run_m, visc=visc_flag)
        else:
            foil.setoper(alpha=run_a, Re=run_r, Ma=run_m, visc=visc_flag)

        try:
            foil.solve(smart_step=False)
        except:
            pass

        # NEW: Neural Nudge (Tier 2 Fast-Retry for Parallel Sweeps)
        if (
            not foil.glob.conv
            and visc_flag
            and nres_chunk is not None
            and (sweep_mode == "alpha" or sweep_mode == "cl")
        ):
            try:
                if sweep_mode == "cl":
                    foil.oper.alpha = float(nres_chunk["target_alphas"][i])
                apply_neural_overlay(foil, res=nres_chunk, batch_idx=i)
                foil.solve(smart_step=False)
            except:
                pass

        if not foil.glob.conv and visc_flag:
            try:
                foil.solve(smart_step=True)
            except:
                pass

        if foil.glob.conv:
            display_val = 0.0 if abs(val) < 1e-4 else val
            res = {
                "sweep_var": display_val,
                "alpha": foil.oper.alpha,
                "cl": foil.post.cl,
                "cd": foil.post.cd if visc_flag else foil.post.cdpi,
                "cm": foil.post.cm,
            }
            if visc_flag:
                ld = foil.post.cl / foil.post.cd if foil.post.cd > 0 else 0.0
                res.update(
                    {
                        "l_d": ld,
                        "xt_up": foil.vsol.Xt[1, 1],
                        "xt_lo": foil.vsol.Xt[0, 1],
                    }
                )
            results.append(res)

        prev_conv = foil.glob.conv

    return results


def run_sweep(
    foil: SwiftFoil,
    sweep_mode: str,
    sweep_vals: np.ndarray,
    base_args: argparse.Namespace,
    visc_flag: bool,
) -> List[dict]:
    """
    Executes a multi-point aerodynamic sweep.
    For viscous alpha sweeps, uses the two-pass neighbour-interpolation engine.
    Maintains Boundary Layer state memory between contiguous points to vastly
    accelerate Newton-Raphson convergence and navigate complex stall regimes.
    """
    results = []
    base_alpha = base_args.alpha if base_args.alpha is not None else 0.0
    base_cl = base_args.cl
    base_re = base_args.re if base_args.re > 0 else 1e5
    base_ma = base_args.mach

    # Matrix Table Header
    header = f"{'Iter':>6} | {'Alpha':>7} | {'Cl':>8} | {'Cd':>8} | {'Cm':>8}"
    if foil.geom.xzhinge is not None:
        header += f" | {'Ch':>8}"
    if visc_flag:
        header += f" | {'L/D':>7} | {'Xt_Up':>6} | {'Xt_Lo':>6}"

    print(header)
    print("-" * len(header))

    # Temporarily silence verbose inner-solver logs to keep the sweep table clean
    orig_verb, orig_doplot = foil.param.verb, foil.param.doplot
    foil.param.verb = 0
    foil.param.doplot = False

    # --------------------------------------------------------------------------
    # VECTORIZED SWEEP PRE-SEEDING (NEW Optimization)
    # --------------------------------------------------------------------------
    # Pre-compute the entire polar using the Neural Engine in one forward pass.
    # This provides high-fidelity starting guesses for EVERY point in the sweep.
    nres = None
    if visc_flag and (sweep_mode == "alpha" or sweep_mode == "cl"):
        from .neural_init import run_neural_inference

        try:
            target_alphas = sweep_vals
            if sweep_mode == "cl":
                # For Cl sweeps, we must first map target Cl -> Alpha using a dense Neural Polar
                ref_alphas = np.linspace(-8, 22, 61)
                ref_res = run_neural_inference(
                    ref_alphas,
                    base_args.re,
                    base_args.ncrit,
                    base_args.xtr[0],
                    base_args.xtr[1],
                    foil.foil.x[0, :],
                    foil.foil.x[1, :],
                    force_fallback=True,
                )
                from scipy.interpolate import interp1d

                # Sort for interpolation safety
                sort_idx = np.argsort(ref_res["CL"])
                cl_to_alpha = interp1d(
                    ref_res["CL"][sort_idx],
                    ref_alphas[sort_idx],
                    kind="linear",
                    fill_value="extrapolate",
                )
                target_alphas = cl_to_alpha(sweep_vals)

            nres = run_neural_inference(
                target_alphas,
                base_args.re,
                base_args.ncrit,
                base_args.xtr[0],
                base_args.xtr[1],
                foil.foil.x[0, :],
                foil.foil.x[1, :],
                force_fallback=True,
            )
            nres["target_alphas"] = target_alphas
        except:
            nres = None

    # --------------------------------------------------------------------------
    # CENTER-OUTWARD SWEEP SCHEDULING
    # --------------------------------------------------------------------------
    # Always start at the point closest to alpha=0 (most benign for the solver).
    # This ensures a clean attached-flow cold start, then warm-continuation outward.
    exec_indices = list(range(len(sweep_vals)))
    forward_pass = exec_indices
    backward_pass = []
    if len(sweep_vals) > 1:
        diffs = np.diff(sweep_vals)
        if np.all(diffs >= 0) or np.all(diffs <= 0):
            # Pick the index with smallest |alpha| (or midpoint if all same sign)
            zero_idx = int(np.argmin(np.abs(sweep_vals)))
            forward_pass = list(range(zero_idx, len(sweep_vals)))
            backward_pass = list(range(zero_idx - 1, -1, -1))
            exec_indices = forward_pass + backward_pass

    prev_conv = False
    last_conv_alpha = sweep_vals[int(np.argmin(np.abs(sweep_vals)))]  # start near zero
    # Pre-allocate results list to maintain original order for the returned list
    unordered_results = [None] * len(sweep_vals)

    for step_idx, i in enumerate(exec_indices):
        val = sweep_vals[i]
        
        # IBL MEMORY: Initialize a blank boundary layer on the very first step,
        # when switching passes (e.g. jumping from +20 back to -1), 
        # OR if the previous step failed to converge.
        is_pass_switch = (step_idx == len(forward_pass)) if 'forward_pass' in locals() else False
        foil.oper.initbl = (step_idx == 0) or is_pass_switch or (not prev_conv)
        foil.oper.redowake = not foil.oper.initbl

        run_a, run_c, run_r, run_m = base_alpha, base_cl, base_re, base_ma
        if sweep_mode == "alpha":
            run_a, run_c = val, None
        elif sweep_mode == "cl":
            run_a, run_c = 0.0, val
        elif sweep_mode == "re":
            run_r = val
        elif sweep_mode == "mach":
            run_m = val

        # STAGNATION SINGULARITY PREVENTION:
        # A perfectly symmetric airfoil at precisely 0.0 Alpha causes a
        # division-by-zero math crash. We offset it by 0.001 degrees.
        if run_a == 0.0 and run_c is None:
            run_a = 0.001
        if run_c == 0.0 and run_a is None:
            run_c = 0.0001

        if run_c is not None:
            foil.setoper(cl=run_c, Re=run_r, Ma=run_m, visc=visc_flag)
        else:
            foil.setoper(alpha=run_a, Re=run_r, Ma=run_m, visc=visc_flag)

        # ── SWEEP-OPTIMIZED SOLVE STRATEGY ──────────────────────────────────────
        is_cold = foil.oper.initbl
        orig_niglob = foil.param.niglob

        # Cold starts (first point or pass-switch) get a larger Newton budget.
        # High-camber airfoils need more iterations to converge from scratch.
        if is_cold:
            foil.param.niglob = max(200, orig_niglob * 2)

        # For cold starts: pre-inject neural BL profile before Newton begins.
        if is_cold and visc_flag and nres is not None and sweep_mode in ("alpha", "cl"):
            if sweep_mode == "cl":
                foil.oper.alpha = float(nres["target_alphas"][i])
            foil.oper.use_neural = True
        else:
            foil.oper.use_neural = False

        # Attempt 1: Direct solve (warm-started or neural-seeded)
        try:
            foil.solve(smart_step=False)
        except:
            pass

        foil.param.niglob = orig_niglob  # restore for sub-steps and retries

        # Attempt 2: If warm-start failed, try sub-step continuation.
        # Walk half-steps from the last known good alpha toward target alpha,
        # building a better warm-start state before re-attempting the target.
        if not foil.glob.conv and not is_cold and sweep_mode == "alpha":
            step_size = abs(val - last_conv_alpha)
            if step_size > 0.05:  # Only sub-step if there's a real gap to bridge
                n_sub = max(2, int(np.ceil(step_size / 0.5)))  # ~0.5° sub-steps
                sub_alphas = np.linspace(last_conv_alpha, val, n_sub + 1)[1:]  # exclude start
                for sub_a in sub_alphas[:-1]:  # Walk intermediate sub-steps
                    foil.oper.initbl = False
                    foil.oper.redowake = True
                    foil.oper.use_neural = False
                    foil.setoper(alpha=sub_a, Re=run_r, Ma=run_m, visc=visc_flag)
                    try:
                        foil.solve(smart_step=False)
                    except:
                        pass
                    if not foil.glob.conv:
                        break  # Sub-step itself failed, give up on sub-stepping
                # Restore the actual target alpha and retry
                foil.oper.initbl = False
                foil.oper.redowake = True
                foil.oper.use_neural = False
                foil.setoper(alpha=val, Re=run_r, Ma=run_m, visc=visc_flag)
                try:
                    foil.solve(smart_step=False)
                except:
                    pass

        # Attempt 3: If still not converged, retry with neural seeding
        if (
            not foil.glob.conv
            and visc_flag
            and nres is not None
            and sweep_mode in ("alpha", "cl")
        ):
            if sweep_mode == "cl":
                foil.oper.alpha = float(nres["target_alphas"][i])
            foil.oper.initbl = True
            foil.oper.use_neural = True
            foil.setoper(alpha=run_a, Re=run_r, Ma=run_m, visc=visc_flag)
            try:
                foil.solve(smart_step=False)
            except:
                pass

        foil.oper.use_neural = False

        is_valid = foil.glob.conv
        if is_valid and sweep_mode == "alpha" and abs(foil.oper.alpha - val) > 0.1:
            is_valid = False
        if is_valid and sweep_mode == "cl" and abs(foil.post.cl - val) > 0.01:
            is_valid = False

        if is_valid:
            # For cleaner reporting, if drift is within tolerance, show intended value
            print_alpha = (
                val
                if sweep_mode == "alpha" and abs(foil.oper.alpha - val) < 0.1
                else foil.oper.alpha
            )
            print_cl = (
                val
                if sweep_mode == "cl" and abs(foil.post.cl - val) < 0.01
                else foil.post.cl
            )

            display_val = 0.0 if abs(val) < 1e-4 else val
            row = f" {display_val:6.3f} | {print_alpha:7.3f} | {print_cl:8.4f} | "
            row += f"{foil.post.cd if visc_flag else foil.post.cdpi:8.5f} | {foil.post.cm:8.4f}"

            res = {
                "sweep_var": display_val,
                "alpha": foil.oper.alpha,
                "cl": foil.post.cl,
                "cd": foil.post.cd if visc_flag else foil.post.cdpi,
                "cm": foil.post.cm,
                "source": "physics"
            }

            if foil.geom.xzhinge is not None:
                row += f" | {foil.post.ch:8.4f}"
                res["ch"] = foil.post.ch

            if visc_flag:
                ld = foil.post.cl / foil.post.cd if foil.post.cd > 0 else 0.0
                row += f" | {ld:7.2f} | {foil.vsol.Xt[1, 1]:6.3f} | {foil.vsol.Xt[0, 1]:6.3f}"
                res.update(
                    {
                        "l_d": ld,
                        "xt_up": foil.vsol.Xt[1, 1],
                        "xt_lo": foil.vsol.Xt[0, 1],
                    }
                )

            print(row)
            unordered_results[i] = res
        else:
            # Check for neural fallback result — print with [NN] tag
            if foil.glob.conv and getattr(foil.post, 'is_neural_result', False):
                display_val = 0.0 if abs(val) < 1e-4 else val
                row = f" {display_val:6.3f} | {foil.oper.alpha:7.3f} | {foil.post.cl:8.4f} | "
                row += f"{foil.post.cd:8.5f} | {foil.post.cm:8.4f}"
                if visc_flag:
                    ld = foil.post.cl / foil.post.cd if foil.post.cd > 0 else 0.0
                    row += f" | {ld:7.2f} |  [NN] |  [NN]"
                print(f"{Fore.YELLOW}{row}  ← Neural Estimate{Style.RESET_ALL}")
                unordered_results[i] = {
                    "sweep_var": display_val, "alpha": foil.oper.alpha,
                    "cl": foil.post.cl, "cd": foil.post.cd, "cm": foil.post.cm,
                    "l_d": ld if visc_flag else 0.0,
                    "source": "neural"
                }
            else:
                print(f"{Fore.RED} {val:6.3f} |  -- FAILED TO CONVERGE --{Style.RESET_ALL}")
                unordered_results[i] = {
                    "sweep_var": val, "alpha": foil.oper.alpha,
                    "cl": 0.0, "cd": 0.0, "cm": 0.0,
                    "l_d": 0.0, "source": "failed"
                }

        prev_conv = foil.glob.conv
        if prev_conv and sweep_mode == "alpha":
            last_conv_alpha = val

    results = unordered_results
    foil.param.verb = orig_verb
    foil.param.doplot = orig_doplot

    # Pass 2: Neighbor Interpolation for Failed/Neural points
    # Replace Neural output with interpolated physical values from i-3..i+3
    from scipy.interpolate import interp1d
    for i, res in enumerate(results):
        if res.get("source") in ("neural", "failed"):
            # Find up to 3 valid physics results before and after
            left_ok = [r for r in results[:i][::-1] if r.get("source") == "physics"][:3]
            right_ok = [r for r in results[i+1:] if r.get("source") == "physics"][:3]
            all_ok = sorted(left_ok + right_ok, key=lambda x: x["sweep_var"])

            if len(all_ok) >= 2:
                x_pts = np.array([r["sweep_var"] for r in all_ok])
                kind = "cubic" if len(x_pts) >= 4 else "linear"
                kw = dict(kind=kind, fill_value="extrapolate", bounds_error=False)

                for key in ["alpha", "cl", "cd", "cm", "l_d", "xt_up", "xt_lo", "ch"]:
                    if key in all_ok[0]:
                        y_pts = np.array([r[key] for r in all_ok])
                        interp_func = interp1d(x_pts, y_pts, **kw)
                        res[key] = float(interp_func(res["sweep_var"]))
                
                res["source"] = "interpolated"

    # Print final consolidated table
    print("\n" + "=" * 88)
    print("                      Final Interpolated Polar".center(88))
    print("=" * 88)
    
    # Rebuild header for final print
    header = f"{'Iter':>6} | {'Alpha':>7} | {'Cl':>8} | {'Cd':>8} | {'Cm':>8}"
    if foil.geom.xzhinge is not None:
        header += f" | {'Ch':>8}"
    if visc_flag:
        header += f" | {'L/D':>7} | {'Xt_Up':>6} | {'Xt_Lo':>6}"
        
    print(header)
    print("-" * len(header))
    
    for res in results:
        row = f" {res['sweep_var']:6.3f} | {res['alpha']:7.3f} | {res['cl']:8.4f} | "
        row += f"{res['cd']:8.5f} | {res['cm']:8.4f}"
        if foil.geom.xzhinge is not None and "ch" in res:
            row += f" | {res['ch']:8.4f}"
        if visc_flag:
            row += f" | {res.get('l_d', 0.0):7.2f} | {res.get('xt_up', 0.0):6.3f} | {res.get('xt_lo', 0.0):6.3f}"
        
        if res.get("source") == "interpolated":
            print(f"{Fore.GREEN}{row}  [Interpolated]{Style.RESET_ALL}")
        elif res.get("source") == "neural":
            print(f"{Fore.YELLOW}{row}  [Neural]{Style.RESET_ALL}")
        elif res.get("source") == "failed":
            print(f"{Fore.RED} {res['sweep_var']:6.3f} |  -- FAILED TO CONVERGE --{Style.RESET_ALL}")
        else:
            print(row)

    return results

    """
    Executes a multi-point aerodynamic sweep.
    Maintains Boundary Layer state memory between contiguous points to vastly
    accelerate Newton-Raphson convergence and navigate complex stall regimes.
    """
    results = []
    base_alpha = base_args.alpha if base_args.alpha is not None else 0.0
    base_cl = base_args.cl
    base_re = base_args.re if base_args.re > 0 else 1e5
    base_ma = base_args.mach

    # Matrix Table Header
    header = f"{'Iter':>6} | {'Alpha':>7} | {'Cl':>8} | {'Cd':>8} | {'Cm':>8}"
    if foil.geom.xzhinge is not None:
        header += f" | {'Ch':>8}"
    if visc_flag:
        header += f" | {'L/D':>7} | {'Xt_Up':>6} | {'Xt_Lo':>6}"

    print(header)
    print("-" * len(header))

    # Temporarily silence verbose inner-solver logs to keep the sweep table clean
    orig_verb, orig_doplot = foil.param.verb, foil.param.doplot
    foil.param.verb = 0
    foil.param.doplot = False

    # --------------------------------------------------------------------------
    # VECTORIZED SWEEP PRE-SEEDING (NEW Optimization)
    # --------------------------------------------------------------------------
    # Pre-compute the entire polar using the Neural Engine in one forward pass.
    # This provides high-fidelity starting guesses for EVERY point in the sweep.
    nres = None
    if visc_flag and (sweep_mode == "alpha" or sweep_mode == "cl"):
        from .neural_init import run_neural_inference

        try:
            target_alphas = sweep_vals
            if sweep_mode == "cl":
                # For Cl sweeps, we must first map target Cl -> Alpha using a dense Neural Polar
                ref_alphas = np.linspace(-8, 22, 61)
                ref_res = run_neural_inference(
                    ref_alphas,
                    base_args.re,
                    base_args.ncrit,
                    base_args.xtr[0],
                    base_args.xtr[1],
                    foil.foil.x[0, :],
                    foil.foil.x[1, :],
                    force_fallback=True,
                )
                from scipy.interpolate import interp1d

                # Sort for interpolation safety
                sort_idx = np.argsort(ref_res["CL"])
                cl_to_alpha = interp1d(
                    ref_res["CL"][sort_idx],
                    ref_alphas[sort_idx],
                    kind="linear",
                    fill_value="extrapolate",
                )
                target_alphas = cl_to_alpha(sweep_vals)

            nres = run_neural_inference(
                target_alphas,
                base_args.re,
                base_args.ncrit,
                base_args.xtr[0],
                base_args.xtr[1],
                foil.foil.x[0, :],
                foil.foil.x[1, :],
                force_fallback=True,
            )
            nres["target_alphas"] = target_alphas
        except:
            nres = None

    prev_conv = False
    for i, val in enumerate(sweep_vals):
        # IBL MEMORY: Only initialize a blank boundary layer on the very first step
        # OR if the previous step failed to converge (to prevent continuing from garbage states).
        foil.oper.initbl = (i == 0) or (not prev_conv)
        foil.oper.redowake = not foil.oper.initbl

        run_a, run_c, run_r, run_m = base_alpha, base_cl, base_re, base_ma
        if sweep_mode == "alpha":
            run_a, run_c = val, None
        elif sweep_mode == "cl":
            run_a, run_c = 0.0, val
        elif sweep_mode == "re":
            run_r = val
        elif sweep_mode == "mach":
            run_m = val

        # STAGNATION SINGULARITY PREVENTION:
        # A perfectly symmetric airfoil at precisely 0.0 Alpha causes a
        # division-by-zero math crash. We offset it by 0.001 degrees.
        if run_a == 0.0 and run_c is None:
            run_a = 0.001
        if run_c == 0.0 and run_a is None:
            run_c = 0.0001

        if run_c is not None:
            foil.setoper(cl=run_c, Re=run_r, Ma=run_m, visc=visc_flag)
        else:
            foil.setoper(alpha=run_a, Re=run_r, Ma=run_m, visc=visc_flag)

        # First Attempt: Fast direct solve using previous boundary layer memory
        try:
            foil.solve(smart_step=False)
        except:
            pass

        # NEW: Neural Nudge (Tier 2 Fast-Retry for Sweeps)
        if (
            not foil.glob.conv
            and visc_flag
            and nres is not None
            and (sweep_mode == "alpha" or sweep_mode == "cl")
        ):
            from .neural_init import apply_neural_overlay

            try:
                # If Cl-targeting, use the neural-predicted alpha as the starting guess
                if sweep_mode == "cl":
                    foil.oper.alpha = float(nres["target_alphas"][i])

                apply_neural_overlay(foil, res=nres, batch_idx=i)
                foil.solve(smart_step=False)
            except:
                pass

        # Second Attempt: If stall broke the matrix, trigger the Smart Stepper
        if not foil.glob.conv and visc_flag:
            try:
                foil.solve(smart_step=True)
            except:
                pass

        is_valid = foil.glob.conv
        if is_valid and sweep_mode == "alpha" and abs(foil.oper.alpha - val) > 0.1:
            is_valid = False
        if is_valid and sweep_mode == "cl" and abs(foil.post.cl - val) > 0.01:
            is_valid = False

        if is_valid:
            # For cleaner reporting, if drift is within tolerance, show intended value
            print_alpha = (
                val
                if sweep_mode == "alpha" and abs(foil.oper.alpha - val) < 0.1
                else foil.oper.alpha
            )
            print_cl = (
                val
                if sweep_mode == "cl" and abs(foil.post.cl - val) < 0.01
                else foil.post.cl
            )

            display_val = 0.0 if abs(val) < 1e-4 else val
            row = f" {display_val:6.3f} | {print_alpha:7.3f} | {print_cl:8.4f} | "
            row += f"{foil.post.cd if visc_flag else foil.post.cdpi:8.5f} | {foil.post.cm:8.4f}"

            res = {
                "sweep_var": display_val,
                "alpha": foil.oper.alpha,
                "cl": foil.post.cl,
                "cd": foil.post.cd if visc_flag else foil.post.cdpi,
                "cm": foil.post.cm,
                "source": "physics"
            }

            if foil.geom.xzhinge is not None:
                row += f" | {foil.post.ch:8.4f}"
                res["ch"] = foil.post.ch

            if visc_flag:
                ld = foil.post.cl / foil.post.cd if foil.post.cd > 0 else 0.0
                row += f" | {ld:7.2f} | {foil.vsol.Xt[1, 1]:6.3f} | {foil.vsol.Xt[0, 1]:6.3f}"
                res.update(
                    {
                        "l_d": ld,
                        "xt_up": foil.vsol.Xt[1, 1],
                        "xt_lo": foil.vsol.Xt[0, 1],
                    }
                )

            print(row)
            results.append(res)
        else:
            # Check for neural fallback result — print with [NN] tag
            if foil.glob.conv and getattr(foil.post, 'is_neural_result', False):
                display_val = 0.0 if abs(val) < 1e-4 else val
                row = f" {display_val:6.3f} | {foil.oper.alpha:7.3f} | {foil.post.cl:8.4f} | "
                row += f"{foil.post.cd:8.5f} | {foil.post.cm:8.4f}"
                if visc_flag:
                    ld = foil.post.cl / foil.post.cd if foil.post.cd > 0 else 0.0
                    row += f" | {ld:7.2f} |  [NN] |  [NN]"
                print(f"{Fore.YELLOW}{row}  ← Neural Estimate{Style.RESET_ALL}")
                results.append({
                    "sweep_var": display_val, "alpha": foil.oper.alpha,
                    "cl": foil.post.cl, "cd": foil.post.cd, "cm": foil.post.cm,
                    "l_d": ld if visc_flag else 0.0,
                    "source": "neural"
                })
            else:
                print(f"{Fore.RED} {val:6.3f} |  -- FAILED TO CONVERGE --{Style.RESET_ALL}")
                results.append({
                    "sweep_var": val, "alpha": foil.oper.alpha,
                    "cl": 0.0, "cd": 0.0, "cm": 0.0,
                    "l_d": 0.0, "source": "failed"
                })


        prev_conv = foil.glob.conv

    foil.param.verb = orig_verb
    foil.param.doplot = orig_doplot
    return results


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
        from .neural_init import run_neural_inference
        from .core import SwiftFoil

        try:
            # Create a temporary foil to get the coordinates for inference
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

            target_alphas = sweep_vals
            if sweep_mode == "cl":
                ref_alphas = np.linspace(-8, 22, 61)
                ref_res = run_neural_inference(
                    ref_alphas,
                    base_args.re,
                    base_args.ncrit,
                    base_args.xtr[0],
                    base_args.xtr[1],
                    temp_foil.foil.x[0, :],
                    temp_foil.foil.x[1, :],
                    force_fallback=True,
                )
                from scipy.interpolate import interp1d

                sort_idx = np.argsort(ref_res["CL"])
                cl_to_alpha = interp1d(
                    ref_res["CL"][sort_idx],
                    ref_alphas[sort_idx],
                    kind="linear",
                    fill_value="extrapolate",
                )
                target_alphas = cl_to_alpha(sweep_vals)

            nres = run_neural_inference(
                target_alphas,
                base_args.re,
                base_args.ncrit,
                base_args.xtr[0],
                base_args.xtr[1],
                temp_foil.foil.x[0, :],
                temp_foil.foil.x[1, :],
                force_fallback=True,
            )
            nres["target_alphas"] = target_alphas
        except:
            nres = None

    chunks = np.array_split(sweep_vals, cores)

    # Split nres into chunks as well
    nres_chunks = []
    if nres is not None:
        idx = 0
        for chunk in chunks:
            chunk_len = len(chunk)
            if chunk_len == 0:
                nres_chunks.append(None)
                continue

            # Slice each array in the dictionary
            chunk_dict = {key: val[idx : idx + chunk_len] for key, val in nres.items()}
            nres_chunks.append(chunk_dict)
            idx += chunk_len
    else:
        nres_chunks = [None] * len(chunks)

    pool_args = []
    chunk_idx = 0
    for chunk in chunks:
        if len(chunk) > 0:
            pool_args.append(
                (
                    chunk,
                    foil_kwargs,
                    sweep_mode,
                    base_args,
                    visc_flag,
                    nres_chunks[chunk_idx],
                )
            )
            chunk_idx += 1

    header = f"{'Parallel Execution':>18} | {'Using ' + str(cores) + ' Cores':>15}"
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

    # Pass 2: Neighbor Interpolation for Failed/Neural points
    # Replace Neural output with interpolated physical values from i-3..i+3
    from scipy.interpolate import interp1d
    for i, res in enumerate(results):
        if res.get("source") in ("neural", "failed"):
            # Find up to 3 valid physics results before and after
            left_ok = [r for r in results[:i][::-1] if r.get("source") == "physics"][:3]
            right_ok = [r for r in results[i+1:] if r.get("source") == "physics"][:3]
            all_ok = sorted(left_ok + right_ok, key=lambda x: x["sweep_var"])

            if len(all_ok) >= 2:
                x_pts = np.array([r["sweep_var"] for r in all_ok])
                kind = "cubic" if len(x_pts) >= 4 else "linear"
                kw = dict(kind=kind, fill_value="extrapolate", bounds_error=False)

                for key in ["alpha", "cl", "cd", "cm", "l_d", "xt_up", "xt_lo", "ch"]:
                    if key in all_ok[0]:
                        y_pts = np.array([r[key] for r in all_ok])
                        interp_func = interp1d(x_pts, y_pts, **kw)
                        res[key] = float(interp_func(res["sweep_var"]))
                
                res["source"] = "interpolated"
                print_info(f"Replaced neural/failed result at {res['sweep_var']} with interpolation from neighbors.")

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
    foil.param.verb = 0 if args.quiet else 1
    foil.param.niglob = args.iter
    foil.param.ncrit = args.ncrit
    foil.param.xtr_upper, foil.param.xtr_lower = args.xtr[0], args.xtr[1]
    foil.param.timeout = args.timeout
    foil.param.doplot = args.plot or (args.output is not None)
    if args.output:
        foil.post.rfile = args.output

    visc_flag = args.viscous or (args.re > 0)
    if visc_flag and args.re == 0:
        args.re = 1e5  # Default initialization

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
        if visc_flag:
            print(
                f"{Fore.CYAN}[*] Aerodynamics: Re = {args.re:.2e} | Mach = {args.mach:.3f} | Ncrit = {args.ncrit}{Style.RESET_ALL}\n"
            )

    # --------------------------------------------------------------------------
    # 5. Routing: Sweep vs Single Point Analysis
    # --------------------------------------------------------------------------
    sweep_mode, sweep_vals = None, None

    def generate_sweep(seq):
        if seq[2] == 0: return np.array([seq[0]])
        start, end, step = seq[0], seq[1], seq[2]
        vals = np.arange(start, end + step * 0.0001, step).tolist()
        if vals[-1] < end - 1e-7:
            vals.append(end)
        return np.round(vals, decimals=4)

    if args.aseq:
        sweep_mode = "alpha"
        sweep_vals = generate_sweep(args.aseq)
    elif args.cseq:
        sweep_mode = "cl"
        sweep_vals = generate_sweep(args.cseq)
    elif args.mseq:
        sweep_mode = "mach"
        sweep_vals = generate_sweep(args.mseq)
    elif args.rseq:
        sweep_mode = "re"
        sweep_vals = generate_sweep(args.rseq)

    if sweep_mode is not None:
        if not args.quiet:
            print_header(
                f"Executing Parametric {sweep_mode.upper()} Sweep ({len(sweep_vals)} points)"
            )

        active_cores = args.cores
        if active_cores == 1 and len(sweep_vals) > 100:
            # Auto-parallelization for large sweeps
            active_cores = max(1, os.cpu_count() // 2)

        if active_cores > 1:
            polar_results = run_parallel_sweep(
                foil_kwargs, sweep_mode, sweep_vals, args, visc_flag, active_cores
            )
            # Re-print results nicely for parallel jobs
            for r in polar_results:
                print(
                    f" {r['sweep_var']:6.3f} | {r['alpha']:7.3f} | {r['cl']:8.4f} | {r['cd']:8.5f} | {r['cm']:8.4f}"
                )
        else:
            polar_results = run_sweep(foil, sweep_mode, sweep_vals, args, visc_flag)

        if args.polar:
            write_polar_csv(args.polar, foil.geom.name, polar_results)
        if (args.plot or args.output) and polar_results:
            from .postprocess import plot_polar

            plot_polar(polar_results, foil_name=foil.geom.name)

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
        except Exception as e:
            print(f"{Fore.RED}[✗] Fatal Engine Crash: {e}{Style.RESET_ALL}")
            sys.exit(1)

        # --------------------------------------------------------------------------
        # 6. Adaptive Mesh Refinement (Triggered by --adapt)
        # --------------------------------------------------------------------------
        if foil.glob.conv and args.adapt > 0:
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
