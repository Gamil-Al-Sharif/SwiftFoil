"""
==============================================================================
FILE: benchmark_ibl_suite.py
PROJECT: SwiftFoil — High-Performance Coupled Aerodynamic Solver
DEVELOPER: Gamil Abdullah Al-Sharif & Yahya Abdullah Al-Wazer
DEPARTMENT: Mechanical Engineering, Sana'a, Yemen
CONTACT: mely104haja@gmail.com
==============================================================================
MIT License
Copyright (c) 2022-2026 Gamil Abdullah Al-Sharif & Yahya Abdullah Al-Wazir
==============================================================================
DESCRIPTION:
    Pure-IBL 12-airfoil x 4-regime stress benchmark suite for SwiftFoil.
==============================================================================
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import contextlib
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from swiftfoil import neural_init, viscous
from swiftfoil.core import SwiftFoil
from swiftfoil.geometry import parse_coordinate_text
from swiftfoil.utils import norm2


ALPHAS = [float(a) for a in range(-10, 18, 2)]  # [-10, -8, ..., +16]

REGIMES: List[Dict[str, Any]] = [
    {"name": "low_re", "Re": 1.5e5, "Ma": 0.05, "xtr_u": 1.0, "xtr_l": 1.0},
    {"name": "cruise", "Re": 2.0e6, "Ma": 0.15, "xtr_u": 1.0, "xtr_l": 1.0},
    {"name": "compressible", "Re": 6.0e6, "Ma": 0.55, "xtr_u": 1.0, "xtr_l": 1.0},
    {"name": "forced_trip", "Re": 1.0e6, "Ma": 0.10, "xtr_u": 0.05, "xtr_l": 0.10},
]

AIRFOIL_SPECS: List[Dict[str, Any]] = [
    {"id": "naca0012", "label": "NACA 0012", "naca": "0012"},
    {"id": "naca0021", "label": "NACA 0021", "naca": "0021"},
    {"id": "naca2412", "label": "NACA 2412", "naca": "2412"},
    {"id": "naca4412", "label": "NACA 4412", "naca": "4412"},
    {"id": "naca7412", "label": "NACA 7412", "naca": "7412"},
    {"id": "naca8412", "label": "NACA 8412", "naca": "8412"},
    {"id": "naca4412_flap", "label": "NACA 4412 Flap (+10 deg)", "naca": "4412", "flap": (0.75, 10.0)},
    {"id": "e387", "label": "Eppler 387 (.dat)", "dat": "e387.dat"},
    {"id": "clarky", "label": "Clark-Y (.dat)", "dat": "clarky.dat"},
    {"id": "sd7037", "label": "SD7037 (.dat)", "dat": "sd7037.dat"},
    {"id": "s1223", "label": "Selig S1223 (.dat)", "dat": "s1223.dat"},
    {"id": "rg15", "label": "RG-15 (.dat)", "dat": "rg15.dat"},
]


@contextlib.contextmanager
def pure_ibl_mode():
    """Strictly disable AeroMoE_Net initialization and pure neural fallback."""
    orig_avail = neural_init._AEROMOE_AVAILABLE
    orig_domain = neural_init.is_neural_domain
    orig_infer = neural_init.run_neural_inference
    orig_fb_alpha = SwiftFoil._apply_pure_neural_fallback
    orig_fb_cl = SwiftFoil._apply_pure_neural_cl_fallback

    neural_init._AEROMOE_AVAILABLE = False
    neural_init.is_neural_domain = lambda *a, **kw: False
    neural_init.run_neural_inference = lambda *a, **kw: None
    SwiftFoil._apply_pure_neural_fallback = lambda self, *a, **kw: False
    SwiftFoil._apply_pure_neural_cl_fallback = lambda self, *a, **kw: False
    try:
        yield
    finally:
        neural_init._AEROMOE_AVAILABLE = orig_avail
        neural_init.is_neural_domain = orig_domain
        neural_init.run_neural_inference = orig_infer
        SwiftFoil._apply_pure_neural_fallback = orig_fb_alpha
        SwiftFoil._apply_pure_neural_cl_fallback = orig_fb_cl


class _NewtonTracker:
    """Thread-local style tracker wrapping viscous.solve_coupled without editing solver files."""

    def __init__(self) -> None:
        self.reset_point()

    def reset_point(self) -> None:
        self.total_iters: int = 0
        self.last_iters: int = 0
        self.last_reason: Optional[str] = None
        self.saw_nan: bool = False
        self.saw_singular: bool = False
        self.saw_timeout: bool = False
        self.last_rnorms: List[float] = []


@contextlib.contextmanager
def track_newton_solver(tracker: _NewtonTracker):
    """Instrument build_glob_sys, solve_glob, and solve_coupled to measure iters and failure modes."""
    orig_build = viscous.build_glob_sys
    orig_solve_glob = viscous.solve_glob
    orig_solve_coupled = viscous.solve_coupled

    def wrapped_build(M):
        tracker.total_iters += 1
        tracker.last_iters += 1
        orig_build(M)
        rn = float(norm2(M.glob.R))
        if math.isnan(rn) or math.isinf(rn):
            tracker.saw_nan = True
        else:
            tracker.last_rnorms.append(rn)

    def wrapped_solve_glob(M, rebuild_jac=True):
        try:
            return orig_solve_glob(M, rebuild_jac=rebuild_jac)
        except np.linalg.LinAlgError:
            tracker.saw_singular = True
            raise
        except ValueError as exc:
            if "NaN" in str(exc) or "Inf" in str(exc):
                tracker.saw_nan = True
            raise
        except RuntimeError:
            tracker.saw_singular = True
            raise

    def wrapped_solve_coupled(M):
        tracker.last_iters = 0
        tracker.last_rnorms = []
        t_start = time.perf_counter()
        orig_solve_coupled(M)
        dt = time.perf_counter() - t_start
        timeout_lim = M.param.timeout if M.param.timeout is not None else 8.0
        if not M.glob.conv:
            if dt >= 0.95 * timeout_lim:
                tracker.saw_timeout = True
                tracker.last_reason = "timeout"
            elif tracker.saw_nan:
                tracker.last_reason = "NaN"
            elif tracker.saw_singular:
                tracker.last_reason = "Jacobian singularity"
            else:
                rns = tracker.last_rnorms
                if len(rns) >= 5:
                    tail = rns[-min(len(rns), 10) :]
                    spread = max(tail[-5:]) - min(tail[-5:])
                    diffs = np.diff(tail)
                    sign_flips = int(np.sum(diffs[:-1] * diffs[1:] < 0.0)) if len(diffs) >= 2 else 0
                    if sign_flips >= 2 and spread >= 1e-4:
                        tracker.last_reason = "limit-cycle"
                    elif spread < 1e-4 or (len(rns) >= 20 and min(tail) > 0.98 * min(rns)):
                        tracker.last_reason = "stagnation"
                    else:
                        tracker.last_reason = "limit-cycle" if sign_flips >= 1 else "stagnation"
                else:
                    tracker.last_reason = "stagnation"
        else:
            tracker.last_reason = None

    viscous.build_glob_sys = wrapped_build
    viscous.solve_glob = wrapped_solve_glob
    viscous.solve_coupled = wrapped_solve_coupled
    try:
        yield
    finally:
        viscous.build_glob_sys = orig_build
        viscous.solve_glob = orig_solve_glob
        viscous.solve_coupled = orig_solve_coupled


def _build_airfoil(spec: Dict[str, Any], npanel: int = 160) -> Optional[SwiftFoil]:
    if "naca" in spec:
        foil = SwiftFoil(naca=spec["naca"], npanel=npanel)
    elif "dat" in spec:
        dat_path = REPO_ROOT / "Airfoils" / spec["dat"]
        if not dat_path.exists():
            return None
        coords = parse_coordinate_text(dat_path.read_text(encoding="utf-8", errors="replace"))
        if coords is None:
            return None
        foil = SwiftFoil(coords=coords, npanel=npanel)
    else:
        return None

    if "flap" in spec:
        xh, eta = spec["flap"]
        foil.geom_flap(np.array([float(xh), 0.0]), float(eta))
    foil.geom.name = spec["label"]
    return foil


def _warmup_numba() -> None:
    with pure_ibl_mode():
        foil = SwiftFoil(naca="0012", npanel=160)
        foil.setoper(alpha=0.0, Re=1e6, Ma=0.1, visc=True)
        foil.param.verb = 0
        foil.solve(smart_step=True)


def _run_polar_task(task: Tuple[Any, ...]) -> Tuple[int, int, str, str, List[Dict[str, Any]]]:
    """Run one (airfoil, regime) polar in strict pure-IBL or hybrid mode."""
    if len(task) == 7:
        a_idx, r_idx, spec, reg, timeout, npanel, smart_step = task
        hybrid = False
    else:
        a_idx, r_idx, spec, reg, timeout, npanel, smart_step, hybrid = task
    tracker = _NewtonTracker()
    pos_alphas = [a for a in ALPHAS if a >= 0.0]
    neg_alphas = sorted([a for a in ALPHAS if a < 0.0], reverse=True)

    mode_ctx = contextlib.nullcontext() if hybrid else pure_ibl_mode()
    with mode_ctx, track_newton_solver(tracker):
        foil = _build_airfoil(spec, npanel=npanel)
        if foil is None:
            return a_idx, r_idx, spec["label"], reg["name"], []

        foil.param.verb = 0
        foil.param.timeout = float(timeout)
        foil.param.xtr_upper = float(reg["xtr_u"])
        foil.param.xtr_lower = float(reg["xtr_l"])
        foil.setoper(alpha=0.0, Re=float(reg["Re"]), Ma=float(reg["Ma"]), visc=True)

        reg_records: Dict[float, Dict[str, Any]] = {}
        zero_ckpt = None
        prev_conv = False

        def _solve_one(alpha_tgt: float, force_initbl: bool) -> Dict[str, Any]:
            nonlocal prev_conv
            tracker.reset_point()
            foil.oper.alpha = float(alpha_tgt)
            foil.oper.givencl = False
            foil.oper.use_neural = False
            foil.oper.initbl = force_initbl or (not prev_conv)
            foil.oper.redowake = not foil.oper.initbl

            t0 = time.perf_counter()
            exc_reason: Optional[str] = None
            try:
                foil.solve(smart_step=smart_step)
            except Exception as exc:
                foil.glob.conv = False
                exc_reason = "Jacobian singularity" if "LinAlg" in type(exc).__name__ else "NaN"
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            is_nn = bool(getattr(foil.post, "is_neural_result", False))
            src = getattr(foil.post, "solver_source", "IBL")
            if not hybrid:
                assert not is_nn and src == "IBL", f"Neural leak detected: source={src}, is_nn={is_nn}"

            alpha_err = abs(float(foil.oper.alpha) - float(alpha_tgt))
            cl = float(foil.post.cl)
            cd = float(foil.post.cd)
            cm = float(foil.post.cm)
            xt_u, xt_l = foil._get_transition_locations()
            finite_ok = all(math.isfinite(v) for v in (cl, cd, cm, xt_u, xt_l)) and cd > 0.0

            conv = bool(foil.glob.conv) and (hybrid or not is_nn) and (alpha_err <= 0.1) and finite_ok
            if conv:
                reason = None
            elif not finite_ok or tracker.saw_nan:
                reason = "NaN"
            elif tracker.saw_timeout:
                reason = "timeout"
            elif tracker.saw_singular:
                reason = "Jacobian singularity"
            elif exc_reason is not None:
                reason = exc_reason
            else:
                reason = tracker.last_reason or "stagnation"

            prev_conv = conv
            return {
                "airfoil_id": spec["id"],
                "airfoil": spec["label"],
                "regime": reg["name"],
                "Re": float(reg["Re"]),
                "Ma": float(reg["Ma"]),
                "alpha": float(alpha_tgt),
                "converged": conv,
                "newton_iters": int(tracker.total_iters),
                "last_solve_iters": int(tracker.last_iters),
                "elapsed_ms": round(elapsed_ms, 3),
                "cl": cl if conv else None,
                "cd": cd if conv else None,
                "cm": cm if conv else None,
                "xtr_u": xt_u if conv else None,
                "xtr_l": xt_l if conv else None,
                "failure_reason": reason,
                "solver_source": src,
            }

        # Branch 1: alpha >= 0 outward (0 -> +16)
        for idx, a_val in enumerate(pos_alphas):
            rec = _solve_one(a_val, force_initbl=(idx == 0))
            reg_records[a_val] = rec
            if idx == 0 and rec["converged"]:
                zero_ckpt = foil._snapshot_viscous_state()

        # Branch 2: alpha < 0 outward (-2 -> -10), restoring alpha=0 checkpoint if available
        if zero_ckpt is not None:
            foil._restore_viscous_state(zero_ckpt)
            foil.oper.alpha = 0.0
            foil._last_conv_alpha = 0.0
            foil.glob.conv = True
            foil.post.is_neural_result = False
            prev_conv = True
        else:
            prev_conv = False

        for idx, a_val in enumerate(neg_alphas):
            rec = _solve_one(a_val, force_initbl=(idx == 0 and zero_ckpt is None))
            reg_records[a_val] = rec

        ordered = [reg_records[a] for a in ALPHAS]
        return a_idx, r_idx, spec["label"], reg["name"], ordered


def run_benchmark(
    timeout: float = 4.0,
    npanel: int = 160,
    smart_step: bool = True,
    workers: int = 4,
    verbose: bool = True,
    hybrid: bool = False,
) -> Dict[str, Any]:
    """Execute the 12-airfoil x 4-regime x 14-alpha benchmark suite."""
    t_suite_start = time.perf_counter()
    tasks = [
        (a_idx, r_idx, spec, reg, timeout, npanel, smart_step, hybrid)
        for a_idx, spec in enumerate(AIRFOIL_SPECS)
        for r_idx, reg in enumerate(REGIMES)
    ]
    results_grid: Dict[Tuple[int, int], List[Dict[str, Any]]] = {}

    if workers <= 1:
        _warmup_numba()
        for task in tasks:
            a_idx, r_idx, label, rname, ordered = _run_polar_task(task)
            results_grid[(a_idx, r_idx)] = ordered
            if verbose:
                if not ordered:
                    print(f"[!] Skipped missing airfoil {label}", flush=True)
                else:
                    n_ok = sum(1 for r in ordered if r["converged"])
                    tot_ms = sum(r["elapsed_ms"] for r in ordered)
                    print(
                        f"  {label:24s} | {rname:12s} | conv={n_ok:2d}/{len(ordered)} | time={tot_ms/1000.0:5.2f}s",
                        flush=True,
                    )
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_warmup_numba) as pool:
            futures = [pool.submit(_run_polar_task, t) for t in tasks]
            for fut in as_completed(futures):
                a_idx, r_idx, label, rname, ordered = fut.result()
                results_grid[(a_idx, r_idx)] = ordered
                if verbose:
                    if not ordered:
                        print(f"[!] Skipped missing airfoil {label}", flush=True)
                    else:
                        n_ok = sum(1 for r in ordered if r["converged"])
                        tot_ms = sum(r["elapsed_ms"] for r in ordered)
                        print(
                            f"  {label:24s} | {rname:12s} | conv={n_ok:2d}/{len(ordered)} | time={tot_ms/1000.0:5.2f}s",
                            flush=True,
                        )

    records: List[Dict[str, Any]] = []
    for a_idx in range(len(AIRFOIL_SPECS)):
        for r_idx in range(len(REGIMES)):
            records.extend(results_grid.get((a_idx, r_idx), []))

    total_wall_s = time.perf_counter() - t_suite_start
    return _build_report(records, total_wall_s, timeout=timeout, npanel=npanel, smart_step=smart_step, hybrid=hybrid)


def _summarize_group(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    conv_rows = [r for r in rows if r["converged"]]
    nc = len(conv_rows)
    iters = [r["newton_iters"] for r in rows]
    ms_list = [r["elapsed_ms"] for r in rows]
    return {
        "total": n,
        "converged": nc,
        "conv_pct": round(100.0 * nc / n, 2) if n else 0.0,
        "mean_newton_iters": round(float(np.mean(iters)), 2) if n else 0.0,
        "p95_newton_iters": round(float(np.percentile(iters, 95)), 2) if n else 0.0,
        "mean_conv_iters": round(float(np.mean([r["newton_iters"] for r in conv_rows])), 2) if nc else 0.0,
        "mean_elapsed_ms": round(float(np.mean(ms_list)), 2) if n else 0.0,
        "median_elapsed_ms": round(float(np.median(ms_list)), 2) if n else 0.0,
        "total_elapsed_s": round(sum(ms_list) / 1000.0, 2),
    }


def _build_report(
    records: List[Dict[str, Any]],
    total_wall_s: float,
    *,
    timeout: float,
    npanel: int,
    smart_step: bool,
    hybrid: bool = False,
) -> Dict[str, Any]:
    by_regime_rows: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    by_airfoil_rows: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    fail_counts: Counter = Counter()
    src_counts: Counter = Counter()

    for r in records:
        by_regime_rows[r["regime"]].append(r)
        by_airfoil_rows[r["airfoil_id"]].append(r)
        if r["converged"]:
            src_counts[r.get("solver_source", "IBL")] += 1
        else:
            fail_counts[r["failure_reason"] or "unknown"] += 1

    return {
        "metadata": {
            "mode": "hybrid_ibl_aeromoe" if hybrid else "strict_pure_ibl",
            "n_points": len(records),
            "npanel": npanel,
            "timeout_s": timeout,
            "smart_step": smart_step,
            "total_wall_s": round(total_wall_s, 2),
        },
        "summary": _summarize_group(records),
        "by_regime": {k: _summarize_group(v) for k, v in by_regime_rows.items()},
        "by_airfoil": {k: _summarize_group(v) for k, v in by_airfoil_rows.items()},
        "source_breakdown": dict(src_counts.most_common()),
        "failure_breakdown": dict(fail_counts.most_common()),
        "points": records,
    }


def _print_summary(report: Dict[str, Any]) -> None:
    s = report["summary"]
    label_mode = "HYBRID" if report.get("metadata", {}).get("mode") == "hybrid_ibl_aeromoe" else "PURE-IBL"
    print("\n" + "=" * 78)
    print(
        f"{label_mode} BENCHMARK SUMMARY | {s['converged']}/{s['total']} converged "
        f"({s['conv_pct']:.2f}%) | mean_iters={s['mean_newton_iters']:.1f} | "
        f"mean_ms={s['mean_elapsed_ms']:.1f} | wall={report['metadata']['total_wall_s']:.1f}s"
    )
    print("=" * 78)
    if report.get("source_breakdown"):
        print("  Sources:", report["source_breakdown"])

    print("\nBy Regime:")
    print(f"  {'Regime':14s} | {'Conv':>9s} | {'Conv %':>7s} | {'Mean Iters':>10s} | {'Mean ms':>9s} | {'Total s':>7s}")
    for name, g in report["by_regime"].items():
        print(
            f"  {name:14s} | {g['converged']:3d}/{g['total']:<5d} | {g['conv_pct']:6.2f}% | "
            f"{g['mean_newton_iters']:10.2f} | {g['mean_elapsed_ms']:9.1f} | {g['total_elapsed_s']:7.2f}"
        )

    print("\nBy Airfoil:")
    print(f"  {'Airfoil':16s} | {'Conv':>9s} | {'Conv %':>7s} | {'Mean Iters':>10s} | {'Mean ms':>9s} | {'Total s':>7s}")
    for aid, g in report["by_airfoil"].items():
        print(
            f"  {aid:16s} | {g['converged']:3d}/{g['total']:<5d} | {g['conv_pct']:6.2f}% | "
            f"{g['mean_newton_iters']:10.2f} | {g['mean_elapsed_ms']:9.1f} | {g['total_elapsed_s']:7.2f}"
        )

    print("\nFailure Mode Breakdown:")
    if report["failure_breakdown"]:
        for reason, cnt in report["failure_breakdown"].items():
            print(f"  {reason:24s}: {cnt}")
    else:
        print("  None (100% converged)")


def _xfoil_mae(rows: List[Dict[str, Any]], xfoil_ref: Optional[Dict[str, Any]]) -> Optional[Dict[str, float]]:
    if not xfoil_ref:
        return None
    dcl, dcd, dcm = [], [], []
    for r in rows:
        if not r["converged"]:
            continue
        key = f"{r['airfoil_id']}::{r['regime']}"
        a_key = str(float(r["alpha"]))
        xref = xfoil_ref.get(key, {}).get(a_key)
        if xref is None:
            continue
        dcl.append(abs(float(r["cl"]) - float(xref["cl"])))
        dcd.append(abs(float(r["cd"]) - float(xref["cd"])))
        dcm.append(abs(float(r["cm"]) - float(xref["cm"])))
    if not dcl:
        return None
    return {
        "n_matched": len(dcl),
        "mae_cl": float(np.mean(dcl)),
        "mae_cd": float(np.mean(dcd)),
        "mae_cm": float(np.mean(dcm)),
    }


def _enrich_stats(report: Dict[str, Any]) -> Dict[str, Any]:
    """Backfill p95_newton_iters and median_elapsed_ms for older baseline JSONs."""
    report["summary"] = _summarize_group(report["points"])
    by_reg = defaultdict(list)
    for r in report["points"]:
        by_reg[r["regime"]].append(r)
    for k, rows in by_reg.items():
        report["by_regime"][k] = _summarize_group(rows)
    return report


def _print_compare(
    before: Dict[str, Any],
    after: Dict[str, Any],
    xfoil_ref: Optional[Dict[str, Any]] = None,
) -> None:
    before = _enrich_stats(before)
    after = _enrich_stats(after)
    b_s, a_s = before["summary"], after["summary"]
    print("\n" + "=" * 96)
    print("BEFORE vs. AFTER PURE-IBL BENCHMARK DELTA")
    print("=" * 96)
    print(
        f"  Overall Conv %     : {b_s['conv_pct']:6.2f}% -> {a_s['conv_pct']:6.2f}% "
        f"({a_s['conv_pct'] - b_s['conv_pct']:+6.2f} pp)"
    )
    print(
        f"  Mean Newton Iters  : {b_s['mean_newton_iters']:6.2f}  -> {a_s['mean_newton_iters']:6.2f}  "
        f"({a_s['mean_newton_iters'] - b_s['mean_newton_iters']:+6.2f})"
    )
    print(
        f"  P95 Newton Iters   : {b_s['p95_newton_iters']:6.2f}  -> {a_s['p95_newton_iters']:6.2f}  "
        f"({a_s['p95_newton_iters'] - b_s['p95_newton_iters']:+6.2f})"
    )
    print(
        f"  Median Elapsed (ms): {b_s['median_elapsed_ms']:7.1f} -> {a_s['median_elapsed_ms']:7.1f} "
        f"({a_s['median_elapsed_ms'] - b_s['median_elapsed_ms']:+7.1f})"
    )
    print(
        f"  Mean Elapsed (ms)  : {b_s['mean_elapsed_ms']:7.1f} -> {a_s['mean_elapsed_ms']:7.1f} "
        f"({a_s['mean_elapsed_ms'] - b_s['mean_elapsed_ms']:+7.1f})"
    )

    bx = _xfoil_mae(before["points"], xfoil_ref)
    ax = _xfoil_mae(after["points"], xfoil_ref)
    if bx and ax:
        print(
            f"  XFOIL 6.99 MAE (Cl): {bx['mae_cl']:.5f} -> {ax['mae_cl']:.5f} ({ax['mae_cl'] - bx['mae_cl']:+.5f}) "
            f"[n={bx['n_matched']}->{ax['n_matched']}]"
        )
        print(
            f"  XFOIL 6.99 MAE (Cd): {bx['mae_cd']:.6f} -> {ax['mae_cd']:.6f} ({ax['mae_cd'] - bx['mae_cd']:+.6f}) "
            f"({(ax['mae_cd'] - bx['mae_cd']) * 1e4:+.2f} counts)"
        )
        print(
            f"  XFOIL 6.99 MAE (Cm): {bx['mae_cm']:.5f} -> {ax['mae_cm']:.5f} ({ax['mae_cm'] - bx['mae_cm']:+.5f})"
        )

    b_map = {(r["airfoil_id"], r["regime"], r["alpha"]): r for r in before["points"]}
    a_map = {(r["airfoil_id"], r["regime"], r["alpha"]): r for r in after["points"]}

    print("\nRegime Deltas (and mutual-converged Cl/Cd/Cm/Xtr mean abs shift):")
    print(
        f"  {'Regime':13s} | {'Conv% (B->A)':>17s} | {'dConv':>7s} | {'dMeanIt':>7s} | {'dP95It':>7s} | "
        f"{'dMed_ms':>8s} | {'|dCl|':>7s} | {'|dCd|cnt':>8s} | {'|dCm|':>7s}"
    )
    for reg_name in after["by_regime"]:
        bg = before["by_regime"].get(reg_name, {})
        ag = after["by_regime"][reg_name]
        mutual = [
            (b_map[k], a_map[k])
            for k in a_map
            if k[1] == reg_name and k in b_map and b_map[k]["converged"] and a_map[k]["converged"]
        ]
        dcl = float(np.mean([abs(a["cl"] - b["cl"]) for b, a in mutual])) if mutual else 0.0
        dcd = float(np.mean([abs(a["cd"] - b["cd"]) * 1e4 for b, a in mutual])) if mutual else 0.0
        dcm = float(np.mean([abs(a["cm"] - b["cm"]) for b, a in mutual])) if mutual else 0.0
        b_cp = bg.get("conv_pct", 0.0)
        b_it = bg.get("mean_newton_iters", 0.0)
        b_p95 = bg.get("p95_newton_iters", 0.0)
        b_med = bg.get("median_elapsed_ms", 0.0)
        print(
            f"  {reg_name:13s} | {b_cp:6.2f}% -> {ag['conv_pct']:6.2f}% | "
            f"{ag['conv_pct'] - b_cp:+6.2f} | {ag['mean_newton_iters'] - b_it:+7.2f} | "
            f"{ag['p95_newton_iters'] - b_p95:+7.2f} | {ag['median_elapsed_ms'] - b_med:+8.1f} | "
            f"{dcl:7.4f} | {dcd:8.2f} | {dcm:7.4f}"
        )

    b_fail = before.get("failure_breakdown", {})
    a_fail = after.get("failure_breakdown", {})
    all_reasons = sorted(set(b_fail) | set(a_fail))
    if all_reasons:
        print("\nFailure Mode Deltas:")
        for reason in all_reasons:
            bc, ac = b_fail.get(reason, 0), a_fail.get(reason, 0)
            print(f"  {reason:24s}: {bc:4d} -> {ac:4d} ({ac - bc:+d})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Strict pure-IBL benchmark suite for SwiftFoil.")
    parser.add_argument("--save-baseline", type=str, default=None, help="Write JSON results to path.")
    parser.add_argument("--compare", type=str, default=None, help="Compare against baseline JSON.")
    parser.add_argument("--current", type=str, default=None, help="Optional existing JSON to compare without re-running.")
    parser.add_argument("--timeout", type=float, default=4.0, help="Per-Newton-solve timeout (seconds).")
    parser.add_argument("--npanel", type=int, default=160, help="Panel count per airfoil.")
    parser.add_argument("--no-smart-step", action="store_true", help="Disable continuation/smart_step.")
    parser.add_argument("--workers", type=int, default=6, help="Parallel worker processes (default: 6).")
    parser.add_argument("--xfoil-ref", type=str, default=str(REPO_ROOT / "work_data" / "xfoil_ref.json"), help="Optional XFOIL 6.99 reference JSON.")
    parser.add_argument("--quiet", action="store_true", help="Suppress per-(airfoil, regime) progress lines.")
    parser.add_argument("--hybrid", action="store_true", help="Enable full SwiftFoil + AeroMoE_Net hybrid mode instead of pure-IBL.")
    args = parser.parse_args()

    if args.current:
        report = json.loads(Path(args.current).read_text(encoding="utf-8"))
    else:
        report = run_benchmark(
            timeout=args.timeout,
            npanel=args.npanel,
            smart_step=not args.no_smart_step,
            workers=max(1, args.workers),
            verbose=not args.quiet,
            hybrid=bool(args.hybrid),
        )

    _print_summary(report)

    if args.save_baseline:
        out_path = Path(args.save_baseline)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\n[+] Saved baseline -> {out_path}")

    if args.compare:
        base_path = Path(args.compare)
        baseline = json.loads(base_path.read_text(encoding="utf-8"))
        xref_path = Path(args.xfoil_ref) if args.xfoil_ref else None
        xref = json.loads(xref_path.read_text(encoding="utf-8")) if (xref_path and xref_path.exists()) else None
        _print_compare(baseline, report, xfoil_ref=xref)


if __name__ == "__main__":
    main()
