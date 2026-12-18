"""
==============================================================================
FILE: fit_envelope_formulas.py
PROJECT: SwiftFoil — High-Performance Coupled Aerodynamic Solver
DEVELOPER: Gamil Abdullah Al-Sharif & Yahya Abdullah Al-Wazer
DEPARTMENT: Mechanical Engineering, Sana'a, Yemen
CONTACT: mely104haja@gmail.com
==============================================================================
MIT License
Copyright (c) 2022-2026 Gamil Abdullah Al-Sharif & Yahya Abdullah Al-Wazir
==============================================================================
DESCRIPTION:
    Fit compact closed-form aerodynamic envelope estimators (alpha_0, dCl_dalpha, alpha_stall) from master_unified_data.h5.
==============================================================================
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Dict, List, Tuple

import h5py
import numpy as np
from scipy.optimize import least_squares

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

MASTER_H5 = Path(r"C:\Users\gamee\Desktop\XFOIL6.99\tr3\processed_unified_v3\master_unified_data.h5")
VAL_SPLIT = Path(r"C:\Users\gamee\Desktop\XFOIL6.99\tr3\Models\val_split_repaired_cst.npy")
OUT_JSON = REPO_ROOT / "work_data" / "envelope_params.json"
CACHE_POLARS = REPO_ROOT / "work_data" / "envelope_polars_cache.npz"


def _compute_split_ids(hf: h5py.File, val_split_path: Path, chunk_size: int = 50_000) -> Tuple[np.ndarray, np.ndarray]:
    """Reproduce exact 85/15 CST-grouped validation split across master_unified_data.h5."""
    n_rows = int(hf["X"].shape[0])
    cst = np.empty((n_rows, 18), dtype=np.float32)
    for s in range(0, n_rows, chunk_size):
        e = min(s + chunk_size, n_rows)
        cst[s:e] = np.round(hf["X"][s:e, :18], 3)
    _, inv = np.unique(cst, axis=0, return_inverse=True)
    del cst
    val_ids = np.load(val_split_path, allow_pickle=False)
    val_mask = np.isin(inv, val_ids)
    return inv.astype(np.int32), val_mask


def _extract_polar_targets(
    alphas: np.ndarray,
    cls: np.ndarray,
) -> Tuple[float, float, float, float]:
    """Extract (alpha_0, dCl_dalpha, alpha_stall_pos, alpha_stall_neg) from one sorted polar."""
    order = np.argsort(alphas)
    a = alphas[order]
    c = cls[order]

    a0 = np.nan
    slope = np.nan
    a_sp = np.nan
    a_sn = np.nan

    # 1. Zero-lift angle & lift-curve slope in attached linear region
    cross = np.flatnonzero((c[:-1] <= 0.0) & (c[1:] >= 0.0) & ((c[1:] - c[:-1]) > 0.02))
    if len(cross) > 0:
        idx = int(cross[len(cross) // 2])
        a0_est = float(a[idx] + (0.0 - c[idx]) * (a[idx + 1] - a[idx]) / (c[idx + 1] - c[idx]))
        lin_m = (a >= a0_est - 4.5) & (a <= a0_est + 5.5) & (np.abs(c) <= 0.9)
        if np.sum(lin_m) >= 4:
            al = a[lin_m]
            cl_l = c[lin_m]
            # Fit Cl = slope * (alpha - alpha_0)
            A = np.column_stack((al, np.ones_like(al)))
            coef, _, _, _ = np.linalg.lstsq(A, cl_l, rcond=None)
            m_sl, b_int = float(coef[0]), float(coef[1])
            pred = m_sl * al + b_int
            ss_res = float(np.sum((cl_l - pred) ** 2))
            ss_tot = float(np.sum((cl_l - np.mean(cl_l)) ** 2))
            r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
            if 0.06 <= m_sl <= 0.20 and r2 >= 0.985:
                slope = m_sl
                a0 = -b_int / m_sl

    if not np.isfinite(a0) or not np.isfinite(slope):
        return a0, slope, a_sp, a_sn

    # 2. Positive stall onset: Cl peak (or local Cl drop / slope collapse) above alpha_0 + 2
    pos_idx = np.flatnonzero(a > a0 + 2.0)
    if len(pos_idx) >= 4:
        # Check for true interior Cl peak (at least 1 higher alpha after peak)
        pk_rel = int(np.argmax(c[pos_idx]))
        pk_i = int(pos_idx[pk_rel])
        if pk_i < len(a) - 1 and c[pk_i] > 0.4:
            # Verify post-peak drop or flat stall plateau (slope <= 0.25 * linear slope)
            post_slope = (c[-1] - c[pk_i]) / max(a[-1] - a[pk_i], 0.5)
            if post_slope < 0.25 * slope:
                a_sp = float(a[pk_i])
        if not np.isfinite(a_sp):
            # Also detect stall onset where local dCl/da drops below 0.30 * linear slope for Cl > 0.6
            for k in pos_idx[:-1]:
                da = a[k + 1] - a[k]
                if da > 0.2 and c[k] > 0.6:
                    loc_sl = (c[k + 1] - c[k]) / da
                    if loc_sl < 0.25 * slope:
                        a_sp = float(a[k])
                        break

    # 3. Negative stall onset: Cl trough below alpha_0 - 2
    neg_idx = np.flatnonzero(a < a0 - 2.0)
    if len(neg_idx) >= 4:
        tr_rel = int(np.argmin(c[neg_idx]))
        tr_i = int(neg_idx[tr_rel])
        if tr_i > 0 and c[tr_i] < -0.25:
            pre_slope = (c[tr_i] - c[0]) / max(a[tr_i] - a[0], 0.5)
            if pre_slope < 0.25 * slope:
                a_sn = float(a[tr_i])
        if not np.isfinite(a_sn):
            for k in neg_idx[::-1][:-1]:
                da = a[k] - a[k - 1]
                if da > 0.2 and c[k] < -0.25:
                    loc_sl = (c[k] - c[k - 1]) / da
                    if loc_sl < 0.25 * slope:
                        a_sn = float(a[k])
                        break

    return a0, slope, a_sp, a_sn


def _mine_polars(max_rows: int = 1_500_000) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Stream master_unified_data.h5 to assemble train & held-out val polars."""
    t0 = time.perf_counter()
    with h5py.File(MASTER_H5, "r") as hf:
        airfoil_ids, val_mask = _compute_split_ids(hf, VAL_SPLIT)
        n_scan = min(max_rows, int(hf["X"].shape[0]))
        X_sub = hf["X"][:n_scan, :31]
        Y_sub = hf["Y"][:n_scan, :6]
        aid_sub = airfoil_ids[:n_scan]
        vm_sub = val_mask[:n_scan]

    sin2a = X_sub[:, 18].astype(np.float64)
    cosa = np.clip(X_sub[:, 19].astype(np.float64), 1e-5, 1.0)
    alphas = np.degrees(np.arcsin(np.clip(sin2a / (2.0 * cosa), -1.0, 1.0)))
    cls = Y_sub[:, 1].astype(np.float64)

    # Group contiguous polar blocks sharing (airfoil_id, round(logRe,3), round(Mach,3))
    logRe_r = np.round(X_sub[:, 22], 3)
    Ma_r = np.round(X_sub[:, 21], 3)
    same_prev = (
        (aid_sub[1:] == aid_sub[:-1])
        & (logRe_r[1:] == logRe_r[:-1])
        & (Ma_r[1:] == Ma_r[:-1])
    )
    breaks = np.concatenate(([0], np.flatnonzero(~same_prev) + 1, [n_scan]))

    tr_rows: List[List[float]] = []
    va_rows: List[List[float]] = []

    for b0, b1 in zip(breaks[:-1], breaks[1:]):
        if b1 - b0 < 8:
            continue
        a0, sl, asp, asn = _extract_polar_targets(alphas[b0:b1], cls[b0:b1])
        if not np.isfinite(a0):
            continue
        row = [
            float(X_sub[b0, 26]),  # 0: t_max
            float(X_sub[b0, 27]),  # 1: x_t_max
            float(X_sub[b0, 28]),  # 2: c_max
            float(X_sub[b0, 29]),  # 3: x_c_max
            float(X_sub[b0, 30]),  # 4: le_radius
            float(X_sub[b0, 22]),  # 5: log10(Re)
            float(X_sub[b0, 21]),  # 6: Mach
            float(X_sub[b0, 23]),  # 7: Ncrit
            a0, sl, asp, asn,      # 8..11: targets
        ]
        if vm_sub[b0]:
            va_rows.append(row)
        else:
            tr_rows.append(row)

    tr_arr = np.array(tr_rows, dtype=np.float64)
    va_arr = np.array(va_rows, dtype=np.float64)
    print(
        f"[*] Mined {len(tr_arr):,} train polars and {len(va_arr):,} held-out val polars "
        f"from {n_scan:,} rows in {time.perf_counter() - t0:.1f}s"
    )
    tr = {"X": tr_arr[:, :8], "a0": tr_arr[:, 8], "sl": tr_arr[:, 9], "asp": tr_arr[:, 10], "asn": tr_arr[:, 11]}
    va = {"X": va_arr[:, :8], "a0": va_arr[:, 8], "sl": va_arr[:, 9], "asp": va_arr[:, 10], "asn": va_arr[:, 11]}
    return tr, va


# --- Closed-form algebraic models (evaluate on X[:, 0..7]) ---
# X cols: 0=t_max, 1=x_t_max, 2=c_max, 3=x_c_max, 4=le_radius, 5=log10(Re), 6=Mach, 7=Ncrit

def pred_alpha0(p: np.ndarray, X: np.ndarray) -> np.ndarray:
    c_max, x_c, t_max, logRe, Ma = X[:, 2], X[:, 3], X[:, 0], X[:, 5], X[:, 6]
    lr = logRe - 6.0
    # Thin-airfoil camber scaling + aft-camber leverage + viscous/thickness/Mach modulation
    return c_max * (p[0] + p[1] * (x_c - 0.4) + p[2] * t_max + p[3] * lr + p[4] * (Ma ** 2)) + p[5]


def pred_dcl_da(p: np.ndarray, X: np.ndarray) -> np.ndarray:
    t_max, logRe, Ma = X[:, 0], X[:, 5], X[:, 6]
    beta = np.sqrt(np.maximum(1.0 - Ma * Ma, 0.1))
    lr = logRe - 6.0
    base = 2.0 * np.pi * (np.pi / 180.0) / beta
    return base * (p[0] + p[1] * t_max + p[2] * lr + p[3] * (lr ** 2) + p[4] * (Ma ** 2) + p[5] * t_max * lr)


def pred_stall_offset(p: np.ndarray, X: np.ndarray) -> np.ndarray:
    t_max, c_max, x_c, le_r, logRe, Ma = X[:, 0], X[:, 2], X[:, 3], X[:, 4], X[:, 5], X[:, 6]
    lr = logRe - 6.0
    return (
        p[0]
        + p[1] * t_max
        + p[2] * np.sqrt(np.maximum(le_r, 1e-5))
        + p[3] * c_max
        + p[4] * lr
        + p[5] * (Ma ** 2)
        + p[6] * (lr ** 2)
        + p[7] * (x_c - 0.4) * c_max
    )


def main() -> None:
    if CACHE_POLARS.exists():
        c = np.load(CACHE_POLARS)
        tr = {k[3:]: c[k] for k in c.files if k.startswith("tr_")}
        va = {k[3:]: c[k] for k in c.files if k.startswith("va_")}
        print(f"[*] Loaded cached polars: train={len(tr['a0']):,}, val={len(va['a0']):,}")
    else:
        tr, va = _mine_polars(max_rows=1_500_000)
        sd = {f"tr_{k}": v for k, v in tr.items()}
        sd.update({f"va_{k}": v for k, v in va.items()})
        np.savez(CACHE_POLARS, **sd)

    # 1. Fit alpha_0
    r_a0 = least_squares(lambda p: pred_alpha0(p, tr["X"]) - tr["a0"], np.array([-100.0, -50.0, 20.0, 5.0, -5.0, 0.0]), loss="soft_l1", f_scale=0.3)
    p_a0 = r_a0.x

    # 2. Fit dCl/dalpha
    r_sl = least_squares(lambda p: pred_dcl_da(p, tr["X"]) - tr["sl"], np.array([0.95, 0.3, 0.03, -0.01, -0.05, 0.0]), loss="soft_l1", f_scale=0.005)
    p_sl = r_sl.x

    # 3. Fit positive stall offset (alpha_stall_pos - alpha_0)
    mp_tr = np.isfinite(tr["asp"])
    r_sp = least_squares(
        lambda p: pred_stall_offset(p, tr["X"][mp_tr]) - (tr["asp"][mp_tr] - pred_alpha0(p_a0, tr["X"][mp_tr])),
        np.array([8.0, 30.0, 15.0, -20.0, 1.5, -8.0, -0.2, 0.0]),
        loss="soft_l1",
        f_scale=1.0,
    )
    p_sp = r_sp.x

    # 4. Fit negative stall offset (alpha_0 - alpha_stall_neg)
    mn_tr = np.isfinite(tr["asn"])
    r_sn = least_squares(
        lambda p: pred_stall_offset(p, tr["X"][mn_tr]) - (pred_alpha0(p_a0, tr["X"][mn_tr]) - tr["asn"][mn_tr]),
        np.array([8.0, 30.0, 15.0, 20.0, 1.5, -8.0, -0.2, 0.0]),
        loss="soft_l1",
        f_scale=1.0,
    )
    p_sn = r_sn.x

    # Held-out validation evaluation
    va_a0_pred = pred_alpha0(p_a0, va["X"])
    va_sl_pred = pred_dcl_da(p_sl, va["X"])
    va_asp_pred = va_a0_pred + pred_stall_offset(p_sp, va["X"])
    va_asn_pred = va_a0_pred - pred_stall_offset(p_sn, va["X"])

    mp_va = np.isfinite(va["asp"])
    mn_va = np.isfinite(va["asn"])

    mae_a0 = float(np.mean(np.abs(va_a0_pred - va["a0"])))
    mae_sl = float(np.mean(np.abs(va_sl_pred - va["sl"])))
    mae_asp = float(np.mean(np.abs(va_asp_pred[mp_va] - va["asp"][mp_va])))
    mae_asn = float(np.mean(np.abs(va_asn_pred[mn_va] - va["asn"][mn_va])))

    print("\n=== FITTED CLOSED-FORM ENVELOPE PARAMETERS ===")
    print("  p_a0 :", np.round(p_a0, 5).tolist())
    print("  p_sl :", np.round(p_sl, 5).tolist())
    print("  p_sp :", np.round(p_sp, 5).tolist())
    print("  p_sn :", np.round(p_sn, 5).tolist())
    print("\n=== HELD-OUT 15% VALIDATION MAE ===")
    print(f"  alpha_0         : {mae_a0:.4f} deg  (n={len(va['a0']):,}, target < 0.50 deg)")
    print(f"  dCl/dalpha      : {mae_sl:.5f} /deg (rel={100*mae_sl/np.mean(va['sl']):.2f}%)")
    print(f"  alpha_stall_pos : {mae_asp:.4f} deg  (n={int(np.sum(mp_va)):,}, target < 1.50 deg)")
    print(f"  alpha_stall_neg : {mae_asn:.4f} deg  (n={int(np.sum(mn_va)):,}, target < 1.50 deg)")

    OUT_JSON.write_text(
        json.dumps(
            {"p_a0": p_a0.tolist(), "p_sl": p_sl.tolist(), "p_sp": p_sp.tolist(), "p_sn": p_sn.tolist()},
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
