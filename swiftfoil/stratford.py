"""
==============================================================================
FILE: stratford.py
PROJECT: SwiftFoil — High-Performance Coupled Aerodynamic Solver
DEVELOPER: Gamil Abdullah Al-Sharif & Yahya Abdullah Al-Wazer
DEPARTMENT: Mechanical Engineering, Sana'a, Yemen
CONTACT: mely104haja@gmail.com
==============================================================================
MIT License
Copyright (c) 2022-2026 Gamil Abdullah Al-Sharif & Yahya Abdullah Al-Wazir
==============================================================================
DESCRIPTION:
    Closed-form separation and laminar-bubble early-warning predictors for SwiftFoil.
==============================================================================
"""
from __future__ import annotations

from typing import Dict, Tuple

from numba import njit
import numpy as np


# Closed-form parameters discovered on 12,000 training airfoils (85% CST split)
# and validated on 6,000 held-out validation airfoils from master_unified_data.h5.
_W_TE = np.array([-3.73458, 1.79673, -2.87108, 2.19914, -1.24929, 1.39492], dtype=np.float64)
_W_BUB = np.array([-1.88236, 5.37725, 0.86126, -1.78930, -0.69344, -1.31703], dtype=np.float64)
_W_X = np.array([0.17129, 0.58649, 0.32975, -0.02377, -0.30149, 0.02332], dtype=np.float64)
_SEP_THRESHOLD = 0.335


@njit(cache=True)
def _sigmoid_scalar(z: float) -> float:
    if z > 35.0:
        z = 35.0
    elif z < -35.0:
        z = -35.0
    return 1.0 / (1.0 + np.exp(-z))


@njit(cache=True)
def _eval_surface_separation_njit(
    x_surf: np.ndarray,
    cp_surf: np.ndarray,
    re_val: float,
    ma_val: float,
    w_te: np.ndarray,
    w_bub: np.ndarray,
    w_x: np.ndarray,
) -> Tuple[float, float, float, float]:
    """Compute (sep_risk, bubble_risk, te_sep_risk, x_est) on a single surface branch."""
    n = len(cp_surf)
    if n < 6:
        return 0.0, 0.0, 0.0, 1.0

    # 3-point binomial filter on interior Cp to suppress panel-spacing gradient jitter
    cp_sm = np.empty(n, dtype=np.float64)
    cp_sm[0] = cp_surf[0]
    cp_sm[n - 1] = cp_surf[n - 1]
    for i in range(1, n - 1):
        cp_sm[i] = 0.25 * cp_surf[i - 1] + 0.5 * cp_surf[i] + 0.25 * cp_surf[i + 1]

    im = 0
    cp_min = cp_sm[0]
    for i in range(1, n):
        if cp_sm[i] < cp_min:
            cp_min = cp_sm[i]
            im = i
    if im >= n - 2:
        return 0.0, 0.0, 0.0, 1.0

    x_min = x_surf[im]
    denom = 1.0 - cp_min
    if denom < 1e-4:
        denom = 1e-4

    cp_bar = np.empty(n, dtype=np.float64)
    for i in range(n):
        v = (cp_sm[i] - cp_min) / denom
        if v < 0.0:
            v = 0.0
        elif v > 1.5:
            v = 1.5
        cp_bar[i] = v

    # Linear interpolation of cp_bar at x/c = 0.85
    cp_bar_85 = cp_bar[n - 1]
    for i in range(n - 1):
        x0 = x_surf[i]
        x1 = x_surf[i + 1]
        if (x0 <= 0.85 <= x1) or (x1 <= 0.85 <= x0):
            dx_seg = x1 - x0
            if abs(dx_seg) > 1e-12:
                t = (0.85 - x0) / dx_seg
                cp_bar_85 = cp_bar[i] + t * (cp_bar[i + 1] - cp_bar[i])
            else:
                cp_bar_85 = cp_bar[i]
            break

    # Monotonic surface coordinate for gradient & Thwaites integral
    x_stag = x_surf[0]
    s_max = 0.0
    x_smax = 1.0
    x_s32 = -1.0
    thw_peak = 0.0
    x_thw = -1.0
    x_thw_peak = 1.0

    ue_prev = np.sqrt(max(1.0 - cp_sm[0], 0.01))
    u5_prev = ue_prev ** 5
    integ_u5 = 0.0

    for i in range(n):
        xi = x_surf[i]
        # Non-uniform central gradient matching numpy.gradient
        if i == 0:
            dxi = x_surf[1] - x_surf[0]
            if dxi < 1e-9:
                dxi = 1e-9
            dcp_dx = (cp_bar[1] - cp_bar[0]) / dxi
            ue_cur = ue_prev
            ue_nxt = np.sqrt(max(1.0 - cp_sm[1], 0.01))
            due_dx = (ue_nxt - ue_cur) / dxi
        elif i == n - 1:
            dxi = x_surf[n - 1] - x_surf[n - 2]
            if dxi < 1e-9:
                dxi = 1e-9
            dcp_dx = (cp_bar[n - 1] - cp_bar[n - 2]) / dxi
            ue_cur = np.sqrt(max(1.0 - cp_sm[n - 1], 0.01))
            integ_u5 += 0.5 * (u5_prev + ue_cur ** 5) * max(x_surf[n - 1] - x_surf[n - 2], 0.0)
            due_dx = (ue_cur - ue_prev) / dxi
            ue_prev = ue_cur
        else:
            dx1 = x_surf[i] - x_surf[i - 1]
            dx2 = x_surf[i + 1] - x_surf[i]
            if dx1 < 1e-9:
                dx1 = 1e-9
            if dx2 < 1e-9:
                dx2 = 1e-9
            dx_tot = dx1 + dx2
            dcp_dx = ((dx1 / dx2) * (cp_bar[i + 1] - cp_bar[i]) + (dx2 / dx1) * (cp_bar[i] - cp_bar[i - 1])) / dx_tot

            ue_cur = np.sqrt(max(1.0 - cp_sm[i], 0.01))
            u5_cur = ue_cur ** 5
            integ_u5 += 0.5 * (u5_prev + u5_cur) * max(x_surf[i] - x_surf[i - 1], 0.0)
            ue_nxt = np.sqrt(max(1.0 - cp_sm[i + 1], 0.01))
            due_dx = ((dx1 / dx2) * (ue_nxt - ue_cur) + (dx2 / dx1) * (ue_cur - ue_prev)) / dx_tot
            ue_prev = ue_cur
            u5_prev = u5_cur

        if i > im and xi <= 0.92:
            xd = abs(xi - x_stag)
            if xd < 1e-4:
                xd = 1e-4
            if cp_bar[i] > 0.02 and dcp_dx > 0.0:
                rex = re_val * xd * 1e-6
                if rex < 1e-6:
                    rex = 1e-6
                s_val = cp_bar[i] * np.sqrt(xd * dcp_dx) * (rex ** (-0.1))
                if s_val > s_max:
                    s_max = s_val
                    x_smax = xi
                if x_s32 < 0.0 and s_val >= 0.32:
                    x_s32 = xi

            if ue_cur > 0.08:
                neg_lam = -0.45 * due_dx * integ_u5 / (ue_cur ** 6)
                if neg_lam > thw_peak:
                    thw_peak = neg_lam
                    x_thw_peak = xi
                if x_thw < 0.0 and neg_lam >= 0.090:
                    x_thw = xi

    if x_s32 < 0.0:
        x_s32 = x_smax if s_max > 0.0 else 1.0
    if x_thw < 0.0:
        x_thw = x_thw_peak if thw_peak > 0.0 else 1.0

    log_cpm = np.log1p(max(-cp_min, 0.0))
    log_re_off = np.log10(max(re_val, 1e3)) - 6.0
    ma2 = ma_val * ma_val

    z_te = (
        w_te[0]
        + w_te[1] * s_max
        + w_te[2] * cp_bar_85
        + w_te[3] * log_cpm
        + w_te[4] * log_re_off
        + w_te[5] * ma2
    )
    te_risk = _sigmoid_scalar(z_te)

    z_bub = (
        w_bub[0]
        + w_bub[1] * cp_bar_85
        + w_bub[2] * (cp_bar_85 * cp_bar_85)
        + w_bub[3] * log_cpm
        + w_bub[4] * log_re_off
        + w_bub[5] * (log_re_off * log_re_off)
    )
    bub_risk = _sigmoid_scalar(z_bub)

    sep_risk = 1.0 - (1.0 - te_risk) * (1.0 - bub_risk)

    b_share = bub_risk / max(bub_risk + te_risk, 1e-6)
    x_cand = b_share * x_thw + (1.0 - b_share) * x_s32
    x_est = (
        w_x[0]
        + w_x[1] * x_cand
        + w_x[2] * x_min
        + w_x[3] * s_max
        + w_x[4] * cp_bar_85
        + w_x[5] * log_re_off
    )
    if x_est < 0.01:
        x_est = 0.01
    elif x_est > 1.0:
        x_est = 1.0

    return sep_risk, bub_risk, te_risk, x_est


def _split_surfaces_from_stagnation(x: np.ndarray, cp: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split airfoil panels into upper and lower downstream branches from stagnation."""
    ile = int(np.argmin(x))
    istag = int(np.argmax(cp))

    if istag <= ile:
        x_lower = x[: istag + 1][::-1]
        cp_lower = cp[: istag + 1][::-1]
        x_upper = np.concatenate((x[istag : ile + 1], x[ile + 1 :]))
        cp_upper = np.concatenate((cp[istag : ile + 1], cp[ile + 1 :]))
    else:
        x_upper = x[istag:]
        cp_upper = cp[istag:]
        x_lower = np.concatenate((x[ile : istag + 1][::-1], x[:ile][::-1]))
        cp_lower = np.concatenate((cp[ile : istag + 1][::-1], cp[:ile][::-1]))

    return np.ascontiguousarray(x_upper, dtype=np.float64), np.ascontiguousarray(cp_upper, dtype=np.float64), np.ascontiguousarray(x_lower, dtype=np.float64), np.ascontiguousarray(cp_lower, dtype=np.float64)


def predict_separation_diagnostics(M) -> Dict[str, object]:
    """Predict separation and laminar-bubble risks directly from inviscid Cp(x/c) and (Re, Mach)."""
    n_foil = int(getattr(M.foil, "N", 0))
    if n_foil < 6 or len(M.post.cp) < n_foil:
        return {
            "sep_flag": False,
            "sep_x": 1.0,
            "sep_side": "",
            "sep_risk": 0.0,
            "bubble_risk": 0.0,
            "te_sep_risk": 0.0,
        }

    x = np.asarray(M.foil.x[0, :n_foil], dtype=np.float64)
    cp = np.asarray(M.post.cp[:n_foil], dtype=np.float64)
    re_val = max(float(getattr(M.oper, "Re", 1e6)), 1e3)
    ma_val = float(np.clip(getattr(M.oper, "Ma", 0.0), 0.0, 0.99))

    x_up, cp_up, x_lo, cp_lo = _split_surfaces_from_stagnation(x, cp)
    sep_u, bub_u, te_u, x_u = _eval_surface_separation_njit(x_up, cp_up, re_val, ma_val, _W_TE, _W_BUB, _W_X)
    sep_l, bub_l, te_l, x_l = _eval_surface_separation_njit(x_lo, cp_lo, re_val, ma_val, _W_TE, _W_BUB, _W_X)

    sep_risk = max(sep_u, sep_l)
    bub_risk = max(bub_u, bub_l)
    te_risk = max(te_u, te_l)
    sep_flag = bool(sep_risk >= _SEP_THRESHOLD)

    if sep_flag:
        if sep_u >= sep_l:
            sep_side = "Upper"
            sep_x = float(x_u)
        else:
            sep_side = "Lower"
            sep_x = float(x_l)
    else:
        sep_side = ""
        sep_x = 1.0

    return {
        "sep_flag": sep_flag,
        "sep_x": float(sep_x),
        "sep_side": sep_side,
        "sep_risk": float(sep_risk),
        "bubble_risk": float(bub_risk),
        "te_sep_risk": float(te_risk),
    }


def stratford_check(M) -> Tuple[bool, float]:
    """
    Stratford Separation & Laminar-Bubble Predictor (Early Warning Radar).
    Preserves backward-compatible (sep_flag, sep_x) signature while using
    closed-form equations calibrated on master_unified_data.h5.
    """
    diag = predict_separation_diagnostics(M)
    if diag["sep_flag"] and getattr(M.param, "verb", 0) > 0:
        print(
            f"\033[93m[RADAR] Separation Predictor: {diag['sep_side']} risk={diag['sep_risk']:.2f} "
            f"(bubble={diag['bubble_risk']:.2f}, TE={diag['te_sep_risk']:.2f}) at x/c = {diag['sep_x']:.3f}\033[0m"
        )
    return bool(diag["sep_flag"]), float(diag["sep_x"])
