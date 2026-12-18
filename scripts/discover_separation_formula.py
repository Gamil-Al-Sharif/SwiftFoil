"""
==============================================================================
FILE: discover_separation_formula.py
PROJECT: SwiftFoil — High-Performance Coupled Aerodynamic Solver
DEVELOPER: Gamil Abdullah Al-Sharif & Yahya Abdullah Al-Wazer
DEPARTMENT: Mechanical Engineering, Sana'a, Yemen
CONTACT: mely104haja@gmail.com
==============================================================================
MIT License
Copyright (c) 2022-2026 Gamil Abdullah Al-Sharif & Yahya Abdullah Al-Wazir
==============================================================================
DESCRIPTION:
    Mine master_unified_data.h5 train/val samples to discover closed-form separation & bubble equations.
==============================================================================
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import time
from typing import Dict, Tuple

import numpy as np
from scipy.optimize import least_squares, minimize

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from swiftfoil.core import SwiftFoil
from swiftfoil.inviscid import solve_inviscid


TRAIN_NPZ = REPO_ROOT / "work_data" / "ibl_train_sample.npz"
VAL_NPZ = REPO_ROOT / "work_data" / "ibl_val_sample.npz"
CACHE_NPZ = REPO_ROOT / "work_data" / "inviscid_sep_cache.npz"
PARAMS_JSON = REPO_ROOT / "work_data" / "discovered_separation_params.json"

_X_COS_200 = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, 200)))
_COMB7 = np.array([1, 7, 21, 35, 35, 21, 7, 1], dtype=np.float64)


def _cst_coords_18(cst18: np.ndarray) -> np.ndarray:
    """Reconstruct exact (2, N) airfoil coordinates from 18 CST parameters (including w_le and dz_te)."""
    w_lo = cst18[:8].astype(np.float64)
    w_up = cst18[8:16].astype(np.float64)
    w_le = float(cst18[16])
    dz_te = max(float(cst18[17]), 0.0)
    x = _X_COS_200
    c = np.sqrt(x) * (1.0 - x)
    # Bernstein basis of degree 7
    b_mat = np.column_stack([_COMB7[i] * (x ** i) * ((1.0 - x) ** (7 - i)) for i in range(8)])
    lem = w_le * x * ((1.0 - x) ** 8.5)
    yu = c * (b_mat @ w_up) + lem + 0.5 * x * dz_te
    yl = c * (b_mat @ w_lo) + lem - 0.5 * x * dz_te
    xs = np.concatenate((x[::-1], x[1:]))
    zs = np.concatenate((yl[::-1], yu[1:]))
    return np.vstack((xs, zs))


def _decode_alpha_deg(sin_2a: float, cos_a: float) -> float:
    c = float(np.clip(cos_a, 1e-5, 1.0))
    s = float(np.clip(sin_2a / (2.0 * c), -1.0, 1.0))
    return float(np.degrees(np.arcsin(s)))


def extract_surface_invariants(
    x_surf: np.ndarray,
    cp_surf: np.ndarray,
    re_val: float,
    ma_val: float,
    ncrit_val: float,
) -> Tuple[np.ndarray, bool, float]:
    """Compute dimensionless pressure-gradient invariants and old Stratford S>=0.39 prediction."""
    n = len(cp_surf)
    if n < 6:
        return np.zeros(11, dtype=np.float64), False, 1.0

    # Mild 3-point binomial smoothing on interior Cp to suppress panel-spacing gradient jitter
    cp_sm = cp_surf.copy()
    cp_sm[1:-1] = 0.25 * cp_surf[:-2] + 0.5 * cp_surf[1:-1] + 0.25 * cp_surf[2:]

    im = int(np.argmin(cp_sm))
    if im >= n - 2:
        return np.zeros(11, dtype=np.float64), False, 1.0

    cp_min = float(cp_sm[im])
    x_min = float(x_surf[im])
    denom = max(1.0 - cp_min, 1e-4)
    cp_bar = np.clip((cp_sm - cp_min) / denom, 0.0, 1.5)

    # Raw forward finite difference for baseline Stratford S >= 0.39 parity
    dx_raw = np.diff(x_surf)
    dcp_raw = np.diff(cp_surf)
    x_dist = np.abs(x_surf - x_surf[0])
    old_flag = False
    old_x = 1.0
    for i in range(im + 1, n):
        if dx_raw[i - 1] <= 0.0 or x_dist[i] <= 0.0:
            continue
        cp_p = (cp_surf[i] - cp_min) / denom
        dcp_p_dx = (dcp_raw[i - 1] / dx_raw[i - 1]) / denom
        if cp_p <= 0.0 or dcp_p_dx <= 0.0:
            continue
        re_x = max(re_val * x_dist[i], 1e-6)
        s_raw = cp_p * np.sqrt(x_dist[i] * dcp_p_dx) * max(1e-6, re_x * 1e-6) ** (-0.1)
        if s_raw >= 0.39:
            old_flag = True
            old_x = float(x_surf[i])
            break

    # Smoothed, TE-singularity-guarded invariants (x <= 0.92)
    x_mono = x_surf + np.arange(n, dtype=np.float64) * 1e-9
    dcp_bar_dx = np.gradient(cp_bar, x_mono)
    xd_safe = np.maximum(x_dist, 1e-4)
    rex_safe = np.maximum(re_val * xd_safe * 1e-6, 1e-6)
    mask_s = (np.arange(n) > im) & (cp_bar > 0.02) & (dcp_bar_dx > 0.0) & (x_surf <= 0.92)
    s_vec = np.zeros(n, dtype=np.float64)
    s_vec[mask_s] = cp_bar[mask_s] * np.sqrt(xd_safe[mask_s] * dcp_bar_dx[mask_s]) * (rex_safe[mask_s] ** (-0.1))

    s_max = float(np.max(s_vec))
    idx_smax = int(np.argmax(s_vec))
    x_smax = float(x_surf[idx_smax]) if s_max > 0.0 else 1.0
    s_hits = np.flatnonzero(s_vec >= 0.32)
    x_s32 = float(x_surf[s_hits[0]]) if len(s_hits) > 0 else x_smax

    # Thwaites dimensionless parameter: -0.45 * (dUe/dx) / Ue^6 * int(Ue^5 dx)
    ue_eq = np.sqrt(np.maximum(1.0 - cp_sm, 0.01))
    dx_pos = np.maximum(np.diff(x_surf), 0.0)
    integ_u5 = np.concatenate(([0.0], np.cumsum(0.5 * (ue_eq[:-1] ** 5 + ue_eq[1:] ** 5) * dx_pos)))
    due_dx = np.gradient(ue_eq, x_mono)
    mask_thw = (ue_eq > 0.08) & (np.arange(n) > im) & (x_surf <= 0.92)
    neg_thw = np.zeros(n, dtype=np.float64)
    neg_thw[mask_thw] = -0.45 * due_dx[mask_thw] * integ_u5[mask_thw] / (ue_eq[mask_thw] ** 6)
    thw_peak = float(np.max(neg_thw))
    thw_hits = np.flatnonzero(neg_thw >= 0.090)
    x_thw = float(x_surf[thw_hits[0]]) if len(thw_hits) > 0 else (float(x_surf[np.argmax(neg_thw)]) if thw_peak > 0.0 else 1.0)

    cp_bar_85 = float(np.interp(0.85, np.minimum.accumulate(x_surf[::-1])[::-1] if False else x_surf, cp_bar))
    log_re_off = float(np.log10(max(re_val, 1e3)) - 6.0)
    nc_off = float(ncrit_val - 9.0)

    vec = np.array(
        [
            s_max,               # 0: peak smooth Stratford number (x <= 0.92)
            cp_bar_85,           # 1: overall pressure recovery at x/c = 0.85
            np.log1p(max(thw_peak, 0.0)),  # 2: log(1 + Thwaites adverse peak)
            np.log1p(max(-cp_min, 0.0)),   # 3: log(1 + suction peak)
            log_re_off,          # 4: log10(Re) - 6
            ma_val * ma_val,     # 5: Mach^2
            nc_off,              # 6: Ncrit - 9
            x_min,               # 7: suction peak location
            x_s32,               # 8: Stratford onset candidate x
            x_thw,               # 9: Thwaites laminar separation candidate x
            ma_val,              # 10: Mach
        ],
        dtype=np.float64,
    )
    return vec, old_flag, old_x


def _extract_surface_labels(H: np.ndarray, xtr: np.ndarray, xn: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract (has_lam_bubble, has_te_sep, x_sep_true) per surface row from 64-node H."""
    n = len(H)
    has_te = np.max(H[:, 60:64], axis=1) > 3.5
    has_bub = np.zeros(n, dtype=bool)
    x_sep = np.ones(n, dtype=np.float64)

    for i in range(n):
        xt = float(xtr[i])
        if 0.0 <= xt < 0.99:
            lam_m = (xn >= 0.01) & (xn <= xt)
            if np.any(lam_m) and np.max(H[i, lam_m]) > 3.5:
                pk_rel = int(np.argmax(H[i, lam_m]))
                pk_idx = int(np.flatnonzero(lam_m)[pk_rel])
                if np.any(H[i, pk_idx + 1 :] < 1.8):
                    has_bub[i] = True

        if has_bub[i] or has_te[i]:
            # First station (x >= 0.01) where H crosses 3.5
            hits = np.flatnonzero((xn >= 0.01) & (H[i] > 3.5))
            if len(hits) > 0:
                x_sep[i] = float(xn[hits[0]])

    return has_bub, has_te, x_sep


def _worker_inviscid_batch(args):
    """Compute inviscid surface invariants and old Stratford flags for a batch of rows."""
    X_b, Y_b, xn = args
    n = len(X_b)
    bl = Y_b[:, 6:390].reshape(-1, 6, 64)
    bu, tu, xsu = _extract_surface_labels(bl[:, 4, :], Y_b[:, 4], xn)
    blf, tlf, xsl = _extract_surface_labels(bl[:, 1, :], Y_b[:, 5], xn)

    f_up = np.zeros((n, 11), dtype=np.float64)
    f_lo = np.zeros((n, 11), dtype=np.float64)
    old_flag = np.zeros(n, dtype=bool)
    old_x = np.ones(n, dtype=np.float64)

    for i in range(n):
        coords = _cst_coords_18(X_b[i, :18])
        alpha_deg = _decode_alpha_deg(float(X_b[i, 18]), float(X_b[i, 19]))
        ma = float(X_b[i, 21])
        re = float(10.0 ** float(X_b[i, 22]))
        nc = float(X_b[i, 23])

        foil = SwiftFoil(coords=coords, npanel=120)
        foil.setoper(alpha=alpha_deg, Re=re, Ma=ma, visc=False)
        solve_inviscid(foil)

        xf = foil.foil.x[0, :]
        cp = foil.post.cp[: foil.foil.N]
        ile = int(np.argmin(xf))
        istag = int(np.argmax(cp))
        if istag <= ile:
            x_lo = xf[: istag + 1][::-1]
            cp_lo = cp[: istag + 1][::-1]
            x_up = np.concatenate((xf[istag : ile + 1], xf[ile + 1 :]))
            cp_up = np.concatenate((cp[istag : ile + 1], cp[ile + 1 :]))
        else:
            x_up = xf[istag:]
            cp_up = cp[istag:]
            x_lo = np.concatenate((xf[ile : istag + 1][::-1], xf[:ile][::-1]))
            cp_lo = np.concatenate((cp[ile : istag + 1][::-1], cp[:ile][::-1]))

        vu, fu, xu = extract_surface_invariants(x_up, cp_up, re, ma, nc)
        vl, fl, xl = extract_surface_invariants(x_lo, cp_lo, re, ma, nc)
        f_up[i] = vu
        f_lo[i] = vl
        if fu or fl:
            old_flag[i] = True
            old_x[i] = min(xu if fu else 1.0, xl if fl else 1.0)

    return f_up, f_lo, bu, tu, xsu, blf, tlf, xsl, old_flag, old_x


def _build_inviscid_dataset(npz_path: Path, n_rows: int, workers: int, seed: int = 42) -> Dict[str, np.ndarray]:
    data = np.load(npz_path)
    X, Y, xn = data["X"], data["Y"], data["xn"]
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(X), size=min(n_rows, len(X)), replace=False))
    Xs, Ys = X[idx], Y[idx]

    batch_size = max(100, len(Xs) // max(workers * 2, 1))
    batches = [(Xs[k : k + batch_size], Ys[k : k + batch_size], xn) for k in range(0, len(Xs), batch_size)]

    if workers <= 1:
        res_list = [_worker_inviscid_batch(b) for b in batches]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            res_list = list(pool.map(_worker_inviscid_batch, batches))

    keys = ["f_up", "f_lo", "bub_up", "te_up", "xsep_up", "bub_lo", "te_lo", "xsep_lo", "old_flag", "old_x"]
    out = {k: np.concatenate([r[j] for r in res_list], axis=0) for j, k in enumerate(keys)}
    out["Re"] = (10.0 ** Xs[:, 22]).astype(np.float64)
    out["Ma"] = Xs[:, 21].astype(np.float64)
    out["Ncrit"] = Xs[:, 23].astype(np.float64)
    return out


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z_c = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z_c))


def _fit_logistic_6param(Z: np.ndarray, y: np.ndarray, l2: float = 1e-3) -> np.ndarray:
    """Fit 6-parameter logistic regression (intercept + 5 physical invariants) via L-BFGS-B."""
    yd = y.astype(np.float64)

    def _loss_grad(w: np.ndarray):
        logits = w[0] + Z @ w[1:]
        p = _sigmoid(logits)
        # Binary cross-entropy + mild L2 regularization on slopes
        eps = 1e-12
        loss = -float(np.mean(yd * np.log(p + eps) + (1.0 - yd) * np.log(1.0 - p + eps)))
        loss += 0.5 * l2 * float(np.sum(w[1:] ** 2))
        diff = (p - yd) / len(yd)
        g0 = float(np.sum(diff))
        gw = Z.T @ diff + l2 * w[1:]
        return loss, np.concatenate(([g0], gw))

    res = minimize(_loss_grad, np.zeros(Z.shape[1] + 1), jac=True, method="L-BFGS-B")
    return res.x


def _auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=bool)
    n_pos = int(np.sum(y))
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(y_score, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y) + 1, dtype=np.float64)
    # Handle ties cleanly
    s_sorted = y_score[order]
    i = 0
    while i < len(s_sorted):
        j = i + 1
        while j < len(s_sorted) and s_sorted[j] == s_sorted[i]:
            j += 1
        if j - i > 1:
            ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    sum_pos = float(np.sum(ranks[y]))
    return (sum_pos - 0.5 * n_pos * (n_pos + 1)) / (n_pos * n_neg)


def _cls_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray) -> Dict[str, float]:
    yt = np.asarray(y_true, dtype=bool)
    yp = np.asarray(y_pred, dtype=bool)
    tp = int(np.sum(yt & yp))
    fp = int(np.sum((~yt) & yp))
    fn = int(np.sum(yt & (~yp)))
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2.0 * prec * rec / max(prec + rec, 1e-12)
    return {"f1": f1, "prec": prec, "rec": rec, "auroc": _auroc(yt, y_score)}


def _bubble_design(F: np.ndarray) -> np.ndarray:
    """5 physical invariants for laminar-bubble probability (unimodal in recovery and Re)."""
    return np.column_stack((F[:, 1], F[:, 1] ** 2, F[:, 3], F[:, 4], F[:, 4] ** 2))


def _predict_surface_risks(F: np.ndarray, params: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate closed-form TE sep, bubble, overall sep risks (noisy-OR), and sep_x on F (N, 11)."""
    # TE separation features (5): [S_max, cp_bar_85, log1p(-cp_min), logRe-6, Ma^2]
    Z_te = F[:, [0, 1, 3, 4, 5]]
    w_te = params["w_te"]
    p_te = _sigmoid(w_te[0] + Z_te @ w_te[1:])

    # Laminar bubble features (5): [cp_bar_85, cp_bar_85^2, log1p(-cp_min), logRe-6, (logRe-6)^2]
    Z_bu = _bubble_design(F)
    w_bu = params["w_bub"]
    p_bub = _sigmoid(w_bu[0] + Z_bu @ w_bu[1:])

    # Overall separation risk via exact independent-event union (zero extra params)
    p_sep = 1.0 - (1.0 - p_te) * (1.0 - p_bub)

    # Separation location sep_x (6 params)
    wx = params["w_x"]
    b_share = p_bub / np.maximum(p_bub + p_te, 1e-6)
    x_cand = b_share * F[:, 9] + (1.0 - b_share) * F[:, 8]
    x_est = np.clip(
        wx[0] + wx[1] * x_cand + wx[2] * F[:, 7] + wx[3] * F[:, 0] + wx[4] * F[:, 1] + wx[5] * F[:, 4],
        0.01,
        1.0,
    )
    return p_sep, p_bub, p_te, x_est


def main() -> None:
    parser = argparse.ArgumentParser(description="Discover compact closed-form separation formulas.")
    parser.add_argument("--train-n", type=int, default=12000)
    parser.add_argument("--val-n", type=int, default=6000)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--rebuild-cache", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    if CACHE_NPZ.exists() and not args.rebuild_cache:
        print(f"[*] Loading cached inviscid features from {CACHE_NPZ}")
        c = np.load(CACHE_NPZ)
        tr = {k[3:]: c[k] for k in c.files if k.startswith("tr_")}
        va = {k[3:]: c[k] for k in c.files if k.startswith("va_")}
    else:
        print(f"[*] Building exact inviscid Cp datasets (train={args.train_n}, val={args.val_n}, workers={args.workers})...")
        tr = _build_inviscid_dataset(TRAIN_NPZ, args.train_n, args.workers, seed=42)
        va = _build_inviscid_dataset(VAL_NPZ, args.val_n, args.workers, seed=43)
        save_dict = {f"tr_{k}": v for k, v in tr.items()}
        save_dict.update({f"va_{k}": v for k, v in va.items()})
        np.savez(CACHE_NPZ, **save_dict)
        print(f"[+] Cached inviscid datasets -> {CACHE_NPZ} in {time.perf_counter() - t0:.1f}s")

    # Stack upper & lower surfaces from TRAINING set ONLY (2 * N_train surface rows)
    F_tr = np.vstack((tr["f_up"], tr["f_lo"]))
    y_te_tr = np.concatenate((tr["te_up"], tr["te_lo"]))
    y_bu_tr = np.concatenate((tr["bub_up"], tr["bub_lo"]))
    y_sep_tr = y_te_tr | y_bu_tr
    x_sep_tr = np.concatenate((tr["xsep_up"], tr["xsep_lo"]))

    w_te = _fit_logistic_6param(F_tr[:, [0, 1, 3, 4, 5]], y_te_tr)
    w_bu = _fit_logistic_6param(_bubble_design(F_tr), y_bu_tr)

    # Fit 6-parameter sep_x equation on separating training surfaces
    p_sep_tr, p_bu_tr, p_te_tr, _ = _predict_surface_risks(
        F_tr, {"w_te": w_te, "w_bub": w_bu, "w_x": np.zeros(6)}
    )
    b_share_tr = p_bu_tr / np.maximum(p_bu_tr + p_te_tr, 1e-6)
    x_cand_tr = b_share_tr * F_tr[:, 9] + (1.0 - b_share_tr) * F_tr[:, 8]
    sep_mask_tr = y_sep_tr

    def _x_res(wx: np.ndarray) -> np.ndarray:
        pred = np.clip(
            wx[0] + wx[1] * x_cand_tr[sep_mask_tr] + wx[2] * F_tr[sep_mask_tr, 7]
            + wx[3] * F_tr[sep_mask_tr, 0] + wx[4] * F_tr[sep_mask_tr, 1] + wx[5] * F_tr[sep_mask_tr, 4],
            0.01,
            1.0,
        )
        return pred - x_sep_tr[sep_mask_tr]

    ls_res = least_squares(_x_res, np.array([0.1, 0.5, 0.3, -0.05, 0.05, 0.02]), loss="soft_l1", f_scale=0.1)
    w_x = ls_res.x

    # Calibrate airfoil-level classification threshold on TRAINING set for max F1
    p_sep_u_tr, _, _, _ = _predict_surface_risks(tr["f_up"], {"w_te": w_te, "w_bub": w_bu, "w_x": w_x})
    p_sep_l_tr, _, _, _ = _predict_surface_risks(tr["f_lo"], {"w_te": w_te, "w_bub": w_bu, "w_x": w_x})
    air_score_tr = np.maximum(p_sep_u_tr, p_sep_l_tr)
    air_y_tr = tr["bub_up"] | tr["te_up"] | tr["bub_lo"] | tr["te_lo"]

    best_thr, best_f1 = 0.5, -1.0
    for thr in np.linspace(0.25, 0.75, 101):
        m = _cls_metrics(air_y_tr, air_score_tr >= thr, air_score_tr)
        if m["f1"] > best_f1:
            best_f1 = m["f1"]
            best_thr = float(thr)

    params = {"w_te": w_te, "w_bub": w_bu, "w_x": w_x, "thr": np.array([best_thr])}
    print("\n=== DISCOVERED CLOSED-FORM PARAMETERS (<= 6 params each) ===")
    print("  w_te  [bias, S_max, Cp_bar85, log1p(-Cp_min), logRe-6, Ma^2]    :", np.round(w_te, 5).tolist())
    print("  w_bub [bias, Cp_bar85, Cp_bar85^2, log1p(-Cp_min), logRe-6, R2] :", np.round(w_bu, 5).tolist())
    print("  w_x   [bias, x_cand, x_min, S_max, Cp_bar85, logRe-6]             :", np.round(w_x, 5).tolist())
    print(f"  sep_threshold (calibrated on train F1={best_f1:.4f})              : {best_thr:.3f}")

    PARAMS_JSON.write_text(
        json.dumps(
            {
                "w_te": w_te.tolist(),
                "w_bub": w_bu.tolist(),
                "w_x": w_x.tolist(),
                "sep_threshold": best_thr,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # === HELD-OUT 15% VALIDATION EVALUATION ===
    pu, pbu, ptu, xu = _predict_surface_risks(va["f_up"], params)
    pl, pbl, ptl, xl = _predict_surface_risks(va["f_lo"], params)

    air_score_va = np.maximum(pu, pl)
    air_pred_new = air_score_va >= best_thr
    air_y_va = va["bub_up"] | va["te_up"] | va["bub_lo"] | va["te_lo"]
    air_x_true = np.where(
        va["bub_up"] | va["te_up"],
        np.where(va["bub_lo"] | va["te_lo"], np.minimum(va["xsep_up"], va["xsep_lo"]), va["xsep_up"]),
        np.where(va["bub_lo"] | va["te_lo"], va["xsep_lo"], 1.0),
    )
    air_x_new = np.where(air_pred_new, np.where(pu >= pl, xu, xl), 1.0)

    old_score_va = np.maximum(va["f_up"][:, 0], va["f_lo"][:, 0])
    old_pred_va = va["old_flag"]
    old_x_va = va["old_x"]

    regimes = [
        ("ALL HELD-OUT", np.ones(len(air_y_va), dtype=bool)),
        ("Low-Re (<2.5e5)", va["Re"] < 2.5e5),
        ("Cruise (mid Re, M<=0.45)", (va["Re"] >= 2.5e5) & (va["Ma"] <= 0.45)),
        ("High-Mach (M>0.45)", va["Ma"] > 0.45),
    ]

    print("\n=== HELD-OUT 15% VALIDATION COMPARISON: Old (S>=0.39) vs. Discovered Closed-Form ===")
    print(f"  {'Regime':24s} | {'Model':10s} | {'F1':>6s} | {'Prec':>6s} | {'Rec':>6s} | {'AUROC':>6s} | {'x_sep MAE':>9s} | {'N':>5s}")
    for rname, rmask in regimes:
        n_r = int(np.sum(rmask))
        if n_r == 0:
            continue
        m_old = _cls_metrics(air_y_va[rmask], old_pred_va[rmask], old_score_va[rmask])
        m_new = _cls_metrics(air_y_va[rmask], air_pred_new[rmask], air_score_va[rmask])
        sep_r = rmask & air_y_va
        mae_old = float(np.mean(np.abs(old_x_va[sep_r] - air_x_true[sep_r]))) if np.any(sep_r) else 0.0
        mae_new = float(np.mean(np.abs(air_x_new[sep_r] - air_x_true[sep_r]))) if np.any(sep_r) else 0.0
        print(
            f"  {rname:24s} | {'Old S>=0.39':10s} | {m_old['f1']:6.4f} | {m_old['prec']:6.4f} | "
            f"{m_old['rec']:6.4f} | {m_old['auroc']:6.4f} | {mae_old:9.4f} | {n_r:5d}"
        )
        print(
            f"  {rname:24s} | {'New Model':10s} | {m_new['f1']:6.4f} | {m_new['prec']:6.4f} | "
            f"{m_new['rec']:6.4f} | {m_new['auroc']:6.4f} | {mae_new:9.4f} | {n_r:5d}"
        )

    # Also report per-component held-out AUROC for bubble_risk and te_sep_risk
    bub_y_va = va["bub_up"] | va["bub_lo"]
    te_y_va = va["te_up"] | va["te_lo"]
    print(
        f"\n  Sub-predictor Held-out AUROC -> bubble_risk: {_auroc(bub_y_va, np.maximum(pbu, pbl)):.4f} | "
        f"te_sep_risk: {_auroc(te_y_va, np.maximum(ptu, ptl)):.4f}"
    )


if __name__ == "__main__":
    main()
