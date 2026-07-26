"""
==============================================================================
FILE: neural_init.py
DESCRIPTION: Vectorized Neural Network Initializer with Exact Normalization.
             Matches AeroSandbox Moment Correction and Preprocessing exactly.
==============================================================================
"""

import os
import numpy as np
from scipy.interpolate import PchipInterpolator
from .cst_engine import CST_Engine
from .boundary_layer import get_cteq
from scipy.sparse import eye, diags
from scipy.sparse.linalg import spsolve

# ----------------------------------------------------------------------------
# GLOBAL CACHE (Prevents loading the Neural Network from disk every iteration)
# ----------------------------------------------------------------------------
_BASE_DIR = os.path.dirname(__file__)
_WEIGHT_PATH = os.path.join(_BASE_DIR, "intt2.npz")
_DIST_PATH = os.path.join(_BASE_DIR, "sc_in_dis.npz")

_NN_LOADED = False
_NN_PARAMS = []
_DIST_PARAMS = {}


def _load_nn():
    global _NN_LOADED, _NN_PARAMS, _DIST_PARAMS
    if _NN_LOADED:
        return
    if not os.path.exists(_WEIGHT_PATH) or not os.path.exists(_DIST_PATH):
        raise FileNotFoundError("Neural weights missing (intt2.npz or sc_in_dis.npz).")
    raw_nn = dict(np.load(_WEIGHT_PATH))
    _DIST_PARAMS = dict(np.load(_DIST_PATH))
    layer_indices = sorted(list(set([int(key.split(".")[1]) for key in raw_nn.keys()])))
    for i in layer_indices:
        _NN_PARAMS.append(
            (raw_nn[f"net.{i}.weight"], raw_nn[f"net.{i}.bias"].reshape(-1, 1))
        )
    _NN_LOADED = True


def evaluate_mlp(X):
    """Highly optimized Neural Network evaluator. Uses in-place memory operations."""
    X = X.T
    for i, (w, b) in enumerate(_NN_PARAMS):
        X = np.dot(w, X) + b
        if i < len(_NN_PARAMS) - 1:
            # Swish Activation: x * sigmoid(x) -> x / (1 + exp(-x))
            X *= 1.0 / (1.0 + np.exp(np.clip(-X, -700, 700)))
    return X.T


def run_neural_inference(
    alpha,
    Re,
    Ncrit,
    xtr_upper,
    xtr_lower,
    x_coords,
    y_coords,
    force_fallback=False,
    cst_w_cache=None,
):
    """Executes the NeuralFoil MLP forward pass with Vectorized Batching."""
    _load_nn()
    alpha_vec = np.atleast_1d(alpha).astype(np.float64)
    n_batch = len(alpha_vec)

    # 1. NORMALIZE AIRFOIL (Match AeroSandbox EXACTLY)
    if cst_w_cache is not None:
        cst_w = cst_w_cache["cst_w"]
        rot_ang_deg = cst_w_cache["rot_ang_deg"]
        scale_fac = cst_w_cache["scale_fac"]
        x_le = cst_w_cache.get("x_le", 0.0)
        y_le = cst_w_cache.get("y_le", 0.0)
        rot_ang_rad = np.radians(rot_ang_deg)
    else:
        x_te_orig, y_te_orig = (
            (x_coords[0] + x_coords[-1]) / 2.0,
            (y_coords[0] + y_coords[-1]) / 2.0,
        )
        distances = np.sqrt((x_coords - x_te_orig) ** 2 + (y_coords - y_te_orig) ** 2)
        le_idx = np.argmax(distances)
        x_le, y_le = x_coords[le_idx], y_coords[le_idx]
        scale_fac = 1.0 / distances[le_idx]

        x_scaled, y_scaled = (
            (x_coords - x_le) * scale_fac,
            (y_coords - y_le) * scale_fac,
        )
        x_te_new, y_te_new = (
            (x_scaled[0] + x_scaled[-1]) / 2.0,
            (y_scaled[0] + y_scaled[-1]) / 2.0,
        )
        rot_ang_rad = -np.arctan2(y_te_new, x_te_new)
        rot_ang_deg = np.degrees(rot_ang_rad)

        engine = CST_Engine(8, 8)
        cos_r, sin_r = np.cos(rot_ang_rad), np.sin(rot_ang_rad)
        xn, yn = (
            x_scaled * cos_r - y_scaled * sin_r,
            x_scaled * sin_r + y_scaled * cos_r,
        )
        cst_w = engine.fit_airfoil(xn, yn)

    effective_alpha = (alpha_vec + rot_ang_deg + 180) % 360 - 180
    alpha_rad = np.radians(effective_alpha)
    Re_safe = max(Re * scale_fac, 1e4)

    x_input = np.empty((n_batch, 25), dtype=np.float64)
    x_input[:, :8], x_input[:, 8:16] = cst_w["weights_top"], cst_w["weights_bot"]
    x_input[:, 16], x_input[:, 17] = (
        cst_w["leading_edge_weight"],
        cst_w["TE_thickness"] * 50.0,
    )
    x_input[:, 18], x_input[:, 19], x_input[:, 20] = (
        np.sin(2 * alpha_rad),
        np.cos(alpha_rad),
        1.0 - np.cos(alpha_rad) ** 2,
    )
    x_input[:, 21], x_input[:, 22] = (np.log(Re_safe) - 12.5) / 3.5, (Ncrit - 9.0) / 4.5
    x_input[:, 23], x_input[:, 24] = xtr_upper, xtr_lower

    mean, inv_cov = (
        _DIST_PARAMS["mean_inputs_scaled"].reshape(1, -1),
        _DIST_PARAMS["inv_cov_inputs_scaled"],
    )
    # Fast vectorized Mahalanobis distance
    sq_mah_dist = np.sum(np.dot(x_input - mean, inv_cov) * (x_input - mean), axis=1)
    if np.any(sq_mah_dist > 80.0) and not force_fallback and n_batch == 1:
        return None

    # ---------------------------------------------------------
    # 2. BATCHED NEURAL NETWORK PASS (Extreme Speed)
    # We evaluate both Normal and Flipped states simultaneously
    # ---------------------------------------------------------
    x_flip = x_input.copy()
    x_flip[:, :8], x_flip[:, 8:16] = x_input[:, 8:16] * -1, x_input[:, :8] * -1
    x_flip[:, 16] *= -1
    x_flip[:, 18] *= -1
    x_flip[:, 23], x_flip[:, 24] = x_input[:, 24], x_input[:, 23]

    # Stack into a single matrix (Shape: 2*N x 25)
    X_batch = np.vstack((x_input, x_flip))
    Y_batch = evaluate_mlp(X_batch)

    # Split outputs back out
    y = Y_batch[:n_batch]
    y_flip = Y_batch[n_batch:]

    y[:, 0] -= sq_mah_dist / 50.0
    y_flip[:, 0] -= sq_mah_dist / 50.0

    y_unflip = y_flip.copy()
    y_unflip[:, 1] *= -1
    y_unflip[:, 3] *= -1
    y_unflip[:, 4], y_unflip[:, 5] = y_flip[:, 5], y_flip[:, 4]
    y_unflip[:, 6:70], y_unflip[:, 102:166] = y_flip[:, 102:166], y_flip[:, 6:70]
    y_unflip[:, 70:102], y_unflip[:, 166:198] = -y_flip[:, 166:198], -y_flip[:, 70:102]

    yf = (y + y_unflip) / 2.0
    CL, CD, CM = yf[:, 1] / 2.0, np.exp((yf[:, 2] - 2.0) * 2.0), yf[:, 3] / 20.0

    # Moment Correction (Back to Original LE)
    x_trans_qc = -x_le + 0.25 * (1.0 / scale_fac * np.cos(rot_ang_rad)) - 0.25
    y_trans_qc = -y_le + 0.25 * (1.0 / scale_fac * np.sin(-rot_ang_rad))
    CM += -CL * x_trans_qc + CD * y_trans_qc

    ue_up, ue_lo = yf[:, 70:102], yf[:, 166:198]
    
    return {
        "CL": CL,
        "CD": CD,
        "CM": CM,
        "xtr_upper": np.clip(yf[:, 4], 0, 1),
        "xtr_lower": np.clip(yf[:, 5], 0, 1),
        "th_up": ((10 ** yf[:, 6:38]) - 0.1) / (np.maximum(np.abs(ue_up), 1e-6) * Re_safe),
        "H_up": 2.6 * np.exp(yf[:, 38:70]),
        "ue_up": ue_up,
        "th_lo": ((10 ** yf[:, 102:134]) - 0.1) / (np.maximum(np.abs(ue_lo), 1e-6) * Re_safe),
        "H_lo": 2.6 * np.exp(yf[:, 134:166]),
        "ue_lo": ue_lo,
    }


def apply_neural_overlay(M, thwaites_success=True, res=None, batch_idx=0):
    from .inviscid import get_ueinv

    if res is None:
        res = run_neural_inference(
            M.oper.alpha,
            M.oper.Re,
            M.param.ncrit,
            M.param.xtr_upper,
            M.param.xtr_lower,
            M.foil.x[0, :],
            M.foil.x[1, :],
            force_fallback=True,
        )
    
    if res is None:
        return False
        
    xn = (np.linspace(0, 1, 33)[1:] + np.linspace(0, 1, 33)[:-1]) / 2.0
    for side in range(2):
        Is = M.vsol.Is[side]
        xs = M.foil.x[0, Is]
        
        # Extract nodal values for the specific batch index
        th_n = res["th_lo"][batch_idx] if side == 0 else res["th_up"][batch_idx]
        H_n = res["H_lo"][batch_idx] if side == 0 else res["H_up"][batch_idx]
        thi, Hi = (
            PchipInterpolator(xn, th_n, extrapolate=True)(xs),
            PchipInterpolator(xn, H_n, extrapolate=True)(xs),
        )
        for idx, sf_i in enumerate(Is):
            th_nn, H_nn = max(thi[idx], 1e-8), max(Hi[idx], 1.05)
            if M.glob.U is not None and M.glob.U.shape[1] > sf_i and M.glob.U[0, sf_i] > 1e-8:
                th_t, H_t = M.glob.U[0, sf_i], M.glob.U[1, sf_i] / M.glob.U[0, sf_i]
                w = np.clip((H_t - 2.4) / 0.6, 0, 1) if xs[idx] > 0.05 else 0.0
                M.glob.U[0, sf_i], M.glob.U[1, sf_i] = (
                    (1 - w) * th_t + w * th_nn,
                    (1 - w) * th_t * H_t + w * th_nn * H_nn,
                )
            else:
                M.glob.U[0, sf_i], M.glob.U[1, sf_i] = th_nn, th_nn * H_nn
            if M.vsol.turb[sf_i]:
                ct, _ = get_cteq(M.glob.U[:, sf_i], M.param, True, False)
                M.glob.U[2, sf_i] = max(ct, 1e-5)

    try:
        ueinv = get_ueinv(M)
        A = (eye(M.glob.Nsys) - M.vsol.ue_m @ diags(M.glob.U[1, :])).tocsc()
        ue_bal = spsolve(A, ueinv)
        if not np.any(np.isnan(ue_bal)):
            M.glob.U[3, :] = ue_bal
    except:
        pass
    return True
