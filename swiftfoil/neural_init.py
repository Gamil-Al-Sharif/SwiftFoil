"""
==============================================================================
FILE: neural_init.py
PROJECT: SwiftFoil — High-Performance Coupled Aerodynamic Solver
DEVELOPER: Gamil Abdullah Al-Sharif & Yahya Abdullah Al-Wazer
DEPARTMENT: Mechanical Engineering, Sana'a, Yemen
CONTACT: mely104haja@gmail.com
==============================================================================
MIT License
Copyright (c) 2022-2026 Gamil Abdullah Al-Sharif & Yahya Abdullah Al-Wazir
==============================================================================
DESCRIPTION:
    Integrates the external AeroMoE_Net Pure-NumPy inference engine
    (installed ``aeromoe-net`` Python package, ``AeroMoE_Net_path.txt``, or
    sibling ``../AeroMoE_Net/`` checkout) directly into SwiftFoil.

    Zero PyTorch dependency — pure NumPy/SciPy forward pass with:
      - Two-stage orthogonal CST(8,8) fitting (weights_lower + weights_upper)
      - Three-regime camber-canonical symmetry involution
      - Supports tiers: '128', '256', '512', 'ensemble' (default: '512')
      - Supports variants: 'swa' (default, Nov-21 SWA weights) or 'npz'

    INTEGRATION MODES:
    1. INITIALIZER FALLBACK (Phase 2): Uses neural displacement thickness
       delta* to compute the viscous-decambered edge velocity Ue_bal and
       updated stagnation point via transpiration coupling, marches the laminar
       and wake boundary layers on Ue_bal, and uses neural turbulent states
       (theta, H, Ctau_eq) wherever transition/separation marching stalls.
    2. PURE-NEURAL FALLBACK: Supplies aerodynamic forces (CL, CD, Cdf, Cdp,
       CM, Xtr) directly for deeply stalled / intractable flight regimes.
==============================================================================
"""
import importlib.util
import os
import sys
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.interpolate import PchipInterpolator

# ----------------------------------------------------------------------------
# LOCATE AeroMoE_Net (Installed Python Package, AeroMoE_Net_path.txt, or Folder)
# ----------------------------------------------------------------------------
_PKG_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _PKG_DIR.parent
_PATH_CONFIG_FILE = _REPO_ROOT / "AeroMoE_Net_path.txt"
_ENV_NEURAL_DIR = os.environ.get("AEROMOE_NET_DIR", "").strip()


def _read_aeromoe_path_file(path_file: Optional[Path] = None) -> list[Path]:
    """Read candidate AeroMoE_Net directories from AeroMoE_Net_path.txt."""
    cfg_candidates = []
    if path_file is not None:
        cfg_candidates.append(Path(path_file))
    else:
        cfg_candidates.append(_PATH_CONFIG_FILE)
        cwd_cfg = Path("AeroMoE_Net_path.txt")
        if cwd_cfg.resolve() != _PATH_CONFIG_FILE.resolve():
            cfg_candidates.append(cwd_cfg)

    dirs: list[Path] = []
    seen: set[str] = set()
    for cfg in cfg_candidates:
        if not cfg.is_file():
            continue
        try:
            text = cfg.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for raw_line in text.splitlines():
            line = raw_line.split("#", 1)[0].strip().strip('"').strip("'")
            if not line:
                continue
            p = Path(line)
            if not p.is_absolute():
                p = (cfg.resolve().parent / p).resolve()
            key = str(p)
            if key not in seen:
                seen.add(key)
                dirs.append(p)
    return dirs


_CANDIDATE_NEURAL_DIRS = [
    *([Path(_ENV_NEURAL_DIR)] if _ENV_NEURAL_DIR else []),
    *_read_aeromoe_path_file(_PATH_CONFIG_FILE),
    _REPO_ROOT.parent / "AeroMoE_Net",
    Path("../AeroMoE_Net"),
]


def _resolve_models_dir(neural_dir: Path, mod: object) -> Path:
    """Resolve Models directory cleanly, honoring AeroMoE_Net DEFAULT_MODELS_DIR when set."""
    default_models = getattr(mod, "DEFAULT_MODELS_DIR", None)
    if default_models:
        p_def = Path(str(default_models))
        if p_def.exists():
            return p_def.resolve()
    models_dir = neural_dir / "Models"
    return (models_dir if models_dir.exists() else neural_dir).resolve()


def _try_import_installed_aeromoe() -> (
    Tuple[bool, Optional[Path], Optional[Path], Optional[object], Optional[object], Optional[object]]
):
    """Attempt importing AeroMoE_Net directly as an installed Python package."""
    for mod_name in ("aeromoe_net", "AeroMoE_Net_super_engine_np"):
        try:
            if mod_name == "aeromoe_net":
                import importlib

                importlib.import_module("aeromoe_net")
                mod = importlib.import_module("AeroMoE_Net_super_engine_np")
            else:
                import importlib

                mod = importlib.import_module("AeroMoE_Net_super_engine_np")
            cst_cls = getattr(mod, "CST_Engine", None)
            pred_cls = getattr(mod, "AeroMoE_NetSuperPredictorNP", None)
            if cst_cls is None or pred_cls is None:
                continue
            mod_file = getattr(mod, "__file__", None)
            neural_dir = Path(mod_file).resolve().parent if mod_file else Path.cwd()
            models_dir = _resolve_models_dir(neural_dir, mod)
            return True, neural_dir, models_dir, mod, cst_cls, pred_cls
        except Exception:
            continue
    return False, None, None, None, None, None


def _load_aeromoe_engine(
    candidate_dirs: Optional[Sequence[Path]] = None,
    path_file: Optional[Path] = None,
    try_import: Optional[bool] = None,
) -> Tuple[Path, Path, bool, Optional[object], Optional[object], Optional[object]]:
    """
    Locate and load AeroMoE_Net without failing import.

    Discovery order (when ``candidate_dirs`` is None):
      1. Installed Python library (``import aeromoe_net`` / ``AeroMoE_Net_super_engine_np``),
         unless ``AEROMOE_NET_DIR`` overrides it.
      2. Path(s) configured in ``AeroMoE_Net_path.txt`` (or ``path_file``).
      3. Sibling / local ``AeroMoE_Net`` checkout directories.
    """
    explicit_dirs = candidate_dirs is not None
    if try_import is None:
        try_import = not explicit_dirs

    if try_import and not _ENV_NEURAL_DIR:
        ok, imp_dir, imp_models, imp_mod, imp_cst, imp_pred = _try_import_installed_aeromoe()
        if ok and imp_dir is not None and imp_models is not None:
            return imp_dir, imp_models, True, imp_mod, imp_cst, imp_pred

    if candidate_dirs is None:
        dirs_to_scan = [
            *([Path(_ENV_NEURAL_DIR)] if _ENV_NEURAL_DIR else []),
            *_read_aeromoe_path_file(path_file),
            _REPO_ROOT.parent / "AeroMoE_Net",
            Path("../AeroMoE_Net"),
        ]
    else:
        dirs_to_scan = [*(_read_aeromoe_path_file(path_file) if path_file is not None else []), *candidate_dirs]

    found_dir = next(
        (p.resolve() for p in dirs_to_scan if (p / "AeroMoE_Net_super_engine_np.py").exists()),
        None,
    )
    if found_dir is None:
        if try_import and _ENV_NEURAL_DIR:
            ok, imp_dir, imp_models, imp_mod, imp_cst, imp_pred = _try_import_installed_aeromoe()
            if ok and imp_dir is not None and imp_models is not None:
                return imp_dir, imp_models, True, imp_mod, imp_cst, imp_pred
        fallback_dir = (_REPO_ROOT.parent / "AeroMoE_Net").resolve()
        return fallback_dir, fallback_dir, False, None, None, None

    neural_dir = found_dir
    super_engine_path = neural_dir / "AeroMoE_Net_super_engine_np.py"
    if not super_engine_path.exists():
        return neural_dir, neural_dir, False, None, None, None

    if str(neural_dir) not in sys.path:
        sys.path.insert(0, str(neural_dir))

    try:
        spec = importlib.util.spec_from_file_location("_aeromoe_super_engine_np", str(super_engine_path))
        if spec is None or spec.loader is None:
            return neural_dir, neural_dir, False, None, None, None
        mod = importlib.util.module_from_spec(spec)
        sys.modules.setdefault("_aeromoe_super_engine_np", mod)
        spec.loader.exec_module(mod)
        models_dir = _resolve_models_dir(neural_dir, mod)
        return (
            neural_dir,
            models_dir,
            True,
            mod,
            mod.CST_Engine,
            mod.AeroMoE_NetSuperPredictorNP,
        )
    except Exception:
        return neural_dir, neural_dir, False, None, None, None


(
    Neural_DIR,
    MODELS_DIR,
    _AEROMOE_AVAILABLE,
    _aeromoe_mod,
    CST_Engine,
    AeroMoE_NetSuperPredictorNP,
) = _load_aeromoe_engine()


def is_aeromoe_available() -> bool:
    """Return True iff the AeroMoE_Net inference engine and weights are available."""
    return bool(_AEROMOE_AVAILABLE and AeroMoE_NetSuperPredictorNP is not None)


def get_aeromoe_unavailable_message() -> str:
    """Return a clear, actionable message when AeroMoE_Net cannot be found."""
    return (
        "AeroMoE_Net was not found (checked Python package import and "
        f"'{_PATH_CONFIG_FILE.name}'). "
        "Install AeroMoE_Net (`pip install git+https://github.com/Gamil-Al-Sharif/AeroMoE_Net.git`), "
        f"write the cloned repository path into '{_PATH_CONFIG_FILE}', "
        "or pass `--no-amn` to run SwiftFoil in pure IBL mode."
    )


__all__ = [
    "Neural_DIR",
    "MODELS_DIR",
    "CST_Engine",
    "is_aeromoe_available",
    "get_aeromoe_unavailable_message",
    "is_neural_domain",
    "run_neural_inference",
    "apply_neural_overlay",
    "set_model_tier",
    "get_model_tier",
    "set_model_variant",
    "get_model_variant",
]

# ----------------------------------------------------------------------------
# MODULE-LEVEL PREDICTOR CACHE
# ----------------------------------------------------------------------------
_MODEL_TIER: str = "512"
_MODEL_VARIANT: str = "swa"
_PREDICTOR_CACHE: Dict[Tuple[str, str], object] = {}
_LAST_DNA_CACHE: Optional[Tuple[np.ndarray, np.ndarray, dict]] = None


def set_model_tier(tier: str):
    """Select active model tier: '128', '256', '512', or 'ensemble'."""
    global _MODEL_TIER
    tier_str = str(tier).strip().lower()
    assert tier_str in ("128", "256", "512", "ensemble"), (
        f"Invalid tier '{tier}'. Must be '128', '256', '512', or 'ensemble'."
    )
    _MODEL_TIER = tier_str


def get_model_tier() -> str:
    """Return currently selected model tier ('128', '256', '512', or 'ensemble')."""
    return _MODEL_TIER


def set_model_variant(variant: str):
    """Select active checkpoint variant: 'swa' (default) or 'npz'/'best'."""
    global _MODEL_VARIANT
    v = str(variant).strip().lower()
    assert v in ("swa", "npz", "best"), f"Invalid variant '{variant}'. Must be 'swa', 'npz', or 'best'."
    _MODEL_VARIANT = v


def get_model_variant() -> str:
    """Return currently selected model variant."""
    return _MODEL_VARIANT


def _get_predictor():
    """Return cached AeroMoE_NetSuperPredictorNP loaded from AeroMoE_Net/Models."""
    if not _AEROMOE_AVAILABLE or AeroMoE_NetSuperPredictorNP is None:
        return None
    key = (_MODEL_TIER, _MODEL_VARIANT)
    if key not in _PREDICTOR_CACHE:
        model_arg = _MODEL_TIER if _MODEL_TIER == "ensemble" else int(_MODEL_TIER)
        _PREDICTOR_CACHE[key] = AeroMoE_NetSuperPredictorNP(
            model_type=model_arg,
            variant=_MODEL_VARIANT,
            models_dir=str(MODELS_DIR),
        )
    return _PREDICTOR_CACHE[key]


# ----------------------------------------------------------------------------
# PUBLIC INFERENCE INTERFACE
# ----------------------------------------------------------------------------
def is_neural_domain(Re: float, Mach: float) -> bool:
    """Return True iff AeroMoE_Net is available and (Re, Mach) lies within its training domain."""
    if not _AEROMOE_AVAILABLE:
        return False
    re_val = float(Re)
    mach_val = float(Mach)
    return (
        np.isfinite(re_val)
        and np.isfinite(mach_val)
        and (8e3 <= re_val <= 3.5e7)
        and (0.0 <= mach_val <= 0.80)
    )


def run_neural_inference(
    alpha,
    Re: float,
    Mach: float,
    Ncrit: float,
    xtr_upper: float,
    xtr_lower: float,
    x_coords: np.ndarray,
    y_coords: np.ndarray,
    force_fallback: bool = False,
    _geo_cache: Optional[dict] = None,
):
    """
    Run fast Pure-NumPy neural inference using AeroMoE_Net (AeroMoE_NetSuperPredictorNP).
    Supports both scalar alpha and 1D array/list of alphas (batch processing).

    Returns
    -------
    dict with keys:
        CL, CD, CM, Cdf, Cdp, Ch, xtr_upper, xtr_lower,
        th_up, H_up, ue_up, cp_up, cf_up,
        th_lo, H_lo, ue_lo, cp_lo, cf_lo, xn
    or None if AeroMoE_Net is unavailable, (Re, Mach) is outside AeroMoE training domain
    [8e3, 3.5e7] x [0, 0.80], or if |alpha| > 25 without force_fallback.
    """
    if not _AEROMOE_AVAILABLE or _aeromoe_mod is None:
        return None
    alphas_arr = np.atleast_1d(np.asarray(alpha, dtype=np.float64))
    if (not is_neural_domain(Re, Mach)) or np.any(~np.isfinite(alphas_arr)):
        return None
    if (not force_fallback) and np.any(np.abs(alphas_arr) > 25.0):
        return None

    xtr_up = float(xtr_upper) if 0.0 <= float(xtr_upper) <= 1.0 else 1.0
    xtr_lo = float(xtr_lower) if 0.0 <= float(xtr_lower) <= 1.0 else 1.0

    global _LAST_DNA_CACHE
    x_arr = np.asarray(x_coords, dtype=np.float64)
    y_arr = np.asarray(y_coords, dtype=np.float64)

    cached_dna = None
    if _geo_cache is not None:
        cached_entry = _geo_cache.get("_aeromoe_dna")
        if cached_entry is not None:
            cx, cy, cdna = cached_entry
            if cx.shape == x_arr.shape and np.array_equal(cx, x_arr) and np.array_equal(cy, y_arr):
                cached_dna = cdna
    elif _LAST_DNA_CACHE is not None:
        cx, cy, cdna = _LAST_DNA_CACHE
        if cx.shape == x_arr.shape and np.array_equal(cx, x_arr) and np.array_equal(cy, y_arr):
            cached_dna = cdna

    coords = np.vstack((x_arr, y_arr)) if cached_dna is None else None
    if cached_dna is None:
        cached_dna = _aeromoe_mod.extract_airfoil_dna(coords=coords)
        entry = (x_arr.copy(), y_arr.copy(), cached_dna)
        if _geo_cache is not None:
            _geo_cache["_aeromoe_dna"] = entry
        _LAST_DNA_CACHE = entry

    try:
        predictor = _get_predictor()
    except FileNotFoundError:
        return None
    if predictor is None:
        return None

    res = predictor.solve(
        alpha=alphas_arr,
        Re=float(Re),
        Mach=max(0.0, float(Mach)),
        Ncrit=float(Ncrit),
        xtr_up=xtr_up,
        xtr_lo=xtr_lo,
        coords=coords,
        enforce_symmetry=True,
        include_360_deg_effects=True,
        include_transonic_wave_drag=True,
        dna=cached_dna,
    )

    return {
        "CL": np.atleast_1d(res["Cl"]).astype(np.float64),
        "CD": np.atleast_1d(res["Cd"]).astype(np.float64),
        "CM": np.atleast_1d(res["Cm"]).astype(np.float64),
        "Cdf": np.atleast_1d(res["Cdf"]).astype(np.float64),
        "Cdp": np.atleast_1d(res["Cdp"]).astype(np.float64),
        "Ch": np.atleast_1d(res["Ch"]).astype(np.float64),
        "xtr_upper": np.atleast_1d(res["Xtr_up"]).astype(np.float64),
        "xtr_lower": np.atleast_1d(res["Xtr_lo"]).astype(np.float64),
        "th_up": np.atleast_2d(res["theta_upper"]).astype(np.float64),
        "H_up": np.atleast_2d(res["H_upper"]).astype(np.float64),
        "ue_up": np.atleast_2d(res["ue_upper"]).astype(np.float64),
        "cp_up": np.atleast_2d(res["cp_upper"]).astype(np.float64),
        "cf_up": np.atleast_2d(res["cf_upper"]).astype(np.float64),
        "th_lo": np.atleast_2d(res["theta_lower"]).astype(np.float64),
        "H_lo": np.atleast_2d(res["H_lower"]).astype(np.float64),
        "ue_lo": np.atleast_2d(res["ue_lower"]).astype(np.float64),
        "cp_lo": np.atleast_2d(res["cp_lower"]).astype(np.float64),
        "cf_lo": np.atleast_2d(res["cf_lower"]).astype(np.float64),
        "xn": np.asarray(res["x_c"], dtype=np.float64),
    }


# ----------------------------------------------------------------------------
# PHYSICS-CONSISTENT BOUNDARY LAYER OVERLAY FOR COUPLED NEWTON SOLVER
# ----------------------------------------------------------------------------
def _build_surface_interpolators(xn: np.ndarray, res: dict, batch_idx: int):
    """Build (th_fn, H_fn, ue_fn) callable interpolators clamped to [xn[0], xn[-1]]."""
    xn_lo, xn_hi = float(xn[0]), float(xn[-1])
    sides = []
    for side in range(2):
        if side == 0:
            th_n, H_n, ue_n = res["th_lo"][batch_idx], res["H_lo"][batch_idx], res["ue_lo"][batch_idx]
        else:
            th_n, H_n, ue_n = res["th_up"][batch_idx], res["H_up"][batch_idx], res["ue_up"][batch_idx]
        try:
            p_th = PchipInterpolator(xn, th_n, extrapolate=False)
            p_H = PchipInterpolator(xn, H_n, extrapolate=False)
            p_ue = PchipInterpolator(xn, ue_n, extrapolate=False)
            f_th = lambda xs, f=p_th, lo=xn_lo, hi=xn_hi: f(np.clip(xs, lo, hi))
            f_H = lambda xs, f=p_H, lo=xn_lo, hi=xn_hi: f(np.clip(xs, lo, hi))
            f_ue = lambda xs, f=p_ue, lo=xn_lo, hi=xn_hi: f(np.clip(xs, lo, hi))
        except Exception:
            f_th = lambda xs, y=th_n: np.interp(xs, xn, y)
            f_H = lambda xs, y=H_n: np.interp(xs, xn, y)
            f_ue = lambda xs, y=ue_n: np.interp(xs, xn, y)
        sides.append((f_th, f_H, f_ue))
    return sides


def _eval_surface_profiles(interp_sides, xs: np.ndarray, side: int):
    """Evaluate cached surface interpolators on panel x-coordinates."""
    f_th, f_H, f_ue = interp_sides[side]
    return (
        np.maximum(f_th(xs), 1e-7),
        np.maximum(f_H(xs), 1.05),
        np.maximum(np.abs(f_ue(xs)), 1e-3),
    )


def _interpolate_surface_profiles(xn: np.ndarray, res: dict, batch_idx: int, xs: np.ndarray, side: int):
    """Interpolate AeroMoE_Net (theta, H, Ue) onto surface panel x-coordinates."""
    return _eval_surface_profiles(_build_surface_interpolators(xn, res, batch_idx), xs, side)


def _estimate_neural_dstar(M, interp_sides, Nsys: int) -> np.ndarray:
    """Build displacement thickness estimate across airfoil + wake from neural predictions."""
    ds_est = np.zeros(Nsys, dtype=np.float64)
    for side in range(2):
        Is = M.vsol.Is[side]
        xs = M.foil.x[0, Is]
        f_th, f_H, _ = interp_sides[side]
        thi = np.maximum(f_th(xs), 1e-7)
        Hi = np.maximum(f_H(xs), 1.05)
        le_idx = int(np.argmin(xs))
        for idx, sf_i in enumerate(Is):
            ds_est[sf_i] = thi[idx] * Hi[idx] if idx >= le_idx else 2e-5

    if len(M.vsol.Is) > 2 and len(M.vsol.Is[2]) > 0:
        iw = M.vsol.Is[2]
        il, iu = M.vsol.Is[0][-1], M.vsol.Is[1][-1]
        ds_te = ds_est[il] + ds_est[iu]
        ds_est[iw] = ds_te * np.exp(-2.0 * np.maximum(M.isol.xi[iw] - M.isol.xi[M.foil.N], 0.0))
    return ds_est


def _build_neural_ue_vector(M, interp_sides, Nsys: int, ueinv: np.ndarray, vinf_act: float) -> np.ndarray:
    """Interpolate neural edge velocity onto all airfoil + wake stations."""
    ue_nn = np.zeros(Nsys, dtype=np.float64)
    for side in range(2):
        Is = M.vsol.Is[side]
        if len(Is) == 0:
            continue
        xs = M.foil.x[0, Is]
        _, _, f_ue = interp_sides[side]
        uei = np.maximum(np.abs(f_ue(xs)), 1e-3)
        le_idx = int(np.argmin(xs))
        # Retain inviscid ue on pre-LE wraparound nodes past stagnation
        on_surface = np.arange(len(Is)) >= le_idx
        ue_nn[Is] = np.where(on_surface, uei * vinf_act, np.maximum(np.abs(ueinv[Is]), 1e-3))
    if len(M.vsol.Is) > 2 and len(M.vsol.Is[2]) > 0:
        iw = M.vsol.Is[2]
        ue_nn[iw] = np.maximum(ueinv[iw], 0.5 * vinf_act)
    return ue_nn


def _solve_safe_transpiration_ue(M, interp_sides, Nsys: int, vinf_act: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute viscous-decambered Ue_bal from neural displacement thickness.
    Falls back to explicit transpiration evaluation when (I - ue_m * ds) hits
    near-singular resonance in deep stall (large delta*).
    """
    from .inviscid import get_ueinv

    ds_est = _estimate_neural_dstar(M, interp_sides, Nsys)
    ueinv = get_ueinv(M)
    ue_nn = _build_neural_ue_vector(M, interp_sides, Nsys, ueinv, vinf_act)

    try:
        A = np.eye(Nsys) - M.vsol.ue_m * ds_est[None, :]
        ue_bal = np.linalg.solve(A, ueinv)
        du_diff = np.max(np.abs(np.diff(ue_bal[:M.foil.N]) - np.diff(ueinv[:M.foil.N])))
        if (
            np.any(np.isnan(ue_bal))
            or np.max(np.abs(ue_bal)) > 4.2 * vinf_act
            or np.min(ue_bal) < -0.4 * vinf_act
            or np.max(ue_bal - ueinv) > 0.70 * vinf_act
            or du_diff > 1.0 * vinf_act
        ):
            raise ValueError("Ill-conditioned transpiration matrix")
    except Exception:
        ue_bal = ueinv + M.vsol.ue_m @ (ds_est * ue_nn)

    return ue_bal, ue_nn


def _compute_viscous_ue_and_stag(M, interp_sides, Nsys: int) -> np.ndarray:
    """
    Compute viscous-decambered Ue_bal without clipping sign flips near stagnation
    so stagpoint_move() finds the viscous stagnation point, then re-evaluate Ue_bal.
    """
    from .viscous import stagpoint_move

    vinf_act = getattr(M.oper, "Vinf", getattr(M.param, "Vinf", 1.0))
    vinf_act = vinf_act if vinf_act > 1e-4 else 1.0

    ue_bal, _ = _solve_safe_transpiration_ue(M, interp_sides, Nsys, vinf_act)

    # Walk stagnation point to viscous-decambered location
    M.glob.U[3, :] = ue_bal
    for _ in range(10):
        I = M.isol.Istag
        if M.glob.U[3, I[0]] >= 0.0 and M.glob.U[3, I[1]] >= 0.0:
            break
        stagpoint_move(M)

    # Recompute Ue_bal with updated Istag and sgnue
    ue_bal, ue_nn = _solve_safe_transpiration_ue(M, interp_sides, Nsys, vinf_act)

    # Replace negative pockets downstream of LE (e.g. separation bubbles) with neural Ue
    for side in range(2):
        Is = M.vsol.Is[side]
        xs = M.foil.x[0, Is]
        le_idx = int(np.argmin(xs))
        for idx, sf_i in enumerate(Is):
            if ue_bal[sf_i] < 1e-3:
                ue_bal[sf_i] = ue_nn[sf_i] if idx >= le_idx else max(abs(ue_bal[sf_i]), 1e-3)

    if len(M.vsol.Is) > 2 and len(M.vsol.Is[2]) > 0:
        iw = np.asarray(M.vsol.Is[2], dtype=int)
        # Avoid creating a near-zero cliff in the near-wake when explicit
        # transpiration dips negative behind large separated delta*.
        bad_wake = ue_bal[iw] < 0.2 * vinf_act
        if np.any(bad_wake):
            ue_bal[iw[bad_wake]] = np.maximum(ue_nn[iw[bad_wake]], 0.5 * vinf_act)

    if M.param.Minf > 0.0:
        from .viscous import _kt_max_ue

        max_ue = _kt_max_ue(M.param, 0.90)
        ue_bal = np.clip(ue_bal, -max_ue, max_ue)

    return ue_bal


def apply_neural_overlay(M, thwaites_success: bool = True, res: Optional[dict] = None, batch_idx: int = 0) -> bool:
    """
    Inject AeroMoE_Net neural BL predictions into the solver state M in a
    physically consistent manner:
      1. Compute viscous-decambered Ue_bal and shift Istag accordingly.
      2. March laminar/transition/turbulent/wake BL against Ue_bal starting
         from exact Falkner-Skan stagnation similarity.
      3. Whenever transition or turbulent marching fails to converge locally
         (e.g. adverse-gradient separation cliff), recover cleanly using
         AeroMoE_Net (theta, H, Ctau_eq) instead of falling back to Blasius/constant H.
    """
    from .boundary_layer import get_cteq, get_Hk
    from .utils import norm2
    from .viscous import (
        _march_bl_side_njit,
        _param_to_tuple,
        _stagnation_newton_njit,
        _surface_trip_xi,
        stagpoint_move,
        store_transition,
        thwaites_init,
        wake_init,
    )

    if res is None:
        ma_val = getattr(M.oper, "Mach", getattr(M.oper, "Ma", 0.0))
        res = run_neural_inference(
            M.oper.alpha,
            M.oper.Re,
            ma_val,
            M.param.ncrit,
            getattr(M.param, "xtr_upper", 1.0),
            getattr(M.param, "xtr_lower", 1.0),
            M.foil.x[0, :],
            M.foil.x[1, :],
            force_fallback=True,
            _geo_cache=getattr(M, "_neural_geo_cache", None),
        )

    if res is None:
        return False

    xn = res["xn"]
    nsys_expected = M.foil.N + (M.wake.N if hasattr(M, "wake") and M.wake.N > 0 else 0)
    if nsys_expected > 0:
        M.glob.Nsys = nsys_expected
    Nsys = M.glob.Nsys

    if M.glob.U.ndim != 2 or M.glob.U.shape != (4, Nsys):
        M.glob.U = np.zeros((4, Nsys), dtype=np.float64)
    if M.vsol.turb is None or len(M.vsol.turb) != Nsys:
        M.vsol.turb = np.zeros(Nsys, dtype=bool)

    interp_sides = _build_surface_interpolators(xn, res, batch_idx)
    try:
        ue_bal = _compute_viscous_ue_and_stag(M, interp_sides, Nsys)
    except Exception:
        return False

    M.vsol.turb[:] = False
    M.vsol.Xt[0, 1] = M.param.xtr_lower
    M.vsol.Xt[1, 1] = M.param.xtr_upper
    M._nn_init_applied = True

    nu = M.param.mu0 / max(M.param.rho0, 1e-12)
    param_tuple = _param_to_tuple(M.param)
    empty_nn = np.empty(0, dtype=np.float64)

    try:
        for side in range(3):
            Is = M.vsol.Is[side]
            xi = np.asarray(M.isol.xi[Is], dtype=np.float64)
            ue = np.asarray(ue_bal[Is], dtype=np.float64)
            N = len(Is)
            if N < 2:
                continue

            U = np.zeros((4, N), dtype=np.float64)
            Aux = np.zeros(N, dtype=np.float64)
            turb_local = np.zeros(N, dtype=bool)
            wake_flag = (side == 2)
            turb_flag = wake_flag

            if wake_flag:
                Aux[:] = M.vsol.wgap
                U[:, 0] = wake_init(M, ue[0])
                turb_local[0] = True
                i0 = 0
                thi = Hi = empty_nn
            else:
                xs = M.foil.x[0, Is]
                thi, Hi, _ = _eval_surface_profiles(interp_sides, xs, side)
                hitstag = xi[0] < 1e-8 * xi[-1]
                if hitstag:
                    K = ue[1] / max(xi[1], 1e-12)
                else:
                    dx_st = xi[1] - xi[0]
                    rx_st = xi[1] / max(xi[0], 1e-12)
                    K_lin = ue[0] / max(xi[0], 1e-12)
                    K_1 = ue[1] / max(xi[1], 1e-12)
                    K = (rx_st / max(dx_st, 1e-12)) * ue[0] - (1.0 / max(rx_st * dx_st, 1e-12)) * ue[1]
                    if K <= 1e-3:
                        K = K_lin if K_lin > 1e-3 else K_1
                    elif xi[0] < 0.25 * xi[1] and K < 0.35 * K_1:
                        # Guard against 2-point extrapolation collapse when the
                        # first station sits very close to the shifted stagnation point.
                        K = K_1
                th, ds = thwaites_init(max(K, 1e-4), nu)
                i0 = 1 if hitstag else 0
                xst = max(float(xi[i0]), 1e-6)
                Ust = _stagnation_newton_njit(param_tuple, K, xst, th, ds)

                if hitstag:
                    U[:, 0] = Ust
                    U[3, 0] = ue[0]
                U[:, i0] = Ust
                U[3, i0] = ue[i0]

            xi_trip = _surface_trip_xi(M, side, xi)
            tran_idx, tran_xt = _march_bl_side_njit(
                param_tuple, xi, U, Aux, ue, turb_local, wake_flag, side < 2,
                i0, turb_flag, M.param.ncrit, not wake_flag, thi, Hi, xi_trip,
            )
            M.vsol.turb[Is] = turb_local
            M.glob.U[:, Is] = U
            if tran_idx >= 0:
                M.vsol.xt = tran_xt
                store_transition(M, side, tran_idx)

        stagpoint_move(M)
    except Exception:
        return False

    return True
