"""
==============================================================================
FILE: app.py
PROJECT: SwiftFoil — High-Performance Coupled Aerodynamic Solver
DEVELOPER: Gamil Abdullah Al-Sharif & Yahya Abdullah Al-Wazer
DEPARTMENT: Mechanical Engineering, Sana'a, Yemen
CONTACT: mely104haja@gmail.com
==============================================================================
MIT License
Copyright (c) 2022-2026 Gamil Abdullah Al-Sharif & Yahya Abdullah Al-Wazir
==============================================================================
DESCRIPTION:
    The Interactive Web Dashboard for SwiftFoil.

    Features Included:
    - Dynamic Geometry Generation (NACA 4/5-digit, CST Weights, Custom .dat files)
    - Trailing Edge Flap Kinematics & Curvature/Cp Adaptive Mesh Refinement
    - Viscous & Inviscid Solvers with e^N + Environmental Tu/ks Transition Sync
    - Automated Parametric Sweeps (Alpha, Cl, Mach, Reynolds) with BL Continuation
    - Unified Solver & AeroMoE_Net Controls (Auto Hybrid, No-Fallback, Pure IBL, Full AeroMoE,
    Model Tier/Variant selection, Smart Stepping, and Newton Tuning)
    - Cl = 0.0 Stabilization & Transparent Solver Attribution (IBL / IBL+NN / AeroMoE)
    - Interactive Plotly Charts (Pressure, Boundary Layer, Drag Polars, 3D Wing)
    - PROFOIL-style Geometric Diagnostics, Biot-Savart Flow Probe, & Built-in Help Guide
    - Multi-Airfoil Comparison Mode, Real Project State Save/Load, & Data Export
==============================================================================
"""
from __future__ import annotations

import base64
import copy
from datetime import datetime
import html as html_lib
import io
import json
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from swiftfoil.core import SwiftFoil, compute_effective_ncrit
from swiftfoil.geometry import analyze_geometry, parse_coordinate_text, validate_naca_code
from swiftfoil.inviscid import build_gamma
from swiftfoil.postprocess import get_offbody_velocity
from swiftfoil.utils import generate_sweep_values


# ==============================================================================
# 1. STREAMLIT CONTEXT & ENVIRONMENT HELPERS
# ==============================================================================

DEFAULT_CST_UPPER = [0.18, 0.22, 0.18, 0.12]
DEFAULT_CST_LOWER = [-0.18, -0.22, -0.18, -0.12]


def _in_streamlit_ctx() -> bool:
    """Return True only when executing inside an active Streamlit ScriptRunContext."""
    try:
        from streamlit.runtime.scriptrunner_utils.script_run_context import get_script_run_ctx

        return get_script_run_ctx(suppress_warning=True) is not None
    except Exception:
        return False


def parse_coordinate_file(uploaded_file: Any) -> Optional[np.ndarray]:
    """Parse airfoil coordinates from an uploaded file object, bytes, or text."""
    if uploaded_file is None:
        return None
    if hasattr(uploaded_file, "getvalue"):
        raw = uploaded_file.getvalue()
    elif isinstance(uploaded_file, (bytes, bytearray)):
        raw = bytes(uploaded_file)
    else:
        raw = str(uploaded_file).encode("utf-8")

    return parse_coordinate_text(raw.decode("utf-8", errors="replace"))


def _effective_target(val: float, is_cl: bool) -> float:
    """Bypass exact stagnation / zero-lift singularities consistently with the CLI."""
    v = float(val)
    if v == 0.0:
        return 0.0001 if is_cl else 0.001
    return v


SOLVER_STRATEGIES = (
    "Auto Hybrid (IBL + AeroMoE)",
    "No AMN Fallback (IBL + IBL+NN)",
    "Strict Pure IBL (No AeroMoE)",
    "Full AeroMoE Surrogate (Fast)",
)
RTOL_PRESETS = {
    "Default (1e-10)": None,
    "1e-5 (Tight)": 1e-5,
    "1e-6 (Ultra)": 1e-6,
    "1e-3 (Loose)": 1e-3,
}


def _apply_solver_controls(M: SwiftFoil, params: Dict[str, Any]) -> None:
    """Apply AeroMoE strategy, tier/variant selection, and Newton solver overrides."""
    strategy = str(params.get("solver_strategy", SOLVER_STRATEGIES[0]))
    if strategy == "Strict Pure IBL (No AeroMoE)":
        M.oper.allow_amn = False
        M.oper.allow_amn_fallback = False
        M.oper.full_amn = False
    elif strategy == "No AMN Fallback (IBL + IBL+NN)":
        M.oper.allow_amn = True
        M.oper.allow_amn_fallback = False
        M.oper.full_amn = False
    elif strategy == "Full AeroMoE Surrogate (Fast)":
        M.oper.allow_amn = True
        M.oper.allow_amn_fallback = True
        M.oper.full_amn = True
    else:
        M.oper.allow_amn = True
        M.oper.allow_amn_fallback = True
        M.oper.full_amn = False

    if M.oper.allow_amn:
        tier = params.get("amn_tier")
        variant = params.get("amn_variant")
        if tier is not None or variant is not None:
            try:
                from swiftfoil.neural_init import set_model_tier, set_model_variant

                if tier is not None:
                    set_model_tier(str(tier))
                if variant is not None:
                    set_model_variant(str(variant))
            except Exception:
                pass

    relax_val = float(params.get("newton_relax", 0.0) or 0.0)
    if 0.0 < relax_val <= 2.0:
        M.param.relax = relax_val

    if "rtol" in params and params["rtol"] is not None:
        M.param.rtol = float(params["rtol"])
    else:
        preset_rtol = RTOL_PRESETS.get(str(params.get("rtol_preset", "Default (1e-10)")))
        if preset_rtol is not None:
            M.param.rtol = float(preset_rtol)

    if "use_gmres" in params:
        M.param.use_gmres = bool(params["use_gmres"])


def _configure_foil_params(M: SwiftFoil, params: Dict[str, Any], default_iter: int = 150) -> None:
    """Apply flow, transition, roughness, turbulence, iteration, and AMN controls cleanly."""
    M.param.ncrit = float(params.get("ncrit", 9.0))
    M.param.Tu = float(params.get("Tu", 0.0))
    M.param.ks = float(params.get("ks", 0.0))
    M.param._ncrit_base = None
    M.param._ncrit_applied = None
    M.param.xtr_upper = float(params.get("xtr_upper", 1.0))
    M.param.xtr_lower = float(params.get("xtr_lower", 1.0))
    M.param.verb = 0
    M.param.doplot = False
    M.param.niglob = int(params.get("max_iter", default_iter))
    raw_timeout = params.get("timeout", 180.0)
    M.param.timeout = 180.0 if raw_timeout is None else float(raw_timeout)
    _apply_solver_controls(M, params)


def _is_target_adherent(
    M: SwiftFoil, target: float, is_cl: bool, viscous: bool, alpha_tol: float, cl_tol: float
) -> bool:
    """Check whether converged solution honors target Alpha/Cl and positive Cd."""
    if not M.glob.conv:
        return False
    if getattr(M.post, "is_neural_result", False):
        if is_cl and abs(float(M.post.cl) - float(target)) > max(0.15, cl_tol):
            return False
        return True
    if viscous and M.post.cd <= 0.0:
        return False
    if is_cl:
        return abs(M.post.cl - target) <= cl_tol
    return abs(M.oper.alpha - target) <= alpha_tol


def _extract_transition_locations(M: SwiftFoil) -> Tuple[float, float]:
    """Return (Xt_upper, Xt_lower) consistently for both IBL and AeroMoE solutions."""
    if getattr(M.post, "is_neural_result", False):
        xt_up = float(getattr(M.post, "xtr_upper", M.vsol.Xt[1, 1]))
        xt_lo = float(getattr(M.post, "xtr_lower", M.vsol.Xt[0, 1]))
        return xt_up, xt_lo
    return float(M.vsol.Xt[1, 1]), float(M.vsol.Xt[0, 1])


# ==============================================================================
# 2. DATAFRAME, EXPORT, AND GEOMETRY SHAPE HELPERS
# ==============================================================================

def get_table_download_links(df: pd.DataFrame, filename: str = "data") -> str:
    """Build HTML download anchors for CSV, JSON, and optional Excel exports."""
    safe_name = html_lib.escape(filename, quote=True)
    b64_csv = base64.b64encode(df.to_csv(index=False).encode("utf-8")).decode()
    link_csv = (
        f'<a href="data:text/csv;base64,{b64_csv}" download="{safe_name}.csv" '
        f'style="text-decoration:none; padding:8px 12px; background:#f1f5f9; border-radius:6px; '
        f'color:#0f172a; font-weight:600;">📥 CSV</a>'
    )

    b64_json = base64.b64encode(df.to_json(orient="records", indent=2).encode("utf-8")).decode()
    link_json = (
        f'<a href="data:application/json;base64,{b64_json}" download="{safe_name}.json" '
        f'style="text-decoration:none; padding:8px 12px; background:#f1f5f9; border-radius:6px; '
        f'color:#0f172a; font-weight:600;">📥 JSON</a>'
    )

    link_excel = ""
    try:
        output = io.BytesIO()
        with pd.ExcelWriter(output, engine="xlsxwriter") as writer:
            df.to_excel(writer, index=False, sheet_name="SwiftFoil")
        b64_excel = base64.b64encode(output.getvalue()).decode()
        link_excel = (
            f'<a href="data:application/vnd.openxmlformats-officedocument.spreadsheetml.sheet;base64,{b64_excel}" '
            f'download="{safe_name}.xlsx" style="text-decoration:none; padding:8px 12px; background:#f1f5f9; '
            f'border-radius:6px; color:#0f172a; font-weight:600;">📥 Excel</a>'
        )
    except Exception:
        pass

    return f"<div style='display:flex; gap:15px; margin-top:10px;'>{link_csv}{link_json}{link_excel}</div>"


def build_html_report_string(run_name: str, df: pd.DataFrame) -> str:
    """Create a standalone sanitized HTML report document string."""
    safe_name = html_lib.escape(str(run_name))
    return f"""<html>
<head><title>SwiftFoil Report - {safe_name}</title>
<style>
    body {{ font-family: 'Inter', sans-serif; padding: 40px; color: #1e293b; }}
    h1 {{ color: #0284c7; }}
    table {{ border-collapse: collapse; width: 100%; margin-top: 20px; font-size: 13px; }}
    th, td {{ border: 1px solid #cbd5e1; padding: 6px 10px; text-align: left; }}
    th {{ background-color: #f1f5f9; }}
</style>
</head>
<body>
    <h1>SwiftFoil Aerodynamic Analysis Report</h1>
    <h2>Run: {safe_name}</h2>
    <p>Generated on: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}</p>
    <hr>
    <h3>Data Summary ({len(df)} rows)</h3>
    {df.to_html(index=False)}
</body>
</html>"""


def generate_html_report(run_name: str, df: pd.DataFrame) -> str:
    """Generate a base64 download anchor wrapping the HTML report."""
    html_str = build_html_report_string(run_name, df)
    safe_file = html_lib.escape(str(run_name).replace(" ", "_"), quote=True)
    b64 = base64.b64encode(html_str.encode("utf-8")).decode()
    return (
        f'<a href="data:text/html;base64,{b64}" download="SwiftFoil_Report_{safe_file}.html" '
        f'style="text-decoration:none; padding:10px 15px; background:#00BFFF; color:white; '
        f'border-radius:6px; font-weight:bold;">📄 Export HTML Report</a>'
    )


def build_nodal_dataframe(M: SwiftFoil) -> pd.DataFrame:
    """Extract aligned airfoil + wake nodal distributions for inspection and export."""
    is_neural = bool(getattr(M.post, "is_neural_result", False))
    include_wake = bool(M.oper.viscous and not is_neural and M.wake.N > 0)
    if include_wake:
        x_dist = np.concatenate((M.foil.x[0, :], M.wake.x[0, :]))
        z_dist = np.concatenate((M.foil.x[1, :], M.wake.x[1, :]))
    else:
        x_dist = M.foil.x[0, :]
        z_dist = M.foil.x[1, :]

    n_pts = len(x_dist)
    data: Dict[str, Any] = {"x/c": x_dist, "z/c": z_dist}
    if is_neural:
        return pd.DataFrame(data)

    for col, arr in (
        ("Cp", M.post.cp),
        ("Cpi", M.post.cpi),
        ("Cf", M.post.cf),
        ("Theta", M.post.th),
        ("DeltaStar", M.post.ds),
        ("Ue/Vinf", M.post.ue),
        ("Hk", M.post.Hk),
    ):
        if arr is not None and len(arr) > 0:
            if len(arr) == n_pts:
                data[col] = arr
            elif len(arr) == M.foil.N and n_pts > M.foil.N:
                data[col] = np.concatenate((arr, np.full(n_pts - M.foil.N, np.nan)))
    return pd.DataFrame(data)


def get_bl_shapes(M: SwiftFoil):
    """Compute boundary-layer displacement envelopes cleanly when full viscous data exists."""
    if (
        not M.oper.viscous
        or getattr(M.post, "is_neural_result", False)
        or M.wake.N == 0
        or len(M.vsol.Is) < 3
    ):
        return None
    N, Nw = M.foil.N, M.wake.N
    ds = M.post.ds
    if len(ds) != N + Nw or abs(ds[N]) < 1e-15:
        return None

    xz = np.hstack((M.foil.x, M.wake.x))
    rl = float(np.clip(0.5 * (1.0 + (ds[0] - ds[N - 1]) / ds[N]), 0.0, 1.0))
    ru = 1.0 - rl

    t = np.hstack((M.foil.t, M.wake.t))
    n = np.vstack((-t[1, :], t[0, :]))
    norms = np.linalg.norm(n, axis=0)
    valid = norms > 1e-12
    n[:, valid] /= norms[valid]

    bl_lines = []
    surface_specs = [
        (1, "Upper BL (δ*)", "rgba(255, 75, 75, 0.85)", xz + n * ds),
        (0, "Lower BL (δ*)", "rgba(31, 119, 180, 0.85)", xz - n * ds * rl),
        (2, "Wake BL (δ*)", "rgba(128, 128, 128, 0.55)", xz + n * ds * ru),
    ]
    for si, label, color, xzd in surface_specs:
        Is = M.vsol.Is[si]
        if len(Is) > 0:
            bl_lines.append((xzd[0, Is], xzd[1, Is], color, label))

    return bl_lines


# ==============================================================================
# 3. SWIFTFOIL EXECUTION WRAPPERS (TEMPLATE-CACHED & ISOLATED)
# ==============================================================================

from swiftfoil.core import Panel


@st.cache_resource(max_entries=8)
def _build_cached_geometry_template(
    naca: Optional[str],
    coords_bytes: Optional[bytes],
    coords_shape: Optional[Tuple[int, int]],
    geom_name: Optional[str],
    cst_u_tuple: Optional[Tuple[float, ...]],
    cst_l_tuple: Optional[Tuple[float, ...]],
    n_panels: int,
    flap_enabled: bool,
    flap_hinge: Optional[float],
    flap_deflection: float,
) -> SwiftFoil:
    """Build and pre-factorize the AIC matrix once per unique geometry configuration."""
    coords = np.frombuffer(coords_bytes, dtype=np.float64).reshape(coords_shape).copy() if coords_bytes else None
    cst_u = list(cst_u_tuple) if cst_u_tuple is not None else None
    cst_l = list(cst_l_tuple) if cst_l_tuple is not None else None

    M = SwiftFoil(naca=naca, coords=coords, cst_u=cst_u, cst_l=cst_l, npanel=n_panels)
    if geom_name:
        M.geom.name = geom_name
    if flap_enabled and flap_hinge is not None:
        M.geom_flap(np.array([float(flap_hinge), 0.0]), float(flap_deflection))
    build_gamma(M, 0.0)
    return M


def build_geometry_template(
    naca: Optional[str],
    coords: Optional[np.ndarray],
    cst_u: Optional[Sequence[float]],
    cst_l: Optional[Sequence[float]],
    n_panels: int,
    flap_enabled: bool,
    flap_hinge: Optional[float],
    flap_deflection: float,
    geom_name: Optional[str] = None,
) -> SwiftFoil:
    """Convert geometry arguments to hashable keys and return cached template SwiftFoil."""
    coords_bytes: Optional[bytes] = None
    coords_shape: Optional[Tuple[int, int]] = None
    if coords is not None:
        arr = np.ascontiguousarray(coords, dtype=np.float64)
        coords_bytes = arr.tobytes()
        coords_shape = arr.shape

    cst_u_t = tuple(float(v) for v in cst_u) if cst_u is not None else None
    cst_l_t = tuple(float(v) for v in cst_l) if cst_l is not None else None
    clean_naca = validate_naca_code(naca) if (naca is not None and coords is None and cst_u_t is None) else naca
    return _build_cached_geometry_template(
        clean_naca,
        coords_bytes,
        coords_shape,
        geom_name,
        cst_u_t,
        cst_l_t,
        int(n_panels),
        bool(flap_enabled),
        float(flap_hinge) if flap_hinge is not None else None,
        float(flap_deflection or 0.0),
    )


def clone_geometry_template(M_template: SwiftFoil) -> SwiftFoil:
    """Clone cached SwiftFoil safely without mutating cached AIC/geometry state."""
    M = copy.copy(M_template)
    M.geom = copy.deepcopy(M_template.geom)
    M.foil = copy.deepcopy(M_template.foil)
    M.wake = Panel()
    M.oper = copy.deepcopy(M_template.oper)
    M.vsol = copy.deepcopy(M_template.vsol)
    M.glob = copy.deepcopy(M_template.glob)
    M.post = copy.deepcopy(M_template.post)
    M.param = copy.deepcopy(M_template.param)
    M._neural_geo_cache = dict(getattr(M_template, "_neural_geo_cache", {}))
    M._last_conv_alpha = None
    M._last_conv_cond = None

    # Reuse read-only AIC, AIC_lu, gamref while cloning mutable vector fields
    isol_copy = copy.copy(M_template.isol)
    for attr in ("gam", "sstag_g", "sstag_ue", "sgnue", "xi", "uewi", "uewiref"):
        val = getattr(M_template.isol, attr, None)
        if isinstance(val, np.ndarray):
            setattr(isol_copy, attr, val.copy())
    isol_copy.Istag = list(M_template.isol.Istag)
    M.isol = isol_copy
    return M


def _template_from_params(params: Dict[str, Any]) -> SwiftFoil:
    return build_geometry_template(
        params.get("naca"),
        params.get("coords"),
        params.get("cst_u"),
        params.get("cst_l"),
        params["n_panels"],
        params.get("flap_enabled", False),
        params.get("flap_hinge"),
        params.get("flap_deflection", 0.0),
        geom_name=params.get("geom_name"),
    )


def run_single_analysis(
    params: Dict[str, Any], progress_callback: Optional[Callable[[str, float], None]] = None
) -> SwiftFoil:
    """Solve a single operating point with Cl=0.0 bypass, continuation, and optional --adapt."""
    M = clone_geometry_template(_template_from_params(params))
    _configure_foil_params(M, params, default_iter=150)

    is_cl = params["mode"] == "cl"
    eff_target = _effective_target(params["target"], is_cl=is_cl)
    viscous = bool(params["viscous"])
    Re_val = float(params["reynolds"])
    Ma_val = float(params["mach"])
    smart_step = bool(params.get("smart_step", True))

    if M.oper.full_amn and viscous:
        if progress_callback:
            progress_callback("Evaluating Pure AeroMoE Surrogate...", 0.6)
        if is_cl:
            M.setoper(cl=eff_target, Re=Re_val, Ma=Ma_val, visc=True)
        else:
            M.setoper(alpha=eff_target, Re=Re_val, Ma=Ma_val, visc=True)
        try:
            M.solve(smart_step=False)
        except Exception:
            M.glob.conv = False
    elif smart_step and params.get("continuation") and (not is_cl) and abs(eff_target) > 3.0 and viscous:
        steps = np.linspace(0.0, eff_target, max(4, int(abs(eff_target) / 2.5)))
        for i, a_step in enumerate(steps):
            if progress_callback:
                progress_callback(f"Continuation Step: {a_step:.1f}°", (i + 1) / len(steps))
            a_step_eff = _effective_target(float(a_step), is_cl=False)
            M.setoper(alpha=a_step_eff, Re=Re_val, Ma=Ma_val, visc=viscous)
            M.oper.initbl = i == 0
            M.oper.redowake = i > 0
            try:
                M.solve(smart_step=False)
            except Exception:
                M.glob.conv = False
            if not M.glob.conv:
                try:
                    M.solve(smart_step=True)
                except Exception:
                    M.glob.conv = False
            if not M.glob.conv:
                break

        # Enforce exact target adherence (or let smart_step / AeroMoE handle the cliff)
        if not _is_target_adherent(M, eff_target, is_cl=False, viscous=viscous, alpha_tol=0.05, cl_tol=0.005):
            M.setoper(alpha=eff_target, Re=Re_val, Ma=Ma_val, visc=viscous)
            M.oper.initbl = True
            try:
                M.solve(smart_step=True)
            except Exception:
                M.glob.conv = False
    else:
        if progress_callback:
            progress_callback("Solving Coupled System...", 0.5)
        if is_cl:
            M.setoper(cl=eff_target, Re=Re_val, Ma=Ma_val, visc=viscous)
        else:
            M.setoper(alpha=eff_target, Re=Re_val, Ma=Ma_val, visc=viscous)
        try:
            M.solve(smart_step=smart_step)
        except Exception:
            M.glob.conv = False
        if (not smart_step) and viscous and (not M.glob.conv) and M._neural_enabled():
            M.oper.initbl = True
            M.oper.use_neural = True
            try:
                M.solve(smart_step=False)
            except Exception:
                M.glob.conv = False
            finally:
                M.oper.use_neural = False

    if not _is_target_adherent(M, eff_target, is_cl=is_cl, viscous=viscous, alpha_tol=0.05, cl_tol=0.005):
        if viscous and M.oper.allow_amn and (M.oper.allow_amn_fallback or M.oper.full_amn):
            ok = M._apply_pure_neural_cl_fallback(eff_target) if is_cl else M._apply_pure_neural_fallback(eff_target)
            if not ok:
                M.glob.conv = False
        else:
            M.glob.conv = False

    adapt_cycles = int(params.get("adapt_cycles", 0) or 0)
    if M.glob.conv and adapt_cycles > 0 and not getattr(M.post, "is_neural_result", False):
        if progress_callback:
            progress_callback(f"Adaptive Mesh Refinement ({adapt_cycles} cycles)...", 0.85)
        try:
            M.refine_panels_adaptive(max_cycles=adapt_cycles, tol=1e-3, use_pressure_gradient=True)
        except Exception:
            pass

    if params.get("enable_sensitivities") and M.glob.conv and not getattr(M.post, "is_neural_result", False):
        if progress_callback:
            progress_callback("Computing Coupled Adjoint Sensitivities...", 0.92)
        try:
            M.compute_sensitivities(
                include_flow=bool(M.oper.viscous),
                include_normal=bool(params.get("enable_normal_sensitivities", False)),
            )
        except Exception:
            pass

    if progress_callback:
        progress_callback("Complete", 1.0)
    return M


def _preseed_neural_sweep(
    M: SwiftFoil, targets: np.ndarray, alpha_is_cl: bool, Re_val: float, Ma_val: float
) -> Optional[Dict[str, Any]]:
    """Batch-evaluate AeroMoE_Net for sweep points when (Re, Mach) is in training domain."""
    from swiftfoil.neural_init import is_neural_domain, run_neural_inference

    if not getattr(M.oper, "allow_amn", True):
        return None
    if not is_neural_domain(float(Re_val), float(Ma_val)):
        return None

    eff_ncrit = compute_effective_ncrit(M.param.ncrit, M.param.Tu, M.param.ks)
    try:
        target_alphas = np.asarray(targets, dtype=float)
        if alpha_is_cl:
            ref_alphas = np.linspace(-18.0, 22.0, 81)
            ref_res = run_neural_inference(
                ref_alphas,
                float(Re_val),
                float(Ma_val),
                eff_ncrit,
                M.param.xtr_upper,
                M.param.xtr_lower,
                M.foil.x[0, :],
                M.foil.x[1, :],
                force_fallback=True,
                _geo_cache=M._neural_geo_cache,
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
                            float(np.interp(0.0, [diff[k], diff[k + 1]], [ref_alphas[k], ref_alphas[k + 1]]))
                            if diff[k] != diff[k + 1]
                            else float(ref_alphas[k])
                        )
                        brackets.append((avg_cd, ak))
                if brackets:
                    brackets.sort(key=lambda item: item[0])
                    mapped.append(brackets[0][1])
                else:
                    mapped.append(float(ref_alphas[int(np.argmin(np.abs(diff)))]))
            target_alphas = np.asarray(mapped, dtype=float)

        nres = run_neural_inference(
            target_alphas,
            float(Re_val),
            float(Ma_val),
            eff_ncrit,
            M.param.xtr_upper,
            M.param.xtr_lower,
            M.foil.x[0, :],
            M.foil.x[1, :],
            force_fallback=True,
            _geo_cache=M._neural_geo_cache,
        )
        if nres is not None:
            nres["target_alphas"] = target_alphas
        return nres
    except Exception:
        return None


def run_multidim_analysis(
    params: Dict[str, Any],
    progress_callback: Optional[Callable[[float], None]] = None,
    text_callback: Optional[Callable[[str], None]] = None,
) -> pd.DataFrame:
    """Execute a multi-dimensional sweep across (Mach x Re x Alpha/Cl) with BL continuation."""
    if "Single" in params["alpha_mode"]:
        alpha_arr = [float(params["alpha_val"])]
    else:
        alpha_arr = generate_sweep_values(params["alpha_start"], params["alpha_end"], params["alpha_step"])

    if "Single" in params["mach_mode"]:
        mach_arr = [float(params["mach_val"])]
    else:
        mach_arr = generate_sweep_values(params["mach_start"], params["mach_end"], params["mach_step"])

    if "Single" in params["reynolds_mode"]:
        re_arr = [float(params["re_val"])]
    else:
        re_arr = generate_sweep_values(params["re_start"], params["re_end"], params["re_step"])

    total_runs = len(alpha_arr) * len(mach_arr) * len(re_arr)
    results = []
    run_idx = 0
    alpha_is_cl = "Cl" in params["alpha_mode"]
    viscous = bool(params["viscous"])
    inner_mode_str = "Cl" if alpha_is_cl else "Alpha"
    M_template = _template_from_params(params)

    from swiftfoil.neural_init import is_neural_domain

    smart_step = bool(params.get("smart_step", True))

    for m_val in mach_arr:
        for r_val in re_arr:
            M = clone_geometry_template(M_template)
            _configure_foil_params(M, params, default_iter=150)
            allow_amn = bool(getattr(M.oper, "allow_amn", True))
            allow_fb = bool(getattr(M.oper, "allow_amn_fallback", True))
            full_amn = bool(getattr(M.oper, "full_amn", False))
            in_nn = allow_amn and is_neural_domain(float(r_val), float(m_val))
            nres = (
                _preseed_neural_sweep(M, np.asarray(alpha_arr, dtype=float), alpha_is_cl, float(r_val), float(m_val))
                if (viscous and in_nn)
                else None
            )

            prev_physics_conv = False
            for i, a_val in enumerate(alpha_arr):
                eff_target = _effective_target(float(a_val), is_cl=alpha_is_cl)
                M.oper.initbl = (i == 0) or (not prev_physics_conv)
                M.oper.redowake = not M.oper.initbl

                saved_ckpt = None
                saved_last_cond = None
                if (
                    prev_physics_conv
                    and viscous
                    and (not full_amn)
                    and M.glob.U.ndim == 2
                    and M.glob.U.shape[1] == (M.foil.N + M.wake.N)
                ):
                    saved_ckpt = M._snapshot_viscous_state()
                    saved_last_cond = (
                        getattr(M, "_last_conv_alpha", None),
                        getattr(M, "_last_conv_cond", None),
                    )

                M.glob.conv = False

                if text_callback:
                    text_callback(
                        f"Point {run_idx + 1}/{total_runs} | {inner_mode_str}={float(a_val):.3f}, Mach={float(m_val):.3f}, Re={float(r_val):.2e}"
                    )

                try:
                    if alpha_is_cl:
                        if M.oper.initbl and nres is not None and "target_alphas" in nres:
                            M.oper.alpha = float(nres["target_alphas"][i])
                        M.setoper(cl=eff_target, Re=float(r_val), Ma=float(m_val), visc=viscous)
                    else:
                        M.setoper(alpha=eff_target, Re=float(r_val), Ma=float(m_val), visc=viscous)

                    if full_amn and viscous:
                        M.solve_pure_amn()
                    else:
                        M.solve(smart_step=False)
                        if not M.glob.conv and viscous and in_nn and nres is not None:
                            try:
                                if alpha_is_cl and "target_alphas" in nres:
                                    M.oper.alpha = float(nres["target_alphas"][i])
                                M.oper.initbl = True
                                M.oper.use_neural = True
                                M.solve(smart_step=False)
                            except Exception:
                                pass
                            finally:
                                M.oper.use_neural = False

                        if not M.glob.conv and viscous and smart_step:
                            if saved_ckpt is not None:
                                M._restore_viscous_state(saved_ckpt)
                                M._last_conv_alpha, M._last_conv_cond = saved_last_cond
                                M.glob.conv = True
                                M.post.is_neural_result = False
                                if alpha_is_cl:
                                    M.setoper(cl=eff_target, Re=float(r_val), Ma=float(m_val), visc=viscous)
                                else:
                                    M.setoper(alpha=eff_target, Re=float(r_val), Ma=float(m_val), visc=viscous)
                            M.solve(smart_step=True)
                except Exception:
                    M.glob.conv = False

                is_neural = bool(getattr(M.post, "is_neural_result", False))
                adherent = _is_target_adherent(M, eff_target, is_cl=alpha_is_cl, viscous=viscous, alpha_tol=0.1, cl_tol=0.01)

                if not adherent and viscous and in_nn and (allow_fb or full_amn):
                    ok = M._apply_pure_neural_cl_fallback(eff_target) if alpha_is_cl else M._apply_pure_neural_fallback(eff_target)
                    is_neural = bool(getattr(M.post, "is_neural_result", False))
                    adherent = bool(ok and M.glob.conv)

                if adherent:
                    cd_val = float(M.post.cd if viscous else M.post.cdpi)
                    solver_name = getattr(
                        M.post,
                        "solver_source",
                        "AeroMoE" if is_neural else ("IBL" if viscous else "Inviscid"),
                    )
                    disp_a = 0.0 if abs(float(a_val)) < 1e-4 else float(a_val)
                    print_alpha = disp_a if (not is_neural and not alpha_is_cl) else float(M.oper.alpha)
                    print_cl = disp_a if (not is_neural and alpha_is_cl) else float(M.post.cl)
                    row = {
                        "Target_Alpha_Cl": disp_a,
                        "Mach": float(m_val),
                        "Reynolds": float(r_val),
                        "Alpha": print_alpha,
                        "Cl": print_cl,
                        "Cd": cd_val,
                        "Cm": float(M.post.cm),
                        "Cd_p": float(M.post.cdp if viscous else M.post.cdpi),
                        "Cd_f": float(M.post.cdf if viscous else 0.0),
                        "L/D": float(print_cl / cd_val) if (viscous and cd_val > 0.0) else 0.0,
                    }
                    if viscous:
                        xt_up, xt_lo = _extract_transition_locations(M)
                        row["Xtr_Top"] = xt_up
                        row["Xtr_Bot"] = xt_lo
                    if M.geom.xzhinge is not None:
                        row["Ch"] = float(M.post.ch)
                    row["Solver"] = solver_name
                    results.append(row)

                prev_physics_conv = bool(adherent and not is_neural)
                run_idx += 1
                if progress_callback:
                    progress_callback(min(run_idx / max(total_runs, 1), 1.0))

    if results:
        df = pd.DataFrame(results)
        df.sort_values(by=["Mach", "Reynolds", "Target_Alpha_Cl"], inplace=True)
        df.reset_index(drop=True, inplace=True)
        return df

    return pd.DataFrame(results)


# ==============================================================================
# 4. INTERACTIVE PLOTLY VISUALIZATION
# ==============================================================================

def set_plotly_layout(fig: go.Figure, title: str) -> None:
    """Apply clean responsive styling across light and dark Streamlit themes."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=20, family="Inter")),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        hovermode="x unified",
        margin=dict(l=40, r=40, t=60, b=40),
    )
    fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor="rgba(128,128,128,0.2)", zeroline=True, zerolinecolor="rgba(128,128,128,0.5)")
    fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor="rgba(128,128,128,0.2)", zeroline=True, zerolinecolor="rgba(128,128,128,0.5)")


def plot_cp_distribution(M: SwiftFoil) -> go.Figure:
    """Plot viscous/inviscid surface Cp distribution, handling AeroMoE cleanly."""
    fig = go.Figure()
    is_neural = bool(getattr(M.post, "is_neural_result", False))

    if is_neural or len(M.post.cp) == 0:
        fig.add_annotation(
            text="Nodal Cp distribution is unavailable for AeroMoE neural fallback results.",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=15),
        )
        set_plotly_layout(fig, "Aerodynamic Pressure Distribution (Surrogate Mode)")
        return fig

    has_visc_cp = (
        M.oper.viscous
        and M.wake.N > 0
        and len(M.vsol.Is) >= 3
        and len(M.post.cp) == M.glob.Nsys
        and M.glob.Nsys == M.foil.N + M.wake.N
    )
    if has_visc_cp:
        x_all = np.concatenate((M.foil.x[0, :], M.wake.x[0, :]))
        cp_all = M.post.cp
        cpi_all = M.post.cpi if len(M.post.cpi) == len(cp_all) else None
        for si, name, color, fill_c in [
            (1, "Upper Surface", "#FF4B4B", "rgba(255, 75, 75, 0.1)"),
            (0, "Lower Surface", "#00BFFF", "rgba(0, 191, 255, 0.1)"),
        ]:
            idx = M.vsol.Is[si]
            fig.add_trace(go.Scatter(x=x_all[idx], y=cp_all[idx], mode="lines", name=name, line=dict(color=color, width=3), fill="tozeroy", fillcolor=fill_c))
            if cpi_all is not None:
                fig.add_trace(go.Scatter(x=x_all[idx], y=cpi_all[idx], mode="lines", name=f"{name} (Inviscid)", line=dict(color=color, width=1.5, dash="dot")))
        idx_wake = M.vsol.Is[2]
        fig.add_trace(go.Scatter(x=x_all[idx_wake], y=cp_all[idx_wake], mode="lines", name="Wake", line=dict(color="gray", width=2, dash="dot")))
    else:
        n_cp = min(M.foil.N, len(M.post.cp))
        fig.add_trace(go.Scatter(x=M.foil.x[0, :n_cp], y=M.post.cp[:n_cp], mode="lines", name="Cp (Inviscid)", line=dict(color="#00BFFF", width=3)))

    fig.update_yaxes(autorange="reversed", title="Pressure Coefficient (Cp)")
    fig.update_xaxes(title="Chord Position (x/c)")
    set_plotly_layout(fig, "Aerodynamic Pressure Distribution")
    return fig


def plot_boundary_layer_metrics(M: SwiftFoil) -> Optional[go.Figure]:
    """Plot Cf, Hk, Ue/Vinf, displacement/momentum thicknesses, and Re_theta."""
    Nsys = M.foil.N + M.wake.N
    if (
        not M.oper.viscous
        or getattr(M.post, "is_neural_result", False)
        or M.wake.N == 0
        or len(M.vsol.Is) < 3
        or len(M.post.cf) != Nsys
    ):
        return None

    fig = make_subplots(
        rows=2,
        cols=3,
        subplot_titles=(
            "Skin Friction (Cf)",
            "Shape Parameter (Hk)",
            "Edge Velocity (Ue/Vinf)",
            "Displacement Thickness (δ*)",
            "Momentum Thickness (θ)",
            "Reynolds Number (Re_θ)",
        ),
        vertical_spacing=0.15,
        horizontal_spacing=0.1,
    )

    x_all = np.concatenate((M.foil.x[0, :], M.wake.x[0, :]))
    vinf = M.param.Vinf if M.param.Vinf > 0 else 1.0
    for si, color, name in zip([1, 0], ["#FF4B4B", "#00BFFF"], ["Upper", "Lower"]):
        idx = M.vsol.Is[si]
        fig.add_trace(go.Scatter(x=x_all[idx], y=M.post.cf[idx], line=dict(color=color, width=2.5), name=name, showlegend=(si == 1)), row=1, col=1)
        fig.add_trace(go.Scatter(x=x_all[idx], y=M.post.Hk[idx], line=dict(color=color, width=2.5), showlegend=False), row=1, col=2)
        fig.add_trace(go.Scatter(x=x_all[idx], y=M.post.ue[idx] / vinf, line=dict(color=color, width=2.5), showlegend=False), row=1, col=3)
        fig.add_trace(go.Scatter(x=x_all[idx], y=M.post.ds[idx], line=dict(color=color, width=2.5), showlegend=False), row=2, col=1)
        fig.add_trace(go.Scatter(x=x_all[idx], y=M.post.th[idx], line=dict(color=color, width=2.5), showlegend=False), row=2, col=2)
        fig.add_trace(go.Scatter(x=x_all[idx], y=M.post.Ret[idx], line=dict(color=color, width=2.5), showlegend=False), row=2, col=3)

    idx_w = M.vsol.Is[2]
    if len(idx_w) > 0:
        fig.add_trace(go.Scatter(x=x_all[idx_w], y=M.post.Hk[idx_w], line=dict(color="gray", dash="dot"), name="Wake", showlegend=True), row=1, col=2)
        fig.add_trace(go.Scatter(x=x_all[idx_w], y=M.post.ds[idx_w], line=dict(color="gray", dash="dot"), showlegend=False), row=2, col=1)
        fig.add_trace(go.Scatter(x=x_all[idx_w], y=M.post.th[idx_w], line=dict(color="gray", dash="dot"), showlegend=False), row=2, col=2)

    set_plotly_layout(fig, "Boundary Layer Diagnostics")
    fig.update_layout(height=700)
    return fig


def plot_geometry_with_bl(
    M: SwiftFoil,
    probe_point: Optional[Tuple[float, float]] = None,
    probe_vel: Optional[Tuple[float, float]] = None,
) -> go.Figure:
    """Plot airfoil section geometry, viscous displacement envelope, and optional velocity probe."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=M.foil.x[0, :],
            y=M.foil.x[1, :],
            fill="toself",
            name="Airfoil",
            line=dict(color="#1e293b", width=2),
            fillcolor="rgba(30,41,59,0.12)",
        )
    )
    bl_lines = get_bl_shapes(M)
    if bl_lines:
        for blx, bly, color, label in bl_lines:
            fig.add_trace(go.Scatter(x=blx, y=bly, mode="lines", name=label, line=dict(color=color, width=2, dash="dash")))

    if probe_point is not None:
        px_c, pz_c = probe_point
        fig.add_trace(
            go.Scatter(
                x=[px_c],
                y=[pz_c],
                mode="markers",
                name="Velocity Probe",
                marker=dict(size=10, color="#f59e0b", symbol="cross"),
            )
        )
        if probe_vel is not None:
            vx, vz = probe_vel
            scale = 0.15
            fig.add_trace(
                go.Scatter(
                    x=[px_c, px_c + vx * scale],
                    y=[pz_c, pz_c + vz * scale],
                    mode="lines+markers",
                    name=f"V vector ({vx:.3f}, {vz:.3f})",
                    line=dict(color="#f59e0b", width=3),
                    marker=dict(size=6),
                )
            )

    fig.update_layout(yaxis=dict(scaleanchor="x", scaleratio=1))
    set_plotly_layout(fig, "Geometry & Viscous Displacement")
    return fig


def plot_sweep_polars(df: pd.DataFrame) -> go.Figure:
    """Render 6-panel parametric sweep charts without mutating the input DataFrame."""
    plot_df = df.copy()
    has_mach = plot_df["Mach"].nunique() > 1
    has_re = plot_df["Reynolds"].nunique() > 1

    if plot_df["Target_Alpha_Cl"].nunique() > 1:
        x_axis = "Target_Alpha_Cl"
    elif has_mach:
        x_axis = "Mach"
    elif has_re:
        x_axis = "Reynolds"
    else:
        x_axis = "Alpha"

    if x_axis == "Mach":
        color_var = "Reynolds" if has_re else None
        symbol_var = None
    elif x_axis == "Reynolds":
        color_var = "Mach" if has_mach else None
        symbol_var = None
    else:
        color_var = "Mach" if has_mach else ("Reynolds" if has_re else None)
        symbol_var = "Reynolds" if (has_mach and has_re) else None

    if color_var:
        plot_df[color_var] = plot_df[color_var].astype(str)
    if symbol_var:
        plot_df[symbol_var] = plot_df[symbol_var].astype(str)

    sort_cols = [c for c in (color_var, symbol_var, x_axis) if c is not None]
    if sort_cols:
        plot_df.sort_values(by=sort_cols, inplace=True)

    fig = make_subplots(
        rows=2,
        cols=3,
        subplot_titles=(
            f"Lift Curve (Cl vs {x_axis})",
            "Drag Polar (Cl vs Cd)",
            f"Moment Curve (Cm vs {x_axis})",
            "Efficiency (L/D)",
            "Transition Location (Upper & Lower)",
            "Drag Breakdown (Cd_p & Cd_f)",
        ),
        vertical_spacing=0.15,
        horizontal_spacing=0.1,
    )

    px_colors = px.colors.qualitative.Plotly

    def _add_px_traces(x_col: str, y_col: str, row: int, col: int, showlegend: bool = False, dash: Optional[str] = None):
        px_f = px.line(plot_df, x=x_col, y=y_col, color=color_var, symbol=symbol_var, markers=True, color_discrete_sequence=px_colors)
        for trace in px_f.data:
            updates: Dict[str, Any] = {"showlegend": showlegend}
            if dash:
                updates["line"] = dict(dash=dash)
            trace.update(**updates)
            fig.add_trace(trace, row=row, col=col)

    _add_px_traces(x_axis, "Cl", 1, 1, showlegend=True)
    _add_px_traces("Cd", "Cl", 1, 2)
    _add_px_traces(x_axis, "Cm", 1, 3)

    if "L/D" in plot_df.columns:
        eff_x = "Cl" if plot_df["Cl"].nunique() > 1 else x_axis
        _add_px_traces(eff_x, "L/D", 2, 1)

    if "Xtr_Top" in plot_df.columns:
        _add_px_traces(x_axis, "Xtr_Top", 2, 2)
    if "Xtr_Bot" in plot_df.columns:
        _add_px_traces(x_axis, "Xtr_Bot", 2, 2, dash="dash")

    if "Cd_p" in plot_df.columns:
        _add_px_traces(x_axis, "Cd_p", 2, 3, dash="dot")
    if "Cd_f" in plot_df.columns and (plot_df["Cd_f"] > 0).any():
        _add_px_traces(x_axis, "Cd_f", 2, 3)

    set_plotly_layout(fig, f"Parametric Sweep Matrix ({len(plot_df)} Points)")
    fig.update_layout(height=800)
    return fig


def plot_comparison(runs_dict: Dict[str, pd.DataFrame]) -> go.Figure:
    """Plot multiple saved runs on shared Drag Polar and Lift Curve axes."""
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Drag Polar (Cl vs Cd)", "Lift Curve (Cl vs Alpha)"),
        horizontal_spacing=0.1,
    )
    colors = px.colors.qualitative.Bold

    for idx, (name, raw_df) in enumerate(runs_dict.items()):
        color = colors[idx % len(colors)]
        df = raw_df.copy()
        group_cols = [c for c in ("Mach", "Reynolds") if c in df.columns and df[c].nunique() > 1]
        if group_cols:
            groups = df.groupby(group_cols, sort=False)
        else:
            groups = [(None, df)]

        first_group = True
        for gkey, sub_df in groups:
            sub = sub_df.sort_values(by="Alpha") if "Alpha" in sub_df.columns else sub_df
            label = name if gkey is None else f"{name} ({gkey})"
            if "Cd" in sub.columns and "Cl" in sub.columns:
                fig.add_trace(
                    go.Scatter(
                        x=sub["Cd"],
                        y=sub["Cl"],
                        mode="lines+markers",
                        name=label,
                        line=dict(color=color, width=2.5),
                        showlegend=first_group or (gkey is not None),
                    ),
                    row=1,
                    col=1,
                )
            if "Alpha" in sub.columns and "Cl" in sub.columns:
                fig.add_trace(
                    go.Scatter(
                        x=sub["Alpha"],
                        y=sub["Cl"],
                        mode="lines+markers",
                        name=label,
                        line=dict(color=color, width=2.5),
                        showlegend=False,
                    ),
                    row=1,
                    col=2,
                )
            first_group = False

    set_plotly_layout(fig, "Multi-Airfoil Aerodynamic Comparison")
    fig.update_xaxes(title_text="Drag Coefficient (Cd)", row=1, col=1)
    fig.update_yaxes(title_text="Lift Coefficient (Cl)", row=1, col=1)
    fig.update_xaxes(title_text="Alpha (°)", row=1, col=2)
    fig.update_yaxes(title_text="Lift Coefficient (Cl)", row=1, col=2)
    return fig


def plot_3d_wing(ar: float, taper_ratio: float) -> go.Figure:
    """Generate a simple 3D planform representation of the finite wing."""
    y = np.linspace(-ar / 2, ar / 2, 20)
    chord = 1.0 - (1.0 - taper_ratio) * np.abs(y) / (ar / 2)
    x_front = -0.25 * chord
    x_back = 0.75 * chord

    fig = go.Figure()
    fig.add_trace(
        go.Surface(
            x=[x_front, x_back],
            y=[y, y],
            z=[np.zeros(20), np.zeros(20)],
            colorscale="Blues",
            opacity=0.8,
            showscale=False,
        )
    )
    fig.update_layout(
        title="Finite Wing Planform (Top-Down Approximation)",
        scene=dict(aspectratio=dict(x=1, y=ar / 2, z=0.1)),
        margin=dict(l=0, r=0, b=0, t=40),
    )
    return fig


def plot_cst_sensitivities(sens: Dict[str, Any]) -> Optional[go.Figure]:
    """Render grouped bar chart of Cl, Cd, and Cm gradients w.r.t. 8 CST weights."""
    cst_u = sens.get("cst_u") or {}
    cst_l = sens.get("cst_l") or {}
    u_cl = cst_u.get("cl")
    l_cl = cst_l.get("cl")
    if not u_cl or not l_cl:
        return None
    labels = [f"Upper w{i}" for i in range(len(u_cl))] + [f"Lower w{i}" for i in range(len(l_cl))]
    dcl = list(u_cl) + list(l_cl)
    dcd = list(cst_u.get("cd", [0.0] * len(u_cl))) + list(cst_l.get("cd", [0.0] * len(l_cl)))
    dcm = list(cst_u.get("cm", [0.0] * len(u_cl))) + list(cst_l.get("cm", [0.0] * len(l_cl)))

    fig = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=("dCl / dCST", "dCd / dCST", "dCm / dCST"),
        horizontal_spacing=0.08,
    )
    fig.add_trace(go.Bar(x=labels, y=dcl, name="dCl/dw", marker_color="#00BFFF"), row=1, col=1)
    fig.add_trace(go.Bar(x=labels, y=dcd, name="dCd/dw", marker_color="#FF4B4B"), row=1, col=2)
    fig.add_trace(go.Bar(x=labels, y=dcm, name="dCm/dw", marker_color="#00CC96"), row=1, col=3)
    set_plotly_layout(fig, "Coupled Adjoint Shape Sensitivities (8-Weight CST Basis)")
    fig.update_layout(height=420, showlegend=False)
    return fig


def plot_normal_sensitivities(M: SwiftFoil, normal_sens: Dict[str, Any]) -> go.Figure:
    """Render surface-normal adjoint gradient dJ/dn along upper and lower airfoil chord."""
    x_coord = np.asarray(M.foil.x[0, :], dtype=float)
    le_idx = int(np.argmin(x_coord))
    upper_mask = np.arange(len(x_coord)) <= le_idx
    lower_mask = np.arange(len(x_coord)) >= le_idx

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Upper Surface dJ / dn", "Lower Surface dJ / dn"),
        horizontal_spacing=0.10,
    )
    palette = {"cl": ("#00BFFF", "dCl/dn"), "cd": ("#FF4B4B", "dCd/dn"), "cm": ("#00CC96", "dCm/dn")}
    for key, (color, label) in palette.items():
        vals = normal_sens.get(key)
        if not vals:
            continue
        arr = np.asarray(vals, dtype=float)
        if len(arr) != len(x_coord):
            continue
        fig.add_trace(
            go.Scatter(x=x_coord[upper_mask], y=arr[upper_mask], name=label, line=dict(color=color, width=2), legendgroup=key),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(x=x_coord[lower_mask], y=arr[lower_mask], name=label, line=dict(color=color, width=2, dash="dash"), legendgroup=key, showlegend=False),
            row=1,
            col=2,
        )
    fig.update_xaxes(title_text="x/c", row=1, col=1)
    fig.update_xaxes(title_text="x/c", row=1, col=2)
    set_plotly_layout(fig, "Outward Surface-Normal Sensitivity Map (dJ / dn)")
    fig.update_layout(height=420)
    return fig


# ==============================================================================
# 5. PROJECT CONFIGURATION SERIALIZATION (SAVE / LOAD)
# ==============================================================================

CONFIG_WIDGET_KEYS = (
    "geom_source",
    "naca_code",
    "n_panels",
    "enable_flap",
    "flap_hinge",
    "flap_def",
    "viscous",
    "ncrit",
    "tu_val",
    "ks_val",
    "xtr_u",
    "xtr_l",
    "adapt_cycles",
    "alpha_mode",
    "alpha_val",
    "alpha_start",
    "alpha_end",
    "alpha_step",
    "mach_mode",
    "mach_val",
    "mach_start",
    "mach_end",
    "mach_step",
    "re_mode",
    "re_val",
    "re_start",
    "re_end",
    "re_step",
    "do_continuation",
    "enable_sensitivities",
    "enable_normal_sensitivities",
    "solver_strategy",
    "amn_tier",
    "amn_variant",
    "smart_step",
    "max_iter",
    "timeout",
    "newton_relax",
    "rtol_preset",
    "use_gmres",
)


_INT_CONFIG_KEYS = {"n_panels", "adapt_cycles", "max_iter"}
_BOOL_CONFIG_KEYS = {
    "enable_flap",
    "viscous",
    "do_continuation",
    "enable_sensitivities",
    "enable_normal_sensitivities",
    "smart_step",
    "use_gmres",
}
_STR_CONFIG_KEYS = {
    "geom_source",
    "naca_code",
    "alpha_mode",
    "mach_mode",
    "re_mode",
    "solver_strategy",
    "amn_tier",
    "amn_variant",
    "rtol_preset",
}

_VALID_CHOICES = {
    "geom_source": ("NACA 4/5 Digit", "CST Weights", "Upload Coordinates (.dat)"),
    "alpha_mode": ("Single Point (Alpha)", "Single Point (Target Cl)", "Alpha Sweep", "Cl Sweep"),
    "mach_mode": ("Single Point (Mach)", "Mach Sweep"),
    "re_mode": ("Single Point (Reynolds)", "Reynolds Sweep"),
    "solver_strategy": SOLVER_STRATEGIES,
    "amn_tier": ("512", "256", "128", "ensemble"),
    "amn_variant": ("swa", "npz", "best"),
    "rtol_preset": tuple(RTOL_PRESETS.keys()),
}

_WIDGET_BOUNDS = {
    "n_panels": (60, 400),
    "adapt_cycles": (0, 5),
    "max_iter": (1, 500),
    "timeout": (1.0, 3600.0),
    "newton_relax": (0.0, 2.0),
    "flap_hinge": (0.05, 0.95),
    "flap_def": (-40.0, 40.0),
    "ncrit": (1.0, 15.0),
    "tu_val": (0.0, 0.2),
    "ks_val": (0.0, 0.01),
    "xtr_u": (0.0, 1.0),
    "xtr_l": (0.0, 1.0),
    "mach_val": (0.0, 0.85),
    "mach_start": (0.0, 0.85),
    "mach_end": (0.0, 0.85),
    "mach_step": (0.01, 0.2),
    "re_val": (1.0e3, 1.0e9),
    "re_start": (1.0e3, 1.0e9),
    "re_end": (1.0e3, 1.0e9),
    "re_step": (0.0, 1.0e9),
}


def build_project_config(state: Dict[str, Any]) -> Dict[str, Any]:
    """Serialize current sidebar settings into a JSON-compatible project dict."""
    cfg: Dict[str, Any] = {"version": "1.2.0"}
    for key in CONFIG_WIDGET_KEYS:
        if key in state:
            cfg[key] = state[key]
    cst_u = [float(state.get(f"cst_u_{i}", DEFAULT_CST_UPPER[i])) for i in range(4)]
    cst_l = [float(state.get(f"cst_l_{i}", DEFAULT_CST_LOWER[i])) for i in range(4)]
    cfg["cst_u"] = cst_u
    cfg["cst_l"] = cst_l
    return cfg


def apply_project_config(state: Dict[str, Any], cfg: Dict[str, Any]) -> None:
    """Restore sidebar widget keys cleanly, clamping bounds so malformed JSON cannot crash widgets."""
    for key in CONFIG_WIDGET_KEYS:
        if key not in cfg or cfg[key] is None:
            continue
        val = cfg[key]
        if key in _INT_CONFIG_KEYS:
            fval = float(val)
            if not np.isfinite(fval):
                continue
            iv = int(round(fval))
            lo, hi = _WIDGET_BOUNDS[key]
            state[key] = max(int(lo), min(int(hi), iv))
        elif key in _BOOL_CONFIG_KEYS:
            state[key] = bool(val)
        elif key in _STR_CONFIG_KEYS:
            sval = str(val)
            if key == "rtol_preset" and sval == "Auto (1e-4)":
                sval = "Default (1e-10)"
            if key in _VALID_CHOICES and sval not in _VALID_CHOICES[key]:
                continue
            state[key] = sval
        else:
            fval = float(val)
            if not np.isfinite(fval):
                continue
            if key in _WIDGET_BOUNDS:
                lo, hi = _WIDGET_BOUNDS[key]
                fval = max(float(lo), min(float(hi), fval))
            state[key] = fval
    if isinstance(cfg.get("cst_u"), list) and len(cfg["cst_u"]) == 4:
        for i, val in enumerate(cfg["cst_u"]):
            fv = float(val)
            if np.isfinite(fv):
                state[f"cst_u_{i}"] = max(0.0, min(1.0, fv))
    if isinstance(cfg.get("cst_l"), list) and len(cfg["cst_l"]) == 4:
        for i, val in enumerate(cfg["cst_l"]):
            fv = float(val)
            if np.isfinite(fv):
                state[f"cst_l_{i}"] = max(-1.0, min(0.0, fv))


@st.cache_resource
def warmup_numba() -> bool:
    """Pre-compile primary Numba JIT kernels once per server startup."""
    try:
        dummy = SwiftFoil(naca="0012", npanel=60)
        dummy.param.niglob = 3
        dummy.param.verb = 0
        dummy.param.doplot = False
        dummy.setoper(alpha=2.0, Re=2e5, Ma=0.0, visc=False)
        dummy.solve(smart_step=False)
        dummy.setoper(alpha=2.0, Re=2e5, Ma=0.0, visc=True)
        dummy.solve(smart_step=False)
        dummy.setoper(alpha=6.0, Re=2e5, Ma=0.0, visc=True)
        dummy.solve(smart_step=False)
    except Exception:
        pass
    return True


# ==============================================================================
# 6. STREAMLIT UI RENDERER
# ==============================================================================

_LOGO_SVG = """
<div style="text-align:center; margin-bottom:8px;">
<svg width="64" height="64" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">
  <circle cx="32" cy="32" r="30" fill="#00BFFF" fill-opacity="0.12" stroke="#00BFFF" stroke-width="2"/>
  <path d="M12 34 C18 22, 34 21, 52 33 C36 33, 22 38, 12 34 Z" fill="#00BFFF"/>
  <path d="M10 42 Q32 45 54 40" stroke="#0077b6" stroke-width="2" stroke-dasharray="3 3" fill="none"/>
</svg>
</div>
"""


def _init_session_defaults() -> None:
    defaults: Dict[str, Any] = {
        "single_result": None,
        "sweep_df": None,
        "last_mode": None,
        "saved_runs": {},
        "geo_metrics_cache": {},
        "_loaded_cfg_sig": None,
        "geom_source": "NACA 4/5 Digit",
        "naca_code": "0012",
        "n_panels": 160,
        "enable_flap": False,
        "flap_hinge": 0.75,
        "flap_def": 5.0,
        "viscous": True,
        "ncrit": 9.0,
        "tu_val": 0.0,
        "ks_val": 0.0,
        "xtr_u": 1.0,
        "xtr_l": 1.0,
        "adapt_cycles": 0,
        "alpha_mode": "Single Point (Alpha)",
        "alpha_val": 0.0,
        "alpha_start": -4.0,
        "alpha_end": 15.0,
        "alpha_step": 1.0,
        "mach_mode": "Single Point (Mach)",
        "mach_val": 0.0,
        "mach_start": 0.0,
        "mach_end": 0.4,
        "mach_step": 0.1,
        "re_mode": "Single Point (Reynolds)",
        "re_val": 1.0e5,
        "re_start": 5.0e5,
        "re_end": 3.0e6,
        "re_step": 5.0e5,
        "do_continuation": False,
        "enable_sensitivities": False,
        "enable_normal_sensitivities": False,
        "solver_strategy": SOLVER_STRATEGIES[0],
        "amn_tier": "512",
        "amn_variant": "swa",
        "smart_step": True,
        "max_iter": 150,
        "timeout": 180.0,
        "newton_relax": 0.0,
        "rtol_preset": "Default (1e-10)",
        "use_gmres": True,
    }
    for i, val in enumerate(DEFAULT_CST_UPPER):
        defaults[f"cst_u_{i}"] = val
    for i, val in enumerate(DEFAULT_CST_LOWER):
        defaults[f"cst_l_{i}"] = val

    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _apply_custom_css() -> None:
    st.markdown(
        """
<style>
    div[data-testid="metric-container"] {
        background-color: var(--secondary-background-color);
        border: 1px solid var(--border-color);
        padding: 15px 20px;
        border-radius: 12px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    div[data-testid="metric-container"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 12px rgba(0, 191, 255, 0.15);
        border-color: #00BFFF;
    }
    .stTabs [data-baseweb="tab-list"] { gap: 10px; border-bottom: 2px solid var(--border-color); }
    .stTabs [data-baseweb="tab"] {
        height: 55px;
        white-space: pre-wrap;
        background-color: transparent;
        border-radius: 8px 8px 0px 0px;
        padding: 10px 20px;
        font-weight: 600;
        color: var(--text-color);
        transition: background-color 0.2s ease;
    }
    .stTabs [data-baseweb="tab"]:hover { background-color: rgba(0, 191, 255, 0.1); }
    .stTabs [aria-selected="true"] {
        background-color: #00BFFF !important;
        color: white !important;
        font-weight: 700;
        border-bottom: 3px solid #005f80;
    }
    h1, h2, h3, h4 { font-family: 'Inter', 'Segoe UI', sans-serif; font-weight: 800; letter-spacing: -0.5px; }
    hr { border-color: var(--border-color); opacity: 0.5; }
    .stButton>button[kind="primary"] {
        background: linear-gradient(135deg, #00BFFF 0%, #0077b6 100%);
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 700;
        font-size: 16px;
        padding: 10px;
        transition: all 0.3s ease-in-out;
        box-shadow: 0 4px 15px rgba(0, 191, 255, 0.4);
    }
    .stButton>button[kind="primary"]:hover {
        transform: scale(1.02);
        box-shadow: 0 6px 20px rgba(0, 191, 255, 0.6);
    }
</style>
""",
        unsafe_allow_html=True,
    )


def _render_help_page() -> None:
    """Render structured reference documentation for GUI and CLI workflows."""
    st.markdown("## 📘 SwiftFoil Documentation & Solver Reference")
    st.caption(
        "Coupled higher-order Panel Method + Integral Boundary Layer (IBL) engine with smooth Newton-Raphson Jacobians and AeroMoE_Net warm-starting."
    )

    h1, h2, h3, h4 = st.tabs(
        ["⚙️ Solver Modes", "🌊 Physics & Transition", "📐 Geometry & Probes", "💻 CLI Reference"]
    )

    with h1:
        st.markdown(
            """
### Solver Execution Strategies
SwiftFoil selects between exact coupled boundary-layer physics (`IBL`), neural boundary-layer initialization (`IBL+NN`), and the fast `AeroMoE` surrogate (`8e3 <= Re <= 3.5e7`, `0 <= Mach <= 0.80`):

| Mode | Sidebar Option / CLI Flag | Behavior |
| :--- | :--- | :--- |
| **Auto Hybrid (Default)** | `Auto Hybrid (IBL + AeroMoE)` | Runs pure coupled `IBL`; if stalled/diverged, initializes BL via `AeroMoE_Net` (`IBL+NN`), falling back to `AeroMoE` only when physics fails. |
| **Strict Coupled Physics** | `No AMN Fallback` / `--no-amn-fallback` | Allows `IBL+NN` initialization, **forbids** pure `AeroMoE` surrogate fallback. Every converged point is an exact IBL Newton solution. |
| **Strict Pure IBL** | `Strict Pure IBL` / `--no-amn` | Disables `AeroMoE_Net` completely for both initialization and fallback (`--no-smart` also disables continuation). |
| **Fast Surrogate** | `Full AeroMoE Surrogate` / `--full-amn` | Evaluates viscous forces directly via `AeroMoE_Net` without running the coupled Newton solver. |

### AeroMoE Model & Newton Tuning
- **Capacity Tier (`--amn-tier`)**: `512` (default, highest single-model accuracy), `256`, `128` (fastest), or `ensemble`.
- **Checkpoint Variant (`--amn-variant`)**: `swa` (default stochastic weight averaging), `npz`, or `best`.
- **Smart Stepping (`--no-smart` disables)**: Uses closed-form aerodynamic envelope estimators (`alpha_0`, `dCl/dalpha`, `alpha_stall`) and `C^∞`-smoothed separation/slip-velocity kernels for reliable post-stall convergence.
- **Newton Under-Relaxation (`--relax`)**: Leave at `0.0 (Default 0.7)` for core/adaptive relaxation (`0.7` base, adaptive `0.30..0.95` based on `max(Hk)` and residual ratio), or fix a value in `(0, 2]`.
- **Shared Core/CLI Defaults**: `NACA 0012`, `160` panels, `alpha = 0.0°`, `Re = 1.0e5` (viscous), `Mach = 0.0`, `Ncrit = 9.0`, `Xtr = 1.0 / 1.0`, `max_iter = 150`, `timeout = 180 s`, `rtol = 1e-10`, GMRES fallback `On`.
"""
        )

    with h2:
        st.markdown(
            """
### Boundary Layer & Transition Physics
- **e^N Transition Method (`--ncrit`)**: Predicts natural transition via Orr-Sommerfeld spatial amplification (`9.0` = clean wind tunnel, `4.0` = turbulent environment).
- **Environmental Sync (`-Tu`, `-ks`)**: Automatically reduces effective `Ncrit` from freestream turbulence intensity `Tu` (Mack's relation) and equivalent sand-grain roughness `ks/c`.
- **Forced Transition Trips (`--xtr TOP BOTTOM`)**: Forces laminar-to-turbulent trip upstream of natural transition (`1.0` = natural transition only).
- **Smooth IBL Regularization**: Uses overflow-safe softplus separation upwinding (`_get_upw_njit`), smooth wall slip-velocity cap (`_get_Us_njit`), hyperbolic equilibrium/shape floors (`_get_cteq_njit`, `_get_Hs_njit`), and exact Karman-Tsien Mach² compressibility.
"""
        )

    with h3:
        st.markdown(
            """
### Geometry, Flaps & Flow Diagnostics
- **Airfoil Sources**: Standard NACA 4/5-digit profiles, 8-weight Class Shape Transformation (`CST(4,4)`), or custom coordinate files (Selig, Lednicer, MSES `.dat`/`.txt`).
- **TE Flap Kinematics (`--flap X_HINGE DEF_DEG`)**: Smoothly deflects the trailing edge behind `x/c` and computes flap hinge moment coefficient `Ch`.
- **Adaptive Mesh Refinement (`--adapt N`)**: Redistributes panels around high curvature and pressure recovery gradients after initial convergence.
- **Coupled Adjoint Sensitivities (`--sensitivities`)**: Computes exact flow (`d/dAlpha`, `d/dRe`, `d/dMach`) and 8-weight CST shape gradients (plus optional surface-normal map `dJ/dn`) via the coupled adjoint linear system.
- **Biot-Savart Probe (`--vel X Z`)**: Evaluates local velocity `(Vx, Vz)`, normalized speed `|V|/Vinf`, and off-body `Cp` anywhere around the airfoil.
"""
        )

    with h4:
        st.markdown(
            """
### CLI Quick Reference
```bash
# Single point with environmental Tu/ks and Adaptive Mesh Refinement
python -m swiftfoil -n 2412 -a 4 -r 1e6 -Tu 0.002 -ks 0.0005 --adapt 2

# Strict coupled sweep (allow IBL+NN init, forbid AeroMoE fallback) + summary + JSON
python -m swiftfoil -n 8412 --aseq -16 18 1 -r 3e6 --no-amn-fallback --rearrange --summary --json-polar polar.json

# Strict pure IBL without smart stepping or neural aid
python -m swiftfoil -n 0012 -a 6 -r 1e6 --no-amn --no-smart --relax 0.7 --rtol 1e-5

# Fast pure AeroMoE sweep with tier 128
python -m swiftfoil -n 4412 --aseq -8 16 0.5 -r 2e6 --full-amn --amn-tier 128 --amn-variant best --summary

# Single point with Coupled Adjoint flow + CST shape sensitivities + JSON export
python -m swiftfoil --cst 0.18 0.22 0.16 0.14 -0.18 -0.12 -0.10 -0.05 -a 4 -r 1e6 --sensitivities -e adj.json
```
"""
        )


def render_app() -> None:
    """Render the complete SwiftFoil Pro Streamlit application."""
    st.set_page_config(
        page_title="SwiftFoil Engine Pro",
        page_icon="🦅",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _apply_custom_css()
    _init_session_defaults()

    st.markdown(
        """
<div style="text-align: center; margin-bottom: 30px;">
    <h1 style="color: #00BFFF; font-size: 3.5rem; margin-bottom: 0px;">SwiftFoil <span style="color:#0077b6">Pro</span></h1>
    <h3 style="color: var(--text-color); margin-top: 5px; opacity: 0.8; font-weight: 400;">Enterprise Airfoil Analysis Suite</h3>
    <p style="color: var(--text-color); font-size: 14px; opacity: 0.6; margin-top: 15px;">
        Gamil Abdullah Al-Sharif , Mechanical Engineer | Contact: <b>mely104haja@gmail.com</b>
    </p>
</div>
<hr>
""",
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown(_LOGO_SVG, unsafe_allow_html=True)
        st.markdown("<h2 style='text-align: center; color: #00BFFF; margin-bottom:0;'>SwiftFoil Pro</h2>", unsafe_allow_html=True)
        st.markdown("<p style='text-align: center; font-size:13px; opacity:0.7;'>Interactive Boundary Layer Solver</p><hr>", unsafe_allow_html=True)

        view_mode = st.radio("🖥️ Dashboard View", ["Run Analysis", "Compare Saved Runs", "Help & Documentation"])
        st.markdown("<br>", unsafe_allow_html=True)

        if view_mode == "Run Analysis":
            # Process project JSON upload BEFORE widgets instantiate so values update immediately
            with st.expander("📁 Project State Management"):
                st.markdown("<span style='font-size:12px;'>Save or restore your setup configuration.</span>", unsafe_allow_html=True)
                uploaded_cfg = st.file_uploader("Import Settings (.json)", type=["json"], key="cfg_uploader")
                if uploaded_cfg is not None:
                    raw_cfg_bytes = uploaded_cfg.getvalue()
                    sig = hash(raw_cfg_bytes)
                    if st.session_state._loaded_cfg_sig != sig:
                        try:
                            parsed_cfg = json.loads(raw_cfg_bytes.decode("utf-8"))
                            apply_project_config(st.session_state, parsed_cfg)
                            st.session_state._loaded_cfg_sig = sig
                            st.success("Loaded project configuration.")
                        except Exception as exc:
                            st.error(f"Invalid configuration JSON: {exc}")
                export_slot = st.empty()

            with st.expander("📐 Geometry & Mesh Definition", expanded=True):
                geom_source = st.radio(
                    "Geometry Source",
                    ["NACA 4/5 Digit", "CST Weights", "Upload Coordinates (.dat)"],
                    key="geom_source",
                    help="Choose analytical NACA 4/5-digit generation, parametric 8-weight CST airfoil, or custom .dat/.txt coordinates.",
                )
                naca_code, coords_array, cst_u, cst_l, geom_name = None, None, None, None, None
                if geom_source == "NACA 4/5 Digit":
                    naca_code = st.text_input("NACA Code", key="naca_code", help="4-digit (e.g., 0012, 2412) or 5-digit (e.g., 23012) NACA designation.")
                elif geom_source == "CST Weights":
                    cst_u = [st.slider(f"Upper w{i}", 0.0, 1.0, step=0.05, key=f"cst_u_{i}") for i in range(4)]
                    cst_l = [st.slider(f"Lower w{i}", -1.0, 0.0, step=0.05, key=f"cst_l_{i}") for i in range(4)]
                else:
                    uploaded = st.file_uploader("Choose coordinate file", type=["dat", "txt"], key="coord_uploader")
                    if uploaded:
                        coords_array = parse_coordinate_file(uploaded)
                        if coords_array is None:
                            st.error("Could not parse at least 3 coordinate points from uploaded file.")
                        else:
                            geom_name = f"Custom ({uploaded.name})"

                n_panels = st.slider("Surface Panels", 60, 400, step=20, key="n_panels", help="Panel count around airfoil contour (160 recommended for balanced speed and accuracy).")
                st.markdown("**Trailing Edge Flap Kinematics**")
                enable_flap = st.checkbox("Deploy TE Flap", key="enable_flap", help="Deflect the trailing-edge flap behind hinge x/c and compute hinge moment Ch.")
                flap_hinge, flap_def = None, 0.0
                if enable_flap:
                    c1, c2 = st.columns(2)
                    flap_hinge = c1.number_input("Hinge (x/c)", 0.05, 0.95, step=0.05, key="flap_hinge")
                    flap_def = c2.number_input("Deflection (°)", -40.0, 40.0, step=1.0, key="flap_def")

            with st.expander("🌬️ Flow Physics & Environment", expanded=True):
                viscous = st.toggle("Enable Viscous Boundary Layer", key="viscous", help="Couple integral boundary-layer & wake displacement equations with the outer potential flow.")
                if viscous:
                    ncrit = st.slider("Base Ncrit (e^N)", 1.0, 15.0, step=0.5, key="ncrit", help="Tollmien-Schlichting critical amplification factor (9.0 = clean tunnel, 4.0 = turbulent air).")
                    e1, e2 = st.columns(2)
                    tu_val = e1.number_input("Turbulence Tu", 0.0, 0.2, step=0.001, format="%.4f", key="tu_val", help="Freestream turbulence intensity (reduces effective Ncrit via Mack's relation).")
                    ks_val = e2.number_input("Roughness ks/c", 0.0, 0.01, step=0.0001, format="%.4f", key="ks_val", help="Equivalent sand-grain surface roughness ratio ks/c.")
                    eff_ncrit = compute_effective_ncrit(ncrit, tu_val, ks_val)
                    if tu_val > 0.0 or ks_val > 0.0:
                        st.caption(f"Effective Ncrit = {eff_ncrit:.2f} (synced from Tu/ks)")
                    c3, c4 = st.columns(2)
                    xtr_u = c3.number_input("Trip Upper", 0.0, 1.0, step=0.05, key="xtr_u", help="Forced upper-surface transition x/c (1.0 = natural free transition).")
                    xtr_l = c4.number_input("Trip Lower", 0.0, 1.0, step=0.05, key="xtr_l", help="Forced lower-surface transition x/c (1.0 = natural free transition).")
                else:
                    ncrit, tu_val, ks_val, xtr_u, xtr_l = 9.0, 0.0, 0.0, 1.0, 1.0

            with st.expander("⚙️ Execution Configuration", expanded=True):
                st.markdown("**1. Alpha / Cl Dimension**")
                alpha_mode = st.selectbox("Mode", ["Single Point (Alpha)", "Single Point (Target Cl)", "Alpha Sweep", "Cl Sweep"], key="alpha_mode")
                if "Single" in alpha_mode:
                    alpha_val = st.number_input("Target Angle/Cl", step=0.1, key="alpha_val")
                    alpha_start = alpha_end = alpha_step = 0.0
                else:
                    c1, c2, c3 = st.columns(3)
                    alpha_start = c1.number_input("Start", key="alpha_start")
                    alpha_end = c2.number_input("End", key="alpha_end")
                    alpha_step = c3.number_input("Step", key="alpha_step")
                    alpha_val = 0.0

                st.markdown("**2. Mach Dimension**")
                mach_mode = st.selectbox("Mach Mode", ["Single Point (Mach)", "Mach Sweep"], key="mach_mode")
                if mach_mode == "Single Point (Mach)":
                    mach_val = st.number_input("Mach Value", 0.0, 0.85, step=0.05, key="mach_val", help="Subsonic Karman-Tsien Mach number (AeroMoE trained up to Mach 0.80).")
                    mach_start = mach_end = mach_step = 0.0
                else:
                    c1, c2, c3 = st.columns(3)
                    mach_start = c1.number_input("Start Mach", 0.0, 0.85, step=0.05, key="mach_start")
                    mach_end = c2.number_input("End Mach", 0.0, 0.85, step=0.05, key="mach_end")
                    mach_step = c3.number_input("Step Mach", 0.01, 0.2, step=0.01, key="mach_step")
                    mach_val = 0.0

                st.markdown("**3. Reynolds Dimension**")
                re_mode = st.selectbox("Re Mode", ["Single Point (Reynolds)", "Reynolds Sweep"], key="re_mode")
                if re_mode == "Single Point (Reynolds)":
                    re_val = st.number_input("Reynolds Value", min_value=1.0e3, max_value=1.0e9, format="%.2e", step=1e5, key="re_val")
                    re_start = re_end = re_step = 0.0
                else:
                    c1, c2, c3 = st.columns(3)
                    re_start = c1.number_input("Start Re", min_value=1.0e3, max_value=1.0e9, format="%.2e", step=1e5, key="re_start")
                    re_end = c2.number_input("End Re", min_value=1.0e3, max_value=1.0e9, format="%.2e", step=1e5, key="re_end")
                    re_step = c3.number_input("Step Re", min_value=0.0, max_value=1.0e9, format="%.2e", step=1e5, key="re_step")
                    re_val = 0.0

                is_single_point = ("Single" in alpha_mode) and ("Single" in mach_mode) and ("Single" in re_mode)
                do_continuation = False
                adapt_cycles = 0
                enable_sensitivities = False
                enable_normal_sensitivities = False
                if is_single_point:
                    adapt_cycles = st.number_input("Adaptive Mesh Cycles (--adapt)", 0, 5, step=1, key="adapt_cycles", help="Re-panel airfoil around pressure/curvature gradients after initial convergence.")
                    if alpha_mode == "Single Point (Alpha)":
                        do_continuation = st.checkbox("Deep Stall Continuation", key="do_continuation", help="Ramp alpha outward from 0° in viscous steps before solving deep angles.")
                    enable_sensitivities = st.checkbox(
                        "Compute Adjoint Sensitivities (--sensitivities)",
                        key="enable_sensitivities",
                        help="Compute coupled adjoint derivatives d(Cl,Cd,Cm)/d(Alpha,Re,Mach,CST) after IBL convergence.",
                    )
                    if enable_sensitivities:
                        enable_normal_sensitivities = st.checkbox(
                            "Include Surface Normal Map (dJ/dn)",
                            key="enable_normal_sensitivities",
                            help="Also evaluate surface-normal shape sensitivities d(Cl,Cd,Cm)/dn along upper and lower contours.",
                        )

                with st.expander("🔧 Solver & AeroMoE Controls", expanded=False):
                    try:
                        from swiftfoil.neural_init import (
                            get_aeromoe_unavailable_message as _amn_missing_msg,
                            is_aeromoe_available as _amn_available,
                        )
                        _has_amn = _amn_available()
                    except Exception:
                        _has_amn = False
                        _amn_missing_msg = lambda: (
                            "AeroMoE_Net was not found (checked Python package import and "
                            "AeroMoE_Net_path.txt). Install AeroMoE_Net, set AeroMoE_Net_path.txt, "
                            "or select Strict Pure IBL (--no-amn)."
                        )
                    if not _has_amn:
                        st.warning(_amn_missing_msg())
                    solver_strategy = st.selectbox(
                        "Solver Strategy",
                        list(SOLVER_STRATEGIES),
                        key="solver_strategy",
                        help="Control coupled IBL vs. AeroMoE_Net initialization/fallback behavior (mirrors --no-amn-fallback, --no-amn, --full-amn).",
                    )
                    n1, n2 = st.columns(2)
                    amn_tier = n1.selectbox("AMN Tier", ["512", "256", "128", "ensemble"], key="amn_tier", help="AeroMoE_Net network capacity tier (default 512).")
                    amn_variant = n2.selectbox("AMN Variant", ["swa", "npz", "best"], key="amn_variant", help="Checkpoint variant (default swa).")
                    smart_step = st.checkbox("Smart Stepping & Continuation", key="smart_step", help="Uncheck to disable smart continuation/envelope stepping (equivalent to --no-smart).")
                    n3, n4 = st.columns(2)
                    max_iter = n3.number_input("Max Newton Iter", 1, 500, step=10, key="max_iter")
                    newton_relax = n4.number_input("Relax (0=Default 0.7)", 0.0, 2.0, step=0.05, format="%.2f", key="newton_relax", help="0.0 keeps core/CLI default (0.7 base / adaptive Hk relaxation); >0 fixes under-relaxation factor.")
                    n5, n6 = st.columns(2)
                    rtol_preset = n5.selectbox("Residual Tol", list(RTOL_PRESETS.keys()), key="rtol_preset")
                    timeout = n6.number_input("Timeout (s)", 1.0, 3600.0, step=10.0, key="timeout", help="Wall-clock Newton solver timeout per point (CLI default 180s).")
                    use_gmres = st.checkbox("GMRES Fallback", key="use_gmres", help="Allow GMRES linear-solver fallback inside coupled Newton updates.")

            # Populate export settings JSON from live state
            live_cfg = build_project_config(dict(st.session_state))
            export_slot.download_button(
                "Export Settings (.json)",
                data=json.dumps(live_cfg, indent=2),
                file_name="swiftfoil_project.json",
                mime="application/json",
            )

            run_clicked = st.button("🚀 EXECUTE ANALYSIS", type="primary", width="stretch")
        else:
            run_clicked = False

    if view_mode == "Run Analysis" and run_clicked:
        if geom_source == "NACA 4/5 Digit":
            try:
                naca_code = validate_naca_code(naca_code)
            except ValueError as exc:
                st.error(str(exc))
                st.stop()
        elif geom_source == "Upload Coordinates (.dat)" and coords_array is None:
            st.error("Please upload a valid airfoil coordinate file (.dat/.txt) before executing.")
            st.stop()
        if viscous and solver_strategy == "Full AeroMoE Surrogate (Fast)" and not _has_amn:
            st.error(_amn_missing_msg())
            st.stop()

        params = {
            "naca": naca_code if geom_source == "NACA 4/5 Digit" else None,
            "coords": coords_array if geom_source == "Upload Coordinates (.dat)" else None,
            "geom_name": geom_name,
            "cst_u": cst_u if geom_source == "CST Weights" else None,
            "cst_l": cst_l if geom_source == "CST Weights" else None,
            "n_panels": n_panels,
            "flap_enabled": enable_flap,
            "flap_hinge": flap_hinge,
            "flap_deflection": flap_def,
            "viscous": viscous,
            "ncrit": ncrit,
            "Tu": tu_val,
            "ks": ks_val,
            "xtr_upper": xtr_u,
            "xtr_lower": xtr_l,
            "max_iter": max_iter,
            "timeout": timeout,
            "newton_relax": newton_relax,
            "rtol_preset": rtol_preset,
            "use_gmres": use_gmres,
            "solver_strategy": solver_strategy,
            "amn_tier": amn_tier,
            "amn_variant": amn_variant,
            "smart_step": smart_step,
            "continuation": do_continuation,
            "enable_sensitivities": enable_sensitivities,
            "enable_normal_sensitivities": enable_normal_sensitivities,
            "adapt_cycles": adapt_cycles,
            "alpha_mode": alpha_mode,
            "mach_mode": mach_mode,
            "reynolds_mode": re_mode,
            "alpha_val": alpha_val,
            "alpha_start": alpha_start,
            "alpha_end": alpha_end,
            "alpha_step": alpha_step,
            "mach_val": mach_val,
            "mach_start": mach_start,
            "mach_end": mach_end,
            "mach_step": mach_step,
            "re_val": re_val,
            "re_start": re_start,
            "re_end": re_end,
            "re_step": re_step,
        }

        if not is_single_point:
            st_prog, st_text = st.empty(), st.empty()
            try:
                df = run_multidim_analysis(params, progress_callback=st_prog.progress, text_callback=st_text.text)
            except ValueError as exc:
                st_prog.empty()
                st_text.empty()
                st.error(str(exc))
                df = pd.DataFrame()
            st_prog.empty()
            st_text.empty()
            if not df.empty:
                st.session_state.sweep_df = df
                st.session_state.last_mode = "sweep"
                st.success(f"✅ Sweep Completed. {len(df)} points converged.")
            else:
                st.error("❌ Sweep failed to converge any operating points.")
        else:
            single_params = {
                **params,
                "mode": "alpha" if "Alpha" in alpha_mode else "cl",
                "target": alpha_val,
                "mach": mach_val,
                "reynolds": re_val,
            }
            st_prog, st_text = st.empty(), st.empty()
            try:
                M = run_single_analysis(single_params, progress_callback=lambda txt, val: (st_text.text(txt), st_prog.progress(val)))
            except ValueError as exc:
                st_prog.empty()
                st_text.empty()
                st.error(str(exc))
                M = None
            st_prog.empty()
            st_text.empty()
            if M is not None and M.glob.conv:
                st.session_state.single_result = M
                st.session_state.last_mode = "single"
                st.success(f"✅ Solution Converged ({getattr(M.post, 'solver_source', 'IBL')}).")
            elif M is not None:
                st.error("❌ Solver failed to converge at the requested operating condition.")

    if view_mode == "Run Analysis":
        if st.session_state.last_mode == "single" and st.session_state.single_result is not None:
            M = st.session_state.single_result
            solver_used = getattr(M.post, "solver_source", "IBL" if M.oper.viscous else "Inviscid")
            if getattr(M.post, "is_neural_result", False):
                st.warning("⚠️ Deep stall / extreme condition reached physics limit — results below come from the AeroMoE neural surrogate (nodal Cp/BL profiles omitted).")

            cols = st.columns(6)
            cols[0].metric("Lift Coefficient", f"{M.post.cl:.4f}")
            cd_disp = M.post.cd if M.oper.viscous else M.post.cdpi
            cols[1].metric("Drag Coefficient", f"{cd_disp:.5f}")
            cols[2].metric("Moment Coeff", f"{M.post.cm:.4f}")
            cols[3].metric("Alpha", f"{M.oper.alpha:.2f}°")
            cols[4].metric("L/D", f"{(M.post.cl / M.post.cd):.1f}" if M.oper.viscous and M.post.cd > 0 else "N/A")
            cols[5].metric("Solver", solver_used)

            if M.oper.viscous:
                xt_up, xt_lo = _extract_transition_locations(M)
                vcols = st.columns(5 if M.geom.xzhinge is None else 6)
                vcols[0].metric("Cd Pressure", f"{M.post.cdp:.5f}")
                vcols[1].metric("Cd Friction", f"{M.post.cdf:.5f}")
                vcols[2].metric("Xtr Upper", f"{xt_up:.3f}")
                vcols[3].metric("Xtr Lower", f"{xt_lo:.3f}")
                vcols[4].metric("Effective Ncrit", f"{M.param.ncrit:.2f}")
                if M.geom.xzhinge is not None:
                    vcols[5].metric("Flap Hinge Ch", f"{M.post.ch:.4f}")
            elif M.geom.xzhinge is not None:
                st.metric("Flap Hinge Ch", f"{M.post.ch:.4f}")

            cache_key = id(M)
            if cache_key not in st.session_state.geo_metrics_cache:
                st.session_state.geo_metrics_cache[cache_key] = analyze_geometry(M)
            geo_metrics = st.session_state.geo_metrics_cache[cache_key]
            g1, g2, g3 = st.columns(3)
            g1.metric("Max Thickness", f"{geo_metrics['t_max'] * 100:.2f}% at {geo_metrics['x_t_max'] * 100:.0f}%")
            g2.metric("Max Camber", f"{geo_metrics['c_max'] * 100:.2f}% at {geo_metrics['x_c_max'] * 100:.0f}%")
            g3.metric("Leading Edge Radius", f"{geo_metrics['le_radius']:.5f}")

            c1, c2 = st.columns([8, 2])
            run_name = c1.text_input("Name this run to save it:", value=f"{M.geom.name} (Single)", key="single_run_name")
            if c2.button("💾 Save to Comparisons", key="save_single_btn"):
                st.session_state.saved_runs[run_name] = pd.DataFrame(
                    [{"Alpha": M.oper.alpha, "Cl": M.post.cl, "Cd": cd_disp, "Cm": M.post.cm, "Solver": solver_used}]
                )
                st.success("Saved!")

            tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
                [
                    "📊 Pressure Distribution",
                    "🌊 Boundary Layer",
                    "📐 Geometry & Flow Probe",
                    "✈️ 3D Wing Estimation",
                    "📋 Data & Export",
                    "🎯 Adjoint Sensitivities",
                ]
            )
            with tab1:
                st.plotly_chart(plot_cp_distribution(M), width="stretch")
            with tab2:
                bl_fig = plot_boundary_layer_metrics(M)
                if bl_fig is not None:
                    st.plotly_chart(bl_fig, width="stretch")
                else:
                    st.info("Boundary layer nodal diagnostics are unavailable (viscous mode disabled or AeroMoE surrogate active).")
            with tab3:
                probe_pt, probe_v = None, None
                if len(M.isol.gam) > 0:
                    st.markdown("**Biot-Savart Off-Body Velocity Calculator**")
                    p1, p2, p3, p4 = st.columns(4)
                    probe_x = p1.number_input("Probe x/c", -2.0, 3.0, 0.5, step=0.05, key="probe_x")
                    probe_z = p2.number_input("Probe z/c", -2.0, 2.0, 0.15, step=0.05, key="probe_z")
                    try:
                        vx, vz = get_offbody_velocity(M, float(probe_x), float(probe_z))
                        vmag = float(np.hypot(vx, vz))
                        cp_pt = 1.0 - (vmag / max(M.param.Vinf, 1e-12)) ** 2
                        p3.metric("Velocity |V|/Vinf", f"{vmag / max(M.param.Vinf, 1e-12):.4f}", delta=f"Vx={vx:.3f}, Vz={vz:.3f}")
                        p4.metric("Local Off-Body Cp", f"{cp_pt:.4f}")
                        probe_pt = (float(probe_x), float(probe_z))
                        probe_v = (float(vx), float(vz))
                    except Exception as exc:
                        st.warning(f"Off-body velocity error: {exc}")
                st.plotly_chart(plot_geometry_with_bl(M, probe_point=probe_pt, probe_vel=probe_v), width="stretch")
            with tab4:
                st.markdown("### Prandtl Lifting-Line Theory Extrapolation")
                c1, c2 = st.columns(2)
                ar = c1.slider("Aspect Ratio (AR)", 4.0, 30.0, 10.0, 0.5)
                oswald = c2.slider("Oswald Efficiency (e)", 0.6, 1.0, 0.85, 0.05)
                if M.oper.viscous and M.post.cd > 0:
                    cl_3d = M.post.cl / (1.0 + (2.0 * np.pi) / (np.pi * ar * oswald))
                    cd_ind = (cl_3d**2) / (np.pi * ar * oswald)
                    cd_3d = M.post.cd + cd_ind
                    wcols = st.columns(3)
                    wcols[0].metric("3D Lift Coeff (CL)", f"{cl_3d:.4f}")
                    wcols[1].metric("3D Drag Coeff (CD)", f"{cd_3d:.5f}")
                    wcols[2].metric("3D Efficiency (L/D)", f"{cl_3d / cd_3d:.1f}")
                    st.plotly_chart(plot_3d_wing(ar, 0.5), width="stretch")
                else:
                    st.warning("Requires viscous solver convergence for 3D drag extrapolation.")
            with tab5:
                df_nodal = build_nodal_dataframe(M)
                d1, d2, d3 = st.columns(3)
                d1.download_button("📥 Download Nodes CSV", data=df_nodal.to_csv(index=False), file_name=f"{M.geom.name}_nodes.csv", mime="text/csv")
                d2.download_button("📥 Download Nodes JSON", data=df_nodal.to_json(orient="records", indent=2), file_name=f"{M.geom.name}_nodes.json", mime="application/json")
                d3.download_button("📄 Download HTML Report", data=build_html_report_string(run_name, df_nodal.head(30)), file_name=f"{M.geom.name}_report.html", mime="text/html")
                st.dataframe(df_nodal, width="stretch")
            with tab6:
                sens = getattr(M.post, "sensitivities", None)
                if getattr(M.post, "is_neural_result", False):
                    st.info("Coupled adjoint sensitivities are unavailable when the pure AeroMoE neural surrogate is active (run in IBL or `--no-amn-fallback` mode).")
                elif sens is None:
                    st.info("Enable **Compute Adjoint Sensitivities (--sensitivities)** under Execution Configuration before executing a Single-Point run to compute coupled flow and CST shape gradients.")
                else:
                    st.markdown("### Coupled Adjoint Operating-Point Gradients")
                    flow_rows = []
                    alpha_g = sens.get("alpha", {})
                    if alpha_g:
                        flow_rows.append(
                            {
                                "Parameter": "Alpha (1/deg)",
                                "dCl/dp": float(alpha_g.get("cl", 0.0)),
                                "dCd/dp": float(alpha_g.get("cd", 0.0)),
                                "dCm/dp": float(alpha_g.get("cm", 0.0)),
                                "d(L/D)/dp": float(alpha_g.get("l_d", 0.0)),
                            }
                        )
                        scols = st.columns(4)
                        scols[0].metric("dCl / dAlpha", f"{alpha_g.get('cl', 0.0):+.5f} /°")
                        scols[1].metric("dCd / dAlpha", f"{alpha_g.get('cd', 0.0):+.6f} /°")
                        scols[2].metric("dCm / dAlpha", f"{alpha_g.get('cm', 0.0):+.5f} /°")
                        scols[3].metric("d(L/D) / dAlpha", f"{alpha_g.get('l_d', 0.0):+.3f} /°")
                    if "mach" in sens:
                        mg = sens["mach"]
                        flow_rows.append(
                            {
                                "Parameter": "Mach",
                                "dCl/dp": float(mg.get("cl", 0.0)),
                                "dCd/dp": float(mg.get("cd", 0.0)),
                                "dCm/dp": float(mg.get("cm", 0.0)),
                                "d(L/D)/dp": np.nan,
                            }
                        )
                    if "re" in sens:
                        rg = sens["re"]
                        flow_rows.append(
                            {
                                "Parameter": "Reynolds",
                                "dCl/dp": float(rg.get("cl", 0.0)),
                                "dCd/dp": float(rg.get("cd", 0.0)),
                                "dCm/dp": float(rg.get("cm", 0.0)),
                                "d(L/D)/dp": np.nan,
                            }
                        )
                    if flow_rows:
                        st.dataframe(pd.DataFrame(flow_rows), width="stretch", hide_index=True)

                    cst_fig = plot_cst_sensitivities(sens)
                    if cst_fig is not None:
                        st.plotly_chart(cst_fig, width="stretch")
                        cst_u = sens.get("cst_u", {})
                        cst_l = sens.get("cst_l", {})
                        cst_rows = []
                        for i in range(len(cst_u.get("cl", []))):
                            cst_rows.append(
                                {
                                    "Mode": f"Upper w{i}",
                                    "dCl/dw": float(cst_u["cl"][i]),
                                    "dCd/dw": float(cst_u["cd"][i]),
                                    "dCm/dw": float(cst_u["cm"][i]),
                                }
                            )
                        for i in range(len(cst_l.get("cl", []))):
                            cst_rows.append(
                                {
                                    "Mode": f"Lower w{i}",
                                    "dCl/dw": float(cst_l["cl"][i]),
                                    "dCd/dw": float(cst_l["cd"][i]),
                                    "dCm/dw": float(cst_l["cm"][i]),
                                }
                            )
                        if cst_rows:
                            st.dataframe(pd.DataFrame(cst_rows), width="stretch", hide_index=True)

                    if "normal" in sens:
                        st.plotly_chart(plot_normal_sensitivities(M, sens["normal"]), width="stretch")

                    st.download_button(
                        "📥 Download Sensitivities JSON",
                        data=json.dumps(sens, indent=2),
                        file_name=f"{M.geom.name}_sensitivities.json",
                        mime="application/json",
                    )

        elif st.session_state.last_mode == "sweep" and st.session_state.sweep_df is not None:
            df = st.session_state.sweep_df
            if "Solver" in df.columns:
                n_ibl = int((df["Solver"] == "IBL").sum())
                n_iblnn = int((df["Solver"] == "IBL+NN").sum())
                n_amn = int((df["Solver"] == "AeroMoE").sum())
                n_inv = int((df["Solver"] == "Inviscid").sum())
                st.caption(
                    f"Solver breakdown ({len(df)} pts): IBL = {n_ibl} | IBL+NN = {n_iblnn} | AeroMoE = {n_amn}"
                    + (f" | Inviscid = {n_inv}" if n_inv else "")
                )
                if n_amn > 0:
                    st.warning(f"⚠️ {n_amn} of {len(df)} sweep point(s) used the AeroMoE neural surrogate.")
            c1, c2 = st.columns([8, 2])
            run_name = c1.text_input("Name this run to save it:", value=f"Sweep {len(df)} pts", key="sweep_run_name")
            if c2.button("💾 Save to Comparisons", key="save_sweep_btn"):
                st.session_state.saved_runs[run_name] = df.copy()
                st.success("Saved!")

            d1, d2, d3 = st.columns(3)
            d1.download_button("📥 Download Polar CSV", data=df.to_csv(index=False), file_name="swiftfoil_sweep_data.csv", mime="text/csv")
            d2.download_button("📥 Download Polar JSON", data=df.to_json(orient="records", indent=2), file_name="swiftfoil_sweep_data.json", mime="application/json")
            d3.download_button("📄 Download HTML Report", data=build_html_report_string(run_name, df), file_name="swiftfoil_sweep_report.html", mime="text/html")

            st.plotly_chart(plot_sweep_polars(df), width="stretch")
            st.dataframe(df, width="stretch")

    elif view_mode == "Compare Saved Runs":
        st.markdown("## 🆚 Multi-Airfoil Comparison Mode")
        if not st.session_state.saved_runs:
            st.info("No runs saved yet. Go to 'Run Analysis' and click 'Save to Comparisons'.")
        else:
            run_keys = list(st.session_state.saved_runs.keys())
            selected_runs = st.multiselect("Select runs to plot:", options=run_keys, default=run_keys)
            if st.button("🗑️ Clear All Saved Runs"):
                st.session_state.saved_runs = {}
                st.rerun()

            if selected_runs:
                active_runs = {k: st.session_state.saved_runs[k] for k in selected_runs}
                st.plotly_chart(plot_comparison(active_runs), width="stretch")
                st.markdown("### Aggregated Data")
                for name, df in active_runs.items():
                    with st.expander(f"Data: {name}"):
                        st.dataframe(df, width="stretch")

    elif view_mode == "Help & Documentation":
        _render_help_page()

    warmup_numba()


if _in_streamlit_ctx():
    render_app()
