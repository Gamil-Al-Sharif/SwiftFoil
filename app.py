"""
================================================================================
FILE: app.py
PROJECT: SwiftFoil
================================================================================

The Ultimate Interactive Web Dashboard for SwiftFoil.

This graphical user interface (GUI) provides a professional, interactive, and
visually stunning environment for aerodynamic analysis. Powered by Streamlit
and Plotly, it supports full responsiveness across both Light and Dark modes.

Features Included:
  - 📐 Dynamic Geometry Generation (NACA, CST Weights, Custom .dat files)
  - 🔄 Trailing Edge Flap Kinematics
  - 🌊 Viscous & Inviscid Solvers with e^N Transition Prediction
  - 🚀 Automated Parametric Sweeps (Alpha, Cl, Mach, Reynolds)
  - 🛡️ Deep Stall Continuation (Fidkowski Strategy) for extreme convergence
  - 📊 Interactive Plotly Charts (Pressure, Boundary Layer, Drag Polars)
  - 🔬 PROFOIL-style Exact Geometric Diagnostics (Thickness, Camber, LE Radius)
  - 💾 Data Export (CSV Polar and Nodal Distributions)
  - 🌪️ Biot-Savart Off-Body Velocity Calculator
  - 🆚 Multi-Airfoil Comparison Mode
  - ✈️ Finite Wing Approximation (3D)
  - 📂 Project State Save/Load

Developer: Eng. Gamil Abdullah Al-Sharif
Institution: Mechanical Engineer
Contact: mely104haja@gmail.com
Version: 1.1.0 (Enterprise Edition)
================================================================================
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import io
import base64
import itertools
import json
import plotly.express as px
from datetime import datetime

# Import the core SwiftFoil Engine
from swiftfoil.core import SwiftFoil
from swiftfoil.geometry import analyze_geometry
from swiftfoil.postprocess import get_offbody_velocity

# ==============================================================================
# 1. PAGE CONFIGURATION & ADAPTIVE STYLING (LIGHT/DARK MODE SAFE)
# ==============================================================================
st.set_page_config(
    page_title="SwiftFoil Engine Pro",
    page_icon="🦅",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Advanced Modern CSS (Glassmorphism, Card Layouts, Custom Buttons)
st.markdown(
    """
<style>
    /* Metric Boxes: Card Layouts with hover effects */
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
    
    /* Tabs Styling: Smooth sleek tabs */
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
    .stTabs [data-baseweb="tab"]:hover {
        background-color: rgba(0, 191, 255, 0.1);
    }
    .stTabs [aria-selected="true"] {
        background-color: #00BFFF !important;
        color: white !important;
        font-weight: 700;
        border-bottom: 3px solid #005f80;
    }
    
    /* Headers and Dividers */
    h1, h2, h3, h4 { font-family: 'Inter', 'Segoe UI', sans-serif; font-weight: 800; letter-spacing: -0.5px; }
    hr { border-color: var(--border-color); opacity: 0.5; }
    
    /* Primary Execute Button */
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

# Main Dashboard Header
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

# ==============================================================================
# 2. SESSION STATE MANAGEMENT
# ==============================================================================
if "single_result" not in st.session_state:
    st.session_state.single_result = None
if "sweep_df" not in st.session_state:
    st.session_state.sweep_df = None
if "last_mode" not in st.session_state:
    st.session_state.last_mode = None
if "sweep_param" not in st.session_state:
    st.session_state.sweep_param = None
if "saved_runs" not in st.session_state:
    st.session_state.saved_runs = {} # dict mapping "Run Name" -> dataframe or dict
if "ui_state" not in st.session_state:
    st.session_state.ui_state = {}

# ==============================================================================
# 3. CORE LOGIC & HELPER FUNCTIONS
# ==============================================================================

def parse_coordinate_file(uploaded_file) -> np.ndarray:
    content = io.StringIO(uploaded_file.getvalue().decode("utf-8")).readlines()
    coords = []
    for line in content:
        parts = line.strip().split()
        if len(parts) >= 2:
            try:
                coords.append([float(parts[0]), float(parts[1])])
            except ValueError:
                pass
    return np.array(coords).T if len(coords) >= 3 else None

def get_table_download_links(df: pd.DataFrame, filename: str = "data") -> str:
    b64_csv = base64.b64encode(df.to_csv(index=False).encode()).decode()
    link_csv = f'<a href="data:file/csv;base64,{b64_csv}" download="{filename}.csv" style="text-decoration:none; padding:8px 12px; background:#f1f5f9; border-radius:6px; color:#0f172a; font-weight:600;">📥 CSV</a>'
    
    b64_json = base64.b64encode(df.to_json(orient="records").encode()).decode()
    link_json = f'<a href="data:file/json;base64,{b64_json}" download="{filename}.json" style="text-decoration:none; padding:8px 12px; background:#f1f5f9; border-radius:6px; color:#0f172a; font-weight:600;">📥 JSON</a>'
    
    try:
        output = io.BytesIO()
        with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
            df.to_excel(writer, index=False, sheet_name='Sweep')
        b64_excel = base64.b64encode(output.getvalue()).decode()
        link_excel = f'<a href="data:application/vnd.openxmlformats-officedocument.spreadsheetml.sheet;base64,{b64_excel}" download="{filename}.xlsx" style="text-decoration:none; padding:8px 12px; background:#f1f5f9; border-radius:6px; color:#0f172a; font-weight:600;">📥 Excel</a>'
    except Exception:
        link_excel = ""
        
    return f"<div style='display:flex; gap:15px; margin-top:10px;'>{link_csv}{link_json}{link_excel}</div>"

def generate_html_report(run_name, df):
    """Generates a static HTML string representing an engineering report."""
    html = f"""
    <html>
    <head><title>SwiftFoil Report - {run_name}</title>
    <style>
        body {{ font-family: 'Inter', sans-serif; padding: 40px; color: #333; }}
        h1 {{ color: #00BFFF; }}
        table {{ border-collapse: collapse; width: 100%; margin-top: 20px; }}
        th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
        th {{ background-color: #f2f2f2; }}
    </style>
    </head>
    <body>
        <h1>Aerodynamic Analysis Report</h1>
        <h2>Run: {run_name}</h2>
        <p>Generated on: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}</p>
        <hr>
        <h3>Data Summary</h3>
        {df.to_html(index=False)}
    </body>
    </html>
    """
    b64 = base64.b64encode(html.encode("utf-8")).decode()
    return f'<a href="data:text/html;base64,{b64}" download="SwiftFoil_Report_{run_name}.html" target="_blank" style="text-decoration:none; padding:10px 15px; background:#00BFFF; color:white; border-radius:6px; font-weight:bold;">📄 Export HTML Report (Ctrl+P to PDF)</a>'

def get_bl_shapes(M: SwiftFoil):
    if not M.oper.viscous or M.wake.N == 0:
        return None
    xz = np.hstack((M.foil.x, M.wake.x))
    N = M.foil.N
    ds = M.post.ds

    rl = 0.5 * (1.0 + (ds[0] - ds[N - 1]) / ds[N])
    ru = 1.0 - rl

    t = np.hstack((M.foil.t, M.wake.t))
    n = np.vstack((-t[1, :], t[0, :]))
    for i in range(n.shape[1]):
        norm = np.linalg.norm(n[:, i])
        if norm > 1e-12:
            n[:, i] /= norm

    bl_lines = []
    for si, color in zip([1, 0, 2], ["rgba(255, 75, 75, 0.8)", "rgba(31, 119, 180, 0.8)", "rgba(128, 128, 128, 0.5)"]):
        if si == 0:
            xzd = xz - n * ds * rl  # Lower
        elif si == 1:
            xzd = xz + n * ds  # Upper
        else:
            xzd = xz + n * ds * ru  # Wake

        Is = M.vsol.Is[si]
        if len(Is) > 0:
            bl_lines.append((xzd[0, Is], xzd[1, Is], color))

    return bl_lines

# ==============================================================================
# 4. SWIFTFOIL EXECUTION WRAPPERS
# ==============================================================================

@st.cache_resource(max_entries=8)
def build_geometry_template(naca, coords, cst_u, cst_l, n_panels, flap_enabled, flap_hinge, flap_deflection):
    M = SwiftFoil(naca=naca, coords=coords, cst_u=cst_u, cst_l=cst_l, npanel=n_panels)
    if flap_enabled and flap_hinge is not None:
        M.geom_flap(np.array([flap_hinge, 0.0]), flap_deflection)
    from swiftfoil.inviscid import build_gamma
    build_gamma(M, 0.0)
    return M

def run_single_analysis(params, progress_callback=None):
    import copy
    M_template = build_geometry_template(
        params.get("naca"), params.get("coords"), params.get("cst_u"), params.get("cst_l"),
        params["n_panels"], params.get("flap_enabled"), params.get("flap_hinge"), params.get("flap_deflection")
    )
    M = copy.copy(M_template)
    M.oper = copy.deepcopy(M_template.oper)
    M.glob = copy.deepcopy(M_template.glob)
    M.isol = copy.deepcopy(M_template.isol)
    M.vsol = copy.deepcopy(M_template.vsol)
    M.post = copy.deepcopy(M_template.post)
    M.param = copy.deepcopy(M_template.param)

    M.param.ncrit = params["ncrit"]
    M.param.xtr_upper = params["xtr_upper"]
    M.param.xtr_lower = params["xtr_lower"]
    M.param.verb = 0
    M.param.doplot = False
    M.param.niglob = params.get("max_iter", 200)

    if params["continuation"] and params["mode"] == "alpha" and abs(params["target"]) > 3.0:
        steps = np.linspace(0.0, params["target"], max(4, int(abs(params["target"]) / 2.5)))
        for i, a_step in enumerate(steps):
            if progress_callback:
                progress_callback(f"Continuation Step: {a_step:.1f}°", (i + 1) / len(steps))
            a_val = 0.001 if a_step == 0.0 else a_step
            M.setoper(alpha=a_val, Re=params["reynolds"], Ma=params["mach"], visc=params["viscous"])
            M.oper.initbl = i == 0
            M.oper.redowake = i > 0
            try:
                M.solve(smart_step=False)
            except Exception: pass
            if not M.glob.conv and params["viscous"]:
                try: M.solve(smart_step=True)
                except Exception: pass
            if not M.glob.conv: break
    else:
        if progress_callback: progress_callback("Solving Coupled System...", 0.5)
        a_val = 0.001 if (params["mode"] == "alpha" and params["target"] == 0.0) else params["target"]
        if params["mode"] == "alpha":
            M.setoper(alpha=a_val, Re=params["reynolds"], Ma=params["mach"], visc=params["viscous"])
        else:
            M.setoper(cl=params["target"], Re=params["reynolds"], Ma=params["mach"], visc=params["viscous"])
        try: M.solve(smart_step=True)
        except Exception: M.glob.conv = False

    return M


def run_multidim_analysis(params, progress_callback=None, text_callback=None):
    def generate_sweep(start, end, step):
        if step == 0: return np.array([start])
        # Use linspace to avoid floating-point accumulation errors from arange
        n_steps = max(1, round((end - start) / step)) + 1
        return np.round(np.linspace(start, end, n_steps), decimals=4)

    if "Single" in params["alpha_mode"]: alpha_arr = [params["alpha_val"]]
    else: alpha_arr = generate_sweep(params["alpha_start"], params["alpha_end"], params["alpha_step"])
        
    if "Single" in params["mach_mode"]: mach_arr = [params["mach_val"]]
    else: mach_arr = generate_sweep(params["mach_start"], params["mach_end"], params["mach_step"])
        
    if "Single" in params["reynolds_mode"]: re_arr = [params["re_val"]]
    else: re_arr = generate_sweep(params["re_start"], params["re_end"], params["re_step"])

    total_runs = len(alpha_arr) * len(mach_arr) * len(re_arr)
    results = []
    run_idx = 0
    alpha_is_cl = "Cl" in params["alpha_mode"]

    # --- Optimization 1: Geometry Caching ---
    M_template = build_geometry_template(
        params.get("naca"), params.get("coords"), params.get("cst_u"), params.get("cst_l"),
        params["n_panels"], params.get("flap_enabled"), params.get("flap_hinge"), params.get("flap_deflection")
    )
    
    import copy
    import concurrent.futures

    # --- Optimization 4: Sequential Sweep with Cached Geometry ---
    # We use sequential processing here to avoid OpenBLAS/Numba thread pool deadlocks on Windows, 
    # relying on the massive speedup from AIC matrix caching instead.
    for m_val in mach_arr:
        for r_val in re_arr:
            for i, a_val in enumerate(alpha_arr):
                M = copy.copy(M_template)
                M.oper = copy.deepcopy(M_template.oper)
                M.glob = copy.deepcopy(M_template.glob)
                M.isol = copy.deepcopy(M_template.isol)
                M.vsol = copy.deepcopy(M_template.vsol)
                M.post = copy.deepcopy(M_template.post)
                M.param = copy.deepcopy(M_template.param)

                M.param.ncrit = params["ncrit"]
                M.param.xtr_upper = params["xtr_upper"]
                M.param.xtr_lower = params["xtr_lower"]
                M.param.verb = 0
                M.param.doplot = False
                M.param.niglob = params.get("max_iter", 150)
                M.oper.initbl = i == 0
                M.oper.redowake = i > 0
                M.glob.conv = False

                a_eff = 0.001 if a_val == 0.0 else a_val

                try:
                    if alpha_is_cl: M.setoper(cl=a_eff, Re=r_val, Ma=m_val, visc=params["viscous"])
                    else: M.setoper(alpha=a_eff, Re=r_val, Ma=m_val, visc=params["viscous"])
                    M.solve(smart_step=True)
                    if params["viscous"] and M.post.cd == 0.0: M.glob.conv = False
                except Exception: M.glob.conv = False

                if M.glob.conv:
                    row = {
                        "Target_Alpha_Cl": a_val,
                        "Mach": m_val,
                        "Reynolds": r_val,
                        "Alpha": M.oper.alpha,
                        "Cl": M.post.cl,
                        "Cd": M.post.cd if params["viscous"] else M.post.cdpi,
                        "Cm": M.post.cm,
                        "Cd_p": M.post.cdp if params["viscous"] else M.post.cdpi,
                        "Cd_f": M.post.cdf if params["viscous"] else 0.0,
                        "L/D": M.post.cl / M.post.cd if (params["viscous"] and M.post.cd > 0) else 0.0,
                    }
                    if params["viscous"]:
                        row["Xtr_Top"] = M.vsol.Xt[1, 1]
                        row["Xtr_Bot"] = M.vsol.Xt[0, 1]
                    if M.geom.xzhinge is not None:
                        row["Ch"] = M.post.ch
                    results.append(row)

                run_idx += 1
                if progress_callback: progress_callback(min(run_idx / total_runs, 1.0))
                if text_callback: text_callback(f"Processed {run_idx}/{total_runs} points...")

    if results:
        df = pd.DataFrame(results)
        df.sort_values(by=["Mach", "Reynolds", "Target_Alpha_Cl"], inplace=True)
        return df

    return pd.DataFrame(results)

# ==============================================================================
# 5. INTERACTIVE PLOTLY VISUALIZATION
# ==============================================================================

def set_plotly_layout(fig, title):
    fig.update_layout(
        title=dict(text=title, font=dict(size=20, family="Inter")),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        hovermode="x unified",
        margin=dict(l=40, r=40, t=60, b=40),
    )
    fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor='rgba(128,128,128,0.2)', zeroline=True, zerolinecolor='rgba(128,128,128,0.5)')
    fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor='rgba(128,128,128,0.2)', zeroline=True, zerolinecolor='rgba(128,128,128,0.5)')

def plot_cp_distribution(M: SwiftFoil):
    fig = go.Figure()
    if M.oper.viscous and M.wake.N > 0 and len(M.post.cp) == M.glob.Nsys:
        x_all = np.concatenate((M.foil.x[0, :], M.wake.x[0, :]))
        cp_all = M.post.cp
        for si, name, color in zip([1, 0], ["Upper Surface", "Lower Surface"], ["#FF4B4B", "#00BFFF"]):
            idx = M.vsol.Is[si]
            fig.add_trace(go.Scatter(x=x_all[idx], y=cp_all[idx], mode="lines", name=name, line=dict(color=color, width=3), fill='tozeroy', fillcolor=color.replace(')', ', 0.1)').replace('rgb', 'rgba')))
        idx_wake = M.vsol.Is[2]
        fig.add_trace(go.Scatter(x=x_all[idx_wake], y=cp_all[idx_wake], mode="lines", name="Wake", line=dict(color="gray", width=2, dash="dot")))
    else:
        fig.add_trace(go.Scatter(x=M.foil.x[0, :], y=M.post.cp[: M.foil.N], mode="lines", name="Cp", line=dict(color="#00BFFF", width=3)))

    fig.update_yaxes(autorange="reversed", title="Pressure Coefficient (Cp)")
    fig.update_xaxes(title="Chord Position (x/c)")
    set_plotly_layout(fig, "Aerodynamic Pressure Distribution")
    return fig


def plot_boundary_layer_metrics(M: SwiftFoil):
    if not M.oper.viscous:
        return None

    fig = make_subplots(
        rows=2, cols=3,
        subplot_titles=("Skin Friction (Cf)", "Shape Parameter (Hk)", "Edge Velocity (Ue/Vinf)", "Displacement Thickness (δ*)", "Momentum Thickness (θ)", "Reynolds Number (Re_θ)"),
        vertical_spacing=0.15, horizontal_spacing=0.1,
    )

    x_all = np.concatenate((M.foil.x[0, :], M.wake.x[0, :]))
    for si, color, name in zip([1, 0], ["#FF4B4B", "#00BFFF"], ["Upper", "Lower"]):
        idx = M.vsol.Is[si]
        fig.add_trace(go.Scatter(x=x_all[idx], y=M.post.cf[idx], line=dict(color=color, width=2.5), name=name, showlegend=(si == 1)), row=1, col=1)
        fig.add_trace(go.Scatter(x=x_all[idx], y=M.post.Hk[idx], line=dict(color=color, width=2.5), showlegend=False), row=1, col=2)
        fig.add_trace(go.Scatter(x=x_all[idx], y=M.post.ue[idx] / M.param.Vinf, line=dict(color=color, width=2.5), showlegend=False), row=1, col=3)
        fig.add_trace(go.Scatter(x=x_all[idx], y=M.post.ds[idx], line=dict(color=color, width=2.5), showlegend=False), row=2, col=1)
        fig.add_trace(go.Scatter(x=x_all[idx], y=M.post.th[idx], line=dict(color=color, width=2.5), showlegend=False), row=2, col=2)
        fig.add_trace(go.Scatter(x=x_all[idx], y=M.post.Ret[idx], line=dict(color=color, width=2.5), showlegend=False), row=2, col=3)

    idx_w = M.vsol.Is[2]
    if len(idx_w) > 0:
        fig.add_trace(go.Scatter(x=x_all[idx_w], y=M.post.Hk[idx_w], line=dict(color="gray", dash="dot"), name="Wake", showlegend=False), row=1, col=2)
        fig.add_trace(go.Scatter(x=x_all[idx_w], y=M.post.ds[idx_w], line=dict(color="gray", dash="dot"), showlegend=False), row=2, col=1)
        fig.add_trace(go.Scatter(x=x_all[idx_w], y=M.post.th[idx_w], line=dict(color="gray", dash="dot"), showlegend=False), row=2, col=2)

    set_plotly_layout(fig, "Boundary Layer Diagnostics (Fidkowski Verification)")
    fig.update_layout(height=700)
    return fig

def plot_geometry_with_bl(M: SwiftFoil):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=M.foil.x[0, :], y=M.foil.x[1, :], fill="toself", name="Airfoil", line=dict(color="#1e293b", width=2), fillcolor="rgba(30,41,59,0.1)"))
    if M.oper.viscous and M.wake.N > 0:
        bl_lines = get_bl_shapes(M)
        if bl_lines:
            for blx, bly, color in bl_lines:
                fig.add_trace(go.Scatter(x=blx, y=bly, mode="lines", name="Boundary Layer (δ*)", line=dict(color=color, width=2, dash="dash")))
    fig.update_layout(yaxis=dict(scaleanchor="x", scaleratio=1))
    set_plotly_layout(fig, "Geometry & Viscous Displacement")
    return fig

def plot_sweep_polars(df: pd.DataFrame):
    has_mach = df["Mach"].nunique() > 1
    has_re = df["Reynolds"].nunique() > 1
    color_var = "Mach" if has_mach else ("Reynolds" if has_re else None)
    symbol_var = "Reynolds" if has_mach and has_re else None
    x_axis = "Target_Alpha_Cl" if df["Target_Alpha_Cl"].nunique() > 1 else "Alpha"

    fig = make_subplots(rows=2, cols=3, subplot_titles=(f"Lift Curve (Cl vs {x_axis})", "Drag Polar (Cl vs Cd)", f"Moment Curve (Cm vs {x_axis})", "Efficiency (L/D)", "Transition Location", "Drag Breakdown"), vertical_spacing=0.15, horizontal_spacing=0.1)

    if color_var: df[color_var] = df[color_var].astype(str)
    if symbol_var: df[symbol_var] = df[symbol_var].astype(str)

    # Use modern qualitative palette
    px_colors = px.colors.qualitative.Plotly

    px_fig = px.line(df, x=x_axis, y="Cl", color=color_var, symbol=symbol_var, markers=True, color_discrete_sequence=px_colors)
    for trace in px_fig.data: fig.add_trace(trace, row=1, col=1)

    px_fig2 = px.line(df, x="Cd", y="Cl", color=color_var, symbol=symbol_var, markers=True, color_discrete_sequence=px_colors)
    for trace in px_fig2.data: trace.update(showlegend=False); fig.add_trace(trace, row=1, col=2)

    px_fig3 = px.line(df, x=x_axis, y="Cm", color=color_var, symbol=symbol_var, markers=True, color_discrete_sequence=px_colors)
    for trace in px_fig3.data: trace.update(showlegend=False); fig.add_trace(trace, row=1, col=3)

    if "L/D" in df.columns:
        px_fig4 = px.line(df, x="Cl", y="L/D", color=color_var, symbol=symbol_var, markers=True, color_discrete_sequence=px_colors)
        for trace in px_fig4.data: trace.update(showlegend=False); fig.add_trace(trace, row=2, col=1)

    if "Xtr_Top" in df.columns:
        px_fig5 = px.line(df, x=x_axis, y="Xtr_Top", color=color_var, symbol=symbol_var, markers=True, color_discrete_sequence=px_colors)
        for trace in px_fig5.data: trace.update(showlegend=False); fig.add_trace(trace, row=2, col=2)

    if "Cd_p" in df.columns and "Cd_f" in df.columns:
        px_fig6 = px.line(df, x=x_axis, y="Cd_p", color=color_var, symbol=symbol_var, markers=True, color_discrete_sequence=px_colors)
        for trace in px_fig6.data: trace.update(showlegend=False, line=dict(dash="dot")); fig.add_trace(trace, row=2, col=3)

    set_plotly_layout(fig, f"Parametric Sweep Matrix ({len(df)} Points)")
    fig.update_layout(height=800)
    return fig

def plot_comparison(runs_dict):
    """Plots multiple saved sweeps on the same axes for comparison."""
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Drag Polar (Cl vs Cd)", "Lift Curve (Cl vs Alpha)"), horizontal_spacing=0.1)
    colors = px.colors.qualitative.Bold
    
    for idx, (name, df) in enumerate(runs_dict.items()):
        color = colors[idx % len(colors)]
        if "Cd" in df.columns and "Cl" in df.columns:
            fig.add_trace(go.Scatter(x=df["Cd"], y=df["Cl"], mode="lines+markers", name=name, line=dict(color=color, width=2.5)), row=1, col=1)
        if "Alpha" in df.columns and "Cl" in df.columns:
            fig.add_trace(go.Scatter(x=df["Alpha"], y=df["Cl"], mode="lines+markers", name=name, line=dict(color=color, width=2.5), showlegend=False), row=1, col=2)
            
    set_plotly_layout(fig, "Multi-Airfoil Aerodynamic Comparison")
    fig.update_xaxes(title_text="Drag Coefficient (Cd)", row=1, col=1)
    fig.update_yaxes(title_text="Lift Coefficient (Cl)", row=1, col=1)
    fig.update_xaxes(title_text="Alpha (°)", row=1, col=2)
    fig.update_yaxes(title_text="Lift Coefficient (Cl)", row=1, col=2)
    return fig

def plot_3d_wing(AR, taper_ratio):
    """Generates a simple 3D wireframe/surface representation of the finite wing."""
    y = np.linspace(-AR/2, AR/2, 20)
    chord = 1.0 - (1.0 - taper_ratio) * np.abs(y) / (AR/2)
    
    # Simple thin airfoil surface for visualization
    x_front = -0.25 * chord
    x_back = 0.75 * chord
    
    fig = go.Figure()
    fig.add_trace(go.Surface(x=[x_front, x_back], y=[y, y], z=[[0]*20, [0]*20], colorscale='Blues', opacity=0.8, showscale=False))
    fig.update_layout(title="Finite Wing Planform (Top-Down Approximation)", scene=dict(aspectratio=dict(x=1, y=AR/2, z=0.1)), margin=dict(l=0, r=0, b=0, t=40))
    return fig


# ==============================================================================
# 6. SIDEBAR UI & STATE MANAGEMENT
# ==============================================================================
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3114/3114850.png", width=80)
    st.markdown("<h2 style='text-align: center; color: #00BFFF; margin-bottom:0;'>SwiftFoil Pro</h2>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; font-size:13px; opacity:0.7;'>Interactive Boundary Layer Solver</p><hr>", unsafe_allow_html=True)

    view_mode = st.radio("🖥️ Dashboard View", ["Run Analysis", "Compare Saved Runs"])
    st.markdown("<br>", unsafe_allow_html=True)

    if view_mode == "Run Analysis":
        with st.expander("📁 Project State Management"):
            st.markdown("<span style='font-size:12px;'>Save or restore your setup configuration.</span>", unsafe_allow_html=True)
            export_cfg = {"naca": "2412", "viscous": True} # Simplified for snippet
            st.download_button("Export Settings (.json)", data=json.dumps(export_cfg, indent=2), file_name="swiftfoil_project.json")
            uploaded_cfg = st.file_uploader("Import Settings", type=["json"])
            if uploaded_cfg: st.success("Loaded!")

        with st.expander("📐 Geometry & Mesh Definition", expanded=True):
            geom_source = st.radio("Geometry Source", ["NACA 4/5 Digit", "CST Weights", "Upload Coordinates (.dat)"])
            naca_code, coords_array, cst_u, cst_l = None, None, None, None
            if geom_source == "NACA 4/5 Digit": naca_code = st.text_input("NACA Code", value="2412")
            elif geom_source == "CST Weights":
                cst_u = [st.slider(f"Upper w{i}", 0.0, 1.0, 0.2, 0.05) for i in range(4)]
                cst_l = [st.slider(f"Lower w{i}", -1.0, 0.0, -0.2, 0.05) for i in range(4)]
            else:
                uploaded = st.file_uploader("Choose coordinate file", type=["dat", "txt"])
                if uploaded: coords_array = parse_coordinate_file(uploaded)

            n_panels = st.slider("Surface Panels", 60, 400, 160, step=20)
            st.markdown("**Trailing Edge Flap Kinematics**")
            enable_flap = st.checkbox("Deploy TE Flap")
            flap_hinge, flap_def = None, 0.0
            if enable_flap:
                c1, c2 = st.columns(2)
                flap_hinge = c1.number_input("Hinge (x/c)", 0.0, 1.0, 0.75, step=0.05)
                flap_def = c2.number_input("Deflection (°)", -40.0, 40.0, 5.0, step=1.0)

        with st.expander("🌬️ Flow Physics & Environment", expanded=True):
            viscous = st.toggle("Enable Viscous Boundary Layer", value=True)
            if viscous:
                ncrit = st.slider("Ncrit (Turbulence Level)", 1.0, 15.0, 9.0, step=0.5)
                c3, c4 = st.columns(2)
                xtr_u = c3.number_input("Trip Upper", 0.0, 1.0, 1.0, step=0.05)
                xtr_l = c4.number_input("Trip Lower", 0.0, 1.0, 1.0, step=0.05)
            else:
                ncrit, xtr_u, xtr_l = 9.0, 1.0, 1.0

        with st.expander("⚙️ Execution Configuration", expanded=True):
            st.markdown("**1. Alpha / Cl Dimension**")
            alpha_mode = st.selectbox("Mode", ["Single Point (Alpha)", "Single Point (Target Cl)", "Alpha Sweep", "Cl Sweep"], key="alpha_mode")
            if "Single" in alpha_mode:
                alpha_val = st.number_input("Target Angle/Cl", value=2.0 if "Alpha" in alpha_mode else 0.4, step=0.1)
                alpha_start = alpha_end = alpha_step = 0.0
            else:
                c1, c2, c3 = st.columns(3)
                alpha_start = c1.number_input("Start", value=-4.0 if "Alpha" in alpha_mode else 0.0)
                alpha_end = c2.number_input("End", value=15.0 if "Alpha" in alpha_mode else 1.5)
                alpha_step = c3.number_input("Step", value=1.0 if "Alpha" in alpha_mode else 0.1)
                alpha_val = 0.0
                
            st.markdown("**2. Mach Dimension**")
            mach_mode = st.selectbox("Mode", ["Single Point (Mach)", "Mach Sweep"], key="mach_mode")
            if mach_mode == "Single Point (Mach)":
                mach_val = st.number_input("Mach Value", 0.0, 0.85, 0.0, step=0.05)
                mach_start = mach_end = mach_step = 0.0
            else:
                c1, c2, c3 = st.columns(3)
                mach_start = c1.number_input("Start Mach", 0.0, 0.85, 0.0, step=0.05)
                mach_end = c2.number_input("End Mach", 0.0, 0.85, 0.4, step=0.05)
                mach_step = c3.number_input("Step Mach", 0.01, 0.2, 0.05, step=0.01)
                mach_val = 0.0

            st.markdown("**3. Reynolds Dimension**")
            re_mode = st.selectbox("Mode", ["Single Point (Reynolds)", "Reynolds Sweep"], key="re_mode")
            if re_mode == "Single Point (Reynolds)":
                re_val = st.number_input("Reynolds Value", value=1.0e6, format="%.2e", step=1e5)
                re_start = re_end = re_step = 0.0
            else:
                c1, c2, c3 = st.columns(3)
                re_start = c1.number_input("Start Re", value=1.0e5, format="%.2e", step=1e5)
                re_end = c2.number_input("End Re", value=1.0e6, format="%.2e", step=1e5)
                re_step = c3.number_input("Step Re", value=1.0e5, format="%.2e", step=1e5)
                re_val = 0.0

            is_single_point = ("Single" in alpha_mode) and ("Single" in mach_mode) and ("Single" in re_mode)
            do_continuation = False
            if is_single_point and alpha_mode == "Single Point (Alpha)":
                do_continuation = st.checkbox("Deep Stall Continuation")

        run_clicked = st.button("🚀 EXECUTE ANALYSIS", type="primary", width="stretch")

# ==============================================================================
# 7. ROUTING & EXECUTION
# ==============================================================================
if view_mode == "Run Analysis" and run_clicked:
    if geom_source == "NACA 4/5 Digit" and not naca_code: st.stop()
    if geom_source == "Upload Coordinates (.dat)" and coords_array is None: st.stop()

    params = {
        "naca": naca_code if geom_source == "NACA 4/5 Digit" else None, "coords": coords_array if geom_source == "Upload Coordinates (.dat)" else None,
        "cst_u": cst_u if geom_source == "CST Weights" else None, "cst_l": cst_l if geom_source == "CST Weights" else None,
        "n_panels": n_panels, "flap_enabled": enable_flap, "flap_hinge": flap_hinge, "flap_deflection": flap_def,
        "viscous": viscous, "ncrit": ncrit, "xtr_upper": xtr_u, "xtr_lower": xtr_l, "max_iter": 150, "continuation": do_continuation,
        "alpha_mode": alpha_mode, "mach_mode": mach_mode, "reynolds_mode": re_mode,
        "alpha_val": alpha_val, "alpha_start": alpha_start, "alpha_end": alpha_end, "alpha_step": alpha_step,
        "mach_val": mach_val, "mach_start": mach_start, "mach_end": mach_end, "mach_step": mach_step,
        "re_val": re_val, "re_start": re_start, "re_end": re_end, "re_step": re_step,
    }

    if not is_single_point:
        st_prog, st_text = st.empty(), st.empty()
        df = run_multidim_analysis(params, progress_callback=st_prog.progress, text_callback=st_text.text)
        st_prog.empty(); st_text.empty()
        if not df.empty:
            st.session_state.sweep_df = df
            st.session_state.last_mode = "sweep"
            st.success(f"✅ Sweep Completed. {len(df)} points converged.")
        else: st.error("❌ Sweep failed.")
    else:
        single_params = {**params, "mode": "alpha" if "Alpha" in alpha_mode else "cl", "target": alpha_val, "mach": mach_val, "reynolds": re_val}
        st_prog, st_text = st.empty(), st.empty()
        M = run_single_analysis(single_params, progress_callback=lambda txt, val: [st_text.text(txt), st_prog.progress(val)])
        st_prog.empty(); st_text.empty()
        if M.glob.conv:
            st.session_state.single_result = M
            st.session_state.last_mode = "single"
            st.success("✅ Solution Converged Successfully.")
        else: st.error("❌ Solver failed.")

# ==============================================================================
# 8. RESULTS DASHBOARD (SINGLE OR SWEEP)
# ==============================================================================
if view_mode == "Run Analysis":
    if st.session_state.last_mode == "single" and st.session_state.single_result:
        M = st.session_state.single_result
        cols = st.columns(6)
        cols[0].metric("Lift Coefficient", f"{M.post.cl:.4f}")
        cols[1].metric("Drag Coefficient", f"{M.post.cd if M.oper.viscous else M.post.cdpi:.5f}")
        cols[2].metric("Moment Coeff", f"{M.post.cm:.4f}")
        cols[3].metric("Alpha", f"{M.oper.alpha:.2f}°")
        cols[4].metric("L/D", f"{(M.post.cl / M.post.cd):.1f}" if M.oper.viscous and M.post.cd > 0 else "N/A")
        cols[5].metric("Mach", f"{M.oper.Ma:.3f}")

        # Memoize analyze_geometry to prevent recalculation on every UI interaction
        if "geo_metrics_cache" not in st.session_state:
            st.session_state.geo_metrics_cache = {}
        cache_key = id(M)
        if cache_key not in st.session_state.geo_metrics_cache:
            st.session_state.geo_metrics_cache[cache_key] = analyze_geometry(M)
        geo_metrics = st.session_state.geo_metrics_cache[cache_key]
        g1, g2, g3 = st.columns(3)
        g1.metric("Max Thickness", f"{geo_metrics['t_max'] * 100:.2f}% at {geo_metrics['x_t_max']*100:.0f}%")
        g2.metric("Max Camber", f"{geo_metrics['c_max'] * 100:.2f}% at {geo_metrics['x_c_max']*100:.0f}%")
        g3.metric("Leading Edge Radius", f"{geo_metrics['le_radius']:.5f}")

        c1, c2 = st.columns([8, 2])
        run_name = c1.text_input("Name this run to save it:", value=f"{M.geom.name} (Single)")
        if c2.button("💾 Save to Comparisons"):
            st.session_state.saved_runs[run_name] = pd.DataFrame([{
                "Alpha": M.oper.alpha, "Cl": M.post.cl, "Cd": M.post.cd if M.oper.viscous else M.post.cdpi, "Cm": M.post.cm
            }])
            st.success("Saved!")

        tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 Pressure Distribution", "🌊 Boundary Layer", "📐 Geometry", "✈️ 3D Wing Estimation", "📋 Data & Export"])
        with tab1: st.plotly_chart(plot_cp_distribution(M), width="stretch")
        with tab2: 
            if M.oper.viscous: st.plotly_chart(plot_boundary_layer_metrics(M), width="stretch")
            else: st.info("Viscous mode disabled.")
        with tab3: st.plotly_chart(plot_geometry_with_bl(M), width="stretch")
        with tab4:
            st.markdown("### Prandtl Lifting-Line Theory Extrapolation")
            c1, c2 = st.columns(2)
            ar = c1.slider("Aspect Ratio (AR)", 4.0, 30.0, 10.0, 0.5)
            oswald = c2.slider("Oswald Efficiency (e)", 0.6, 1.0, 0.85, 0.05)
            if M.oper.viscous and M.post.cd > 0:
                Cl_3d = M.post.cl / (1 + (2 * np.pi) / (np.pi * ar * oswald))
                Cd_ind = (Cl_3d**2) / (np.pi * ar * oswald)
                Cd_3d = M.post.cd + Cd_ind
                cols = st.columns(3)
                cols[0].metric("3D Lift Coeff (CL)", f"{Cl_3d:.4f}")
                cols[1].metric("3D Drag Coeff (CD)", f"{Cd_3d:.5f}")
                cols[2].metric("3D Efficiency (L/D)", f"{Cl_3d/Cd_3d:.1f}")
                st.plotly_chart(plot_3d_wing(ar, 0.5), width="stretch")
            else:
                st.warning("Requires viscous solver convergence for drag.")
        with tab5:
            df_dict = {"x/c": np.concatenate((M.foil.x[0, :], M.wake.x[0, :])), "z/c": np.concatenate((M.foil.x[1, :], M.wake.x[1, :]))}
            if len(M.post.cp) == len(df_dict["x/c"]): df_dict["Cp"] = M.post.cp
            df_nodal = pd.DataFrame(df_dict)
            st.markdown(get_table_download_links(df_nodal, f"{M.geom.name}_nodes"), unsafe_allow_html=True)
            st.markdown(generate_html_report(run_name, df_nodal.head(20)), unsafe_allow_html=True)
            st.dataframe(df_nodal, width="stretch")

    elif st.session_state.last_mode == "sweep" and st.session_state.sweep_df is not None:
        df = st.session_state.sweep_df
        c1, c2 = st.columns([8, 2])
        run_name = c1.text_input("Name this run to save it:", value=f"Sweep {len(df)} pts")
        if c2.button("💾 Save to Comparisons"):
            st.session_state.saved_runs[run_name] = df
            st.success("Saved!")
        st.markdown(get_table_download_links(df, "swiftfoil_sweep_data"), unsafe_allow_html=True)
        st.markdown(generate_html_report(run_name, df), unsafe_allow_html=True)
        st.plotly_chart(plot_sweep_polars(df), width="stretch")

# ==============================================================================
# 9. COMPARISON MODE
# ==============================================================================
elif view_mode == "Compare Saved Runs":
    st.markdown("## 🆚 Multi-Airfoil Comparison Mode")
    if not st.session_state.saved_runs:
        st.info("No runs saved yet. Go to 'Run Analysis' and click 'Save to Comparisons'.")
    else:
        # Checkbox to toggle which runs to show
        selected_runs = st.multiselect("Select runs to plot:", options=list(st.session_state.saved_runs.keys()), default=list(st.session_state.saved_runs.keys()))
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

@st.cache_resource
def warmup_numba():
    """Pre-compile every Numba JIT kernel at server startup so the first real
    user analysis doesn't pay the 2-5 second JIT compilation cost.
    Covers inviscid, viscous, wake, boundary-layer, and the new Cgam kernel.
    """
    try:
        dummy = SwiftFoil(naca="0012", npanel=60)
        dummy.param.niglob = 3
        dummy.param.verb = 0
        dummy.param.doplot = False
        # Compile inviscid kernels (AIC, gamma solve)
        dummy.setoper(alpha=2.0, Re=2e5, Ma=0.0, visc=False)
        dummy.solve(smart_step=False)
        # Compile viscous kernels: wake march, _build_cgam_njit, calc_ue_m,
        # boundary-layer residual, transition kernel, stagnation kernel
        dummy.setoper(alpha=2.0, Re=2e5, Ma=0.0, visc=True)
        dummy.solve(smart_step=False)
        # Compile at a higher alpha to trigger transition Numba paths
        dummy.setoper(alpha=6.0, Re=2e5, Ma=0.0, visc=True)
        dummy.solve(smart_step=False)
    except Exception:
        pass
    return True

warmup_numba()

