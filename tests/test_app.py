"""
==============================================================================
FILE: test_app.py
PROJECT: SwiftFoil — High-Performance Coupled Aerodynamic Solver
DEVELOPER: Gamil Abdullah Al-Sharif & Yahya Abdullah Al-Wazer
DEPARTMENT: Mechanical Engineering, Sana'a, Yemen
CONTACT: mely104haja@gmail.com
==============================================================================
MIT License
Copyright (c) 2022-2026 Gamil Abdullah Al-Sharif & Yahya Abdullah Al-Wazir
==============================================================================
DESCRIPTION:
    Regression and Streamlit UI tests for app.py.
==============================================================================
"""
from __future__ import annotations

import json
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import app
from swiftfoil.core import compute_effective_ncrit


REPO_ROOT = Path(__file__).resolve().parent.parent


def test_validate_naca_code_and_sweep_generation():
    """NACA designation normalizer and sweep generator must handle valid and invalid inputs."""
    assert app.validate_naca_code(" 2412 ") == "2412"
    assert app.validate_naca_code("naca 8412") == "8412"
    assert app.validate_naca_code("23012") == "23012"

    for bad in ("", "0000", "123", "123456", "26012", "abcd"):
        with pytest.raises(ValueError):
            app.validate_naca_code(bad)

    np.testing.assert_allclose(app.generate_sweep_values(10.0, 10.0, 1.0), [10.0])
    np.testing.assert_allclose(app.generate_sweep_values(-2.0, 2.0, 0.0), [-2.0])
    np.testing.assert_allclose(app.generate_sweep_values(0.0, 0.5, 0.25), [0.0, 0.25, 0.5])
    np.testing.assert_allclose(app.generate_sweep_values(4.0, 0.0, 2.0), [4.0, 2.0, 0.0])

    with pytest.raises(ValueError):
        app.generate_sweep_values(0.0, 10.0, 0.001, max_points=100)


def test_parse_coordinate_file_formats():
    """Coordinate parser must support real .dat files, comments, and Lednicer headers."""
    dat_bytes = (REPO_ROOT / "Airfoils" / "NACA0012.dat").read_bytes()
    coords = app.parse_coordinate_file(dat_bytes)
    assert coords is not None and coords.shape[0] == 2 and coords.shape[1] > 50

    lednicer = "Sample Lednicer\n 5. 5.\n" + "\n".join(
        f"{x:.4f} {0.05 * x:.4f}" for x in np.linspace(0.0, 1.0, 5)
    ) + "\n\n" + "\n".join(
        f"{x:.4f} {-0.05 * x:.4f}" for x in np.linspace(0.0, 1.0, 5)
    )
    coords_led = app.parse_coordinate_file(lednicer)
    assert coords_led is not None and coords_led.shape == (2, 10)
    assert app.parse_coordinate_file("Header Only\n0.1 0.2\n") is None


def test_template_clone_isolation_and_single_modes():
    """Cloning cached geometry must isolate mutations including wake and --adapt refinement."""
    tmpl = app.build_geometry_template("8412", None, None, None, 120, False, None, 0.0)
    assert tmpl.wake.N == 0
    orig_x = tmpl.foil.x.copy()

    res = app.run_single_analysis(
        {
            "naca": "8412",
            "n_panels": 120,
            "viscous": True,
            "ncrit": 9.0,
            "Tu": 0.002,
            "ks": 0.0005,
            "xtr_upper": 1.0,
            "xtr_lower": 1.0,
            "adapt_cycles": 1,
            "max_iter": 200,
            "continuation": False,
            "mode": "alpha",
            "target": 0.0,
            "mach": 0.0,
            "reynolds": 1e6,
        }
    )
    assert res.glob.conv
    assert abs(res.oper.alpha - 0.001) < 1e-4
    assert res.param.ncrit == pytest.approx(compute_effective_ncrit(9.0, 0.002, 0.0005), abs=1e-9)
    # Cached template must remain clean and unmutated
    assert tmpl.wake.N == 0
    np.testing.assert_allclose(tmpl.foil.x, orig_x)

    # Cl = 0.0 at Re=1e6, Ma=0.2 must converge via physics IBL/IBL+NN
    res_cl0 = app.run_single_analysis(
        {
            "naca": "8412",
            "n_panels": 160,
            "viscous": True,
            "ncrit": 9.0,
            "Tu": 0.0,
            "ks": 0.0,
            "xtr_upper": 1.0,
            "xtr_lower": 1.0,
            "continuation": False,
            "mode": "cl",
            "target": 0.0,
            "mach": 0.2,
            "reynolds": 1e6,
        }
    )
    assert res_cl0.glob.conv
    assert not res_cl0.post.is_neural_result
    assert res_cl0.post.solver_source in ("IBL", "IBL+NN")
    assert abs(res_cl0.post.cl - 0.0001) < 1e-3

    # CST + Flap + Inviscid mode
    res_flap = app.run_single_analysis(
        {
            "cst_u": [0.18, 0.22, 0.18, 0.12],
            "cst_l": [-0.18, -0.22, -0.18, -0.12],
            "n_panels": 120,
            "flap_enabled": True,
            "flap_hinge": 0.75,
            "flap_deflection": 5.0,
            "viscous": False,
            "ncrit": 9.0,
            "xtr_upper": 1.0,
            "xtr_lower": 1.0,
            "continuation": False,
            "mode": "alpha",
            "target": 2.0,
            "mach": 0.0,
            "reynolds": 1e6,
        }
    )
    assert res_flap.glob.conv
    assert res_flap.post.solver_source == "Inviscid"
    assert res_flap.post.cl > 0.2 and abs(res_flap.post.ch) > 0.0

    # Deep negative stall triggers AeroMoE and plot helpers must not crash
    res_nn = app.run_single_analysis(
        {
            "naca": "8412",
            "n_panels": 160,
            "viscous": True,
            "ncrit": 9.0,
            "xtr_upper": 1.0,
            "xtr_lower": 1.0,
            "continuation": False,
            "mode": "alpha",
            "target": -15.0,
            "mach": 0.0,
            "reynolds": 3e6,
        }
    )
    assert res_nn.glob.conv and res_nn.post.is_neural_result
    assert app.get_bl_shapes(res_nn) is None
    assert app.plot_boundary_layer_metrics(res_nn) is None
    assert len(app.plot_cp_distribution(res_nn).layout.annotations) == 1
    assert app.plot_geometry_with_bl(res_nn).data[0].x is not None
    df_nn = app.build_nodal_dataframe(res_nn)
    assert list(df_nn.columns) == ["x/c", "z/c"]


def test_multidim_analysis_plots_and_exports():
    """Multi-dim Cl=0.0 & Alpha sweeps, non-mutating plots, off-body velocity, and exports."""
    df_alpha = app.run_multidim_analysis(
        {
            "naca": "2412",
            "n_panels": 120,
            "viscous": True,
            "ncrit": 9.0,
            "Tu": 0.002,
            "ks": 0.0005,
            "xtr_upper": 1.0,
            "xtr_lower": 1.0,
            "alpha_mode": "Alpha Sweep",
            "alpha_val": 0.0,
            "alpha_start": 0.0,
            "alpha_end": 4.0,
            "alpha_step": 4.0,
            "mach_mode": "Mach Sweep",
            "mach_val": 0.0,
            "mach_start": 0.0,
            "mach_end": 0.2,
            "mach_step": 0.2,
            "reynolds_mode": "Reynolds Sweep",
            "re_val": 1e6,
            "re_start": 1e6,
            "re_end": 3e6,
            "re_step": 2e6,
        }
    )
    assert len(df_alpha) == 8
    assert {"Target_Alpha_Cl", "Mach", "Reynolds", "Cl", "Cd", "Cd_p", "Cd_f", "Xtr_Top", "Xtr_Bot", "Solver"}.issubset(df_alpha.columns)
    assert pd.api.types.is_numeric_dtype(df_alpha["Mach"])
    assert pd.api.types.is_numeric_dtype(df_alpha["Reynolds"])

    fig_sweep = app.plot_sweep_polars(df_alpha)
    assert len(fig_sweep.data) > 0
    # Ensure input DataFrame dtypes were NOT mutated
    assert pd.api.types.is_numeric_dtype(df_alpha["Mach"])
    assert pd.api.types.is_numeric_dtype(df_alpha["Reynolds"])

    # Pure Mach sweep must plot without collapsing onto a single x=Alpha point
    df_mach = df_alpha[(df_alpha["Target_Alpha_Cl"] == 0.0) & (df_alpha["Reynolds"] == 1e6)].copy()
    fig_mach = app.plot_sweep_polars(df_mach)
    assert "vs Mach" in fig_mach.layout.annotations[0].text

    # Cl=0.0 sweep on NACA 8412 must converge cleanly via physics IBL
    df_cl0 = app.run_multidim_analysis(
        {
            "naca": "8412",
            "n_panels": 160,
            "viscous": True,
            "ncrit": 9.0,
            "Tu": 0.0,
            "ks": 0.0,
            "xtr_upper": 1.0,
            "xtr_lower": 1.0,
            "alpha_mode": "Cl Sweep",
            "alpha_val": 0.0,
            "alpha_start": 0.0,
            "alpha_end": 0.5,
            "alpha_step": 0.5,
            "mach_mode": "Single Point (Mach)",
            "mach_val": 0.2,
            "mach_start": 0.0,
            "mach_end": 0.0,
            "mach_step": 0.0,
            "reynolds_mode": "Single Point (Reynolds)",
            "re_val": 1e6,
            "re_start": 1e6,
            "re_end": 1e6,
            "re_step": 0.0,
        }
    )
    assert len(df_cl0) == 2
    assert set(df_cl0["Solver"]).issubset({"IBL", "IBL+NN"})

    # Comparison, 3D wing, HTML report escaping, and download anchors
    comp_fig = app.plot_comparison({"Sweep": df_alpha, "ZeroCl": df_cl0})
    assert len(comp_fig.data) > 0
    assert len(app.plot_3d_wing(10.0, 0.5).data) == 1
    html_str = app.build_html_report_string("<script>alert(1)</script>", df_cl0)
    assert "<script>alert(1)</script>" not in html_str and "&lt;script&gt;alert(1)&lt;/script&gt;" in html_str
    links_html = app.get_table_download_links(df_cl0, "test_polar")
    assert "download=\"test_polar.csv\"" in links_html and "download=\"test_polar.json\"" in links_html

    # Off-body velocity and nodal dataframe on converged viscous solve
    res_v = app.run_single_analysis(
        {
            "naca": "2412",
            "n_panels": 120,
            "viscous": True,
            "ncrit": 9.0,
            "xtr_upper": 1.0,
            "xtr_lower": 1.0,
            "continuation": False,
            "mode": "alpha",
            "target": 4.0,
            "mach": 0.0,
            "reynolds": 1e6,
        }
    )
    assert res_v.glob.conv and not res_v.post.is_neural_result
    assert len(app.get_bl_shapes(res_v)) == 3
    assert len(app.plot_boundary_layer_metrics(res_v).data) == 15
    assert len(app.plot_cp_distribution(res_v).data) == 5
    vx, vz = app.get_offbody_velocity(res_v, 0.5, 0.2)
    geom_fig = app.plot_geometry_with_bl(res_v, probe_point=(0.5, 0.2), probe_vel=(vx, vz))
    assert len(geom_fig.data) == 6
    df_nodal = app.build_nodal_dataframe(res_v)
    assert {"x/c", "z/c", "Cp", "Cf", "Theta", "DeltaStar", "Ue/Vinf", "Hk"}.issubset(df_nodal.columns)


def test_project_config_roundtrip_types():
    """Project JSON serialization/deserialization must preserve all keys and strict Streamlit types."""
    raw_state = {
        "geom_source": "CST Weights",
        "naca_code": "8412",
        "n_panels": 180,
        "enable_flap": True,
        "flap_hinge": 0.75,
        "flap_def": 8.0,
        "viscous": True,
        "ncrit": 7.5,
        "tu_val": 0.002,
        "ks_val": 0.0005,
        "xtr_u": 0.85,
        "xtr_l": 0.90,
        "adapt_cycles": 2,
        "alpha_mode": "Cl Sweep",
        "alpha_val": 0.5,
        "alpha_start": 0.0,
        "alpha_end": 1.0,
        "alpha_step": 0.25,
        "mach_mode": "Single Point (Mach)",
        "mach_val": 0.2,
        "re_mode": "Single Point (Reynolds)",
        "re_val": 2.0e6,
        "solver_strategy": "No AMN Fallback (IBL + IBL+NN)",
        "amn_tier": "256",
        "amn_variant": "best",
        "smart_step": False,
        "max_iter": 120,
        "timeout": 90.0,
        "newton_relax": 0.75,
        "rtol_preset": "1e-5 (Tight)",
        "use_gmres": False,
        "enable_sensitivities": True,
        "enable_normal_sensitivities": True,
        "cst_u_0": 0.19,
    }
    cfg = app.build_project_config(raw_state)
    # Simulate JSON load where int fields may arrive as float
    cfg["n_panels"] = 200.0
    cfg["adapt_cycles"] = 1.0
    cfg["max_iter"] = 180.0

    restored: dict = {}
    app.apply_project_config(restored, json.loads(json.dumps(cfg)))
    assert restored["n_panels"] == 200 and isinstance(restored["n_panels"], int)
    assert restored["adapt_cycles"] == 1 and isinstance(restored["adapt_cycles"], int)
    assert restored["max_iter"] == 180 and isinstance(restored["max_iter"], int)
    assert restored["solver_strategy"] == "No AMN Fallback (IBL + IBL+NN)"
    assert restored["amn_tier"] == "256" and restored["amn_variant"] == "best"
    assert restored["smart_step"] is False and restored["use_gmres"] is False
    assert restored["timeout"] == pytest.approx(90.0)
    assert restored["enable_sensitivities"] is True
    assert restored["enable_normal_sensitivities"] is True
    assert restored["newton_relax"] == pytest.approx(0.75)
    assert restored["rtol_preset"] == "1e-5 (Tight)"
    assert isinstance(restored["enable_flap"], bool) and restored["enable_flap"] is True
    assert restored["tu_val"] == pytest.approx(0.002)
    assert restored["ks_val"] == pytest.approx(0.0005)
    assert restored["cst_u_0"] == pytest.approx(0.19)

    # Legacy rtol_preset value migrates cleanly to Default (1e-10)
    migrated: dict = {}
    app.apply_project_config(migrated, {"rtol_preset": "Auto (1e-4)"})
    assert migrated["rtol_preset"] == "Default (1e-10)"


def test_streamlit_apptest_single_sweep_and_comparison_workflows():
    """Exercise interactive Streamlit UI flows end-to-end via AppTest."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=180)
    at.run()
    assert not at.exception
    assert not at.error

    # 1. Single-point viscous analysis with environmental Tu/ks and NACA 8412 at alpha=4
    at.text_input(key="naca_code").set_value("8412")
    at.number_input(key="tu_val").set_value(0.002)
    at.number_input(key="ks_val").set_value(0.0005)
    at.number_input(key="alpha_val").set_value(4.0)
    at.button[-1].click().run()
    assert not at.exception
    assert not at.error
    assert any("Solution Converged" in s.value for s in at.success)
    metric_labels = {m.label: m.value for m in at.metric}
    assert metric_labels["Solver"] in ("IBL", "IBL+NN")
    assert metric_labels["Effective Ncrit"] == "4.99"

    # Verify Biot-Savart off-body velocity probe update works
    at.number_input(key="probe_x").set_value(0.25)
    at.number_input(key="probe_z").set_value(0.20).run()
    assert not at.exception

    # Save single-point result to comparisons
    at.button(key="save_single_btn").click().run()
    assert not at.exception
    assert len(at.session_state["saved_runs"]) == 1

    # 2. Cl = 0.0 single-point execution in UI
    at.selectbox(key="alpha_mode").select("Single Point (Target Cl)").run()
    at.number_input(key="alpha_val").set_value(0.0)
    at.number_input(key="mach_val").set_value(0.2)
    at.button[-1].click().run()
    assert not at.exception
    assert any("Solution Converged" in s.value for s in at.success)

    # 3. Multi-dimensional Alpha x Mach sweep in UI + Save + Comparison View + Clear
    at.selectbox(key="alpha_mode").select("Alpha Sweep").run()
    at.number_input(key="alpha_start").set_value(0.0)
    at.number_input(key="alpha_end").set_value(4.0)
    at.number_input(key="alpha_step").set_value(4.0)
    at.selectbox(key="mach_mode").select("Mach Sweep").run()
    at.number_input(key="mach_start").set_value(0.0)
    at.number_input(key="mach_end").set_value(0.2)
    at.number_input(key="mach_step").set_value(0.2)
    at.button[-1].click().run()
    assert not at.exception
    assert any("Sweep Completed. 4 points converged." in s.value for s in at.success)

    at.button(key="save_sweep_btn").click().run()
    assert len(at.session_state["saved_runs"]) == 2

    at.radio[0].set_value("Compare Saved Runs").run()
    assert not at.exception
    assert len(at.multiselect) == 1 and len(at.multiselect[0].value) == 2

    at.button[0].click().run()  # Clear All Saved Runs
    assert not at.exception
    assert len(at.session_state["saved_runs"]) == 0


def test_streamlit_apptest_cst_flap_inviscid_validation_and_aeromoe():
    """Verify validation error, CST+Flap inviscid, AeroMoE UI warning, and config import in AppTest."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=180)
    at.run()
    assert not at.exception

    # 1. Invalid NACA code should display validation error without raising exception
    at.text_input(key="naca_code").set_value("0000")
    at.button[-1].click().run()
    assert not at.exception
    assert any("thickness" in e.value.lower() for e in at.error)

    # 2. Switch to CST Weights + Flap + Inviscid mode and solve
    at.radio(key="geom_source").set_value("CST Weights").run()
    at.checkbox(key="enable_flap").check().run()
    at.number_input(key="flap_hinge").set_value(0.75)
    at.number_input(key="flap_def").set_value(5.0)
    at.toggle(key="viscous").set_value(False).run()
    at.button[-1].click().run()
    assert not at.exception
    assert not at.error
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Solver"] == "Inviscid"
    assert "Flap Hinge Ch" in metrics

    # 3. Restore viscous NACA 8412 at -15 deg via project config helper and verify AeroMoE warning UI
    app.apply_project_config(
        at.session_state,
        {
            "geom_source": "NACA 4/5 Digit",
            "naca_code": "8412",
            "enable_flap": False,
            "viscous": True,
            "alpha_mode": "Single Point (Alpha)",
            "alpha_val": -15.0,
            "re_val": 3.0e6,
            "mach_val": 0.0,
        },
    )
    at.run()
    at.button[-1].click().run()
    assert not at.exception
    assert any("AeroMoE" in w.value for w in at.warning)
    metrics_nn = {m.label: m.value for m in at.metric}
    assert metrics_nn["Solver"] == "AeroMoE"

    # 4. Also verify Upload Coordinates error guard when no file uploaded
    at.radio(key="geom_source").set_value("Upload Coordinates (.dat)").run()
    at.button[-1].click().run()
    assert not at.exception
    assert any("upload a valid airfoil coordinate file" in e.value.lower() for e in at.error)


def test_solver_strategy_modes_newton_controls_and_help_view():
    """Verify Strict Pure IBL, No AMN Fallback, Full AeroMoE, Newton overrides, and Help & Documentation view."""
    from streamlit.testing.v1 import AppTest
    from swiftfoil.neural_init import set_model_tier, set_model_variant

    base = {
        "naca": "8412",
        "n_panels": 160,
        "viscous": True,
        "ncrit": 9.0,
        "xtr_upper": 1.0,
        "xtr_lower": 1.0,
        "continuation": False,
        "smart_step": False,
        "mode": "alpha",
        "target": -15.0,
        "mach": 0.0,
        "reynolds": 3e6,
    }

    # Strict Pure IBL disables AeroMoE initialization and fallback
    res_pure = app.run_single_analysis({**base, "solver_strategy": "Strict Pure IBL (No AeroMoE)"})
    assert not res_pure.glob.conv and not res_pure.post.is_neural_result

    # No AMN Fallback blocks AeroMoE fallback on diverged point, still permits IBL+NN init
    res_nofb = app.run_single_analysis({**base, "solver_strategy": "No AMN Fallback (IBL + IBL+NN)"})
    assert not res_nofb.glob.conv and not res_nofb.post.is_neural_result

    res_iblnn = app.run_single_analysis(
        {**base, "target": 11.47, "solver_strategy": "No AMN Fallback (IBL + IBL+NN)"}
    )
    assert res_iblnn.glob.conv and res_iblnn.post.solver_source == "IBL+NN"

    try:
        # Full AeroMoE Surrogate single point + multi-dim sweep with tier/variant and Newton param overrides
        res_full = app.run_single_analysis(
            {
                **base,
                "naca": "2412",
                "target": 4.0,
                "solver_strategy": "Full AeroMoE Surrogate (Fast)",
                "amn_tier": "128",
                "amn_variant": "best",
                "max_iter": 90,
                "newton_relax": 0.75,
                "rtol_preset": "1e-5 (Tight)",
                "use_gmres": False,
            }
        )
        assert res_full.glob.conv and res_full.post.solver_source == "AeroMoE"
        assert res_full.param.niglob == 90
        assert res_full.param.relax == pytest.approx(0.75)
        assert res_full.param.rtol == pytest.approx(1e-5)
        assert res_full.param.use_gmres is False

        df_full = app.run_multidim_analysis(
            {
                "naca": "2412",
                "n_panels": 120,
                "viscous": True,
                "ncrit": 9.0,
                "xtr_upper": 1.0,
                "xtr_lower": 1.0,
                "solver_strategy": "Full AeroMoE Surrogate (Fast)",
                "amn_tier": "128",
                "amn_variant": "best",
                "alpha_mode": "Alpha Sweep",
                "alpha_val": 0.0,
                "alpha_start": 0.0,
                "alpha_end": 4.0,
                "alpha_step": 4.0,
                "mach_mode": "Single Point (Mach)",
                "mach_val": 0.0,
                "mach_start": 0.0,
                "mach_end": 0.0,
                "mach_step": 0.0,
                "reynolds_mode": "Single Point (Reynolds)",
                "re_val": 1e6,
                "re_start": 1e6,
                "re_end": 1e6,
                "re_step": 0.0,
            }
        )
        assert len(df_full) == 2
        assert set(df_full["Solver"]) == {"AeroMoE"}
    finally:
        set_model_tier("512")
        set_model_variant("swa")

    # Verify Help & Documentation view renders cleanly in Streamlit AppTest
    at = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=180)
    at.run()
    assert not at.exception
    at.radio[0].set_value("Help & Documentation").run()
    assert not at.exception
    assert not at.error
    assert any("SwiftFoil Documentation" in md.value for md in at.markdown)


def test_app_aligned_defaults_and_sensitivities_workflow():
    """Verify App defaults match Core/CLI defaults and Adjoint Sensitivities run cleanly in UI and backend."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=180)
    at.run()
    assert not at.exception

    # Aligned defaults matching core.py & cli.py
    ss = at.session_state
    assert ss["naca_code"] == "0012"
    assert ss["alpha_val"] == pytest.approx(0.0)
    assert ss["re_val"] == pytest.approx(1.0e5)
    assert ss["mach_val"] == pytest.approx(0.0)
    assert ss["n_panels"] == 160
    assert ss["ncrit"] == pytest.approx(9.0)
    assert ss["xtr_u"] == pytest.approx(1.0)
    assert ss["xtr_l"] == pytest.approx(1.0)
    assert ss["max_iter"] == 150
    assert ss["timeout"] == pytest.approx(180.0)
    assert ss["newton_relax"] == pytest.approx(0.0)
    assert ss["rtol_preset"] == "Default (1e-10)"
    assert ss["use_gmres"] is True
    assert ss["smart_step"] is True
    assert ss["enable_sensitivities"] is False

    # Backend run_single_analysis with sensitivities & normal sensitivity map
    res_sens = app.run_single_analysis(
        {
            "cst_u": list(app.DEFAULT_CST_UPPER),
            "cst_l": list(app.DEFAULT_CST_LOWER),
            "n_panels": 120,
            "viscous": True,
            "ncrit": 9.0,
            "xtr_upper": 1.0,
            "xtr_lower": 1.0,
            "continuation": False,
            "mode": "alpha",
            "target": 4.0,
            "mach": 0.0,
            "reynolds": 1.0e6,
            "enable_sensitivities": True,
            "enable_normal_sensitivities": True,
        }
    )
    assert res_sens.glob.conv and not res_sens.post.is_neural_result
    assert res_sens.param.niglob == 150
    assert res_sens.param.timeout == pytest.approx(180.0)
    sens = res_sens.post.sensitivities
    assert sens is not None and sens["viscous"] is True
    assert set(sens["alpha"].keys()) >= {"cl", "cd", "cm", "l_d"}
    assert "re" in sens and "mach" in sens
    assert len(sens["cst_u"]["cl"]) == 4 and len(sens["cst_l"]["cl"]) == 4
    assert "normal" in sens and len(sens["normal"]["cl"]) == res_sens.foil.N

    # Interactive UI checkbox for --sensitivities renders Adjoint Sensitivities metrics
    at.radio(key="geom_source").set_value("CST Weights").run()
    at.number_input(key="alpha_val").set_value(4.0)
    at.number_input(key="re_val").set_value(1.0e6)
    at.checkbox(key="enable_sensitivities").check().run()
    at.checkbox(key="enable_normal_sensitivities").check().run()
    at.button[-1].click().run()
    assert not at.exception
    assert not at.error
    metric_labels = {m.label: m.value for m in at.metric}
    assert "dCl / dAlpha" in metric_labels
    assert "dCd / dAlpha" in metric_labels
    assert "dCm / dAlpha" in metric_labels


def test_streamlit_live_server_boots_cleanly():
    """Start headless Streamlit server briefly and confirm HTTP 200 on health endpoint."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(REPO_ROOT / "app.py"),
            "--server.headless=true",
            "--server.address=127.0.0.1",
            f"--server.port={port}",
            "--browser.gatherUsageStats=false",
        ],
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    try:
        health_url = f"http://127.0.0.1:{port}/_stcore/health"
        deadline = time.time() + 45.0
        healthy = False
        while time.time() < deadline:
            if proc.poll() is not None:
                out, err = proc.communicate(timeout=5)
                pytest.fail(f"Streamlit server exited prematurely ({proc.returncode}):\n{out}\n{err}")
            try:
                with urllib.request.urlopen(health_url, timeout=2.0) as resp:
                    if resp.status == 200:
                        healthy = True
                        break
            except Exception:
                time.sleep(0.5)
        assert healthy, f"Streamlit server did not respond 200 on {health_url} within timeout"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
