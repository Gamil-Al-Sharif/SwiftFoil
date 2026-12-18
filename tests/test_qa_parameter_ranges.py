"""
==============================================================================
FILE: test_qa_parameter_ranges.py
PROJECT: SwiftFoil — High-Performance Coupled Aerodynamic Solver
DEVELOPER: Gamil Abdullah Al-Sharif & Yahya Abdullah Al-Wazer
DEPARTMENT: Mechanical Engineering, Sana'a, Yemen
CONTACT: mely104haja@gmail.com
==============================================================================
MIT License
Copyright (c) 2022-2026 Gamil Abdullah Al-Sharif & Yahya Abdullah Al-Wazir
==============================================================================
DESCRIPTION:
    QA and parameter-range boundary tests covering CLI, Geometry, Physics, Exports, and app.py.
==============================================================================
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import app as sf_app
from swiftfoil import inviscid, viscous
from swiftfoil.core import SwiftFoil
from swiftfoil.geometry import (
    TE_info,
    analyze_geometry,
    parse_coordinate_text,
    space_geom,
    validate_naca_code,
)
from swiftfoil.postprocess import export_results, get_offbody_velocity


REPO_ROOT = Path(__file__).resolve().parent.parent


def _run_cli(*args: str, timeout: int = 120) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "swiftfoil", *args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


def test_geometry_validation_and_real_dat_edge_cases():
    """Validate NACA bounds, MSES/Selig/Lednicer .dat parsing, blunt LE, space_geom, and TE_info."""
    for bad_naca in ("", "0000", "2400", "2012", "26012", "abc", "12"):
        with pytest.raises(ValueError):
            validate_naca_code(bad_naca)
        with pytest.raises(ValueError):
            SwiftFoil(naca=bad_naca, npanel=60)

    # Zero-chord and too-few-point arrays raise clear ValueError
    with pytest.raises(ValueError):
        SwiftFoil(coords=np.array([[0.5, 0.5, 0.5, 0.5], [0.0, 0.1, -0.1, 0.0]]), npanel=60)
    with pytest.raises(ValueError):
        SwiftFoil(coords=np.array([[0.0, 1.0], [0.0, 0.0]]), npanel=60)
    with pytest.raises(ValueError):
        SwiftFoil(naca="0012", npanel=2)

    # space_geom small Np (2 and 3 previously hit 2*a == 0)
    np.testing.assert_allclose(space_geom(0.1, 1.0, 2), [0.0, 1.0])
    s3 = space_geom(0.2, 1.0, 3)
    assert len(s3) == 3 and s3[0] == 0.0 and np.isfinite(s3).all()

    # Duplicate TE neighbor guard in TE_info
    dup_te = np.array([[1.0, 1.0, 0.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0, 0.0]])
    t_vec, h_te, _, _, _ = TE_info(dup_te)
    assert np.all(np.isfinite(t_vec)) and np.isfinite(h_te)

    # Real Airfoils/*.dat edge formats: MSES header, trailing changelog, blunt LE (duplicate x=0)
    for fname in ("tasopt-b.dat", "tasopt-c130.dat", "nm26-3smoothed.dat", "ag10.dat", "e297.dat"):
        raw_txt = (REPO_ROOT / "Airfoils" / fname).read_text(encoding="utf-8", errors="replace")
        coords = parse_coordinate_text(raw_txt)
        assert coords is not None
        foil = SwiftFoil(coords=coords, npanel=100)
        geo = analyze_geometry(foil)
        assert 0.01 < geo["t_max"] < 0.45 and np.isfinite(geo["c_max"]) and np.isfinite(geo["le_radius"])

    # Extreme CST (zero thickness) and extreme flaps remain finite
    m_cst0 = SwiftFoil(cst_u=[0.0, 0.0, 0.0, 0.0], cst_l=[0.0, 0.0, 0.0, 0.0], npanel=100)
    m_cst0.setoper(alpha=2.0, Re=1e6, visc=True)
    m_cst0.solve()
    assert m_cst0.glob.conv and np.isfinite(m_cst0.post.cd)


def test_thermo_bounds_reset_and_unreachable_targets(make_foil):
    """Out-of-range domain inputs raise ValueError; Mach reset clears KTb/KTl/cps; unreachable Cl fails cleanly."""
    foil = make_foil("2412", Re=1e6, Ma=0.5, alpha=2.0)
    foil.solve()
    assert foil.glob.conv and foil.param.KTl > 0.0

    # Switching Ma=0.5 -> Ma=0.0 must reset Karman-Tsien constants
    foil.setoper(alpha=2.0, Re=1e6, Ma=0.0, visc=True)
    foil.solve()
    assert foil.glob.conv
    assert foil.param.KTb == pytest.approx(1.0)
    assert foil.param.KTl == pytest.approx(0.0)
    assert foil.param.cps == pytest.approx(0.0)

    # Invalid domain parameters must fail loudly with ValueError
    for bad_ma in (-0.1, 1.0, 1.2):
        f_bad = make_foil("0012", Re=1e6, Ma=bad_ma, alpha=2.0)
        with pytest.raises(ValueError):
            f_bad.solve()

    for bad_re in (0.0, -1e5):
        f_bad = make_foil("0012", Re=bad_re, Ma=0.0, alpha=2.0, visc=True)
        with pytest.raises(ValueError):
            f_bad.solve()

    f_nc = make_foil("0012", Re=1e6, alpha=2.0)
    f_nc.param.ncrit = 0.0
    with pytest.raises(ValueError):
        f_nc.solve()

    f_xtr = make_foil("0012", Re=1e6, alpha=2.0)
    f_xtr.param.xtr_upper = 1.2
    with pytest.raises(ValueError):
        f_xtr.solve()

    # Non-unit freestream density must converge cleanly
    f_rho = make_foil("2412", Re=1e6, alpha=2.0)
    f_rho.oper.rho = 0.4
    f_rho.solve()
    assert f_rho.glob.conv and np.isfinite(f_rho.post.cd)

    # Unreachable target Cl in both inviscid and viscous modes must report conv=False
    f_inv = make_foil("0012", alpha=0.0, cl=20.0, visc=False)
    f_inv.solve()
    assert not f_inv.glob.conv

    f_visc = make_foil("2412", Re=1e6, cl=10.0, visc=True)
    f_visc.solve()
    assert not f_visc.glob.conv


def test_offbody_node_singularity_and_exports(make_foil, tmp_path):
    """Off-body velocity on surface nodes must be finite and export_results handles dotted paths cleanly."""
    foil = make_foil("2412", Re=1e6, alpha=2.0)
    foil.solve()
    assert foil.glob.conv

    vx_mid, vz_mid = get_offbody_velocity(foil, float(foil.foil.x[0, 60]), float(foil.foil.x[1, 60]))
    vx_te, vz_te = get_offbody_velocity(foil, float(foil.foil.x[0, 0]), float(foil.foil.x[1, 0]))
    assert np.isfinite([vx_mid, vz_mid, vx_te, vz_te]).all()

    dotted = tmp_path / "v1.2.dir" / "nested" / "result_no_ext"
    export_results(foil, str(dotted))
    assert dotted.exists()

    jpath = tmp_path / "out" / "sol.json"
    export_results(foil, str(jpath))
    data = json.loads(jpath.read_text(encoding="utf-8"))
    assert data["globals"]["Solver"] in ("IBL", "IBL+NN")


def test_cli_qa_edge_cases_and_parallel_flap(tmp_path):
    """Verify CLI --help, input validation errors, reverse sweeps, -o polar saving, and --cores + --flap."""
    p_help = _run_cli("--help")
    assert p_help.returncode == 0
    assert "SwiftFoil" in p_help.stdout

    # Validation rejections
    for bad_args in (
        ["-n", "26012", "-a", "2"],
        ["-n", "0012", "-a", "2", "-m", "1.1"],
        ["-n", "0012", "-a", "2", "-r", "-100"],
        ["-n", "0012", "--aseq", "0", "1", "1e-6", "-r", "1e6"],
        ["-n", "0012", "-a", "2", "--xtr", "-0.1", "1.0"],
    ):
        p_err = _run_cli(*bad_args)
        assert p_err.returncode != 0

    # Reverse step sweep + -o plot output + nested --polar path
    polar_csv = tmp_path / "sub_csv" / "polar_rev.csv"
    polar_png = tmp_path / "sub_png" / "polar_rev.png"
    p_rev = _run_cli(
        "-n", "2412", "--aseq", "4", "0", "2", "-r", "1e6", "--polar", str(polar_csv), "-o", str(polar_png)
    )
    assert p_rev.returncode == 0
    assert all(x in p_rev.stdout for x in ("4.000", "2.000", "0.000"))
    assert polar_csv.exists() and polar_png.exists()

    # Combined --rseq + --mseq with scalar --cl target must honor --cl
    p_rcl = _run_cli(
        "-n", "2412", "--rseq", "1e6", "1e6", "1e6", "--mseq", "0.0", "0.0", "0.1", "--cl", "0.5", "-v"
    )
    assert p_rcl.returncode == 0
    assert "0.5000" in p_rcl.stdout

    # Parallel sweep with flap deployed
    p_par = _run_cli(
        "-n", "0012", "--flap", "0.75", "5.0", "--aseq", "0", "2", "2", "-r", "1e6", "--cores", "2"
    )
    assert p_par.returncode == 0
    assert "Ch" in p_par.stdout


def test_app_config_clamping_and_infeasible_cl():
    """Out-of-range project JSON must clamp cleanly in Streamlit UI without crashing."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=180)
    at.run()
    sf_app.apply_project_config(
        at.session_state,
        {
            "geom_source": "Unsupported",
            "n_panels": 9999,
            "mach_val": 1.5,
            "re_val": 0.0,
            "ncrit": 50.0,
            "tu_val": 5.0,
            "ks_val": -1.0,
            "xtr_u": -0.3,
            "xtr_l": 1.8,
            "adapt_cycles": 99,
            "solver_strategy": "Invalid Strategy",
            "amn_tier": "999",
            "max_iter": 9999,
            "newton_relax": 9.0,
            "cst_u": [2.0, -1.0, 0.2, 0.1],
            "cst_l": [0.4, -2.0, -0.2, -0.1],
        },
    )
    at.run()
    assert not at.exception
    assert at.session_state["n_panels"] == 400
    assert at.session_state["mach_val"] == pytest.approx(0.85)
    assert at.session_state["re_val"] == pytest.approx(1.0e3)
    assert at.session_state["xtr_u"] == pytest.approx(0.0)
    assert at.session_state["xtr_l"] == pytest.approx(1.0)
    assert at.session_state["max_iter"] == 500
    assert at.session_state["newton_relax"] == pytest.approx(2.0)
    assert at.session_state["solver_strategy"] == sf_app.SOLVER_STRATEGIES[0]
    assert at.session_state["amn_tier"] == "512"
