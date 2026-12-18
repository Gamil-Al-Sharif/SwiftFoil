"""
==============================================================================
FILE: test_cli_workflows.py
PROJECT: SwiftFoil — High-Performance Coupled Aerodynamic Solver
DEVELOPER: Gamil Abdullah Al-Sharif & Yahya Abdullah Al-Wazer
DEPARTMENT: Mechanical Engineering, Sana'a, Yemen
CONTACT: mely104haja@gmail.com
==============================================================================
MIT License
Copyright (c) 2022-2026 Gamil Abdullah Al-Sharif & Yahya Abdullah Al-Wazir
==============================================================================
DESCRIPTION:
    CLI integration tests covering sweeps, Ncrit banner sync, geometry modes, and exports.
==============================================================================
"""
import csv
import json
import subprocess
import sys

from pathlib import Path
import pytest


REPO_ROOT = Path(__file__).resolve().parent.parent


def _run_cli_raw(*args: str, timeout: int = 180) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "swiftfoil", *args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


def _run_cli(*args: str, timeout: int = 180) -> subprocess.CompletedProcess:
    proc = _run_cli_raw(*args, timeout=timeout)
    assert proc.returncode == 0, f"CLI failed ({proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    return proc


def test_cli_single_point_positive_and_negative_stall():
    p_pos = _run_cli("-n", "8412", "-a", "11.47", "-r", "3e6")
    assert "IBL+NN" in p_pos.stdout
    assert "Cl:" in p_pos.stdout and "Cd (total):" in p_pos.stdout

    p_neg = _run_cli("-n", "8412", "-a", "-15.0", "-r", "3e6")
    assert "AeroMoE" in p_neg.stdout
    assert "Alpha:        -15.0000 deg" in p_neg.stdout


def test_cli_aseq_high_aoa_and_polar_csv(tmp_path):
    polar_file = tmp_path / "polar_8412.csv"
    proc = _run_cli("-n", "8412", "--aseq", "10", "15", "2.5", "-r", "3e6", "--polar", str(polar_file))
    assert "10.000" in proc.stdout and "12.500" in proc.stdout and "15.000" in proc.stdout
    assert "Solver" in proc.stdout
    assert polar_file.exists()

    with open(polar_file, newline="") as fh:
        rows = [row for row in csv.reader(fh) if row and not row[0].startswith("#")]
    assert len(rows) == 4  # header + 3 data points
    assert "solver" in [c.lower() for c in rows[0]]


def test_cli_combined_multi_sweep_parallel_and_cl_ncrit_sync():
    p_alpha = _run_cli(
        "-n", "8412", "--aseq", "0", "10", "5", "--rseq", "1e6", "3e6", "2e6", "--mseq", "0", "0.4", "0.2", "--cores", "2"
    )
    assert "Executing Multi-Dimensional Sweep (3 Mach x 2 Re x 3 ALPHA = 18 points)" in p_alpha.stdout
    assert "Parallel Multi-Sweep" in p_alpha.stdout
    assert "FAILED TO CONVERGE" not in p_alpha.stdout

    p_cl = _run_cli(
        "-n", "8412",
        "--cseq", "0", "0.5", "0.25",
        "--rseq", "1e6", "3e6", "2e6",
        "--mseq", "0", "0.2", "0.2",
        "-Tu", "0.002", "-ks", "0.0005",
    )
    assert "Ncrit = 4.99 (Tu=0.002, ks=0.0005)" in p_cl.stdout
    assert "Executing Multi-Dimensional Sweep (2 Mach x 2 Re x 3 CL = 12 points)" in p_cl.stdout
    assert "FAILED TO CONVERGE" not in p_cl.stdout
    assert "[NN]" not in p_cl.stdout

    p_cl_par = _run_cli("-n", "8412", "--cseq", "0", "0.5", "0.25", "-r", "1e6", "--cores", "2")
    assert "FAILED TO CONVERGE" not in p_cl_par.stdout


def test_cli_custom_dat_cst_flap_adapt_and_json_export(tmp_path):
    dat_path = REPO_ROOT / "Airfoils" / "NACA0012.dat"
    p_dat = _run_cli("-f", str(dat_path), "-a", "2.0", "-r", "1e6")
    assert "Custom (NACA0012.dat)" in p_dat.stdout

    dist_json = tmp_path / "cst_dist.json"
    p_cst = _run_cli(
        "--cst", "0.18", "0.22", "0.18", "0.12", "-0.18", "-0.22", "-0.18", "-0.12",
        "-a", "2.0", "-r", "1e6", "-e", str(dist_json),
    )
    assert "Solver:" in p_cst.stdout
    assert dist_json.exists()
    data = json.loads(dist_json.read_text())
    assert "globals" in data and "distributions" in data
    assert data["globals"]["Cd"] > 0
    assert len(data["distributions"]["Cp"]) > 50

    p_flap = _run_cli("-n", "0012", "--flap", "0.75", "5.0", "-a", "2.0", "-r", "1e6")
    assert "Ch (Flap):" in p_flap.stdout

    p_adapt = _run_cli("-n", "2412", "-a", "4.0", "-r", "1e6", "--adapt", "1")
    assert "Activating Adaptive Curvature" in p_adapt.stdout
    assert "Solver:" in p_adapt.stdout


def test_cli_aseq_coarse_post_stall_recovery():
    """Coarse 1.0 deg step sweep past negative stall recovers IBL instead of staying locked in AeroMoE."""
    import re

    p = _run_cli("-n", "9412", "--aseq", "-5", "-10", "1", "-r", "1e6")
    ansi_re = re.compile(r"\x1b\[[0-9;]*m")
    by_alpha = {}
    for ln in p.stdout.splitlines():
        clean = ansi_re.sub("", ln)
        if "|" not in clean:
            continue
        parts = [c.strip() for c in clean.split("|")]
        if len(parts) >= 9 and parts[0].lstrip("-").replace(".", "", 1).isdigit():
            by_alpha[round(float(parts[1]), 2)] = (float(parts[2]), float(parts[3]), parts[8])

    assert by_alpha[-6.0][2] == "IBL" and by_alpha[-6.0][1] < 0.016
    assert by_alpha[-8.0][2] == "IBL" and by_alpha[-8.0][1] > 0.065
    assert by_alpha[-9.0][2] == "IBL"
    assert by_alpha[-10.0][2] == "IBL" and abs(by_alpha[-10.0][0] - 0.1407) < 0.005


def test_parallel_sweep_nres_chunking_preserves_xn_and_skips_empty_chunks(monkeypatch):
    """run_parallel_sweep must not slice 64-node 'xn' by sweep point and must align non-empty chunks."""
    import argparse
    import multiprocessing
    import numpy as np
    from swiftfoil import cli

    captured_calls = []

    class FakePool:
        def __init__(self, processes=None):
            self.processes = processes

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def starmap(self, func, pool_args):
            captured_calls.append(list(pool_args))
            out = []
            for chunk, *_rest in pool_args:
                out.append([
                    {
                        "sweep_var": float(v),
                        "alpha": float(v),
                        "cl": 0.1 * float(v),
                        "cd": 0.01,
                        "cm": 0.0,
                        "l_d": 10.0 * float(v),
                        "xt_up": 0.5,
                        "xt_lo": 0.5,
                        "solver": "IBL",
                    }
                    for v in chunk
                ])
            return out

    monkeypatch.setattr(multiprocessing, "Pool", FakePool)

    base_args = argparse.Namespace(
        alpha=None, cl=None, re=1e6, mach=0.0, ncrit=9.0,
        turbulence=0.0, roughness=0.0, xtr=[1.0, 1.0],
        flap=None, adapt=0, cores=4,
    )
    foil_kwargs = {"naca": "0012", "npanel": 80}

    # Test both 70 points (> 64, old IndexError regression) and exact 64 points (len == len(xn))
    for n_pts, lo, hi in [(70, -2.0, 2.0), (64, 1.0, 5.0)]:
        captured_calls.clear()
        sweep_vals = np.linspace(lo, hi, n_pts)
        results = cli.run_parallel_sweep(foil_kwargs, "alpha", sweep_vals, base_args, True, cores=4)
        assert len(results) == n_pts
        assert len(captured_calls) == 1
        pool_args = captured_calls[0]
        assert len(pool_args) >= 1
        for chunk, _, _, _, _, nres_c in pool_args:
            assert nres_c is not None
            assert np.asarray(nres_c["xn"]).shape == (64,)
            assert len(nres_c["CL"]) == len(chunk)
            assert np.allclose(nres_c["target_alphas"], chunk, atol=1e-9)


def test_cli_no_smart_no_amn_and_full_amn_modes():
    """Verify --no-smart (allows AMN), --no-amn (disables AMN), and --full-amn (pure AMN)."""
    from swiftfoil.core import SwiftFoil

    # Python Oper API parity: full_amn & allow_amn
    f_full = SwiftFoil(naca="8412")
    f_full.setoper(alpha=5.0, Re=3e6, Ma=0.0, visc=True)
    f_full.oper.full_amn = True
    f_full.solve()
    assert f_full.glob.conv and f_full.post.solver_source == "AeroMoE"

    f_no_amn = SwiftFoil(naca="8412")
    f_no_amn.setoper(alpha=-15.0, Re=3e6, Ma=0.0, visc=True)
    f_no_amn.oper.allow_amn = False
    f_no_amn.solve()
    assert not f_no_amn.glob.conv and not f_no_amn.post.is_neural_result

    # CLI --no-smart allows AeroMoE_Net (IBL+NN and AeroMoE fallback)
    p_ns_nn = _run_cli("-n", "8412", "-a", "11.47", "-r", "3e6", "--no-smart")
    assert "Solver:       IBL+NN" in p_ns_nn.stdout

    p_ns_amn = _run_cli("-n", "8412", "-a", "-15.0", "-r", "3e6", "--no-smart")
    assert "Solver:       AeroMoE" in p_ns_amn.stdout

    # CLI --no-amn disables AeroMoE_Net everywhere
    p_no_amn = _run_cli_raw("-n", "8412", "-a", "-15.0", "-r", "3e6", "--no-smart", "--no-amn", timeout=120)
    assert p_no_amn.returncode != 0
    assert "AeroMoE" not in p_no_amn.stdout

    # CLI --full-amn computes fast sweeps directly from AeroMoE_Net (alpha and cl)
    p_full_a = _run_cli("-n", "8412", "--aseq", "-4", "4", "4", "-r", "3e6", "--full-amn")
    assert all(tok in p_full_a.stdout for tok in ("-4.000", "0.000", "4.000"))
    assert p_full_a.stdout.count("AeroMoE") >= 3

    p_full_cl = _run_cli("-n", "8412", "--cseq", "0", "1", "0.5", "-r", "3e6", "--full-amn")
    assert all(tok in p_full_cl.stdout for tok in ("0.000", "0.500", "1.000"))
    assert p_full_cl.stdout.count("AeroMoE") >= 3

    # CLI rejects mutually exclusive --no-amn + --full-amn
    p_conflict = _run_cli_raw("-n", "8412", "-a", "5", "-r", "3e6", "--no-amn", "--full-amn", timeout=60)
    assert p_conflict.returncode != 0
    assert "--no-amn and --full-amn" in p_conflict.stderr


def test_cli_extended_solver_and_sweep_controls(tmp_path):
    """Verify --no-amn-fallback, --amn-tier/--amn-variant, --sweep-order, --no-pass2, Newton overrides, --summary, and --json-polar."""
    from swiftfoil.core import SwiftFoil

    # Python Oper API parity: allow_amn_fallback=False blocks pure AeroMoE fallback
    f_strict = SwiftFoil(naca="8412")
    f_strict.setoper(alpha=-15.0, Re=3e6, Ma=0.0, visc=True)
    f_strict.oper.allow_amn = True
    f_strict.oper.allow_amn_fallback = False
    f_strict.solve(smart_step=False)
    assert not f_strict.glob.conv and not f_strict.post.is_neural_result

    # CLI --no-amn-fallback still allows IBL+NN init, but blocks pure AeroMoE fallback
    p_iblnn = _run_cli("-n", "8412", "-a", "11.47", "-r", "3e6", "--no-smart", "--no-amn-fallback")
    assert "Solver:       IBL+NN" in p_iblnn.stdout

    p_no_fb = _run_cli_raw("-n", "8412", "-a", "-15.0", "-r", "3e6", "--no-smart", "--no-amn-fallback", timeout=120)
    assert p_no_fb.returncode != 0
    assert "AeroMoE" not in p_no_fb.stdout

    # --amn-tier and --amn-variant with --full-amn
    p_tier = _run_cli("-n", "2412", "-a", "3.0", "-r", "1e6", "--full-amn", "--amn-tier", "128", "--amn-variant", "best")
    assert "Solver:       AeroMoE" in p_tier.stdout

    # --sweep-order sequential, --no-pass2, --summary, --json-polar
    json_out = tmp_path / "polar_out.json"
    p_seq = _run_cli(
        "-n", "0012", "--aseq", "-2", "4", "2", "-r", "1e6",
        "--sweep-order", "sequential", "--no-pass2", "--summary", "--json-polar", str(json_out),
    )
    pos_m2 = p_seq.stdout.find(" -2.000 |  -2.000 |")
    pos_0 = p_seq.stdout.find("  0.000 |   0.000 |")
    pos_p2 = p_seq.stdout.find("  2.000 |   2.000 |")
    assert 0 <= pos_m2 < pos_0 < pos_p2
    assert "[Summary] Total: 4 | IBL:" in p_seq.stdout
    assert "Failed: 0 | Time:" in p_seq.stdout
    assert json_out.exists()
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload["airfoil"] == "NACA 0012"
    assert payload["count"] == 4 and len(payload["points"]) == 4

    # Newton overrides (--relax, --rtol, --no-gmres, --solver-verb)
    p_newton = _run_cli(
        "-n", "0012", "-a", "4.0", "-r", "1e6",
        "--relax", "0.7", "--rtol", "1e-5", "--no-gmres", "--solver-verb", "0",
    )
    assert "Cl:" in p_newton.stdout

    # Validation errors for invalid/conflicting flags
    for bad_flags, err_tok in [
        (["--no-amn-fallback", "--full-amn"], "--no-amn-fallback and --full-amn"),
        (["--relax", "2.5"], "--relax"),
        (["--rtol", "0"], "--rtol"),
    ]:
        p_bad = _run_cli_raw("-n", "0012", "-a", "2", *bad_flags, timeout=60)
        assert p_bad.returncode != 0
        assert err_tok in p_bad.stderr

    # Help text includes updated solver controls and usage examples
    p_help = _run_cli("--help")
    for tok in (
        "--no-amn-fallback",
        "--amn-tier {128,256,512,ensemble}",
        "(default: 512)",
        "--sweep-order {auto,sequential,center-outward}",
        "--json-polar",
        "--summary",
        "--sensitivities",
        "SOLVER MODES & ATTRIBUTION:",
    ):
        assert tok in p_help.stdout


def test_cli_sensitivities_single_point_cst_and_sweep_warning(tmp_path):
    """Verify --sensitivities prints flow/CST gradients, exports JSON payload, and warns on sweeps."""
    sens_json = tmp_path / "cst_sens.json"
    p_sens = _run_cli(
        "--cst",
        "0.18", "0.22", "0.16", "0.14",
        "-0.18", "-0.12", "-0.10", "-0.05",
        "-a", "4.0",
        "-r", "1e6",
        "--sensitivities",
        "-e", str(sens_json),
    )
    for tok in (
        "COUPLED ADJOINT SENSITIVITIES",
        "d/dAlpha (/deg):",
        "d/dRe:",
        "d/dMach:",
        "Upper dCl/dw:",
        "Lower dCl/dw:",
    ):
        assert tok in p_sens.stdout

    assert sens_json.exists()
    data = json.loads(sens_json.read_text(encoding="utf-8"))
    assert "sensitivities" in data
    sens = data["sensitivities"]
    assert sens["viscous"] is True
    assert set(sens["alpha"].keys()) >= {"cl", "cd", "cm", "l_d"}
    assert len(sens["cst_u"]["cl"]) == 4 and len(sens["cst_l"]["cl"]) == 4

    p_swp = _run_cli("-n", "0012", "--aseq", "0", "2", "2", "-r", "1e6", "--sensitivities")
    assert "[!] --sensitivities is currently supported for single-point analysis (-a / -c) only." in p_swp.stdout


