"""CLI integration tests covering sweeps, Ncrit banner sync, geometry modes, and exports."""

import csv
import json
import subprocess
import sys

from pathlib import Path
import pytest


REPO_ROOT = Path(__file__).resolve().parent.parent


def _run_cli(*args: str, timeout: int = 180) -> subprocess.CompletedProcess:
    proc = subprocess.run(
        [sys.executable, "-m", "swiftfoil", *args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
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
