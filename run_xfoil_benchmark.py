"""
==============================================================================
FILE: run_xfoil_benchmark.py
PROJECT: SwiftFoil — High-Performance Coupled Aerodynamic Solver
DEVELOPER: Gamil Abdullah Al-Sharif & Yahya Abdullah Al-Wazir
DEPARTMENT: Mechanical Engineering, Sana'a, Yemen
CONTACT: mely104haja@gmail.com
==============================================================================
MIT License
Copyright (c) 2022-2026 Gamil Abdullah Al-Sharif & Yahya Abdullah Al-Wazir
==============================================================================
DESCRIPTION:
    Comprehensive wide-parameter benchmark comparing XFOIL 6.99 (xfoil.exe) vs
    SwiftFoil across airfoil families, Reynolds/Mach sweeps, transition modes,
    target-Cl mode, inviscid parity, and nodal boundary-layer distributions.
==============================================================================
"""

from __future__ import annotations

import json
import math
import os
import platform
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

from swiftfoil.cli import _preseed_neural_polar, _solve_sweep_point
from swiftfoil.core import SwiftFoil, compute_effective_ncrit
from swiftfoil.geometry import analyze_geometry


REPO_ROOT = Path(__file__).resolve().parent
XFOIL_EXE = (
    str(REPO_ROOT / "xfoil.exe")
    if (REPO_ROOT / "xfoil.exe").exists()
    else (shutil.which("xfoil") or "xfoil")
)
PLOTS_DIR = REPO_ROOT / "comparison_plots"
DOCS_REPORT_PATH = REPO_ROOT / "docs" / "XFOIL_COMPARISON.md"
ROOT_REPORT_PATH = REPO_ROOT / "XFOIL_COMPARISON.md"
REPORT_PATH = DOCS_REPORT_PATH
RESULTS_JSON = REPO_ROOT / "xfoil_benchmark_results.json"


def load_dat_coords(filepath: Path) -> np.ndarray:
    coords = []
    for ln in filepath.read_text(encoding="utf-8", errors="replace").splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        if len(parts) >= 2:
            try:
                coords.append([float(parts[0]), float(parts[1])])
            except ValueError:
                continue
    return np.array(coords, dtype=np.float64).T


def make_foil_instance(spec: Dict[str, Any], npanel: int = 160) -> SwiftFoil:
    if spec.get("naca"):
        M = SwiftFoil(naca=spec["naca"], npanel=npanel)
    elif spec.get("dat"):
        coords = load_dat_coords(REPO_ROOT / "Airfoils" / spec["dat"])
        M = SwiftFoil(coords=coords, npanel=npanel)
        M.geom.name = spec["label"]
    elif spec.get("cst_u") is not None:
        M = SwiftFoil(cst_u=spec["cst_u"], cst_l=spec["cst_l"], npanel=npanel)
        M.geom.name = spec["label"]
    else:
        raise ValueError(f"Unknown airfoil spec: {spec}")

    if spec.get("flap"):
        xh, defl = spec["flap"]
        M.geom_flap(np.array([float(xh), 0.0]), float(defl))
        M.geom.name = spec["label"]
    return M


def _to_ccw_coords(panel_x: np.ndarray) -> np.ndarray:
    x, y = panel_x[0, :], panel_x[1, :]
    area2 = float(np.sum(x[:-1] * y[1:] - x[1:] * y[:-1]))
    return panel_x[:, ::-1] if area2 < 0.0 else panel_x


def run_xfoil_polar(
    label: str,
    panel_x: np.ndarray,
    targets: Sequence[float],
    *,
    Re: float = 1e6,
    Mach: float = 0.0,
    Ncrit: float = 9.0,
    xtr_up: float = 1.0,
    xtr_lo: float = 1.0,
    viscous: bool = True,
    mode: str = "alpha",
    dump_alpha: Optional[float] = None,
    timeout: float = 30.0,
) -> Tuple[Dict[float, Dict[str, Any]], float, Optional[Dict[str, Any]]]:
    """Run xfoil.exe in a clean temp directory with PACC accumulation."""
    tmp_dir = tempfile.mkdtemp(prefix="sf_xf_")
    profile_data: Optional[Dict[str, Any]] = None
    out_map: Dict[float, Dict[str, Any]] = {}
    t0 = time.perf_counter()

    try:
        ccw = _to_ccw_coords(panel_x)
        af_path = os.path.join(tmp_dir, "af.dat")
        with open(af_path, "w") as fh:
            fh.write(f"{label}\n")
            for i in range(ccw.shape[1]):
                fh.write(f"{ccw[0, i]:.7f} {ccw[1, i]:.7f}\n")

        cmds = [
            "PLOP",
            "G",
            "",
            "LOAD af.dat",
            f"PPAR",
            "N 160",
            "",
            "",
            "PANE",
            "OPER",
        ]
        if viscous:
            cmds.extend([
                f"VISC {Re:.6e}",
                f"MACH {Mach:.4f}",
                "ITER 300",
                "VPAR",
                f"N {Ncrit:.4f}",
                f"XTR {xtr_up:.4f} {xtr_lo:.4f}",
                "",
            ])
        else:
            if Mach > 0.0:
                cmds.append(f"MACH {Mach:.4f}")
            cmds.append("ITER 200")

        cmds.extend(["PACC", "pol.tmp", ""])

        def _is_uniform(seq: List[float]) -> Optional[float]:
            if len(seq) < 3 or dump_alpha is not None:
                return None
            diffs = np.diff(np.asarray(seq, dtype=float))
            if np.max(np.abs(diffs - diffs[0])) < 1e-4:
                return float(diffs[0])
            return None

        t_list = [round(float(v), 4) for v in targets]
        if mode == "cl":
            pos_t = sorted(v for v in t_list if v >= 0.0)
            neg_t = sorted((v for v in t_list if v < 0.0), reverse=True)
            step_p = _is_uniform(pos_t)
            if step_p is not None:
                cmds.append(f"CSEQ {pos_t[0]:.4f} {pos_t[-1]:.4f} {step_p:.4f}")
            else:
                for v in pos_t:
                    cmds.append(f"CL {v:.4f}")
            if neg_t:
                cmds.append("INIT")
                for v in neg_t:
                    cmds.append(f"CL {v:.4f}")
        else:
            pos_t = sorted(v for v in t_list if v >= 0.0)
            neg_t = sorted((v for v in t_list if v < 0.0), reverse=True)
            if pos_t:
                step_p = _is_uniform(pos_t)
                if step_p is not None:
                    cmds.append(f"ASEQ {pos_t[0]:.4f} {pos_t[-1]:.4f} {step_p:.4f}")
                else:
                    for v in pos_t:
                        cmds.append(f"ALFA {v:.4f}")
                        if dump_alpha is not None and abs(v - dump_alpha) < 1e-3:
                            cmds.extend(["DUMP dump.tmp", "CPWR cpwr.tmp"])
            if neg_t:
                cmds.append("INIT")
                # Start from 0.0 anchor if 0 wasn't just solved or step uniformly down from 0
                step_n = _is_uniform([0.0] + neg_t)
                if step_n is not None and 0.0 in t_list:
                    cmds.append(f"ASEQ 0.0000 {neg_t[-1]:.4f} {step_n:.4f}")
                else:
                    if 0.0 in t_list:
                        cmds.append("ALFA 0.0000")
                    for v in neg_t:
                        cmds.append(f"ALFA {v:.4f}")
                        if dump_alpha is not None and abs(v - dump_alpha) < 1e-3:
                            cmds.extend(["DUMP dump.tmp", "CPWR cpwr.tmp"])

        cmds.extend(["PACC", "", "QUIT"])

        proc = subprocess.Popen(
            [XFOIL_EXE],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            cwd=tmp_dir,
            creationflags=subprocess.CREATE_NO_WINDOW if platform.system() == "Windows" else 0,
        )
        try:
            proc.communicate(input="\n".join(cmds) + "\n", timeout=timeout)
        except subprocess.TimeoutExpired:
            if platform.system() == "Windows":
                subprocess.call(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            else:
                proc.kill()
            proc.wait(timeout=3)

        pol_file = os.path.join(tmp_dir, "pol.tmp")
        if os.path.exists(pol_file):
            for ln in open(pol_file, "r", encoding="utf-8", errors="replace"):
                parts = ln.split()
                if len(parts) == 7:
                    try:
                        vals = [float(p) for p in parts]
                    except ValueError:
                        continue
                    a_v, cl_v, cd_v, cdp_v, cm_v, xtu_v, xtl_v = vals
                    if viscous and (cd_v <= 1e-5 or any(math.isnan(x) for x in vals)):
                        continue
                    key = round(cl_v, 4) if mode == "cl" else round(a_v, 4)
                    # Match closest requested target within tolerance
                    tol = 5e-3 if mode == "cl" else 2e-2
                    matched = min(t_list, key=lambda t: abs(t - key), default=None)
                    if matched is not None and abs(matched - key) <= tol:
                        out_map[matched] = {
                            "alpha": a_v,
                            "cl": cl_v,
                            "cd": cd_v,
                            "cdp": cdp_v,
                            "cdf": max(0.0, cd_v - cdp_v) if viscous else 0.0,
                            "cm": cm_v,
                            "l_d": cl_v / cd_v if (viscous and cd_v > 0) else 0.0,
                            "xt_up": xtu_v,
                            "xt_lo": xtl_v,
                        }

        if dump_alpha is not None:
            dump_p = os.path.join(tmp_dir, "dump.tmp")
            cp_p = os.path.join(tmp_dir, "cpwr.tmp")
            if os.path.exists(dump_p) and os.path.exists(cp_p):
                profile_data = _parse_xfoil_profiles(dump_p, cp_p)
    finally:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return out_map, elapsed_ms, profile_data


def _parse_xfoil_profiles(dump_path: str, cp_path: str) -> Dict[str, Any]:
    cp_rows = []
    for ln in open(cp_path, "r", encoding="utf-8", errors="replace"):
        if ln.strip().startswith("#"):
            continue
        parts = ln.split()
        if len(parts) == 3:
            try:
                cp_rows.append([float(v) for v in parts])
            except ValueError:
                pass
    cp_arr = np.array(cp_rows, dtype=np.float64)
    n_foil = len(cp_arr)

    dump_rows = []
    for ln in open(dump_path, "r", encoding="utf-8", errors="replace"):
        if ln.strip().startswith("#"):
            continue
        parts = ln.split()
        if len(parts) >= 8:
            try:
                dump_rows.append([float(v) for v in parts[:8]])
            except ValueError:
                pass
    d_arr = np.array(dump_rows[:n_foil], dtype=np.float64)
    x = d_arr[:, 1]
    le_idx = int(np.argmin(x))

    # XFOIL dump follows CCW: TE upper -> LE -> TE lower
    up_slice = slice(le_idx, None, -1)
    lo_slice = slice(le_idx, n_foil)
    # Reverse up_slice manually for positive LE -> TE ordering
    up_idx = np.arange(le_idx, -1, -1)
    lo_idx = np.arange(le_idx, n_foil)

    return {
        "x_up": d_arr[up_idx, 1].tolist(),
        "cp_up": cp_arr[up_idx, 2].tolist(),
        "ue_up": np.abs(d_arr[up_idx, 3]).tolist(),
        "ds_up": d_arr[up_idx, 4].tolist(),
        "th_up": d_arr[up_idx, 5].tolist(),
        "cf_up": d_arr[up_idx, 6].tolist(),
        "hk_up": d_arr[up_idx, 7].tolist(),
        "x_lo": d_arr[lo_idx, 1].tolist(),
        "cp_lo": cp_arr[lo_idx, 2].tolist(),
        "ue_lo": np.abs(d_arr[lo_idx, 3]).tolist(),
        "ds_lo": d_arr[lo_idx, 4].tolist(),
        "th_lo": d_arr[lo_idx, 5].tolist(),
        "cf_lo": d_arr[lo_idx, 6].tolist(),
        "hk_lo": d_arr[lo_idx, 7].tolist(),
    }


def _dummy_args(ncrit: float, xtr_up: float, xtr_lo: float, Tu: float, ks: float):
    class _Args:
        pass
    a = _Args()
    a.ncrit = ncrit
    a.xtr = [xtr_up, xtr_lo]
    a.turbulence = Tu
    a.roughness = ks
    return a


def run_swiftfoil_polar(
    spec: Dict[str, Any],
    targets: Sequence[float],
    *,
    Re: float = 1e6,
    Mach: float = 0.0,
    Ncrit: float = 9.0,
    Tu: float = 0.0,
    ks: float = 0.0,
    xtr_up: float = 1.0,
    xtr_lo: float = 1.0,
    viscous: bool = True,
    mode: str = "alpha",
    dump_alpha: Optional[float] = None,
) -> Tuple[Dict[float, Dict[str, Any]], float, Optional[Dict[str, Any]], SwiftFoil]:
    """Run SwiftFoil with CLI-parity outward BL continuation + neural fallback tracking."""
    t_list = [round(float(v), 4) for v in targets]
    if mode == "cl":
        branches = [
            sorted(v for v in t_list if v >= 0.0),
            sorted((v for v in t_list if v < 0.0), reverse=True),
        ]
    else:
        branches = [
            sorted(v for v in t_list if v >= 0.0),
            sorted((v for v in t_list if v < 0.0), reverse=True),
        ]

    t0 = time.perf_counter()
    M = make_foil_instance(spec, npanel=160)
    M.param.verb = 0
    M.param.doplot = False
    M.param.niglob = 150
    M.param.ncrit = Ncrit
    M.param.Tu = Tu
    M.param.ks = ks
    M.param.xtr_upper = xtr_up
    M.param.xtr_lower = xtr_lo
    eff_ncrit = compute_effective_ncrit(Ncrit, Tu, ks)

    out_map: Dict[float, Dict[str, Any]] = {}
    profile_data: Optional[Dict[str, Any]] = None
    dummy_ns = _dummy_args(eff_ncrit, xtr_up, xtr_lo, 0.0, 0.0)

    for branch in branches:
        if not branch:
            continue
        b_arr = np.asarray(branch, dtype=float)
        nres = _preseed_neural_polar(M, b_arr, mode, Re, Mach, dummy_ns) if viscous else None
        prev_physics_conv = False

        for i, val in enumerate(branch):
            run_a = float(val) if mode == "alpha" else None
            run_c = float(val) if mode == "cl" else None
            res, prev_physics_conv = _solve_sweep_point(
                M,
                val=float(val),
                sweep_mode=mode,
                run_a=run_a,
                run_c=run_c,
                run_r=float(Re),
                run_m=float(Mach),
                visc_flag=viscous,
                nres=nres,
                idx=i,
                prev_physics=prev_physics_conv,
                no_smart=False,
            )
            if res is None:
                continue

            is_neural = res.get("solver") == "AeroMoE"
            is_valid = not is_neural
            if is_valid and mode == "alpha" and abs(float(res["alpha"]) - (0.001 if val == 0.0 else val)) > 0.1:
                is_valid = False
                prev_physics_conv = False
                continue
            if is_valid and mode == "cl" and abs(float(res["cl"]) - (0.0001 if val == 0.0 else val)) > 0.01:
                is_valid = False
                prev_physics_conv = False
                continue

            cd_v = float(res["cd"])
            cl_v = float(res["cl"])
            out_map[val] = {
                "alpha": float(res["alpha"]),
                "cl": cl_v,
                "cd": cd_v,
                "cdp": float(res.get("cdp", cd_v)),
                "cdf": float(res.get("cdf", 0.0)),
                "cm": float(res["cm"]),
                "l_d": float(cl_v / cd_v) if (viscous and cd_v > 0) else 0.0,
                "xt_up": float(res.get("xt_up", 0.0)),
                "xt_lo": float(res.get("xt_lo", 0.0)),
                "solver": str(res["solver"]),
                "is_neural": is_neural,
            }
            if dump_alpha is not None and abs(val - dump_alpha) < 1e-3 and not is_neural and viscous:
                up_i = list(M.vsol.Is[1])
                lo_i = list(M.vsol.Is[0])
                vinf = M.param.Vinf if M.param.Vinf > 0 else 1.0
                profile_data = {
                    "x_up": M.foil.x[0, up_i].tolist(),
                    "cp_up": M.post.cp[up_i].tolist(),
                    "ue_up": (M.post.ue[up_i] / vinf).tolist(),
                    "ds_up": M.post.ds[up_i].tolist(),
                    "th_up": M.post.th[up_i].tolist(),
                    "cf_up": M.post.cf[up_i].tolist(),
                    "hk_up": M.post.Hk[up_i].tolist(),
                    "x_lo": M.foil.x[0, lo_i].tolist(),
                    "cp_lo": M.post.cp[lo_i].tolist(),
                    "ue_lo": (M.post.ue[lo_i] / vinf).tolist(),
                    "ds_lo": M.post.ds[lo_i].tolist(),
                    "th_lo": M.post.th[lo_i].tolist(),
                    "cf_lo": M.post.cf[lo_i].tolist(),
                    "hk_lo": M.post.Hk[lo_i].tolist(),
                }

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return out_map, elapsed_ms, profile_data, M


def compute_stats(
    targets: Sequence[float],
    sf_map: Dict[float, dict],
    xf_map: Dict[float, dict],
    *,
    mode: str = "alpha",
) -> Dict[str, Any]:
    t_list = [round(float(v), 4) for v in targets]
    n_req = len(t_list)
    xf_conv = sum(1 for t in t_list if t in xf_map)
    sf_phys = sum(1 for t in t_list if t in sf_map and not sf_map[t].get("is_neural", False))
    sf_total = sum(1 for t in t_list if t in sf_map)

    paired_phys = [t for t in t_list if t in xf_map and t in sf_map and not sf_map[t].get("is_neural", False)]
    paired_all = [t for t in t_list if t in xf_map and t in sf_map]

    def _solver_counts(keys: List[float]) -> Dict[str, int]:
        counts = {"IBL": 0, "IBL+NN": 0, "AeroMoE": 0, "other": 0}
        for k in keys:
            s = str(sf_map[k].get("solver", ""))
            if s == "IBL":
                counts["IBL"] += 1
            elif s == "IBL+NN":
                counts["IBL+NN"] += 1
            elif s == "AeroMoE" or sf_map[k].get("is_neural", False):
                counts["AeroMoE"] += 1
            else:
                counts["other"] += 1
        return counts

    def _err_block(keys: List[float]) -> Dict[str, Any]:
        if not keys:
            return {
                "n": 0,
                "mae_cl": None, "rmse_cl": None,
                "mae_cd_cnt": None, "rmse_cd_cnt": None,
                "mae_cm": None, "rmse_cm": None,
                "mae_xtu": None, "rmse_xtu": None,
                "mae_xtl": None, "rmse_xtl": None,
                "mae_alpha": None, "rmse_alpha": None,
            }
        cl_err = np.asarray([sf_map[k]["cl"] - xf_map[k]["cl"] for k in keys], dtype=float)
        cd_cnt = np.asarray([(sf_map[k]["cd"] - xf_map[k]["cd"]) * 1e4 for k in keys], dtype=float)
        cm_err = np.asarray([sf_map[k]["cm"] - xf_map[k]["cm"] for k in keys], dtype=float)
        xtu_err = np.asarray([sf_map[k]["xt_up"] - xf_map[k]["xt_up"] for k in keys], dtype=float)
        xtl_err = np.asarray([sf_map[k]["xt_lo"] - xf_map[k]["xt_lo"] for k in keys], dtype=float)
        a_err = np.asarray([sf_map[k]["alpha"] - xf_map[k]["alpha"] for k in keys], dtype=float)
        return {
            "n": len(keys),
            "mae_cl": float(np.mean(np.abs(cl_err))),
            "rmse_cl": float(np.sqrt(np.mean(cl_err ** 2))),
            "mae_cd_cnt": float(np.mean(np.abs(cd_cnt))),
            "rmse_cd_cnt": float(np.sqrt(np.mean(cd_cnt ** 2))),
            "mae_cm": float(np.mean(np.abs(cm_err))),
            "rmse_cm": float(np.sqrt(np.mean(cm_err ** 2))),
            "mae_xtu": float(np.mean(np.abs(xtu_err))),
            "rmse_xtu": float(np.sqrt(np.mean(xtu_err ** 2))),
            "mae_xtl": float(np.mean(np.abs(xtl_err))),
            "rmse_xtl": float(np.sqrt(np.mean(xtl_err ** 2))),
            "mae_alpha": float(np.mean(np.abs(a_err))),
            "rmse_alpha": float(np.sqrt(np.mean(a_err ** 2))),
        }

    sf_all_keys = [t for t in t_list if t in sf_map]
    return {
        "n_req": n_req,
        "xf_conv": xf_conv,
        "sf_phys_conv": sf_phys,
        "sf_total_conv": sf_total,
        "solver_counts": _solver_counts(sf_all_keys),
        "phys": _err_block(paired_phys),
        "all": _err_block(paired_all),
    }


def warmup_swiftfoil():
    M = SwiftFoil(naca="0012", npanel=80)
    M.param.verb = 0
    M.param.niglob = 5
    M.setoper(alpha=2.0, Re=1e6, Ma=0.0, visc=False)
    M.solve(smart_step=False)
    M.setoper(alpha=2.0, Re=1e6, Ma=0.0, visc=True)
    M.solve(smart_step=False)
    M.setoper(alpha=6.0, Re=1e6, Ma=0.0, visc=True)
    M.solve(smart_step=False)


def run_suite_d() -> Dict[str, Any]:
    """Run Suite D: Transition Parameters (Ncrit, Forced Trip Xtr, -Tu & -ks)."""
    alphas_d = [-2, 0, 2, 4, 6, 8, 10, 12]
    d_cases = [
        {"id": "ncrit_3", "label": "Ncrit = 3.0 (High Turb)", "Ncrit": 3.0, "Tu": 0.0, "ks": 0.0, "xtr": (1.0, 1.0)},
        {"id": "ncrit_9", "label": "Ncrit = 9.0 (Baseline)", "Ncrit": 9.0, "Tu": 0.0, "ks": 0.0, "xtr": (1.0, 1.0)},
        {"id": "ncrit_12", "label": "Ncrit = 12.0 (Low Turb)", "Ncrit": 12.0, "Tu": 0.0, "ks": 0.0, "xtr": (1.0, 1.0)},
        {"id": "trip_30", "label": "Forced Trip Xtr=(0.30, 0.30)", "Ncrit": 9.0, "Tu": 0.0, "ks": 0.0, "xtr": (0.30, 0.30)},
        {"id": "trip_asym", "label": "Asymmetric Trip Xtr=(0.05, 0.50)", "Ncrit": 9.0, "Tu": 0.0, "ks": 0.0, "xtr": (0.05, 0.50)},
        {"id": "tu_ks_sync", "label": "Env -Tu 0.002 -ks 0.0005 (N_eff=4.985)", "Ncrit": 9.0, "Tu": 0.002, "ks": 0.0005, "xtr": (1.0, 1.0)},
    ]
    spec_2412 = {"label": "NACA 2412", "naca": "2412"}
    suite_d: Dict[str, Any] = {}
    for dc in d_cases:
        print(f"[Suite D] {dc['label']}...")
        sf_map, sf_ms, _, f_obj = run_swiftfoil_polar(
            spec_2412, alphas_d, Re=1e6, Mach=0.0,
            Ncrit=dc["Ncrit"], Tu=dc["Tu"], ks=dc["ks"], xtr_up=dc["xtr"][0], xtr_lo=dc["xtr"][1],
        )
        eff_n = compute_effective_ncrit(dc["Ncrit"], dc["Tu"], dc["ks"])
        xf_map, xf_ms, _ = run_xfoil_polar(
            spec_2412["label"], f_obj.foil.x, alphas_d, Re=1e6, Mach=0.0,
            Ncrit=eff_n, xtr_up=dc["xtr"][0], xtr_lo=dc["xtr"][1],
        )
        suite_d[dc["id"]] = {
            "label": dc["label"], "eff_ncrit": eff_n, "xtr": dc["xtr"], "alphas": alphas_d,
            "sf": sf_map, "xf": xf_map, "sf_ms": sf_ms, "xf_ms": xf_ms,
            "stats": compute_stats(alphas_d, sf_map, xf_map),
        }
    return suite_d


def _restore_float_keys(results: Dict[str, Any]) -> Dict[str, Any]:
    for e in results["suite_a"].values():
        e["sf"] = {float(k): v for k, v in e["sf"].items()}
        e["xf"] = {float(k): v for k, v in e["xf"].items()}
    for fid in ("naca2412", "naca8412"):
        for e in results["suite_b"][fid].values():
            e["sf"] = {float(k): v for k, v in e["sf"].items()}
            e["xf"] = {float(k): v for k, v in e["xf"].items()}
        for e in results["suite_c"][fid].values():
            e["sf"] = {float(k): v for k, v in e["sf"].items()}
            e["xf"] = {float(k): v for k, v in e["xf"].items()}
    for e in results["suite_d"].values():
        e["sf"] = {float(k): v for k, v in e["sf"].items()}
        e["xf"] = {float(k): v for k, v in e["xf"].items()}
    for grp in (results["suite_e"]["cl_mode"], results["suite_e"]["inviscid"]):
        for e in grp.values():
            e["sf"] = {float(k): v for k, v in e["sf"].items()}
            e["xf"] = {float(k): v for k, v in e["xf"].items()}
    return results


def _collect_metadata() -> Dict[str, Any]:
    """Collect reproducible run metadata without leaking user-specific filesystem paths."""
    import datetime as _dt
    import numba as _numba
    import scipy as _scipy
    import swiftfoil as _sf
    from swiftfoil.neural_init import is_aeromoe_available

    git_commit = "unknown"
    try:
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip() or "unknown"
    except Exception:
        pass

    return {
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "git_commit": git_commit,
        "swiftfoil_version": str(getattr(_sf, "__version__", "1.0.0")),
        "python_version": platform.python_version(),
        "os_platform": platform.platform(),
        "numpy_version": np.__version__,
        "scipy_version": _scipy.__version__,
        "numba_version": _numba.__version__,
        "matplotlib_version": matplotlib.__version__,
        "xfoil_version": "6.99",
        "xfoil_binary": Path(XFOIL_EXE).name,
        "aeromoe_available": bool(is_aeromoe_available()),
        "solver_mode": "hybrid (default: allow_amn=True, no_smart=False, AeroMoE_Net preseed/fallback when available)",
        "npanel": 160,
    }


def run_all_benchmarks() -> Dict[str, Any]:
    warmup_swiftfoil()
    data: Dict[str, Any] = {
        "metadata": _collect_metadata(),
        "suite_a": {},
        "suite_b": {},
        "suite_c": {},
        "suite_d": {},
        "suite_e": {},
        "suite_f": {},
    }

    # ------------------------------------------------------------------
    # SUITE A: 10 Diverse Airfoil Families (Re=1e6, Mach=0.0, Ncrit=9)
    # ------------------------------------------------------------------
    alphas_dense = list(range(-14, 19, 1))
    alphas_wide = list(range(-12, 17, 2))
    suite_a_specs = [
        {"id": "naca0012", "label": "NACA 0012", "category": "Symmetric NACA", "naca": "0012", "alphas": alphas_dense},
        {"id": "naca2412", "label": "NACA 2412", "category": "Standard GA NACA", "naca": "2412", "alphas": alphas_dense},
        {"id": "naca4412", "label": "NACA 4412", "category": "Moderate Camber NACA", "naca": "4412", "alphas": alphas_dense},
        {"id": "naca8412", "label": "NACA 8412", "category": "High-Camber NACA (8%)", "naca": "8412", "alphas": alphas_dense},
        {"id": "naca23012", "label": "NACA 23012", "category": "5-Digit NACA", "naca": "23012", "alphas": alphas_wide},
        {"id": "e387", "label": "Eppler 387", "category": "Laminar / Sailplane (.dat)", "dat": "e387.dat", "alphas": alphas_wide},
        {"id": "clarky", "label": "Clark-Y", "category": "Flat-Bottom Classic (.dat)", "dat": "clarky.dat", "alphas": alphas_wide},
        {"id": "sd7037", "label": "SD7037", "category": "Low-Re High-Lift (.dat)", "dat": "sd7037.dat", "alphas": alphas_wide},
        {
            "id": "cst_airfoil",
            "label": "CST Custom",
            "category": "8-Weight CST Parameterized",
            "cst_u": [0.18, 0.22, 0.18, 0.12],
            "cst_l": [-0.18, -0.22, -0.18, -0.12],
            "alphas": alphas_wide,
        },
        {
            "id": "naca0012_flap",
            "label": "NACA 0012 + Flap (0.75c, 5 deg)",
            "category": "TE Flap Deflection",
            "naca": "0012",
            "flap": (0.75, 5.0),
            "alphas": alphas_wide,
        },
    ]

    for spec in suite_a_specs:
        print(f"[Suite A] {spec['label']}...")
        sf_map, sf_ms, _, foil_obj = run_swiftfoil_polar(spec, spec["alphas"], Re=1e6, Mach=0.0, Ncrit=9.0)
        geo = analyze_geometry(foil_obj)
        xf_map, xf_ms, _ = run_xfoil_polar(spec["label"], foil_obj.foil.x, spec["alphas"], Re=1e6, Mach=0.0, Ncrit=9.0)
        stats = compute_stats(spec["alphas"], sf_map, xf_map)
        data["suite_a"][spec["id"]] = {
            "label": spec["label"],
            "category": spec["category"],
            "geo": {k: float(v) for k, v in geo.items()},
            "alphas": spec["alphas"],
            "sf": sf_map,
            "xf": xf_map,
            "sf_ms": sf_ms,
            "xf_ms": xf_ms,
            "stats": stats,
        }

    # ------------------------------------------------------------------
    # SUITE B: Reynolds Number Sweep + Zero-Lift Cl=0.0 across Re
    # ------------------------------------------------------------------
    re_list = [1e5, 2e5, 5e5, 1e6, 3e6, 6e6]
    alphas_b_2412 = [-4, -2, 0, 2, 4, 6, 8, 10, 12]
    alphas_b_8412 = [-6, -4, -2, 0, 2, 4, 6, 8, 10]
    data["suite_b"] = {"naca2412": {}, "naca8412": {}, "cl_zero": {}}

    for fid, naca_c, a_b in [("naca2412", "2412", alphas_b_2412), ("naca8412", "8412", alphas_b_8412)]:
        for re_v in re_list:
            print(f"[Suite B] {fid} Re={re_v:.1e}...")
            spec = {"label": f"NACA {naca_c}", "naca": naca_c}
            sf_map, sf_ms, _, f_obj = run_swiftfoil_polar(spec, a_b, Re=re_v, Mach=0.0, Ncrit=9.0)
            xf_map, xf_ms, _ = run_xfoil_polar(spec["label"], f_obj.foil.x, a_b, Re=re_v, Mach=0.0, Ncrit=9.0)
            data["suite_b"][fid][f"{re_v:.0e}"] = {
                "Re": re_v,
                "alphas": a_b,
                "sf": sf_map,
                "xf": xf_map,
                "sf_ms": sf_ms,
                "xf_ms": xf_ms,
                "stats": compute_stats(a_b, sf_map, xf_map),
            }

    for naca_c in ["0012", "2412", "4412", "8412"]:
        data["suite_b"]["cl_zero"][naca_c] = {}
        for re_v in [2e5, 5e5, 1e6, 3e6]:
            for ma_v in [0.0, 0.2, 0.4]:
                spec = {"label": f"NACA {naca_c}", "naca": naca_c}
                sf_map, sf_ms, _, f_obj = run_swiftfoil_polar(spec, [0.0], Re=re_v, Mach=ma_v, Ncrit=9.0, mode="cl")
                xf_map, xf_ms, _ = run_xfoil_polar(spec["label"], f_obj.foil.x, [0.0], Re=re_v, Mach=ma_v, Ncrit=9.0, mode="cl")
                data["suite_b"]["cl_zero"][naca_c][f"{re_v:.0e}_M{ma_v:.1f}"] = {
                    "Re": re_v, "Mach": ma_v,
                    "sf": sf_map.get(0.0), "xf": xf_map.get(0.0),
                    "sf_ms": sf_ms, "xf_ms": xf_ms,
                }

    # ------------------------------------------------------------------
    # SUITE C: Mach Compressibility Sweep (Re=3e6)
    # ------------------------------------------------------------------
    mach_list = [0.0, 0.2, 0.4, 0.6]
    alphas_c_2412 = [-4, 0, 2, 4, 6, 8, 10]
    alphas_c_8412 = [-6, -2, 0, 2, 4, 6, 8]
    data["suite_c"] = {"naca2412": {}, "naca8412": {}}
    for fid, naca_c, a_c in [("naca2412", "2412", alphas_c_2412), ("naca8412", "8412", alphas_c_8412)]:
        for ma_v in mach_list:
            print(f"[Suite C] {fid} Mach={ma_v:.1f}...")
            spec = {"label": f"NACA {naca_c}", "naca": naca_c}
            sf_map, sf_ms, _, f_obj = run_swiftfoil_polar(spec, a_c, Re=3e6, Mach=ma_v, Ncrit=9.0)
            xf_map, xf_ms, _ = run_xfoil_polar(spec["label"], f_obj.foil.x, a_c, Re=3e6, Mach=ma_v, Ncrit=9.0)
            data["suite_c"][fid][f"{ma_v:.1f}"] = {
                "Mach": ma_v, "alphas": a_c, "sf": sf_map, "xf": xf_map,
                "sf_ms": sf_ms, "xf_ms": xf_ms, "stats": compute_stats(a_c, sf_map, xf_map),
            }

    # ------------------------------------------------------------------
    # SUITE D: Transition Parameters (Ncrit, Forced Trip Xtr, -Tu & -ks)
    # ------------------------------------------------------------------
    data["suite_d"] = run_suite_d()

    # ------------------------------------------------------------------
    # SUITE E: Target-Cl Sweep (CL mode) & Inviscid Mode
    # ------------------------------------------------------------------
    cl_vals = [0.0, 0.25, 0.50, 0.75, 1.00, 1.25]
    data["suite_e"] = {"cl_mode": {}, "inviscid": {}}
    for fid, naca_c in [("naca8412", "8412"), ("naca2412", "2412")]:
        print(f"[Suite E CL] {fid}...")
        spec = {"label": f"NACA {naca_c}", "naca": naca_c}
        sf_map, sf_ms, _, f_obj = run_swiftfoil_polar(spec, cl_vals, Re=1e6, Mach=0.2, Ncrit=9.0, mode="cl")
        xf_map, xf_ms, _ = run_xfoil_polar(spec["label"], f_obj.foil.x, cl_vals, Re=1e6, Mach=0.2, Ncrit=9.0, mode="cl")
        data["suite_e"]["cl_mode"][fid] = {
            "targets": cl_vals, "sf": sf_map, "xf": xf_map, "sf_ms": sf_ms, "xf_ms": xf_ms,
            "stats": compute_stats(cl_vals, sf_map, xf_map, mode="cl"),
        }

    alphas_inv = [-8, -4, 0, 2, 4, 6, 8, 10, 12]
    for fid, naca_c in [("naca0012", "0012"), ("naca2412", "2412")]:
        print(f"[Suite E Inviscid] {fid}...")
        spec = {"label": f"NACA {naca_c}", "naca": naca_c}
        sf_map, sf_ms, _, f_obj = run_swiftfoil_polar(spec, alphas_inv, Re=0.0, Mach=0.0, viscous=False)
        xf_map, xf_ms, _ = run_xfoil_polar(spec["label"], f_obj.foil.x, alphas_inv, Re=0.0, Mach=0.0, viscous=False)
        data["suite_e"]["inviscid"][fid] = {
            "alphas": alphas_inv, "sf": sf_map, "xf": xf_map, "sf_ms": sf_ms, "xf_ms": xf_ms,
            "stats": compute_stats(alphas_inv, sf_map, xf_map),
        }

    # ------------------------------------------------------------------
    # SUITE F: Nodal Cp & BL Profile Comparisons (DUMP + CPWR)
    # ------------------------------------------------------------------
    f_specs = [
        {"id": "naca2412_a4_m02", "label": "NACA 2412 (alpha=4, Re=1e6, M=0.2)", "naca": "2412", "alpha": 4.0, "Re": 1e6, "Mach": 0.2},
        {"id": "e387_a6_re2e5", "label": "Eppler 387 (alpha=6, Re=2e5, M=0.0)", "dat": "e387.dat", "alpha": 6.0, "Re": 2e5, "Mach": 0.0},
    ]
    for fs in f_specs:
        print(f"[Suite F] {fs['label']}...")
        a_tgt = fs["alpha"]
        a_seq = [0.0, 2.0, a_tgt] if a_tgt == 4.0 else [0.0, 2.0, 4.0, a_tgt]
        sf_map, _, sf_prof, f_obj = run_swiftfoil_polar(fs, a_seq, Re=fs["Re"], Mach=fs["Mach"], Ncrit=9.0, dump_alpha=a_tgt)
        xf_map, _, xf_prof = run_xfoil_polar(fs["label"], f_obj.foil.x, a_seq, Re=fs["Re"], Mach=fs["Mach"], Ncrit=9.0, dump_alpha=a_tgt)
        data["suite_f"][fs["id"]] = {
            "label": fs["label"],
            "alpha": a_tgt, "Re": fs["Re"], "Mach": fs["Mach"],
            "sf_scalar": sf_map.get(a_tgt), "xf_scalar": xf_map.get(a_tgt),
            "sf_prof": sf_prof, "xf_prof": xf_prof,
        }

    RESULTS_JSON.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


def _sorted_xy(data_map: Dict[Any, dict], x_key: str, y_key: str, scale: float = 1.0):
    items = sorted(((float(k), v) for k, v in data_map.items()), key=lambda item: item[0])
    xs = [k if x_key == "_key" else v[x_key] for k, v in items]
    ys = [v[y_key] * scale for _, v in items]
    return xs, ys, [v for _, v in items]


def _plot_polar_grid(entries: List[dict], suptitle: str, out_path: Path):
    n = len(entries)
    fig, axes = plt.subplots(n, 4, figsize=(18, 3.3 * n), dpi=140)
    if n == 1:
        axes = np.array([axes])
    fig.suptitle(suptitle, fontsize=15, fontweight="bold", y=0.995)

    for r_i, e in enumerate(entries):
        sf, xf = e["sf"], e["xf"]
        sf_phys = {k: v for k, v in sf.items() if not v.get("is_neural", False)}
        sf_nn = {k: v for k, v in sf.items() if v.get("is_neural", False)}

        for c_i, (xk, yk, sc, xlabel, ylabel, title) in enumerate([
            ("_key", "cl", 1.0, "$\\alpha$ (deg)", "$C_l$", f"{e['label']} — Lift"),
            ("cd", "cl", 1.0, "$C_d$ (counts)", "$C_l$", "Drag Polar"),
            ("_key", "cm", 1.0, "$\\alpha$ (deg)", "$C_{m,c/4}$", "Moment"),
            ("_key", "xt_up", 1.0, "$\\alpha$ (deg)", "$X_{tr}/c$", "Transition $X_{tr,u}$"),
        ]):
            ax = axes[r_i, c_i]
            # Plot Physics SwiftFoil
            xs_p, ys_p, _ = _sorted_xy(sf_phys, xk, yk)
            if xk == "cd":
                xs_p = [x * 1e4 for x in xs_p]
            if xs_p:
                ax.plot(xs_p, ys_p, "-", color="#0284c7", lw=2.0, label="SwiftFoil (IBL / IBL+NN)")
            # Plot AeroMoE points distinctly
            if sf_nn:
                xs_n, ys_n, _ = _sorted_xy(sf_nn, xk, yk)
                if xk == "cd":
                    xs_n = [x * 1e4 for x in xs_n]
                ax.plot(xs_n, ys_n, "*", color="#f59e0b", ms=8, ls="none", label="SwiftFoil (AeroMoE Fallback)")
            # Plot XFOIL ground truth
            xs_x, ys_x, _ = _sorted_xy(xf, xk, yk)
            if xk == "cd":
                xs_x = [x * 1e4 for x in xs_x]
            if xs_x:
                ax.plot(xs_x, ys_x, "o", color="#111827", mfc="none", ms=5.0, mew=1.3, label="XFOIL 6.99")

            ax.set_xlabel(xlabel, fontsize=9)
            ax.set_ylabel(ylabel, fontsize=9)
            ax.set_title(title if r_i == 0 or c_i == 0 else "", fontsize=10, fontweight="bold")
            if yk == "xt_up":
                ax.set_ylim(-0.04, 1.05)
            ax.grid(True, alpha=0.28)
            if r_i == 0 and c_i == 0:
                ax.legend(loc="best", fontsize=7.5)

    plt.tight_layout(rect=[0, 0, 1, 0.975])
    plt.savefig(out_path, bbox_inches="tight", dpi=140)
    plt.close(fig)


def generate_plots(data: Dict[str, Any]) -> Dict[str, str]:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, str] = {}

    # 1 & 2: Suite A split across 2 clean 5-row figures
    sa = data["suite_a"]
    _plot_polar_grid(
        [sa[k] for k in ["naca0012", "naca2412", "naca4412", "naca8412", "naca23012"]],
        "Suite A1: NACA Airfoil Families — SwiftFoil vs XFOIL 6.99 (Re=1e6, Mach=0.0, Ncrit=9)",
        PLOTS_DIR / "01_naca_families_polars.png",
    )
    paths["fig1"] = "comparison_plots/01_naca_families_polars.png"

    _plot_polar_grid(
        [sa[k] for k in ["e387", "clarky", "sd7037", "cst_airfoil", "naca0012_flap"]],
        "Suite A2: .dat Airfoils, CST Custom, & Flapped NACA 0012 — SwiftFoil vs XFOIL 6.99",
        PLOTS_DIR / "02_custom_cst_flap_polars.png",
    )
    paths["fig2"] = "comparison_plots/02_custom_cst_flap_polars.png"

    # 3: Reynolds Sweep + Zero-Lift Cl=0.0
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), dpi=140)
    fig.suptitle("Suite B: Reynolds Number Scaling (1e5 to 6e6) & Zero-Lift (Cl = 0.0) Parity", fontsize=13.5, fontweight="bold")
    re_colors = ["#dc2626", "#ea580c", "#ca8a04", "#16a34a", "#0284c7", "#7c3aed"]
    for idx, (rk, rentry) in enumerate(data["suite_b"]["naca2412"].items()):
        c = re_colors[idx % len(re_colors)]
        lbl = f"Re={rentry['Re']:.0e}"
        xs_s, ys_s, _ = _sorted_xy({k: v for k, v in rentry["sf"].items() if not v.get("is_neural")}, "_key", "cd", 1e4)
        xs_x, ys_x, _ = _sorted_xy(rentry["xf"], "_key", "cd", 1e4)
        axes[0].plot(xs_s, ys_s, "-", color=c, lw=1.8, label=lbl)
        axes[0].plot(xs_x, ys_x, "o", color=c, mfc="none", ms=5)
        xs_ls, ys_ls, _ = _sorted_xy({k: v for k, v in rentry["sf"].items() if not v.get("is_neural")}, "_key", "l_d")
        xs_lx, ys_lx, _ = _sorted_xy(rentry["xf"], "_key", "l_d")
        axes[1].plot(xs_ls, ys_ls, "-", color=c, lw=1.8, label=lbl)
        axes[1].plot(xs_lx, ys_lx, "o", color=c, mfc="none", ms=5)

    axes[0].set_title("NACA 2412 $C_d(\\alpha)$ (Solid=SwiftFoil, O=XFOIL)", fontweight="bold")
    axes[0].set_xlabel("$\\alpha$ (deg)"); axes[0].set_ylabel("$C_d$ (counts)"); axes[0].grid(True, alpha=0.3); axes[0].legend(fontsize=8)
    axes[1].set_title("NACA 2412 Aerodynamic Efficiency $L/D$", fontweight="bold")
    axes[1].set_xlabel("$\\alpha$ (deg)"); axes[1].set_ylabel("$L/D$"); axes[1].grid(True, alpha=0.3)

    # Zero-lift Cl=0.0 Cd vs Re at Mach 0.0, 0.2, 0.4 on NACA 8412 & 2412
    for fid, marker, ls in [("2412", "s", "--"), ("8412", "^", "-")]:
        for ma_s, col in [("0.0", "#0284c7"), ("0.2", "#16a34a"), ("0.4", "#dc2626")]:
            res_pts, sf_cds, xf_cds = [], [], []
            for re_v in [2e5, 5e5, 1e6, 3e6]:
                rec = data["suite_b"]["cl_zero"][fid][f"{re_v:.0e}_M{ma_s}"]
                if rec["sf"] and not rec["sf"].get("is_neural") and rec["xf"]:
                    res_pts.append(re_v)
                    sf_cds.append(rec["sf"]["cd"] * 1e4)
                    xf_cds.append(rec["xf"]["cd"] * 1e4)
            if res_pts:
                axes[2].plot(res_pts, sf_cds, ls, color=col, lw=1.7, label=f"NACA {fid} M={ma_s} (SF)")
                axes[2].plot(res_pts, xf_cds, marker, color=col, mfc="none", ms=6)
    axes[2].set_xscale("log")
    axes[2].set_title("$C_l=0.0$ Drag vs Re & Mach (Solid/Dash=SF, Markers=XFOIL)", fontweight="bold")
    axes[2].set_xlabel("Reynolds Number"); axes[2].set_ylabel("$C_d$ at $C_l=0.0$ (counts)"); axes[2].grid(True, alpha=0.3); axes[2].legend(fontsize=7)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(PLOTS_DIR / "03_reynolds_and_cl0_sweep.png", bbox_inches="tight", dpi=140)
    plt.close(fig)
    paths["fig3"] = "comparison_plots/03_reynolds_and_cl0_sweep.png"

    # 4: Mach Compressibility Sweep
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9), dpi=140)
    fig.suptitle("Suite C: Mach Compressibility Effects (Mach 0.0 to 0.6 at Re=3e6)", fontsize=13.5, fontweight="bold")
    m_cols = ["#0284c7", "#16a34a", "#f59e0b", "#dc2626"]
    for row_i, fid, title_pre in [(0, "naca2412", "NACA 2412"), (1, "naca8412", "NACA 8412")]:
        for idx, (mk, mentry) in enumerate(data["suite_c"][fid].items()):
            col = m_cols[idx % len(m_cols)]
            lbl = f"M={mentry['Mach']:.1f}"
            sf_p = {k: v for k, v in mentry["sf"].items() if not v.get("is_neural")}
            for c_i, (xk, yk, sc, ylab) in enumerate([("_key", "cl", 1.0, "$C_l$"), ("_key", "cd", 1e4, "$C_d$ (counts)"), ("_key", "cm", 1.0, "$C_m$")]):
                ax = axes[row_i, c_i]
                xs_s, ys_s, _ = _sorted_xy(sf_p, xk, yk, sc)
                xs_x, ys_x, _ = _sorted_xy(mentry["xf"], xk, yk, sc)
                ax.plot(xs_s, ys_s, "-", color=col, lw=1.9, label=lbl if (row_i == 0 and c_i == 0) else None)
                ax.plot(xs_x, ys_x, "o", color=col, mfc="none", ms=5)
                ax.set_xlabel("$\\alpha$ (deg)"); ax.set_ylabel(ylab)
                ax.set_title(f"{title_pre} — {ylab} (Lines=SwiftFoil, O=XFOIL)", fontsize=10, fontweight="bold")
                ax.grid(True, alpha=0.3)
    axes[0, 0].legend(fontsize=8.5)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(PLOTS_DIR / "04_mach_compressibility.png", bbox_inches="tight", dpi=140)
    plt.close(fig)
    paths["fig4"] = "comparison_plots/04_mach_compressibility.png"

    # 5: Transition Ncrit, Forced Trips & -Tu/-ks Env Sync
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5), dpi=140)
    fig.suptitle("Suite D: Transition Modeling (Ncrit, Forced Trips Xtr, & -Tu/-ks Env Sync on NACA 2412, Re=1e6)", fontsize=13.5, fontweight="bold")
    sd = data["suite_d"]
    grp1 = [("ncrit_3", "#dc2626"), ("ncrit_9", "#0284c7"), ("ncrit_12", "#16a34a"), ("tu_ks_sync", "#9333ea")]
    for cid, col in grp1:
        e = sd[cid]
        sf_p = {k: v for k, v in e["sf"].items() if not v.get("is_neural")}
        xs_s, ys_s, _ = _sorted_xy(sf_p, "_key", "cd", 1e4)
        xs_x, ys_x, _ = _sorted_xy(e["xf"], "_key", "cd", 1e4)
        axes[0, 0].plot(xs_s, ys_s, "-", color=col, lw=1.9, label=e["label"])
        axes[0, 0].plot(xs_x, ys_x, "o", color=col, mfc="none", ms=5)
        xs_ts, ys_ts, _ = _sorted_xy(sf_p, "_key", "xt_up")
        xs_tx, ys_tx, _ = _sorted_xy(e["xf"], "_key", "xt_up")
        axes[0, 1].plot(xs_ts, ys_ts, "-", color=col, lw=1.9, label=e["label"])
        axes[0, 1].plot(xs_tx, ys_tx, "o", color=col, mfc="none", ms=5)

    grp2 = [("ncrit_9", "#0284c7"), ("trip_30", "#ea580c"), ("trip_asym", "#db2777")]
    for cid, col in grp2:
        e = sd[cid]
        sf_p = {k: v for k, v in e["sf"].items() if not v.get("is_neural")}
        xs_s, ys_s, _ = _sorted_xy(sf_p, "_key", "cd", 1e4)
        xs_x, ys_x, _ = _sorted_xy(e["xf"], "_key", "cd", 1e4)
        axes[1, 0].plot(xs_s, ys_s, "-", color=col, lw=1.9, label=e["label"])
        axes[1, 0].plot(xs_x, ys_x, "o", color=col, mfc="none", ms=5)
        xs_ts, ys_ts, _ = _sorted_xy(sf_p, "_key", "xt_up")
        xs_tx, ys_tx, _ = _sorted_xy(e["xf"], "_key", "xt_up")
        axes[1, 1].plot(xs_ts, ys_ts, "-", color=col, lw=1.9, label=e["label"])
        axes[1, 1].plot(xs_tx, ys_tx, "o", color=col, mfc="none", ms=5)

    axes[0, 0].set_title("$N_{crit}$ & $-Tu/-ks$ Effect on Drag (Lines=SF, O=XFOIL)", fontweight="bold")
    axes[0, 1].set_title("$N_{crit}$ & $-Tu/-ks$ Effect on Upper Transition $X_{tr,u}$", fontweight="bold")
    axes[1, 0].set_title("Forced Transition Trips Effect on Drag", fontweight="bold")
    axes[1, 1].set_title("Forced Transition Verification $X_{tr,u}$", fontweight="bold")
    for ax in axes.flat:
        ax.set_xlabel("$\\alpha$ (deg)"); ax.grid(True, alpha=0.3); ax.legend(fontsize=8)
    axes[0, 0].set_ylabel("$C_d$ (counts)"); axes[1, 0].set_ylabel("$C_d$ (counts)")
    axes[0, 1].set_ylabel("$X_{tr,u}/c$"); axes[1, 1].set_ylabel("$X_{tr,u}/c$")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(PLOTS_DIR / "05_transition_ncrit_trips_tu_ks.png", bbox_inches="tight", dpi=140)
    plt.close(fig)
    paths["fig5"] = "comparison_plots/05_transition_ncrit_trips_tu_ks.png"

    # 6: Target Cl mode & Inviscid comparison
    fig, axes = plt.subplots(2, 2, figsize=(15, 9), dpi=140)
    fig.suptitle("Suite E: Target-$C_l$ Solver Mode (Re=1e6, M=0.2) & Inviscid Potential Flow Parity", fontsize=13.5, fontweight="bold")
    for fid, col, lbl in [("naca2412", "#0284c7", "NACA 2412"), ("naca8412", "#dc2626", "NACA 8412")]:
        cm = data["suite_e"]["cl_mode"][fid]
        xs_s, ys_s, _ = _sorted_xy(cm["sf"], "_key", "alpha")
        xs_x, ys_x, _ = _sorted_xy(cm["xf"], "_key", "alpha")
        axes[0, 0].plot(xs_s, ys_s, "-s", color=col, lw=1.8, ms=5, label=f"{lbl} SwiftFoil")
        axes[0, 0].plot(xs_x, ys_x, "o", color=col, mfc="none", ms=7, mew=1.5, label=f"{lbl} XFOIL")
        xs_ds, ys_ds, _ = _sorted_xy(cm["sf"], "_key", "cd", 1e4)
        xs_dx, ys_dx, _ = _sorted_xy(cm["xf"], "_key", "cd", 1e4)
        axes[0, 1].plot(xs_ds, ys_ds, "-s", color=col, lw=1.8, ms=5, label=f"{lbl} SwiftFoil")
        axes[0, 1].plot(xs_dx, ys_dx, "o", color=col, mfc="none", ms=7, mew=1.5, label=f"{lbl} XFOIL")

    for fid, col, lbl in [("naca0012", "#16a34a", "NACA 0012"), ("naca2412", "#0284c7", "NACA 2412")]:
        im = data["suite_e"]["inviscid"][fid]
        xs_s, ys_s, _ = _sorted_xy(im["sf"], "_key", "cl")
        xs_x, ys_x, _ = _sorted_xy(im["xf"], "_key", "cl")
        axes[1, 0].plot(xs_s, ys_s, "-", color=col, lw=2.0, label=f"{lbl} SwiftFoil")
        axes[1, 0].plot(xs_x, ys_x, "o", color=col, mfc="none", ms=6, label=f"{lbl} XFOIL")
        xs_ms, ys_ms, _ = _sorted_xy(im["sf"], "_key", "cm")
        xs_mx, ys_mx, _ = _sorted_xy(im["xf"], "_key", "cm")
        axes[1, 1].plot(xs_ms, ys_ms, "-", color=col, lw=2.0, label=f"{lbl} SwiftFoil")
        axes[1, 1].plot(xs_mx, ys_mx, "o", color=col, mfc="none", ms=6, label=f"{lbl} XFOIL")

    axes[0, 0].set_title("Target-$C_l$ Mode: Solved $\\alpha(C_l)$", fontweight="bold"); axes[0, 0].set_xlabel("Target $C_l$"); axes[0, 0].set_ylabel("$\\alpha$ (deg)")
    axes[0, 1].set_title("Target-$C_l$ Mode: Drag $C_d(C_l)$", fontweight="bold"); axes[0, 1].set_xlabel("Target $C_l$"); axes[0, 1].set_ylabel("$C_d$ (counts)")
    axes[1, 0].set_title("Inviscid Lift $C_l(\\alpha)$", fontweight="bold"); axes[1, 0].set_xlabel("$\\alpha$ (deg)"); axes[1, 0].set_ylabel("$C_l$")
    axes[1, 1].set_title("Inviscid Pitching Moment $C_m(\\alpha)$", fontweight="bold"); axes[1, 1].set_xlabel("$\\alpha$ (deg)"); axes[1, 1].set_ylabel("$C_m$")
    for ax in axes.flat:
        ax.grid(True, alpha=0.3); ax.legend(fontsize=8)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(PLOTS_DIR / "06_target_cl_and_inviscid.png", bbox_inches="tight", dpi=140)
    plt.close(fig)
    paths["fig6"] = "comparison_plots/06_target_cl_and_inviscid.png"

    # 7: Nodal Cp / Cf / Hk / Delta* BL Profiles + Suite A Runtime & Error Summary
    fig, axes = plt.subplots(2, 3, figsize=(17.5, 9.5), dpi=140)
    fig.suptitle("Suite F & G: Nodal Surface/BL Profiles & Benchmark Speed Comparison", fontsize=13.5, fontweight="bold")
    p24 = data["suite_f"]["naca2412_a4_m02"]
    sfp, xfp = p24["sf_prof"], p24["xf_prof"]
    if sfp and xfp:
        for idx_c, (k, title, ylab, inv_y) in enumerate([
            ("cp", "NACA 2412 ($\\alpha=4^\\circ, M=0.2$) — $C_p$", "$C_p$", True),
            ("cf", "NACA 2412 — Skin Friction $C_f$", "$C_f$", False),
            ("hk", "NACA 2412 — Shape Factor $H_k$", "$H_k$", False),
        ]):
            ax = axes[0, idx_c]
            ax.plot(sfp["x_up"], sfp[f"{k}_up"], "-", color="#dc2626", lw=2.0, label="SF Upper")
            ax.plot(sfp["x_lo"], sfp[f"{k}_lo"], "-", color="#0284c7", lw=2.0, label="SF Lower")
            ax.plot(xfp["x_up"], xfp[f"{k}_up"], "o", color="#7f1d1d", mfc="none", ms=3.5, label="XFOIL Upper")
            ax.plot(xfp["x_lo"], xfp[f"{k}_lo"], "s", color="#1e3a8a", mfc="none", ms=3.5, label="XFOIL Lower")
            if inv_y:
                ax.invert_yaxis()
            ax.set_title(title, fontweight="bold"); ax.set_xlabel("$x/c$"); ax.set_ylabel(ylab); ax.grid(True, alpha=0.3); ax.legend(fontsize=7.5, ncol=2)

    pe3 = data["suite_f"]["e387_a6_re2e5"]
    if pe3["sf_prof"] and pe3["xf_prof"]:
        sf2, xf2 = pe3["sf_prof"], pe3["xf_prof"]
        axes[1, 0].plot(sf2["x_up"], np.array(sf2["ds_up"]) * 100, "-", color="#dc2626", lw=2.0, label="SF Upper $\\delta^*$")
        axes[1, 0].plot(sf2["x_lo"], np.array(sf2["ds_lo"]) * 100, "-", color="#0284c7", lw=2.0, label="SF Lower $\\delta^*$")
        axes[1, 0].plot(xf2["x_up"], np.array(xf2["ds_up"]) * 100, "o", color="#7f1d1d", mfc="none", ms=3.5, label="XFOIL Upper")
        axes[1, 0].plot(xf2["x_lo"], np.array(xf2["ds_lo"]) * 100, "s", color="#1e3a8a", mfc="none", ms=3.5, label="XFOIL Lower")
        axes[1, 0].set_title("Eppler 387 ($\\alpha=6^\\circ, Re=2e5$) — $\\delta^*$ (% c)", fontweight="bold")
        axes[1, 0].set_xlabel("$x/c$"); axes[1, 0].set_ylabel("$\\delta^*$ (% chord)"); axes[1, 0].grid(True, alpha=0.3); axes[1, 0].legend(fontsize=7.5)

    # Suite A MAE(Cd) & Convergence summary bars
    labels = [v["label"].replace(" (0.75c, 5 deg)", "") for v in sa.values()]
    cd_errs = [v["stats"]["phys"]["mae_cd_cnt"] or 0.0 for v in sa.values()]
    sf_times = [v["sf_ms"] / 1000.0 for v in sa.values()]
    xf_times = [v["xf_ms"] / 1000.0 for v in sa.values()]
    x_idx = np.arange(len(labels))

    axes[1, 1].barh(x_idx, cd_errs, color="#0284c7", alpha=0.85)
    axes[1, 1].set_yticks(x_idx); axes[1, 1].set_yticklabels(labels, fontsize=8)
    axes[1, 1].set_xlabel("Physics MAE($C_d$) (counts)"); axes[1, 1].set_title("Suite A Physics Drag Error vs XFOIL", fontweight="bold"); axes[1, 1].grid(True, axis="x", alpha=0.3)

    w = 0.38
    axes[1, 2].barh(x_idx - w / 2, sf_times, height=w, color="#0284c7", label="SwiftFoil Sweep (s)")
    axes[1, 2].barh(x_idx + w / 2, xf_times, height=w, color="#374151", label="XFOIL 6.99 (s)")
    axes[1, 2].set_yticks(x_idx); axes[1, 2].set_yticklabels(labels, fontsize=8)
    axes[1, 2].set_xlabel("Wall Time per Full Polar (s)"); axes[1, 2].set_title("Wall-Clock Polar Time (s)", fontweight="bold"); axes[1, 2].grid(True, axis="x", alpha=0.3); axes[1, 2].legend(fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(PLOTS_DIR / "07_bl_profiles_and_summary.png", bbox_inches="tight", dpi=140)
    plt.close(fig)
    paths["fig7"] = "comparison_plots/07_bl_profiles_and_summary.png"
    return paths


def _fmt(v: Optional[float], spec: str = ".4f", scale: float = 1.0) -> str:
    if v is None:
        return "N/A"
    return format(v * scale, spec)


def _compute_pair_metrics(pairs: List[Tuple[dict, dict]]) -> Dict[str, Any]:
    """Compute exact pooled MAE and RMSE over matched (sf_row, xf_row) pairs."""
    if not pairs:
        return {
            "n": 0,
            "mae_cl": None, "rmse_cl": None,
            "mae_cd_cnt": None, "rmse_cd_cnt": None,
            "mae_cm": None, "rmse_cm": None,
            "mae_xtu": None, "rmse_xtu": None,
            "mae_xtl": None, "rmse_xtl": None,
            "mae_alpha": None, "rmse_alpha": None,
        }
    cl_e = np.asarray([s["cl"] - x["cl"] for s, x in pairs], dtype=float)
    cd_e = np.asarray([(s["cd"] - x["cd"]) * 1e4 for s, x in pairs], dtype=float)
    cm_e = np.asarray([s["cm"] - x["cm"] for s, x in pairs], dtype=float)
    xtu_e = np.asarray([s["xt_up"] - x["xt_up"] for s, x in pairs], dtype=float)
    xtl_e = np.asarray([s["xt_lo"] - x["xt_lo"] for s, x in pairs], dtype=float)
    a_e = np.asarray([s["alpha"] - x["alpha"] for s, x in pairs], dtype=float)
    return {
        "n": len(pairs),
        "mae_cl": float(np.mean(np.abs(cl_e))),
        "rmse_cl": float(np.sqrt(np.mean(cl_e ** 2))),
        "mae_cd_cnt": float(np.mean(np.abs(cd_e))),
        "rmse_cd_cnt": float(np.sqrt(np.mean(cd_e ** 2))),
        "mae_cm": float(np.mean(np.abs(cm_e))),
        "rmse_cm": float(np.sqrt(np.mean(cm_e ** 2))),
        "mae_xtu": float(np.mean(np.abs(xtu_e))),
        "rmse_xtu": float(np.sqrt(np.mean(xtu_e ** 2))),
        "mae_xtl": float(np.mean(np.abs(xtl_e))),
        "rmse_xtl": float(np.sqrt(np.mean(xtl_e ** 2))),
        "mae_alpha": float(np.mean(np.abs(a_e))),
        "rmse_alpha": float(np.sqrt(np.mean(a_e ** 2))),
    }


def _collect_group_stats(entries: Sequence[dict]) -> Dict[str, Any]:
    """Aggregate convergence, solver breakdown, runtime, and exact pooled error metrics."""
    n_req = n_xf = n_sf_phys = n_sf_tot = 0
    sf_ms = xf_ms = 0.0
    solver_counts = {"IBL": 0, "IBL+NN": 0, "AeroMoE": 0, "other": 0}
    phys_pairs: List[Tuple[dict, dict]] = []
    all_pairs: List[Tuple[dict, dict]] = []

    for e in entries:
        st = e["stats"]
        n_req += st["n_req"]
        n_xf += st["xf_conv"]
        n_sf_phys += st["sf_phys_conv"]
        n_sf_tot += st["sf_total_conv"]
        sf_ms += float(e.get("sf_ms", 0.0))
        xf_ms += float(e.get("xf_ms", 0.0))
        sf_m, xf_m = e["sf"], e["xf"]
        for k, srow in sf_m.items():
            sname = str(srow.get("solver", ""))
            if sname == "IBL":
                solver_counts["IBL"] += 1
            elif sname == "IBL+NN":
                solver_counts["IBL+NN"] += 1
            elif sname == "AeroMoE" or srow.get("is_neural", False):
                solver_counts["AeroMoE"] += 1
            else:
                solver_counts["other"] += 1
            if k in xf_m:
                all_pairs.append((srow, xf_m[k]))
                if not srow.get("is_neural", False):
                    phys_pairs.append((srow, xf_m[k]))

    return {
        "n_req": n_req,
        "xf_conv": n_xf,
        "sf_phys_conv": n_sf_phys,
        "sf_total_conv": n_sf_tot,
        "sf_s": sf_ms / 1000.0,
        "xf_s": xf_ms / 1000.0,
        "solver_counts": solver_counts,
        "phys": _compute_pair_metrics(phys_pairs),
        "all": _compute_pair_metrics(all_pairs),
    }


def _entry_solver_str(e: dict) -> str:
    sc = {"IBL": 0, "IBL+NN": 0, "AeroMoE": 0}
    for srow in e["sf"].values():
        sname = str(srow.get("solver", ""))
        if sname == "IBL":
            sc["IBL"] += 1
        elif sname == "IBL+NN":
            sc["IBL+NN"] += 1
        elif sname == "AeroMoE" or srow.get("is_neural", False):
            sc["AeroMoE"] += 1
    parts = [f"{k}:{v}" for k, v in sc.items() if v > 0]
    return ", ".join(parts) if parts else "—"


def _pct(num: int, den: int) -> str:
    return f"{100.0 * num / den:.1f}%" if den > 0 else "N/A"


def _url_encode_badge(val: str) -> str:
    return val.replace("-", "--").replace(" ", "_").replace("%", "%25")


def write_markdown_report(data: Dict[str, Any], plot_paths: Dict[str, str]) -> None:
    sa = data["suite_a"]
    meta = data.get("metadata") or _collect_metadata()

    # Group entries for Suites A-E (viscous sweeps) and auxiliary sets
    groups = {
        "Suite A (10 Airfoils)": list(sa.values()),
        "Suite B (Re Sweep)": list(data["suite_b"]["naca2412"].values()) + list(data["suite_b"]["naca8412"].values()),
        "Suite C (Mach Sweep)": list(data["suite_c"]["naca2412"].values()) + list(data["suite_c"]["naca8412"].values()),
        "Suite D (Transition)": list(data["suite_d"].values()),
        "Suite E (Target-Cl)": list(data["suite_e"]["cl_mode"].values()),
    }
    viscous_entries = [e for grp in groups.values() for e in grp]
    overall = _collect_group_stats(viscous_entries)
    suite_stats = {name: _collect_group_stats(entries) for name, entries in groups.items()}
    inviscid_entries = list(data["suite_e"]["inviscid"].values())
    inv_stats = _collect_group_stats(inviscid_entries)

    # Attached-regime subset (-4 deg <= alpha <= +10 deg) across Suite A
    att_pairs: List[Tuple[dict, dict]] = []
    for e in sa.values():
        sf_m, xf_m = e["sf"], e["xf"]
        for k, srow in sf_m.items():
            a_v = float(k)
            if -4.0 <= a_v <= 10.0 and k in xf_m and not srow.get("is_neural", False):
                att_pairs.append((srow, xf_m[k]))
    att = _compute_pair_metrics(att_pairs)

    # Suite B zero-lift (Cl=0.0) aggregate
    cl0_tot = cl0_xf = cl0_sf_phys = cl0_sf_tot = 0
    cl0_phys_pairs: List[Tuple[dict, dict]] = []
    cl0_low_camber_pairs: List[Tuple[dict, dict]] = []
    cl0_solver_counts = {"IBL": 0, "IBL+NN": 0, "AeroMoE": 0}
    for fid in ["0012", "2412", "4412", "8412"]:
        for rec in data["suite_b"]["cl_zero"][fid].values():
            cl0_tot += 1
            sf_r, xf_r = rec["sf"], rec["xf"]
            if xf_r:
                cl0_xf += 1
            if sf_r:
                cl0_sf_tot += 1
                sname = str(sf_r.get("solver", ""))
                if sname in cl0_solver_counts:
                    cl0_solver_counts[sname] += 1
                if not sf_r.get("is_neural", False):
                    cl0_sf_phys += 1
                    if xf_r:
                        cl0_phys_pairs.append((sf_r, xf_r))
                        if fid in ("0012", "2412", "4412"):
                            cl0_low_camber_pairs.append((sf_r, xf_r))
    cl0_phys = _compute_pair_metrics(cl0_phys_pairs)
    cl0_mild = _compute_pair_metrics(cl0_low_camber_pairs)

    # Dynamically detect high-delta bifurcation / stall outliers (|dCd| > 100 counts)
    outliers: List[str] = []
    outlier_sources = (
        [("Suite A", e.get("label", "airfoil"), "α", e) for e in sa.values()]
        + [("Suite B", f"NACA 2412 Re={e['Re']:.0e}", "α", e) for e in data["suite_b"]["naca2412"].values()]
        + [("Suite B", f"NACA 8412 Re={e['Re']:.0e}", "α", e) for e in data["suite_b"]["naca8412"].values()]
        + [("Suite C", f"NACA 2412 M={e['Mach']:.1f}", "α", e) for e in data["suite_c"]["naca2412"].values()]
        + [("Suite C", f"NACA 8412 M={e['Mach']:.1f}", "α", e) for e in data["suite_c"]["naca8412"].values()]
        + [("Suite D", e.get("label", "transition"), "α", e) for e in data["suite_d"].values()]
        + [("Suite E", f"Target-Cl {fid.upper()}", "Cl", e) for fid, e in data["suite_e"]["cl_mode"].items()]
    )
    for sname, lbl, var_lbl, e in outlier_sources:
        sf_m, xf_m = e["sf"], e["xf"]
        for k, srow in sf_m.items():
            if k in xf_m and not srow.get("is_neural", False):
                dcd = abs(srow["cd"] - xf_m[k]["cd"]) * 1e4
                if dcd > 100.0:
                    unit = "°" if var_lbl == "α" else ""
                    outliers.append(
                        f"`{sname}` / **{lbl}** at `{var_lbl}={float(k):g}{unit}`: "
                        f"SF=`{srow['cd']*1e4:.1f}` cnt vs. XF=`{xf_m[k]['cd']*1e4:.1f}` cnt (`Δ={dcd:.1f}` cnt, solver=`{srow['solver']}`)"
                    )

    op = overall["phys"]
    oa = overall["all"]
    sc_all = overall["solver_counts"]
    amn_label = "Hybrid (AeroMoE_Net Active)" if meta.get("aeromoe_available") else "Pure-IBL (AeroMoE_Net Unavailable)"

    # ------------------------------------------------------------------
    # Build detailed docs/XFOIL_COMPARISON.md
    # ------------------------------------------------------------------
    docs_plot = {k: f"../{v}" for k, v in plot_paths.items()}
    lines: List[str] = []

    lines.append("# SwiftFoil vs. XFOIL 6.99 — Comprehensive Multi-Parameter Benchmark\n")
    lines.append(
        "> Head-to-head validation of **SwiftFoil** against native **XFOIL 6.99** (`xfoil.exe`) "
        "using identical 160-panel coordinates, transition settings, and `PACC` / `DUMP` / `CPWR` outputs.\n"
    )

    # Metadata badges
    att_cl_badge = f"{att['mae_cl']:.4f}" if att["mae_cl"] is not None else "N/A"
    att_cd_badge = _url_encode_badge(f"{att['mae_cd_cnt']:.2f} cnt") if att["mae_cd_cnt"] is not None else "N/A"
    mode_badge = "hybrid" if meta.get("aeromoe_available") else "pure--IBL"
    badges = [
        f"![Commit](https://img.shields.io/badge/commit-{_url_encode_badge(meta['git_commit'])}-0284c7?style=flat-square)",
        "![XFOIL](https://img.shields.io/badge/reference-XFOIL_6.99-111827?style=flat-square)",
        f"![Points](https://img.shields.io/badge/viscous_points-{overall['n_req']}-16a34a?style=flat-square)",
        f"![Convergence](https://img.shields.io/badge/SF_physics_conv-{_url_encode_badge(_pct(overall['sf_phys_conv'], overall['n_req']))}-0284c7?style=flat-square)",
        f"![Attached MAE Cl](https://img.shields.io/badge/attached_MAE(Cl)-{att_cl_badge}-7c3aed?style=flat-square)",
        f"![Attached MAE Cd](https://img.shields.io/badge/attached_MAE(Cd)-{att_cd_badge}-ea580c?style=flat-square)",
        f"![Solver Mode](https://img.shields.io/badge/mode-{mode_badge}-0f766e?style=flat-square)",
        f"![Python](https://img.shields.io/badge/python-{_url_encode_badge(meta['python_version'])}-3776ab?style=flat-square)",
    ]
    lines.append(" ".join(badges) + "\n")

    # Quick navigation links
    lines.append(
        "**Related docs:** [Documentation Index](INDEX.md) · "
        "[Benchmarks & Validation Hub](BENCHMARKS_AND_VALIDATION.md) · "
        "[Pure-IBL Formula Improvements](benchmarks/IBL_FORMULA_IMPROVEMENTS.md) · "
        "[Root Summary Pointer](../XFOIL_COMPARISON.md) · "
        "[Raw JSON Results](../xfoil_benchmark_results.json)\n"
    )

    # Table of Contents
    lines.append("## Table of Contents\n")
    lines.append("1. [Executive Summary](#executive-summary)")
    lines.append("2. [Methodology & Solver Configuration](#methodology--solver-configuration)")
    lines.append("3. [Suite A — Diverse Airfoil Families](#suite-a--diverse-airfoil-families)")
    lines.append("4. [Suite B — Reynolds Number Scaling & Zero-Lift](#suite-b--reynolds-number-scaling--zero-lift)")
    lines.append("5. [Suite C — Mach Compressibility Sweep](#suite-c--mach-compressibility-sweep)")
    lines.append("6. [Suite D — Transition Modeling (`Ncrit`, Forced Trips, `-Tu`/`-ks`)](#suite-d--transition-modeling)")
    lines.append("7. [Suite E — Target-`Cl` Mode & Inviscid Potential Flow](#suite-e--target-cl-mode--inviscid-potential-flow)")
    lines.append("8. [Suite F — Surface & Boundary-Layer Distributions](#suite-f--surface--boundary-layer-distributions)")
    lines.append("9. [Accuracy & Convergence Analysis](#accuracy--convergence-analysis)")
    lines.append("10. [Wall-Clock Runtime Notes](#wall-clock-runtime-notes)")
    lines.append("11. [Caveats, Limitations & Reference Behavior](#caveats-limitations--reference-behavior)")
    lines.append("12. [Reproducing This Benchmark](#reproducing-this-benchmark)\n")

    # Executive Summary
    lines.append("## Executive Summary\n")
    lines.append(
        f"Across **{overall['n_req']} viscous sweep operating points** spanning Suites A–E "
        f"(10 airfoil families, `Re = 1e5–6e6`, `Mach = 0.0–0.6`, natural/forced/environmental transition, and target-`Cl` sweeps), "
        f"SwiftFoil converged **{_pct(overall['sf_phys_conv'], overall['n_req'])} ({overall['sf_phys_conv']}/{overall['n_req']})** "
        f"in its coupled viscous physics solver (`IBL` / `IBL+NN`) and "
        f"**{_pct(overall['sf_total_conv'], overall['n_req'])} ({overall['sf_total_conv']}/{overall['n_req']})** "
        f"including `AeroMoE` stall fallback, compared to "
        f"**{_pct(overall['xf_conv'], overall['n_req'])} ({overall['xf_conv']}/{overall['n_req']})** for XFOIL 6.99.\n"
    )

    lines.append("| Metric | Full Range (All Paired Suites A–E) | Attached Core (Suite A, $-4^\\circ \\le \\alpha \\le +10^\\circ$) | All SF incl. `AeroMoE` (Suites A–E) |")
    lines.append("| :--- | :---: | :---: | :---: |")
    lines.append(f"| Operating Points Evaluated | **{overall['n_req']}** | **—** | **{overall['n_req']}** |")
    lines.append(f"| XFOIL 6.99 Converged | **{overall['xf_conv']} / {overall['n_req']} ({_pct(overall['xf_conv'], overall['n_req'])})** | — | **{overall['xf_conv']} / {overall['n_req']} ({_pct(overall['xf_conv'], overall['n_req'])})** |")
    lines.append(f"| SwiftFoil Converged | **{overall['sf_phys_conv']} / {overall['n_req']} ({_pct(overall['sf_phys_conv'], overall['n_req'])})** (physics) | — | **{overall['sf_total_conv']} / {overall['n_req']} ({_pct(overall['sf_total_conv'], overall['n_req'])})** (total) |")
    lines.append(f"| Matched Pairs (`n`) vs. XFOIL 6.99 | **{op['n']}** | **{att['n']}** | **{oa['n']}** |")
    lines.append(f"| $\\text{{MAE}}(C_l)$ / $\\text{{RMSE}}(C_l)$ | **{_fmt(op['mae_cl'], '.4f')}** / {_fmt(op['rmse_cl'], '.4f')} | **{_fmt(att['mae_cl'], '.4f')}** / {_fmt(att['rmse_cl'], '.4f')} | {_fmt(oa['mae_cl'], '.4f')} / {_fmt(oa['rmse_cl'], '.4f')} |")
    lines.append(f"| $\\text{{MAE}}(C_d)$ / $\\text{{RMSE}}(C_d)$ (counts) | **{_fmt(op['mae_cd_cnt'], '.2f')}** / {_fmt(op['rmse_cd_cnt'], '.2f')} | **{_fmt(att['mae_cd_cnt'], '.2f')}** / {_fmt(att['rmse_cd_cnt'], '.2f')} | {_fmt(oa['mae_cd_cnt'], '.2f')} / {_fmt(oa['rmse_cd_cnt'], '.2f')} |")
    lines.append(f"| $\\text{{MAE}}(C_m)$ / $\\text{{RMSE}}(C_m)$ | **{_fmt(op['mae_cm'], '.4f')}** / {_fmt(op['rmse_cm'], '.4f')} | **{_fmt(att['mae_cm'], '.4f')}** / {_fmt(att['rmse_cm'], '.4f')} | {_fmt(oa['mae_cm'], '.4f')} / {_fmt(oa['rmse_cm'], '.4f')} |")
    lines.append(f"| $\\text{{MAE}}(X_{{tr,u}})$ / $\\text{{RMSE}}(X_{{tr,u}})$ (c) | **{_fmt(op['mae_xtu'], '.4f')}** / {_fmt(op['rmse_xtu'], '.4f')} | **{_fmt(att['mae_xtu'], '.4f')}** / {_fmt(att['rmse_xtu'], '.4f')} | {_fmt(oa['mae_xtu'], '.4f')} / {_fmt(oa['rmse_xtu'], '.4f')} |")
    lines.append(
        f"| Solver Breakdown (SF points) | `IBL`: {sc_all['IBL']} · `IBL+NN`: {sc_all['IBL+NN']} | — | `AeroMoE`: {sc_all['AeroMoE']} |\n"
    )

    lines.append("### Per-Suite Summary (Coupled Physics vs. XFOIL 6.99)\n")
    lines.append("| Suite | Eval | XFOIL Conv | SF Phys Conv | SF Total Conv | Matched (`n`) | MAE / RMSE ($C_l$) | MAE / RMSE ($C_d$ cnt) | MAE / RMSE ($C_m$) | MAE ($X_{tr,u}$) | Solver Mix |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |")
    for sname, sst in suite_stats.items():
        sp = sst["phys"]
        sc = sst["solver_counts"]
        smix = ", ".join(f"{k}:{v}" for k, v in sc.items() if v > 0 and k != "other")
        lines.append(
            f"| **{sname}** | {sst['n_req']} | {sst['xf_conv']}/{sst['n_req']} ({_pct(sst['xf_conv'], sst['n_req'])}) | "
            f"{sst['sf_phys_conv']}/{sst['n_req']} ({_pct(sst['sf_phys_conv'], sst['n_req'])}) | "
            f"{sst['sf_total_conv']}/{sst['n_req']} ({_pct(sst['sf_total_conv'], sst['n_req'])}) | {sp['n']} | "
            f"{_fmt(sp['mae_cl'], '.4f')} / {_fmt(sp['rmse_cl'], '.4f')} | "
            f"{_fmt(sp['mae_cd_cnt'], '.2f')} / {_fmt(sp['rmse_cd_cnt'], '.2f')} | "
            f"{_fmt(sp['mae_cm'], '.4f')} / {_fmt(sp['rmse_cm'], '.4f')} | "
            f"{_fmt(sp['mae_xtu'], '.4f')} | {smix} |"
        )
    # Auxiliary rows
    ip = inv_stats["phys"]
    lines.append(
        f"| **Suite E (Inviscid)** *(excl. above)* | {inv_stats['n_req']} | {inv_stats['xf_conv']}/{inv_stats['n_req']} | "
        f"{inv_stats['sf_phys_conv']}/{inv_stats['n_req']} | {inv_stats['sf_total_conv']}/{inv_stats['n_req']} | {ip['n']} | "
        f"{_fmt(ip['mae_cl'], '.5f')} / {_fmt(ip['rmse_cl'], '.5f')} | 0.00 / 0.00 | "
        f"{_fmt(ip['mae_cm'], '.5f')} / {_fmt(ip['rmse_cm'], '.5f')} | — | Inviscid |"
    )
    cl0_smix = ", ".join(f"{k}:{v}" for k, v in cl0_solver_counts.items() if v > 0)
    lines.append(
        f"| **Suite B (Zero-Lift $C_l=0$)** *(excl. above)* | {cl0_tot} | {cl0_xf}/{cl0_tot} | "
        f"{cl0_sf_phys}/{cl0_tot} | {cl0_sf_tot}/{cl0_tot} | {cl0_phys['n']} | "
        f"{_fmt(cl0_phys['mae_cl'], '.5f')} / {_fmt(cl0_phys['rmse_cl'], '.5f')} | "
        f"{_fmt(cl0_phys['mae_cd_cnt'], '.2f')} / {_fmt(cl0_phys['rmse_cd_cnt'], '.2f')} | "
        f"{_fmt(cl0_phys['mae_cm'], '.4f')} / {_fmt(cl0_phys['rmse_cm'], '.4f')} | — | {cl0_smix} |\n"
    )
    lines.append(
        "> [!NOTE]\n"
        "> The **446-point** headline viscous KPI covers Suites A, B (`Re` sweep), C (`Mach` sweep), D (transition), and E (target-`Cl`). "
        "Suite B's 48 single-point zero-lift solves, Suite E's 18 inviscid points, and Suite F's 2 nodal BL dumps are reported separately above and in their own sections.\n"
    )

    # Methodology & Solver Configuration
    lines.append("## Methodology & Solver Configuration\n")
    lines.append(
        "1. **Shared Geometry & Panelization**: Each airfoil is constructed in SwiftFoil at `npanel = 160` "
        "(NACA 4/5-digit generator, `.dat` spline, 8-weight CST, or trailing-edge flap deflection). "
        "The exact resulting panel coordinates are exported in CCW order (`af.dat`) to `xfoil.exe` with `PPAR N 160` and `PANE`.\n"
        "2. **Reference Execution (`xfoil.exe`)**: XFOIL runs inside an isolated temp directory per polar with "
        "`PLOP G`, `OPER`, `VISC Re`, `MACH M`, `ITER 300`, `VPAR N Ncrit / XTR xtr_up xtr_lo`, and `PACC pol.tmp`. "
        "Positive branches run first (using `ASEQ`/`CSEQ` when uniformly spaced), followed by `INIT` and the negative branch. "
        "Each subprocess has a `30 s` wall-clock timeout.\n"
        "3. **SwiftFoil Execution**: Uses the exact CLI sweep orchestration helpers (`_preseed_neural_polar` and `_solve_sweep_point` from `swiftfoil/cli.py`) "
        "with `niglob = 150`, positive/negative outward continuation branches, warm boundary-layer state reuse strictly from converged physics states, "
        "and separate tagging of `IBL`, `IBL+NN`, and `AeroMoE` fallback solutions.\n"
    )
    lines.append(
        "> [!IMPORTANT]\n"
        f"> **Solver Mode Used — `{amn_label}`**\n"
        "> `run_xfoil_benchmark.py` runs SwiftFoil in its **default hybrid configuration** (`no_smart=False`, `allow_amn=True`, "
        "`_preseed_neural_polar` enabled when `AeroMoE_Net` is installed and within domain). "
        "Points that converge purely in the Newton IBL solver are labeled `IBL`; points that used neural initialization to reach a converged coupled physics residual are labeled `IBL+NN`; "
        "points where physics did not converge and fell back to the neural surrogate are labeled `AeroMoE` and **excluded from physics-only error metrics**. "
        "For the **strictly pure-IBL (`--no-amn`)** benchmark across the 672-case stress suite "
        "(active `cand19`: `610/672 = 90.77%`, `839.4 ms` median; `cand16`: `614/672 = 91.37%`), "
        "see [IBL Formula Improvements](benchmarks/IBL_FORMULA_IMPROVEMENTS.md).\n"
    )

    lines.append("### Run Environment & Metadata\n")
    lines.append("| Field | Value |")
    lines.append("| :--- | :--- |")
    lines.append(f"| Timestamp (UTC) | `{meta['timestamp_utc']}` |")
    lines.append(f"| Git Commit | `{meta['git_commit']}` |")
    lines.append(f"| SwiftFoil Version | `{meta['swiftfoil_version']}` |")
    lines.append(f"| Reference Solver | XFOIL `{meta['xfoil_version']}` (`{meta['xfoil_binary']}`) |")
    lines.append(f"| Panel Count | `{meta['npanel']}` |")
    lines.append(f"| `AeroMoE_Net` Available | `{meta['aeromoe_available']}` |")
    lines.append(f"| Python / OS | `{meta['python_version']}` / `{meta['os_platform']}` |")
    lines.append(f"| Scientific Stack | NumPy `{meta['numpy_version']}`, SciPy `{meta['scipy_version']}`, Numba `{meta['numba_version']}`, Matplotlib `{meta['matplotlib_version']}` |\n")

    # Suite A
    lines.append("## Suite A — Diverse Airfoil Families\n")
    lines.append(
        "Conditions: $Re = 1\\times 10^6$, $M = 0.0$, $N_{crit} = 9.0$, free transition ($X_{tr} = 1.0, 1.0$). "
        "Polars span $-14^\\circ$ to $+18^\\circ$ (`1°` step on NACA `0012`/`2412`/`4412`/`8412`) and "
        "$-12^\\circ$ to $+16^\\circ$ (`2°` step on NACA `23012`, `.dat` airfoils, CST Custom, and flapped NACA 0012).\n"
    )
    lines.append("| Airfoil | Category | $t_{max}$ | XF Conv | SF Phys | SF Total | Paired `n` | MAE / RMSE ($C_l$) | MAE / RMSE ($C_d$ cnt) | MAE ($C_m$) | MAE ($X_{tr,u}$) | Solver Mix | SF (s) | XF (s) |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: |")
    for e in sa.values():
        st, p, g = e["stats"], e["stats"]["phys"], e["geo"]
        p_full = _compute_pair_metrics([(e["sf"][k], e["xf"][k]) for k in e["sf"] if k in e["xf"] and not e["sf"][k].get("is_neural", False)])
        lines.append(
            f"| {e['label']} | {e['category']} | {g['t_max']*100:.1f}% | "
            f"{st['xf_conv']}/{st['n_req']} | {st['sf_phys_conv']}/{st['n_req']} | {st['sf_total_conv']}/{st['n_req']} | {p_full['n']} | "
            f"{_fmt(p_full['mae_cl'], '.4f')} / {_fmt(p_full['rmse_cl'], '.4f')} | "
            f"{_fmt(p_full['mae_cd_cnt'], '.2f')} / {_fmt(p_full['rmse_cd_cnt'], '.2f')} | "
            f"{_fmt(p_full['mae_cm'], '.4f')} | {_fmt(p_full['mae_xtu'], '.4f')} | "
            f"{_entry_solver_str(e)} | {e['sf_ms']/1000:.2f} | {e['xf_ms']/1000:.2f} |"
        )
    lines.append("")
    lines.append(f"![NACA Families Polars]({docs_plot['fig1']})\n")
    lines.append(f"![Custom CST and Flap Polars]({docs_plot['fig2']})\n")

    # Suite B
    lines.append("## Suite B — Reynolds Number Scaling & Zero-Lift\n")
    lines.append(
        "Reynolds sweep spans $Re \\in [10^5, 6\\times 10^6]$ at $M = 0.0, N_{crit} = 9.0$ on NACA 2412 "
        "($\\alpha \\in [-4^\\circ, +12^\\circ]$ step `2°`) and high-camber NACA 8412 ($\\alpha \\in [-6^\\circ, +10^\\circ]$ step `2°`).\n"
    )
    lines.append("| Airfoil | $Re$ | XF Conv | SF Phys | SF Total | Paired `n` | MAE / RMSE ($C_l$) | MAE / RMSE ($C_d$ cnt) | MAE ($C_m$) | MAE ($X_{tr,u}$) | Solver Mix |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |")
    for fid, fname in [("naca2412", "NACA 2412"), ("naca8412", "NACA 8412")]:
        for re_k, re_e in data["suite_b"][fid].items():
            st = re_e["stats"]
            pf = _compute_pair_metrics([(re_e["sf"][k], re_e["xf"][k]) for k in re_e["sf"] if k in re_e["xf"] and not re_e["sf"][k].get("is_neural", False)])
            lines.append(
                f"| {fname} | {re_e['Re']:.0e} | {st['xf_conv']}/{st['n_req']} | {st['sf_phys_conv']}/{st['n_req']} | "
                f"{st['sf_total_conv']}/{st['n_req']} | {pf['n']} | "
                f"{_fmt(pf['mae_cl'], '.4f')} / {_fmt(pf['rmse_cl'], '.4f')} | "
                f"{_fmt(pf['mae_cd_cnt'], '.2f')} / {_fmt(pf['rmse_cd_cnt'], '.2f')} | "
                f"{_fmt(pf['mae_cm'], '.4f')} | {_fmt(pf['mae_xtu'], '.4f')} | {_entry_solver_str(re_e)} |"
            )
    lines.append("\n### Zero-Lift ($C_l = 0.0$) Across Low Re & Moderate Mach\n")
    lines.append(
        f"Across **NACA 0012 / 2412 / 4412** (`{cl0_mild['n']}` paired physics solves), zero-lift drag matched XFOIL 6.99 to "
        f"**{_fmt(cl0_mild['mae_cd_cnt'], '.2f')} counts MAE** (`RMSE = {_fmt(cl0_mild['rmse_cd_cnt'], '.2f')} counts`) and "
        f"**{_fmt(cl0_mild['mae_alpha'], '.3f')}° MAE($\\alpha$)**. Including the deeply separated **NACA 8412** negative-stall cliff (`{cl0_phys['n']}` total paired physics solves), "
        f"overall zero-lift $\\text{{MAE}}(C_d) = {_fmt(cl0_phys['mae_cd_cnt'], '.2f')}$ counts.\n"
    )
    lines.append("| Airfoil | $Re$ | Mach | SF Solver | SF $\\alpha$ (°) | XFOIL $\\alpha$ (°) | SF $C_d$ (cnt) | XFOIL $C_d$ (cnt) | $|\\Delta C_d|$ (cnt) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for fid in ["0012", "2412", "4412", "8412"]:
        for key, rec in data["suite_b"]["cl_zero"][fid].items():
            sf_r, xf_r = rec["sf"], rec["xf"]
            sf_s = sf_r["solver"] if sf_r else "FAIL"
            sf_a = _fmt(sf_r["alpha"], ".3f") if sf_r else "N/A"
            xf_a = _fmt(xf_r["alpha"], ".3f") if xf_r else "N/A"
            sf_cd = _fmt(sf_r["cd"], ".2f", 1e4) if sf_r else "N/A"
            xf_cd = _fmt(xf_r["cd"], ".2f", 1e4) if xf_r else "N/A"
            dcd = _fmt(abs(sf_r["cd"] - xf_r["cd"]), ".2f", 1e4) if (sf_r and xf_r) else "N/A"
            lines.append(f"| NACA {fid} | {rec['Re']:.0e} | {rec['Mach']:.1f} | {sf_s} | {sf_a} | {xf_a} | {sf_cd} | {xf_cd} | {dcd} |")
    lines.append("")
    lines.append(f"![Reynolds and Cl=0 Comparison]({docs_plot['fig3']})\n")

    # Suite C
    lines.append("## Suite C — Mach Compressibility Sweep\n")
    lines.append("Conditions: $M \\in [0.0, 0.2, 0.4, 0.6]$, $Re = 3\\times 10^6$, $N_{crit} = 9.0$ using Kármán–Tsien compressibility correction.\n")
    lines.append("| Airfoil | Mach | XF Conv | SF Phys | SF Total | Paired `n` | MAE / RMSE ($C_l$) | MAE / RMSE ($C_d$ cnt) | MAE / RMSE ($C_m$) | Solver Mix |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |")
    for fid, fname in [("naca2412", "NACA 2412"), ("naca8412", "NACA 8412")]:
        for mk, me in data["suite_c"][fid].items():
            st = me["stats"]
            pf = _compute_pair_metrics([(me["sf"][k], me["xf"][k]) for k in me["sf"] if k in me["xf"] and not me["sf"][k].get("is_neural", False)])
            lines.append(
                f"| {fname} | {me['Mach']:.1f} | {st['xf_conv']}/{st['n_req']} | {st['sf_phys_conv']}/{st['n_req']} | "
                f"{st['sf_total_conv']}/{st['n_req']} | {pf['n']} | "
                f"{_fmt(pf['mae_cl'], '.4f')} / {_fmt(pf['rmse_cl'], '.4f')} | "
                f"{_fmt(pf['mae_cd_cnt'], '.2f')} / {_fmt(pf['rmse_cd_cnt'], '.2f')} | "
                f"{_fmt(pf['mae_cm'], '.4f')} / {_fmt(pf['rmse_cm'], '.4f')} | {_entry_solver_str(me)} |"
            )
    lines.append("")
    lines.append(f"![Mach Compressibility Sweep]({docs_plot['fig4']})\n")

    # Suite D
    lines.append("## Suite D — Transition Modeling\n")
    lines.append(
        "Conditions: NACA 2412, $Re = 1\\times 10^6$, $M = 0.0$, $\\alpha \\in [-2^\\circ, +12^\\circ]$ step `2°`. "
        "Verifies natural $e^N$ sensitivity ($N_{crit} \\in \\{3, 9, 12\\}$), symmetric/asymmetric forced boundary-layer trips (`--xtr`), "
        "and environmental freestream turbulence/roughness (`-Tu` / `-ks`) mapping to effective $N_{crit}$.\n"
    )
    lines.append("| Case | Eff. $N_{crit}$ | XF Conv | SF Phys | Paired `n` | MAE / RMSE ($C_d$ cnt) | MAE ($X_{tr,u}$) | MAE ($X_{tr,l}$) | Solver Mix |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |")
    for de in data["suite_d"].values():
        st = de["stats"]
        pf = _compute_pair_metrics([(de["sf"][k], de["xf"][k]) for k in de["sf"] if k in de["xf"] and not de["sf"][k].get("is_neural", False)])
        lines.append(
            f"| {de['label']} | {de['eff_ncrit']:.3f} | {st['xf_conv']}/{st['n_req']} | {st['sf_phys_conv']}/{st['n_req']} | {pf['n']} | "
            f"{_fmt(pf['mae_cd_cnt'], '.2f')} / {_fmt(pf['rmse_cd_cnt'], '.2f')} | "
            f"{_fmt(pf['mae_xtu'], '.4f')} | {_fmt(pf['mae_xtl'], '.4f')} | {_entry_solver_str(de)} |"
        )
    lines.append("")
    lines.append(f"![Transition Ncrit Trips Tu ks]({docs_plot['fig5']})\n")

    # Suite E
    lines.append("## Suite E — Target-$C_l$ Mode & Inviscid Potential Flow\n")
    lines.append(
        "Target-$C_l$ sweeps prescribe $C_l \\in [0.0, 1.25]$ (step `0.25`) at $Re = 10^6, M = 0.2, N_{crit} = 9.0$. "
        "Inviscid comparisons run `visc=False` across $\\alpha \\in [-8^\\circ, +12^\\circ]$ at $M = 0.0$.\n"
    )
    lines.append("| Mode / Airfoil | Targets | XF Conv | SF Phys | Paired `n` | MAE / RMSE ($\\alpha$, °) | MAE ($C_l$) | MAE / RMSE ($C_d$ cnt) | MAE / RMSE ($C_m$) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for fid, fname in [("naca2412", "Target-$C_l$: NACA 2412"), ("naca8412", "Target-$C_l$: NACA 8412")]:
        ce = data["suite_e"]["cl_mode"][fid]
        st = ce["stats"]
        pf = _compute_pair_metrics([(ce["sf"][k], ce["xf"][k]) for k in ce["sf"] if k in ce["xf"] and not ce["sf"][k].get("is_neural", False)])
        lines.append(
            f"| {fname} ($M=0.2$) | 0.0..1.25 | {st['xf_conv']}/{st['n_req']} | {st['sf_phys_conv']}/{st['n_req']} | {pf['n']} | "
            f"{_fmt(pf['mae_alpha'], '.4f')} / {_fmt(pf['rmse_alpha'], '.4f')} | {_fmt(pf['mae_cl'], '.5f')} | "
            f"{_fmt(pf['mae_cd_cnt'], '.2f')} / {_fmt(pf['rmse_cd_cnt'], '.2f')} | "
            f"{_fmt(pf['mae_cm'], '.4f')} / {_fmt(pf['rmse_cm'], '.4f')} |"
        )
    for fid, fname in [("naca0012", "Inviscid: NACA 0012"), ("naca2412", "Inviscid: NACA 2412")]:
        ie = data["suite_e"]["inviscid"][fid]
        st = ie["stats"]
        pf = _compute_pair_metrics([(ie["sf"][k], ie["xf"][k]) for k in ie["sf"] if k in ie["xf"] and not ie["sf"][k].get("is_neural", False)])
        lines.append(
            f"| {fname} | -8..+12° | {st['xf_conv']}/{st['n_req']} | {st['sf_phys_conv']}/{st['n_req']} | {pf['n']} | "
            f"0.0000 / 0.0000 | {_fmt(pf['mae_cl'], '.5f')} | 0.00 / 0.00 | "
            f"{_fmt(pf['mae_cm'], '.5f')} / {_fmt(pf['rmse_cm'], '.5f')} |"
        )
    lines.append("")
    lines.append(f"![Target Cl and Inviscid]({docs_plot['fig6']})\n")

    # Suite F
    lines.append("## Suite F — Surface & Boundary-Layer Distributions\n")
    lines.append("Nodal comparisons extracted via XFOIL `DUMP` + `CPWR` against SwiftFoil's post-processed surface/BL vectors ($C_p$, $C_f$, $H_k$, $\\delta^*$).\n")
    lines.append("| Case | SF Solver | SF $C_l$ / XF $C_l$ | SF $C_d$ / XF $C_d$ (cnt) | SF $C_m$ / XF $C_m$ | SF $X_{tr,u}$ / XF $X_{tr,u}$ |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for fentry in data["suite_f"].values():
        sf_s, xf_s = fentry["sf_scalar"], fentry["xf_scalar"]
        if sf_s and xf_s:
            lines.append(
                f"| **{fentry['label']}** | `{sf_s['solver']}` | "
                f"{sf_s['cl']:.4f} / {xf_s['cl']:.4f} | "
                f"{sf_s['cd']*1e4:.2f} / {xf_s['cd']*1e4:.2f} | "
                f"{sf_s['cm']:.4f} / {xf_s['cm']:.4f} | "
                f"{sf_s['xt_up']:.3f} / {xf_s['xt_up']:.3f} |"
            )
    lines.append("")
    lines.append(f"![BL Profiles and Summary]({docs_plot['fig7']})\n")

    # Accuracy & Convergence Analysis
    lines.append("## Accuracy & Convergence Analysis\n")
    e387_f = data["suite_f"]["e387_a6_re2e5"]
    e387_sf = e387_f.get("sf_scalar") or {}
    e387_xf = e387_f.get("xf_scalar") or {}
    tu_ks_e = data["suite_d"]["tu_ks_sync"]
    tu_ks_p = tu_ks_e["stats"]["phys"]
    t30 = data["suite_d"]["trip_30"]["stats"]["phys"]
    ta = data["suite_d"]["trip_asym"]["stats"]["phys"]
    cl24_p = data["suite_e"]["cl_mode"]["naca2412"]["stats"]["phys"]
    inv_cls = [
        (data["suite_e"]["inviscid"][fid]["stats"]["phys"].get("mae_cl") or 0.0)
        for fid in ("naca0012", "naca2412")
    ]
    inv_cms = [
        (data["suite_e"]["inviscid"][fid]["stats"]["phys"].get("mae_cm") or 0.0)
        for fid in ("naca0012", "naca2412")
    ]

    lines.append(
        f"- **Attached Core & Separation-Bubble Fidelity**: Across the attached polar core (`-4° <= α <= +10°`, `{att['n']}` paired physics points), "
        f"SwiftFoil achieves $\\text{{MAE}}(C_l) = {_fmt(att['mae_cl'], '.4f')}$ (`RMSE = {_fmt(att['rmse_cl'], '.4f')}`), "
        f"$\\text{{MAE}}(C_d) = {_fmt(att['mae_cd_cnt'], '.2f')}$ counts (`RMSE = {_fmt(att['rmse_cd_cnt'], '.2f')}`), "
        f"$\\text{{MAE}}(C_m) = {_fmt(att['mae_cm'], '.4f')}$, and $\\text{{MAE}}(X_{{tr,u}}) = {_fmt(att['mae_xtu'], '.4f')}$ c. "
        f"On **Eppler 387** (`Re = 2e5, α = 6°`), SwiftFoil resolves the laminar separation bubble displacement peak ($\\delta^*$) with "
        f"`Cl = {_fmt(e387_sf.get('cl'), '.4f')}` (XF: `{_fmt(e387_xf.get('cl'), '.4f')}`), "
        f"`Cd = {_fmt(e387_sf.get('cd'), '.5f')}` (XF: `{_fmt(e387_xf.get('cd'), '.5f')}`), and "
        f"`Xtr_u = {_fmt(e387_sf.get('xt_up'), '.3f')}` (XF: `{_fmt(e387_xf.get('xt_up'), '.3f')}`)."
    )
    lines.append(
        f"- **Higher Stall & Cliff Convergence**: Across all `{overall['n_req']}` viscous sweep points, SwiftFoil converged "
        f"**{_pct(overall['sf_phys_conv'], overall['n_req'])} ({overall['sf_phys_conv']}/{overall['n_req']})** in coupled physics (`IBL`: `{sc_all['IBL']}`, `IBL+NN`: `{sc_all['IBL+NN']}`) "
        f"and **{_pct(overall['sf_total_conv'], overall['n_req'])} ({overall['sf_total_conv']}/{overall['n_req']})** with `AeroMoE` fallback (`{sc_all['AeroMoE']}` pts), "
        f"versus **{_pct(overall['xf_conv'], overall['n_req'])} ({overall['xf_conv']}/{overall['n_req']})** for XFOIL 6.99."
    )
    lines.append(
        f"- **Transition, Forced-Trip & Environmental `-Tu`/`-ks` Parity**: "
        f"Running SwiftFoil with `-Tu 0.002 -ks 0.0005` (`effective Ncrit = {tu_ks_e['eff_ncrit']:.3f}`) matched XFOIL at `N = {tu_ks_e['eff_ncrit']:.3f}` "
        f"to **{_fmt(tu_ks_p.get('mae_cd_cnt'), '.2f')} counts MAE($C_d$)** and **{_fmt(tu_ks_p.get('mae_xtu'), '.4f')} c MAE($X_{{tr,u}}$)**. "
        f"Symmetric (`0.30, 0.30`) and asymmetric (`0.05, 0.50`) forced trips matched to **{_fmt(t30['mae_cd_cnt'], '.2f')} / {_fmt(ta['mae_cd_cnt'], '.2f')} counts MAE($C_d$)**, "
        f"**{_fmt(t30['mae_xtu'], '.4f')} / {_fmt(ta['mae_xtu'], '.4f')} c MAE($X_{{tr,u}}$)**, and **{_fmt(t30['mae_xtl'], '.4f')} / {_fmt(ta['mae_xtl'], '.4f')} c MAE($X_{{tr,l}}$)**."
    )
    lines.append(
        f"- **Target-$C_l$, Compressibility & Inviscid Parity**: `NACA 2412` target-$C_l$ (`0.0..1.25` at `M = 0.2`) achieved "
        f"`MAE(α) = {_fmt(cl24_p.get('mae_alpha'), '.4f')}°` and `MAE(Cd) = {_fmt(cl24_p.get('mae_cd_cnt'), '.2f')} counts`. "
        f"Inviscid potential flow matched within `{min(inv_cls):.5f}–{max(inv_cls):.5f} Cl` and `<= {max(inv_cms):.5f} Cm`."
    )
    cl0_84_1e6 = data["suite_b"]["cl_zero"]["8412"].get("1e+06_M0.0", {})
    if cl0_84_1e6.get("sf") and cl0_84_1e6.get("xf"):
        sf_b, xf_b = cl0_84_1e6["sf"], cl0_84_1e6["xf"]
        lines.append(
            f"- **Zero-Lift Bifurcation Example**: On `NACA 8412` at `Re = 1e6, M = 0.0, Cl = 0.0`, "
            f"SwiftFoil (`{sf_b['solver']}`) settled at `α = {sf_b['alpha']:.3f}°`, `Cd = {sf_b['cd']*1e4:.2f}` cnt while "
            f"XFOIL 6.99 settled at `α = {xf_b['alpha']:.3f}°`, `Cd = {xf_b['cd']*1e4:.2f}` cnt."
        )
    if outliers:
        lines.append(
            f"- **Post-Stall / Bifurcation Outliers Driving Aggregate Drag RMSE** ({len(outliers)} paired points with $|\\Delta C_d| > 100$ counts):"
        )
        for item in outliers[:12]:
            lines.append(f"  - {item}")
        if len(outliers) > 12:
            lines.append(f"  - *(plus {len(outliers) - 12} additional post-stall cliff points recorded in `xfoil_benchmark_results.json`)*")
    lines.append("")

    # Wall-Clock Runtime Notes
    lines.append("## Wall-Clock Runtime Notes\n")
    fast_sf_times = [sa[k]["sf_ms"] / 1000.0 for k in ("naca0012", "naca2412", "cst_airfoil", "naca0012_flap")]
    fast_xf_times = [sa[k]["xf_ms"] / 1000.0 for k in ("naca0012", "naca2412", "cst_airfoil", "naca0012_flap")]
    slow_sf_entry = max(sa.values(), key=lambda item: item["sf_ms"])
    lines.append("| Suite | SwiftFoil Total Wall Time (s) | XFOIL 6.99 Total Wall Time (s) |")
    lines.append("| :--- | :---: | :---: |")
    for sname, sst in suite_stats.items():
        lines.append(f"| {sname} | {sst['sf_s']:.2f} | {sst['xf_s']:.2f} |")
    lines.append(f"| **Total (Suites A–E)** | **{overall['sf_s']:.2f}** | **{overall['xf_s']:.2f}** |\n")
    lines.append(
        f"- On well-behaved Suite A airfoils (`NACA 0012`, `2412`, `CST Custom`, `NACA 0012 + Flap`), warmed SwiftFoil sweeps completed 15–33 point polars in "
        f"**{min(fast_sf_times):.1f}–{max(fast_sf_times):.1f} s** vs. native Fortran `xfoil.exe`'s **{min(fast_xf_times):.1f}–{max(fast_xf_times):.1f} s**.\n"
        f"- Slowest Suite A polar: **{slow_sf_entry['label']}** in **{slow_sf_entry['sf_ms']/1000.0:.1f} s** "
        "(driven by high-camber negative-stall bifurcation retries and continuation sub-stepping).\n"
    )

    # Caveats & Limitations
    lines.append("## Caveats, Limitations & Reference Behavior\n")
    lines.append(
        "> [!WARNING]\n"
        "> **Multiple Equilibrium Branches Near Stall**: On high-camber airfoils (e.g., `NACA 8412` near `α = -8°` / `Cl = 0.0`, `NACA 4412` at `-12°..-14°`, `NACA 23012` at `-12°`), "
        "both attached and massively separated equilibria can exist. When SwiftFoil and XFOIL land on opposite branches, drag differs by hundreds of counts (`~100–190` vs. `~1100+` counts), "
        "dominating full-range `RMSE(Cd)` despite `<1–2` count agreement across attached conditions.\n"
    )
    lines.append(
        "- **XFOIL 6.99 Reference Behavior**: `xfoil.exe` (XFOIL 6.99, © 2000 Mark Drela & Harold Youngren, GPL) is an external compiled Fortran reference binary — "
        "not a SwiftFoil runtime dependency. It prints `PACC` polars rounded to 7 columns, occasionally skips non-converging stall points or hits the `30 s` subprocess timeout, "
        "and restarts boundary layers with `INIT` when switching to the negative-`α` / negative-`Cl` branch.\n"
        "- **Pure-IBL vs. Hybrid Solver Mode**: This report benchmarks SwiftFoil's **default hybrid mode** (`allow_amn=True`, `no_smart=False`), "
        "keeping `AeroMoE` fallback points strictly separated from coupled physics metrics (`IBL` / `IBL+NN`). "
        "When `AeroMoE_Net` is absent (or `--no-amn` is passed), SwiftFoil runs purely in `IBL` mode without neural pre-seeding or fallback.\n"
        "- **Subsonic Compressibility Scope**: Suite C stops at `M = 0.6` (subsonic Kármán–Tsien compressibility); transonic shock-capturing is outside panel+IBL scope.\n"
        "- **Exact-Zero Target Mapping**: Following `swiftfoil/cli.py`, exact `α = 0.0°` and `Cl = 0.0` sweep targets are perturbed to `0.001°` and `0.0001` respectively.\n"
        "- **Single-Machine Timing**: Wall-clock timings reflect one local run (with Numba JIT warmed before Suite A) and include Python orchestration and `xfoil.exe` subprocess I/O overhead; they are not isolated microbenchmarks.\n"
    )

    # Reproduction
    lines.append("## Reproducing This Benchmark\n")
    lines.append("```bash")
    lines.append("# Full benchmark against local xfoil.exe (regenerates JSON, all 7 plots, and both Markdown reports)")
    lines.append("python run_xfoil_benchmark.py")
    lines.append("")
    lines.append("# Regenerate plots and Markdown reports from existing xfoil_benchmark_results.json (no xfoil.exe needed)")
    lines.append("python run_xfoil_benchmark.py --replot")
    lines.append("")
    lines.append("# Re-run only Suite D (transition/trip/-Tu/-ks) and refresh plots + reports")
    lines.append("python run_xfoil_benchmark.py --refresh-suite-d")
    lines.append("```\n")
    lines.append(
        "> [!TIP]\n"
        "> Place `xfoil.exe` in the repository root (or ensure `xfoil` is on your `PATH`). "
        "`AeroMoE_Net` is optional; see [Installation Guide](INSTALLATION.md) for setup details.\n"
    )

    DOCS_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    DOCS_REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")

    # ------------------------------------------------------------------
    # Build concise root XFOIL_COMPARISON.md summary + pointer
    # ------------------------------------------------------------------
    root_lines: List[str] = []
    root_lines.append("# SwiftFoil vs. XFOIL 6.99 — Benchmark Summary\n")
    root_lines.append(
        "> **Full report moved to [`docs/XFOIL_COMPARISON.md`](docs/XFOIL_COMPARISON.md).** "
        "This root summary is kept for backwards compatibility with existing links and references.\n"
    )
    root_lines.append(
        f"Benchmarked on commit `{meta['git_commit']}` against XFOIL `{meta['xfoil_version']}` (`{meta['xfoil_binary']}`) "
        f"using identical 160-panel coordinates (`{amn_label}`, `{meta['timestamp_utc']}`).\n"
    )
    root_lines.append("## Headline Metrics (Suites A–E Viscous Sweeps)\n")
    root_lines.append("| Metric | Full Range (All Paired Suites A–E) | Attached Core (Suite A, $-4^\\circ \\le \\alpha \\le +10^\\circ$) |")
    root_lines.append("| :--- | :---: | :---: |")
    root_lines.append(f"| Operating Points Evaluated | **{overall['n_req']}** | **{att['n']} paired** |")
    root_lines.append(f"| XFOIL 6.99 Converged | **{overall['xf_conv']}/{overall['n_req']} ({_pct(overall['xf_conv'], overall['n_req'])})** | — |")
    root_lines.append(f"| SwiftFoil Physics Converged (`IBL` / `IBL+NN`) | **{overall['sf_phys_conv']}/{overall['n_req']} ({_pct(overall['sf_phys_conv'], overall['n_req'])})** | — |")
    root_lines.append(f"| SwiftFoil Total Converged (incl. `AeroMoE`) | **{overall['sf_total_conv']}/{overall['n_req']} ({_pct(overall['sf_total_conv'], overall['n_req'])})** | — |")
    root_lines.append(f"| $\\text{{MAE}}(C_l)$ / $\\text{{RMSE}}(C_l)$ | **{_fmt(op['mae_cl'], '.4f')}** / {_fmt(op['rmse_cl'], '.4f')} | **{_fmt(att['mae_cl'], '.4f')}** / {_fmt(att['rmse_cl'], '.4f')} |")
    root_lines.append(f"| $\\text{{MAE}}(C_d)$ / $\\text{{RMSE}}(C_d)$ (counts) | **{_fmt(op['mae_cd_cnt'], '.2f')}** / {_fmt(op['rmse_cd_cnt'], '.2f')} | **{_fmt(att['mae_cd_cnt'], '.2f')}** / {_fmt(att['rmse_cd_cnt'], '.2f')} |")
    root_lines.append(f"| $\\text{{MAE}}(C_m)$ / $\\text{{RMSE}}(C_m)$ | **{_fmt(op['mae_cm'], '.4f')}** / {_fmt(op['rmse_cm'], '.4f')} | **{_fmt(att['mae_cm'], '.4f')}** / {_fmt(att['rmse_cm'], '.4f')} |")
    root_lines.append(f"| $\\text{{MAE}}(X_{{tr,u}})$ / $\\text{{RMSE}}(X_{{tr,u}})$ (c) | **{_fmt(op['mae_xtu'], '.4f')}** / {_fmt(op['rmse_xtu'], '.4f')} | **{_fmt(att['mae_xtu'], '.4f')}** / {_fmt(att['rmse_xtu'], '.4f')} |\n")
    root_lines.append(
        "### Quick Links\n"
        "- [Full Multi-Parameter Benchmark Report (`docs/XFOIL_COMPARISON.md`)](docs/XFOIL_COMPARISON.md)\n"
        "- [Pure-IBL Formula Improvements (`docs/benchmarks/IBL_FORMULA_IMPROVEMENTS.md`)](docs/benchmarks/IBL_FORMULA_IMPROVEMENTS.md)\n"
        "- [Benchmarks & Validation Hub (`docs/BENCHMARKS_AND_VALIDATION.md`)](docs/BENCHMARKS_AND_VALIDATION.md)\n"
        "- [Raw Benchmark Data (`xfoil_benchmark_results.json`)](xfoil_benchmark_results.json)\n"
    )
    root_lines.append("### Comparison Plots\n")
    root_lines.append(f"![NACA Families Polars]({plot_paths['fig1']})\n")
    root_lines.append(
        f"- [01 — NACA Families Polars]({plot_paths['fig1']})\n"
        f"- [02 — Custom CST, .dat, and Flapped Airfoils]({plot_paths['fig2']})\n"
        f"- [03 — Reynolds Number & Zero-Lift Sweep]({plot_paths['fig3']})\n"
        f"- [04 — Mach Compressibility Sweep]({plot_paths['fig4']})\n"
        f"- [05 — Transition, Forced Trips & `-Tu`/`-ks` Sync]({plot_paths['fig5']})\n"
        f"- [06 — Target-$C_l$ Mode & Inviscid Parity]({plot_paths['fig6']})\n"
        f"- [07 — Boundary-Layer Profiles & Runtime Summary]({plot_paths['fig7']})\n"
    )
    root_lines.append("```bash\npython run_xfoil_benchmark.py\n```\n")
    ROOT_REPORT_PATH.write_text("\n".join(root_lines), encoding="utf-8")


if __name__ == "__main__":
    import sys

    if "--refresh-suite-d" in sys.argv and RESULTS_JSON.exists():
        warmup_swiftfoil()
        results = _restore_float_keys(json.loads(RESULTS_JSON.read_text(encoding="utf-8")))
        results["metadata"] = _collect_metadata()
        results["suite_d"] = run_suite_d()
        RESULTS_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    elif "--replot" in sys.argv and RESULTS_JSON.exists():
        results = _restore_float_keys(json.loads(RESULTS_JSON.read_text(encoding="utf-8")))
    else:
        results = run_all_benchmarks()
    plots = generate_plots(results)
    write_markdown_report(results, plots)
    print(f"[DONE] Wrote {DOCS_REPORT_PATH}, {ROOT_REPORT_PATH}, and {len(plots)} figures.")
