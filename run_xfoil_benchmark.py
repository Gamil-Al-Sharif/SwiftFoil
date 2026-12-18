"""
==============================================================================
FILE: run_xfoil_benchmark.py
PROJECT: SwiftFoil — High-Performance Coupled Aerodynamic Solver
DEVELOPER: Gamil Abdullah Al-Sharif & Yahya Abdullah Al-Wazer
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
REPORT_PATH = REPO_ROOT / "XFOIL_COMPARISON.md"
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

    def _err_block(keys: List[float]) -> Dict[str, Any]:
        if not keys:
            return {"n": 0, "mae_cl": None, "rmse_cl": None, "mae_cd_cnt": None, "mae_cm": None, "mae_xtu": None, "mae_xtl": None, "mae_alpha": None}
        cl_err = [abs(sf_map[k]["cl"] - xf_map[k]["cl"]) for k in keys]
        cd_cnt = [abs(sf_map[k]["cd"] - xf_map[k]["cd"]) * 1e4 for k in keys]
        cm_err = [abs(sf_map[k]["cm"] - xf_map[k]["cm"]) for k in keys]
        xtu_err = [abs(sf_map[k]["xt_up"] - xf_map[k]["xt_up"]) for k in keys]
        xtl_err = [abs(sf_map[k]["xt_lo"] - xf_map[k]["xt_lo"]) for k in keys]
        a_err = [abs(sf_map[k]["alpha"] - xf_map[k]["alpha"]) for k in keys]
        return {
            "n": len(keys),
            "mae_cl": float(np.mean(cl_err)),
            "rmse_cl": float(np.sqrt(np.mean(np.square(cl_err)))),
            "mae_cd_cnt": float(np.mean(cd_cnt)),
            "mae_cm": float(np.mean(cm_err)),
            "mae_xtu": float(np.mean(xtu_err)),
            "mae_xtl": float(np.mean(xtl_err)),
            "mae_alpha": float(np.mean(a_err)),
        }

    return {
        "n_req": n_req,
        "xf_conv": xf_conv,
        "sf_phys_conv": sf_phys,
        "sf_total_conv": sf_total,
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


def run_all_benchmarks() -> Dict[str, Any]:
    warmup_swiftfoil()
    data: Dict[str, Any] = {"suite_a": {}, "suite_b": {}, "suite_c": {}, "suite_d": {}, "suite_e": {}, "suite_f": {}}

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


def write_markdown_report(data: Dict[str, Any], plot_paths: Dict[str, str]) -> None:
    sa = data["suite_a"]
    lines: List[str] = []
    lines.append("# SwiftFoil vs. XFOIL 6.99 — Comprehensive Multi-Parameter Benchmark\n")
    lines.append(
        "> Generated directly against `xfoil.exe` (XFOIL Version 6.99) using identical 160-panel geometry coordinates, boundary-layer settings, and `PACC` / `DUMP` / `CPWR` ground-truth outputs.\n"
    )

    # Aggregate global viscous KPIs across suites A-E (excluding inviscid-only cases from viscous drag average)
    all_phys_cl, all_phys_cd, all_phys_cm, all_phys_xtu = [], [], [], []
    tot_pts = tot_xf = tot_sf_phys = tot_sf_all = 0
    for grp in [data["suite_a"].values(), data["suite_b"]["naca2412"].values(), data["suite_b"]["naca8412"].values(),
                data["suite_c"]["naca2412"].values(), data["suite_c"]["naca8412"].values(),
                data["suite_d"].values(), data["suite_e"]["cl_mode"].values()]:
        for entry in grp:
            st = entry["stats"]
            tot_pts += st["n_req"]
            tot_xf += st["xf_conv"]
            tot_sf_phys += st["sf_phys_conv"]
            tot_sf_all += st["sf_total_conv"]
            p = st["phys"]
            if p["n"] > 0 and p["mae_cl"] is not None:
                all_phys_cl.append((p["n"], p["mae_cl"]))
                all_phys_cm.append((p["n"], p["mae_cm"]))
                if p["mae_cd_cnt"] is not None:
                    all_phys_cd.append((p["n"], p["mae_cd_cnt"]))
                if p["mae_xtu"] is not None:
                    all_phys_xtu.append((p["n"], p["mae_xtu"]))

    def _wavg(pairs):
        w_sum = sum(w for w, _ in pairs)
        return sum(w * v for w, v in pairs) / w_sum if w_sum > 0 else 0.0

    # Attached-regime subset (-4 deg <= alpha <= +10 deg) across Suite A
    att_cl, att_cd, att_cm, att_xtu = [], [], [], []
    for e in sa.values():
        sf_m, xf_m = e["sf"], e["xf"]
        for k in sf_m:
            a_v = float(k)
            if -4.0 <= a_v <= 10.0 and k in xf_m and not sf_m[k].get("is_neural", False):
                att_cl.append((1, abs(sf_m[k]["cl"] - xf_m[k]["cl"])))
                att_cd.append((1, abs(sf_m[k]["cd"] - xf_m[k]["cd"]) * 1e4))
                att_cm.append((1, abs(sf_m[k]["cm"] - xf_m[k]["cm"])))
                att_xtu.append((1, abs(sf_m[k]["xt_up"] - xf_m[k]["xt_up"])))

    lines.append("## Executive Summary\n")
    lines.append("| Metric | Full Range (All Paired Suites A–E) | Attached Core (Suite A, $-4^\\circ \\le \\alpha \\le +10^\\circ$) |")
    lines.append("| :--- | :---: | :---: |")
    lines.append(f"| Total Operating Points Evaluated | **{tot_pts}** | **{len(att_cl)} paired** |")
    lines.append(f"| XFOIL 6.99 Converged Points | **{tot_xf} / {tot_pts} ({100.0 * tot_xf / tot_pts:.1f}%)** | — |")
    lines.append(f"| SwiftFoil Coupled Physics Converged (`IBL` / `IBL+NN`) | **{tot_sf_phys} / {tot_pts} ({100.0 * tot_sf_phys / tot_pts:.1f}%)** | — |")
    lines.append(f"| SwiftFoil Total Converged (incl. `AeroMoE` Stall Fallback) | **{tot_sf_all} / {tot_pts} ({100.0 * tot_sf_all / tot_pts:.1f}%)** | — |")
    lines.append(f"| Weighted Physics $\\text{{MAE}}(C_l)$ vs. XFOIL 6.99 | **{_wavg(all_phys_cl):.4f}** | **{_wavg(att_cl):.4f}** |")
    lines.append(f"| Weighted Physics $\\text{{MAE}}(C_d)$ vs. XFOIL 6.99 | **{_wavg(all_phys_cd):.2f} counts** | **{_wavg(att_cd):.2f} counts** |")
    lines.append(f"| Weighted Physics $\\text{{MAE}}(C_m)$ vs. XFOIL 6.99 | **{_wavg(all_phys_cm):.4f}** | **{_wavg(att_cm):.4f}** |")
    lines.append(f"| Weighted Physics $\\text{{MAE}}(X_{{tr,u}})$ vs. XFOIL 6.99 | **{_wavg(all_phys_xtu):.4f} c** | **{_wavg(att_xtu):.4f} c** |\n")

    # Suite A
    lines.append("## 1. Suite A — Diverse Airfoil Families ($Re = 1\\times 10^6$, $M = 0.0$, $N_{crit} = 9.0$)\n")
    lines.append("Polars span $-14^\\circ$ to $+18^\\circ$ (`1°` step on NACA `0012`/`2412`/`4412`/`8412`; `-12°` to `+16°` step `2°` on `.dat`/CST/Flap).\n")
    lines.append("| Airfoil | Category | $t_{max}$ | XFOIL Conv | SF Physics Conv | SF Total Conv | Physics MAE($C_l$) | Physics MAE($C_d$ cnt) | Physics MAE($C_m$) | Physics MAE($X_{tr,u}$) | SF Time (s) | XFOIL Time (s) |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for e in sa.values():
        st, p, g = e["stats"], e["stats"]["phys"], e["geo"]
        lines.append(
            f"| {e['label']} | {e['category']} | {g['t_max']*100:.1f}% | "
            f"{st['xf_conv']}/{st['n_req']} | {st['sf_phys_conv']}/{st['n_req']} | {st['sf_total_conv']}/{st['n_req']} | "
            f"{_fmt(p['mae_cl'], '.4f')} | {_fmt(p['mae_cd_cnt'], '.2f')} | {_fmt(p['mae_cm'], '.4f')} | {_fmt(p['mae_xtu'], '.4f')} | "
            f"{e['sf_ms']/1000:.2f} | {e['xf_ms']/1000:.2f} |"
        )
    lines.append("")
    lines.append(f"![NACA Families Polars]({plot_paths['fig1']})\n")
    lines.append(f"![Custom CST and Flap Polars]({plot_paths['fig2']})\n")

    # Suite B
    lines.append("## 2. Suite B — Reynolds Number Scaling ($10^5$ to $6\\times 10^6$) & Zero-Lift ($C_l = 0.0$)\n")
    lines.append("| Airfoil | $Re$ | XFOIL Conv | SF Phys Conv | Physics MAE($C_l$) | Physics MAE($C_d$ cnt) | Physics MAE($C_m$) | Physics MAE($X_{tr,u}$) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for fid, fname in [("naca2412", "NACA 2412"), ("naca8412", "NACA 8412")]:
        for re_k, re_e in data["suite_b"][fid].items():
            st, p = re_e["stats"], re_e["stats"]["phys"]
            lines.append(
                f"| {fname} | {re_e['Re']:.0e} | {st['xf_conv']}/{st['n_req']} | {st['sf_phys_conv']}/{st['n_req']} | "
                f"{_fmt(p['mae_cl'], '.4f')} | {_fmt(p['mae_cd_cnt'], '.2f')} | {_fmt(p['mae_cm'], '.4f')} | {_fmt(p['mae_xtu'], '.4f')} |"
            )
    lines.append("\n### Zero-Lift ($C_l = 0.0$) Across Low Re & Moderate Mach\n")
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
    lines.append(f"![Reynolds and Cl=0 Comparison]({plot_paths['fig3']})\n")

    # Suite C
    lines.append("## 3. Suite C — Mach Compressibility Sweep ($M \\in [0.0, 0.6]$, $Re = 3\\times 10^6$)\n")
    lines.append("| Airfoil | Mach | XFOIL Conv | SF Phys Conv | Physics MAE($C_l$) | Physics MAE($C_d$ cnt) | Physics MAE($C_m$) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for fid, fname in [("naca2412", "NACA 2412"), ("naca8412", "NACA 8412")]:
        for mk, me in data["suite_c"][fid].items():
            st, p = me["stats"], me["stats"]["phys"]
            lines.append(
                f"| {fname} | {me['Mach']:.1f} | {st['xf_conv']}/{st['n_req']} | {st['sf_phys_conv']}/{st['n_req']} | "
                f"{_fmt(p['mae_cl'], '.4f')} | {_fmt(p['mae_cd_cnt'], '.2f')} | {_fmt(p['mae_cm'], '.4f')} |"
            )
    lines.append("")
    lines.append(f"![Mach Compressibility Sweep]({plot_paths['fig4']})\n")

    # Suite D
    lines.append("## 4. Suite D — Transition ($N_{crit}$, Forced Trips $X_{tr}$, & `-Tu`/`-ks` Environmental Sync)\n")
    lines.append("| Case (NACA 2412, $Re=10^6$) | Effective $N_{crit}$ | XFOIL Conv | SF Phys Conv | Physics MAE($C_d$ cnt) | Physics MAE($X_{tr,u}$) | Physics MAE($X_{tr,l}$) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for de in data["suite_d"].values():
        st, p = de["stats"], de["stats"]["phys"]
        lines.append(
            f"| {de['label']} | {de['eff_ncrit']:.3f} | {st['xf_conv']}/{st['n_req']} | {st['sf_phys_conv']}/{st['n_req']} | "
            f"{_fmt(p['mae_cd_cnt'], '.2f')} | {_fmt(p['mae_xtu'], '.4f')} | {_fmt(p['mae_xtl'], '.4f')} |"
        )
    lines.append("")
    lines.append(f"![Transition Ncrit Trips Tu ks]({plot_paths['fig5']})\n")

    # Suite E
    lines.append("## 5. Suite E — Target-$C_l$ Mode (`--cl`) & Inviscid Potential Flow (`visc=False`)\n")
    lines.append("| Mode / Airfoil | Targets | XFOIL Conv | SF Phys Conv | MAE($\\alpha$) (deg) | MAE($C_l$) | MAE($C_d$ cnt) | MAE($C_m$) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for fid, fname in [("naca2412", "Target-$C_l$: NACA 2412"), ("naca8412", "Target-$C_l$: NACA 8412")]:
        ce = data["suite_e"]["cl_mode"][fid]
        st, p = ce["stats"], ce["stats"]["phys"]
        lines.append(f"| {fname} ($M=0.2$) | 0.0..1.25 | {st['xf_conv']}/{st['n_req']} | {st['sf_phys_conv']}/{st['n_req']} | {_fmt(p['mae_alpha'], '.4f')} | {_fmt(p['mae_cl'], '.5f')} | {_fmt(p['mae_cd_cnt'], '.2f')} | {_fmt(p['mae_cm'], '.4f')} |")
    for fid, fname in [("naca0012", "Inviscid: NACA 0012"), ("naca2412", "Inviscid: NACA 2412")]:
        ie = data["suite_e"]["inviscid"][fid]
        st, p = ie["stats"], ie["stats"]["phys"]
        lines.append(f"| {fname} | -8..+12° | {st['xf_conv']}/{st['n_req']} | {st['sf_phys_conv']}/{st['n_req']} | 0.0000 | {_fmt(p['mae_cl'], '.5f')} | 0.00 | {_fmt(p['mae_cm'], '.5f')} |")
    lines.append("")
    lines.append(f"![Target Cl and Inviscid]({plot_paths['fig6']})\n")

    # Suite F & G
    lines.append("## 6. Suite F & G — Surface / Boundary-Layer Distributions & Performance\n")
    for fentry in data["suite_f"].values():
        sf_s, xf_s = fentry["sf_scalar"], fentry["xf_scalar"]
        if sf_s and xf_s:
            lines.append(
                f"- **{fentry['label']}**: SwiftFoil (`{sf_s['solver']}`): $C_l={sf_s['cl']:.4f}, C_d={sf_s['cd']:.5f}, C_m={sf_s['cm']:.4f}, X_{{tr,u}}={sf_s['xt_up']:.3f}$ vs. XFOIL 6.99: $C_l={xf_s['cl']:.4f}, C_d={xf_s['cd']:.5f}, C_m={xf_s['cm']:.4f}, X_{{tr,u}}={xf_s['xt_up']:.3f}$\n"
            )
    lines.append(f"![BL Profiles and Summary]({plot_paths['fig7']})\n")

    lines.append("## 7. Key Technical Findings & Solver Diagnostics\n")
    e387_f = data["suite_f"]["e387_a6_re2e5"]
    e387_sf = e387_f.get("sf_scalar") or {}
    e387_xf = e387_f.get("xf_scalar") or {}
    tu_ks_p = data["suite_d"]["tu_ks_sync"]["stats"]["phys"]
    cl24_p = data["suite_e"]["cl_mode"]["naca2412"]["stats"]["phys"]
    inv_cls = [
        (data["suite_e"]["inviscid"][fid]["stats"]["phys"].get("mae_cl") or 0.0)
        for fid in ("naca0012", "naca2412")
    ]
    inv_cms = [
        (data["suite_e"]["inviscid"][fid]["stats"]["phys"].get("mae_cm") or 0.0)
        for fid in ("naca0012", "naca2412")
    ]
    fast_sf_times = [sa[k]["sf_ms"] / 1000.0 for k in ("naca0012", "naca2412", "cst_airfoil", "naca0012_flap")]
    fast_xf_times = [sa[k]["xf_ms"] / 1000.0 for k in ("naca0012", "naca2412", "cst_airfoil", "naca0012_flap")]
    slow_sf_entry = max(sa.values(), key=lambda item: item["sf_ms"])
    lines.append(
        f"- **High-Precision Attached & Separation-Bubble Physics**: Across the attached polar core (`-4° <= alpha <= +10°`), SwiftFoil reproduces XFOIL 6.99 closely in `Cl`, `Cd`, `Cm`, and free transition `Xtr`. On **Eppler 387** at `Re = 2e5, alpha = 6°`, SwiftFoil captures the laminar separation bubble displacement peak (`delta*`), predicting `Cl = {_fmt(e387_sf.get('cl'), '.4f')}` (`{_fmt(e387_xf.get('cl'), '.4f')}` in XFOIL), `Cd = {_fmt(e387_sf.get('cd'), '.5f')}` (`{_fmt(e387_xf.get('cd'), '.5f')}` in XFOIL), and `Xtr_u = {_fmt(e387_sf.get('xt_up'), '.3f')}` (`{_fmt(e387_xf.get('xt_up'), '.3f')}` in XFOIL)."
    )
    lines.append(
        f"- **Superior Stall & Cliff Convergence**: Across all {tot_pts} viscous evaluations, SwiftFoil converged **{100.0 * tot_sf_phys / tot_pts:.1f}% ({tot_sf_phys}/{tot_pts})** purely in its coupled IBL solver (`IBL` / `IBL+NN`) and **{100.0 * tot_sf_all / tot_pts:.1f}% ({tot_sf_all}/{tot_pts})** with `AeroMoE` fallback, compared to **{100.0 * tot_xf / tot_pts:.1f}% ({tot_xf}/{tot_pts})** in XFOIL 6.99."
    )
    lines.append(
        "- **Post-Stall / Bifurcation Branches Explain Aggregate Drag Outliers**: On high-camber **NACA 8412** near `alpha = -8°` (`Cl = 0.0` cliff), **NACA 4412** at `-12°..-14°`, and **NACA 23012** at `-12°`, multiple physically valid equilibrium branches exist (attached vs. massively separated lower-surface flow), where one solver settles on the attached branch (`Cd ~ 100–190` counts) while the other settles on the separated branch (`Cd ~ 1100+` counts). Both `Mach = 0.4` (`NACA 8412`) and `NACA 8412 Cl = 0.0` at `Re = 1e6` exhibit this exact branch bifurcation."
    )
    lines.append(
        f"- **Environmental `-Tu` / `-ks` & `Ncrit` Parity**: Running SwiftFoil with `-Tu 0.002 -ks 0.0005` (`effective Ncrit = 4.985`) matched XFOIL configured at `N = 4.985` to **{_fmt(tu_ks_p.get('mae_cd_cnt'), '.2f')} counts MAE($C_d$)** and **{_fmt(tu_ks_p.get('mae_xtu'), '.4f')} c MAE($X_{{tr,u}}$)**."
    )
    lines.append(
        f"- **Target-$C_l$, Compressibility, & Inviscid Parity**: `NACA 2412` Target-$C_l$ (`0.0..1.25` at `M = 0.2`) achieved `MAE(alpha) = {_fmt(cl24_p.get('mae_alpha'), '.4f')}°` and `MAE(Cd) = {_fmt(cl24_p.get('mae_cd_cnt'), '.2f')} counts`; Inviscid potential flow matched within `{min(inv_cls):.5f}–{max(inv_cls):.5f} Cl` and `<= {max(inv_cms):.5f} Cm`."
    )
    t30 = data["suite_d"]["trip_30"]["stats"]["phys"]
    ta = data["suite_d"]["trip_asym"]["stats"]["phys"]
    lines.append(
        f"- **Forced Transition Trips (`--xtr`) XFOIL Parity**: Across symmetric (`Xtr = (0.30, 0.30)`) and asymmetric (`Xtr = (0.05, 0.50)`) trips on **NACA 2412**, SwiftFoil reproduces XFOIL 6.99 to **{_fmt(t30['mae_cd_cnt'], '.2f')} / {_fmt(ta['mae_cd_cnt'], '.2f')} counts MAE($C_d$)**, **{_fmt(t30['mae_xtu'], '.4f')} / {_fmt(ta['mae_xtu'], '.4f')} c MAE($X_{{tr,u}}$)**, and **{_fmt(t30['mae_xtl'], '.4f')} / {_fmt(ta['mae_xtl'], '.4f')} c MAE($X_{{tr,l}}$)** — clamping transition sharply at the requested trip while seamlessly yielding to natural $e^N$ transition whenever natural amplification reaches $N_{{crit}}$ upstream."
    )
    lines.append(
        f"- **Wall-Clock Runtime**: On well-behaved airfoils (`NACA 0012`, `2412`, `CST Custom`, `NACA 0012 + Flap`), warmed SwiftFoil sweeps complete a 15–33 point polar in **{min(fast_sf_times):.1f}–{max(fast_sf_times):.1f} s** (vs. native Fortran `xfoil.exe`'s **{min(fast_xf_times):.1f}–{max(fast_xf_times):.1f} s**). Slowest Suite A polar: **{slow_sf_entry['label']}** in **{slow_sf_entry['sf_ms']/1000.0:.1f} s**.\n"
    )

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    import sys

    if "--refresh-suite-d" in sys.argv and RESULTS_JSON.exists():
        warmup_swiftfoil()
        results = _restore_float_keys(json.loads(RESULTS_JSON.read_text(encoding="utf-8")))
        results["suite_d"] = run_suite_d()
        RESULTS_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    elif "--replot" in sys.argv and RESULTS_JSON.exists():
        results = _restore_float_keys(json.loads(RESULTS_JSON.read_text(encoding="utf-8")))
    else:
        results = run_all_benchmarks()
    plots = generate_plots(results)
    write_markdown_report(results, plots)
    print(f"[DONE] Wrote {REPORT_PATH} and {len(plots)} figures.")
