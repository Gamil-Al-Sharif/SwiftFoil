# SwiftFoil vs. XFOIL 6.99 — Comprehensive Multi-Parameter Benchmark

> Head-to-head validation of **SwiftFoil** against native **XFOIL 6.99** (`xfoil.exe`) using identical 160-panel coordinates, transition settings, and `PACC` / `DUMP` / `CPWR` outputs.

![Commit](https://img.shields.io/badge/commit-1145dea-0284c7?style=flat-square) ![XFOIL](https://img.shields.io/badge/reference-XFOIL_6.99-111827?style=flat-square) ![Points](https://img.shields.io/badge/viscous_points-446-16a34a?style=flat-square) ![Convergence](https://img.shields.io/badge/SF_physics_conv-98.0%25-0284c7?style=flat-square) ![Attached MAE Cl](https://img.shields.io/badge/attached_MAE(Cl)-0.0029-7c3aed?style=flat-square) ![Attached MAE Cd](https://img.shields.io/badge/attached_MAE(Cd)-1.01_cnt-ea580c?style=flat-square) ![Solver Mode](https://img.shields.io/badge/mode-hybrid-0f766e?style=flat-square) ![Python](https://img.shields.io/badge/python-3.13.7-3776ab?style=flat-square)

**Related docs:** [Documentation Index](INDEX.md) · [Benchmarks & Validation Hub](BENCHMARKS_AND_VALIDATION.md) · [Pure-IBL Formula Improvements](benchmarks/IBL_FORMULA_IMPROVEMENTS.md) · [Root Summary Pointer](../XFOIL_COMPARISON.md) · [Raw JSON Results](../xfoil_benchmark_results.json)

## Table of Contents

1. [Executive Summary](#executive-summary)
2. [Methodology & Solver Configuration](#methodology--solver-configuration)
3. [Suite A — Diverse Airfoil Families](#suite-a--diverse-airfoil-families)
4. [Suite B — Reynolds Number Scaling & Zero-Lift](#suite-b--reynolds-number-scaling--zero-lift)
5. [Suite C — Mach Compressibility Sweep](#suite-c--mach-compressibility-sweep)
6. [Suite D — Transition Modeling (`Ncrit`, Forced Trips, `-Tu`/`-ks`)](#suite-d--transition-modeling)
7. [Suite E — Target-`Cl` Mode & Inviscid Potential Flow](#suite-e--target-cl-mode--inviscid-potential-flow)
8. [Suite F — Surface & Boundary-Layer Distributions](#suite-f--surface--boundary-layer-distributions)
9. [Accuracy & Convergence Analysis](#accuracy--convergence-analysis)
10. [Wall-Clock Runtime Notes](#wall-clock-runtime-notes)
11. [Caveats, Limitations & Reference Behavior](#caveats-limitations--reference-behavior)
12. [Reproducing This Benchmark](#reproducing-this-benchmark)

## Executive Summary

Across **446 viscous sweep operating points** spanning Suites A–E (10 airfoil families, `Re = 1e5–6e6`, `Mach = 0.0–0.6`, natural/forced/environmental transition, and target-`Cl` sweeps), SwiftFoil converged **98.0% (437/446)** in its coupled viscous physics solver (`IBL` / `IBL+NN`) and **100.0% (446/446)** including `AeroMoE` stall fallback, compared to **94.2% (420/446)** for XFOIL 6.99.

| Metric | Full Range (All Paired Suites A–E) | Attached Core (Suite A, $-4^\circ \le \alpha \le +10^\circ$) | All SF incl. `AeroMoE` (Suites A–E) |
| :--- | :---: | :---: | :---: |
| Operating Points Evaluated | **446** | **—** | **446** |
| XFOIL 6.99 Converged | **420 / 446 (94.2%)** | — | **420 / 446 (94.2%)** |
| SwiftFoil Converged | **437 / 446 (98.0%)** (physics) | — | **446 / 446 (100.0%)** (total) |
| Matched Pairs (`n`) vs. XFOIL 6.99 | **413** | **100** | **420** |
| $\text{MAE}(C_l)$ / $\text{RMSE}(C_l)$ | **0.0091** / 0.0355 | **0.0029** / 0.0038 | 0.0101 / 0.0392 |
| $\text{MAE}(C_d)$ / $\text{RMSE}(C_d)$ (counts) | **12.01** / 70.72 | **1.01** / 2.47 | 13.66 / 74.59 |
| $\text{MAE}(C_m)$ / $\text{RMSE}(C_m)$ | **0.0017** / 0.0049 | **0.0007** / 0.0008 | 0.0023 / 0.0104 |
| $\text{MAE}(X_{tr,u})$ / $\text{RMSE}(X_{tr,u})$ (c) | **0.0013** / 0.0035 | **0.0017** / 0.0057 | 0.0014 / 0.0037 |
| Solver Breakdown (SF points) | `IBL`: 404 · `IBL+NN`: 33 | — | `AeroMoE`: 9 |

### Per-Suite Summary (Coupled Physics vs. XFOIL 6.99)

| Suite | Eval | XFOIL Conv | SF Phys Conv | SF Total Conv | Matched (`n`) | MAE / RMSE ($C_l$) | MAE / RMSE ($C_d$ cnt) | MAE / RMSE ($C_m$) | MAE ($X_{tr,u}$) | Solver Mix |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Suite A (10 Airfoils)** | 222 | 207/222 (93.2%) | 215/222 (96.8%) | 222/222 (100.0%) | 201 | 0.0136 / 0.0504 | 17.78 / 94.20 | 0.0019 / 0.0052 | 0.0014 | IBL:206, IBL+NN:9, AeroMoE:7 |
| **Suite B (Re Sweep)** | 108 | 102/108 (94.4%) | 107/108 (99.1%) | 108/108 (100.0%) | 102 | 0.0054 / 0.0085 | 9.68 / 42.77 | 0.0018 / 0.0053 | 0.0016 | IBL:99, IBL+NN:8, AeroMoE:1 |
| **Suite C (Mach Sweep)** | 56 | 52/56 (92.9%) | 55/56 (98.2%) | 56/56 (100.0%) | 51 | 0.0057 / 0.0073 | 0.89 / 1.42 | 0.0012 / 0.0014 | 0.0011 | IBL:44, IBL+NN:11, AeroMoE:1 |
| **Suite D (Transition)** | 48 | 48/48 (100.0%) | 48/48 (100.0%) | 48/48 (100.0%) | 48 | 0.0034 / 0.0040 | 0.84 / 1.37 | 0.0008 / 0.0010 | 0.0005 | IBL:47, IBL+NN:1 |
| **Suite E (Target-Cl)** | 12 | 11/12 (91.7%) | 12/12 (100.0%) | 12/12 (100.0%) | 11 | 0.0000 / 0.0000 | 28.42 / 92.91 | 0.0042 / 0.0113 | 0.0014 | IBL:8, IBL+NN:4 |
| **Suite E (Inviscid)** *(excl. above)* | 18 | 18/18 | 18/18 | 18/18 | 18 | 0.00017 / 0.00020 | 0.00 / 0.00 | 0.00002 / 0.00003 | — | Inviscid |
| **Suite B (Zero-Lift $C_l=0$)** *(excl. above)* | 48 | 44/48 | 48/48 | 48/48 | 44 | 0.00000 / 0.00000 | 32.44 / 152.53 | 0.0028 / 0.0129 | — | IBL:39, IBL+NN:9 |

> [!NOTE]
> The **446-point** headline viscous KPI covers Suites A, B (`Re` sweep), C (`Mach` sweep), D (transition), and E (target-`Cl`). Suite B's 48 single-point zero-lift solves, Suite E's 18 inviscid points, and Suite F's 2 nodal BL dumps are reported separately above and in their own sections.

## Methodology & Solver Configuration

1. **Shared Geometry & Panelization**: Each airfoil is constructed in SwiftFoil at `npanel = 160` (NACA 4/5-digit generator, `.dat` spline, 8-weight CST, or trailing-edge flap deflection). The exact resulting panel coordinates are exported in CCW order (`af.dat`) to `xfoil.exe` with `PPAR N 160` and `PANE`.
2. **Reference Execution (`xfoil.exe`)**: XFOIL runs inside an isolated temp directory per polar with `PLOP G`, `OPER`, `VISC Re`, `MACH M`, `ITER 300`, `VPAR N Ncrit / XTR xtr_up xtr_lo`, and `PACC pol.tmp`. Positive branches run first (using `ASEQ`/`CSEQ` when uniformly spaced), followed by `INIT` and the negative branch. Each subprocess has a `30 s` wall-clock timeout.
3. **SwiftFoil Execution**: Uses the exact CLI sweep orchestration helpers (`_preseed_neural_polar` and `_solve_sweep_point` from `swiftfoil/cli.py`) with `niglob = 150`, positive/negative outward continuation branches, warm boundary-layer state reuse strictly from converged physics states, and separate tagging of `IBL`, `IBL+NN`, and `AeroMoE` fallback solutions.

> [!IMPORTANT]
> **Solver Mode Used — `Hybrid (AeroMoE_Net Active)`**
> `run_xfoil_benchmark.py` runs SwiftFoil in its **default hybrid configuration** (`no_smart=False`, `allow_amn=True`, `_preseed_neural_polar` enabled when `AeroMoE_Net` is installed and within domain). Points that converge purely in the Newton IBL solver are labeled `IBL`; points that used neural initialization to reach a converged coupled physics residual are labeled `IBL+NN`; points where physics did not converge and fell back to the neural surrogate are labeled `AeroMoE` and **excluded from physics-only error metrics**. For the **strictly pure-IBL (`--no-amn`)** benchmark across the 672-case stress suite (`614/672 = 91.37%`), see [IBL Formula Improvements](benchmarks/IBL_FORMULA_IMPROVEMENTS.md).

### Run Environment & Metadata

| Field | Value |
| :--- | :--- |
| Timestamp (UTC) | `2026-12-19 02:11 UTC` |
| Git Commit | `1145dea` |
| SwiftFoil Version | `1.0.0` |
| Reference Solver | XFOIL `6.99` (`xfoil.exe`) |
| Panel Count | `160` |
| `AeroMoE_Net` Available | `True` |
| Python / OS | `3.13.7` / `Windows-11-10.0.26100-SP0` |
| Scientific Stack | NumPy `2.2.6`, SciPy `1.16.2`, Numba `0.63.1`, Matplotlib `3.10.6` |

## Suite A — Diverse Airfoil Families

Conditions: $Re = 1\times 10^6$, $M = 0.0$, $N_{crit} = 9.0$, free transition ($X_{tr} = 1.0, 1.0$). Polars span $-14^\circ$ to $+18^\circ$ (`1°` step on NACA `0012`/`2412`/`4412`/`8412`) and $-12^\circ$ to $+16^\circ$ (`2°` step on NACA `23012`, `.dat` airfoils, CST Custom, and flapped NACA 0012).

| Airfoil | Category | $t_{max}$ | XF Conv | SF Phys | SF Total | Paired `n` | MAE / RMSE ($C_l$) | MAE / RMSE ($C_d$ cnt) | MAE ($C_m$) | MAE ($X_{tr,u}$) | Solver Mix | SF (s) | XF (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: |
| NACA 0012 | Symmetric NACA | 12.0% | 33/33 | 33/33 | 33/33 | 33 | 0.0085 / 0.0168 | 3.19 / 9.69 | 0.0012 | 0.0004 | IBL:33 | 3.91 | 1.95 |
| NACA 2412 | Standard GA NACA | 12.0% | 33/33 | 33/33 | 33/33 | 33 | 0.0074 / 0.0115 | 3.27 / 5.79 | 0.0014 | 0.0007 | IBL:31, IBL+NN:2 | 6.08 | 1.83 |
| NACA 4412 | Moderate Camber NACA | 12.0% | 30/33 | 33/33 | 33/33 | 30 | 0.0309 / 0.0959 | 53.37 / 190.13 | 0.0039 | 0.0011 | IBL:31, IBL+NN:2 | 11.91 | 6.25 |
| NACA 8412 | High-Camber NACA (8%) | 12.0% | 30/33 | 26/33 | 33/33 | 24 | 0.0065 / 0.0077 | 6.90 / 10.41 | 0.0016 | 0.0020 | IBL:24, IBL+NN:2, AeroMoE:7 | 169.30 | 7.18 |
| NACA 23012 | 5-Digit NACA | 12.0% | 15/15 | 15/15 | 15/15 | 15 | 0.0387 / 0.1163 | 65.83 / 210.07 | 0.0037 | 0.0011 | IBL:14, IBL+NN:1 | 4.39 | 1.56 |
| Eppler 387 | Laminar / Sailplane (.dat) | 9.1% | 9/15 | 15/15 | 15/15 | 9 | 0.0173 / 0.0318 | 21.95 / 42.00 | 0.0009 | 0.0069 | IBL:15 | 4.83 | 30.22 |
| Clark-Y | Flat-Bottom Classic (.dat) | 11.7% | 14/15 | 15/15 | 15/15 | 14 | 0.0069 / 0.0102 | 10.92 / 21.88 | 0.0013 | 0.0013 | IBL:13, IBL+NN:2 | 7.38 | 2.62 |
| SD7037 | Low-Re High-Lift (.dat) | 9.2% | 14/15 | 15/15 | 15/15 | 14 | 0.0052 / 0.0086 | 13.62 / 23.02 | 0.0014 | 0.0020 | IBL:15 | 4.71 | 4.06 |
| CST Custom | 8-Weight CST Parameterized | 15.1% | 14/15 | 15/15 | 15/15 | 14 | 0.0058 / 0.0090 | 1.73 / 2.75 | 0.0012 | 0.0016 | IBL:15 | 2.54 | 2.09 |
| NACA 0012 + Flap (0.75c, 5 deg) | TE Flap Deflection | 12.0% | 15/15 | 15/15 | 15/15 | 15 | 0.0094 / 0.0158 | 2.71 / 5.52 | 0.0015 | 0.0017 | IBL:15 | 2.40 | 1.36 |

![NACA Families Polars](../comparison_plots/01_naca_families_polars.png)

![Custom CST and Flap Polars](../comparison_plots/02_custom_cst_flap_polars.png)

## Suite B — Reynolds Number Scaling & Zero-Lift

Reynolds sweep spans $Re \in [10^5, 6\times 10^6]$ at $M = 0.0, N_{crit} = 9.0$ on NACA 2412 ($\alpha \in [-4^\circ, +12^\circ]$ step `2°`) and high-camber NACA 8412 ($\alpha \in [-6^\circ, +10^\circ]$ step `2°`).

| Airfoil | $Re$ | XF Conv | SF Phys | SF Total | Paired `n` | MAE / RMSE ($C_l$) | MAE / RMSE ($C_d$ cnt) | MAE ($C_m$) | MAE ($X_{tr,u}$) | Solver Mix |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| NACA 2412 | 1e+05 | 9/9 | 9/9 | 9/9 | 9 | 0.0056 / 0.0087 | 5.01 / 11.41 | 0.0009 | 0.0032 | IBL:9 |
| NACA 2412 | 2e+05 | 9/9 | 9/9 | 9/9 | 9 | 0.0050 / 0.0071 | 1.34 / 2.31 | 0.0010 | 0.0015 | IBL:9 |
| NACA 2412 | 5e+05 | 9/9 | 9/9 | 9/9 | 9 | 0.0028 / 0.0041 | 0.78 / 1.53 | 0.0007 | 0.0006 | IBL:9 |
| NACA 2412 | 1e+06 | 9/9 | 9/9 | 9/9 | 9 | 0.0029 / 0.0035 | 0.82 / 1.34 | 0.0007 | 0.0006 | IBL:8, IBL+NN:1 |
| NACA 2412 | 3e+06 | 9/9 | 9/9 | 9/9 | 9 | 0.0030 / 0.0033 | 0.65 / 0.90 | 0.0007 | 0.0007 | IBL:9 |
| NACA 2412 | 6e+06 | 9/9 | 9/9 | 9/9 | 9 | 0.0029 / 0.0032 | 0.75 / 1.06 | 0.0007 | 0.0009 | IBL:7, IBL+NN:2 |
| NACA 8412 | 1e+05 | 6/9 | 8/9 | 9/9 | 6 | 0.0183 / 0.0228 | 44.90 / 61.29 | 0.0051 | 0.0027 | IBL:8, AeroMoE:1 |
| NACA 8412 | 2e+05 | 8/9 | 9/9 | 9/9 | 8 | 0.0053 / 0.0076 | 15.24 / 37.92 | 0.0018 | 0.0006 | IBL:9 |
| NACA 8412 | 5e+05 | 9/9 | 9/9 | 9/9 | 9 | 0.0052 / 0.0057 | 13.34 / 37.87 | 0.0028 | 0.0036 | IBL:7, IBL+NN:2 |
| NACA 8412 | 1e+06 | 7/9 | 9/9 | 9/9 | 7 | 0.0094 / 0.0145 | 53.99 / 140.59 | 0.0075 | 0.0018 | IBL:8, IBL+NN:1 |
| NACA 8412 | 3e+06 | 9/9 | 9/9 | 9/9 | 9 | 0.0048 / 0.0050 | 0.75 / 1.37 | 0.0011 | 0.0019 | IBL:8, IBL+NN:1 |
| NACA 8412 | 6e+06 | 9/9 | 9/9 | 9/9 | 9 | 0.0049 / 0.0053 | 0.80 / 1.05 | 0.0011 | 0.0019 | IBL:8, IBL+NN:1 |

### Zero-Lift ($C_l = 0.0$) Across Low Re & Moderate Mach

Across **NACA 0012 / 2412 / 4412** (`35` paired physics solves), zero-lift drag matched XFOIL 6.99 to **0.48 counts MAE** (`RMSE = 0.85 counts`) and **0.012° MAE($\alpha$)**. Including the deeply separated **NACA 8412** negative-stall cliff (`44` total paired physics solves), overall zero-lift $\text{MAE}(C_d) = 32.44$ counts.

| Airfoil | $Re$ | Mach | SF Solver | SF $\alpha$ (°) | XFOIL $\alpha$ (°) | SF $C_d$ (cnt) | XFOIL $C_d$ (cnt) | $|\Delta C_d|$ (cnt) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| NACA 0012 | 2e+05 | 0.0 | IBL | -0.009 | -0.000 | 101.98 | 102.00 | 0.02 |
| NACA 0012 | 2e+05 | 0.2 | IBL | 0.001 | -0.000 | 101.77 | 101.70 | 0.07 |
| NACA 0012 | 2e+05 | 0.4 | IBL | 0.001 | -0.000 | 102.04 | 101.90 | 0.14 |
| NACA 0012 | 5e+05 | 0.0 | IBL+NN | 0.001 | -0.000 | 61.14 | 61.70 | 0.56 |
| NACA 0012 | 5e+05 | 0.2 | IBL+NN | 0.001 | -0.000 | 62.55 | 62.80 | 0.25 |
| NACA 0012 | 5e+05 | 0.4 | IBL+NN | 0.001 | -0.000 | 66.48 | 66.70 | 0.22 |
| NACA 0012 | 1e+06 | 0.0 | IBL | 0.001 | -0.000 | 53.82 | 54.00 | 0.18 |
| NACA 0012 | 1e+06 | 0.2 | IBL | 0.001 | -0.000 | 54.86 | 55.20 | 0.34 |
| NACA 0012 | 1e+06 | 0.4 | IBL+NN | 0.001 | -0.000 | 58.46 | 58.60 | 0.14 |
| NACA 0012 | 3e+06 | 0.0 | IBL | 0.001 | 0.000 | 50.81 | 51.00 | 0.19 |
| NACA 0012 | 3e+06 | 0.2 | IBL | 0.001 | -0.000 | 51.38 | 51.60 | 0.22 |
| NACA 0012 | 3e+06 | 0.4 | IBL | 0.001 | -0.000 | 53.42 | 53.50 | 0.08 |
| NACA 2412 | 2e+05 | 0.0 | IBL | -1.976 | -2.015 | 110.99 | 111.60 | 0.61 |
| NACA 2412 | 2e+05 | 0.2 | IBL+NN | -2.015 | -2.050 | 113.22 | 113.80 | 0.58 |
| NACA 2412 | 2e+05 | 0.4 | IBL | -2.099 | -2.121 | 121.35 | 121.70 | 0.35 |
| NACA 2412 | 5e+05 | 0.0 | IBL | -2.250 | -2.245 | 77.51 | 78.00 | 0.49 |
| NACA 2412 | 5e+05 | 0.2 | IBL | -2.247 | -2.241 | 79.32 | 79.40 | 0.08 |
| NACA 2412 | 5e+05 | 0.4 | IBL | -2.248 | -2.227 | 83.76 | 84.20 | 0.44 |
| NACA 2412 | 1e+06 | 0.0 | IBL | -2.212 | -2.198 | 66.68 | 66.90 | 0.22 |
| NACA 2412 | 1e+06 | 0.2 | IBL | -2.207 | -2.196 | 67.78 | 67.90 | 0.12 |
| NACA 2412 | 1e+06 | 0.4 | IBL | -2.191 | -2.180 | 71.57 | 71.70 | 0.13 |
| NACA 2412 | 3e+06 | 0.0 | IBL | -2.159 | -2.151 | 58.32 | 58.60 | 0.28 |
| NACA 2412 | 3e+06 | 0.2 | IBL | -2.155 | -2.148 | 59.15 | 59.30 | 0.15 |
| NACA 2412 | 3e+06 | 0.4 | IBL | -2.141 | -2.134 | 61.45 | 61.70 | 0.25 |
| NACA 4412 | 2e+05 | 0.0 | IBL | -4.016 | -4.044 | 167.31 | 167.80 | 0.49 |
| NACA 4412 | 2e+05 | 0.2 | IBL | -4.046 | -4.078 | 170.60 | 173.60 | 3.00 |
| NACA 4412 | 2e+05 | 0.4 | IBL | -3.997 | -4.082 | 186.71 | 190.00 | 3.29 |
| NACA 4412 | 5e+05 | 0.0 | IBL | -4.329 | -4.325 | 102.14 | 102.80 | 0.66 |
| NACA 4412 | 5e+05 | 0.2 | IBL | -4.316 | -4.308 | 104.69 | 104.80 | 0.11 |
| NACA 4412 | 5e+05 | 0.4 | IBL+NN | -4.261 | -4.255 | 113.19 | 113.20 | 0.01 |
| NACA 4412 | 1e+06 | 0.0 | IBL+NN | -4.289 | -4.277 | 81.04 | 81.40 | 0.36 |
| NACA 4412 | 1e+06 | 0.2 | IBL | -4.275 | -4.262 | 82.66 | 83.30 | 0.64 |
| NACA 4412 | 1e+06 | 0.4 | IBL+NN | -4.218 | -4.210 | 87.76 | 88.80 | 1.04 |
| NACA 4412 | 3e+06 | 0.0 | IBL | -4.232 | N/A | 64.94 | N/A | N/A |
| NACA 4412 | 3e+06 | 0.2 | IBL+NN | -4.218 | -4.211 | 65.82 | 66.30 | 0.48 |
| NACA 4412 | 3e+06 | 0.4 | IBL | -4.162 | -4.157 | 68.86 | 69.60 | 0.74 |
| NACA 8412 | 2e+05 | 0.0 | IBL | -9.758 | N/A | 1088.66 | N/A | N/A |
| NACA 8412 | 2e+05 | 0.2 | IBL | -10.062 | -9.833 | 1135.24 | 1140.80 | 5.56 |
| NACA 8412 | 2e+05 | 0.4 | IBL | -11.028 | -13.419 | 1284.51 | 1436.20 | 151.69 |
| NACA 8412 | 5e+05 | 0.0 | IBL | -11.668 | -14.447 | 1162.31 | 1378.10 | 215.79 |
| NACA 8412 | 5e+05 | 0.2 | IBL | -12.035 | -11.880 | 1221.14 | 1228.30 | 7.16 |
| NACA 8412 | 5e+05 | 0.4 | IBL | -13.073 | -12.895 | 1382.23 | 1385.70 | 3.47 |
| NACA 8412 | 1e+06 | 0.0 | IBL | -12.107 | -8.279 | 1164.56 | 188.70 | 975.86 |
| NACA 8412 | 1e+06 | 0.2 | IBL | -12.610 | N/A | 1232.95 | N/A | N/A |
| NACA 8412 | 1e+06 | 0.4 | IBL | -13.863 | -13.145 | 1414.93 | 1374.70 | 40.23 |
| NACA 8412 | 3e+06 | 0.0 | IBL | -8.240 | -8.227 | 96.39 | 92.20 | 4.19 |
| NACA 8412 | 3e+06 | 0.2 | IBL | -8.164 | -8.146 | 107.64 | 101.00 | 6.64 |
| NACA 8412 | 3e+06 | 0.4 | IBL | -13.556 | N/A | 1347.73 | N/A | N/A |

![Reynolds and Cl=0 Comparison](../comparison_plots/03_reynolds_and_cl0_sweep.png)

## Suite C — Mach Compressibility Sweep

Conditions: $M \in [0.0, 0.2, 0.4, 0.6]$, $Re = 3\times 10^6$, $N_{crit} = 9.0$ using Kármán–Tsien compressibility correction.

| Airfoil | Mach | XF Conv | SF Phys | SF Total | Paired `n` | MAE / RMSE ($C_l$) | MAE / RMSE ($C_d$ cnt) | MAE / RMSE ($C_m$) | Solver Mix |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| NACA 2412 | 0.0 | 7/7 | 7/7 | 7/7 | 7 | 0.0030 / 0.0031 | 0.55 / 0.76 | 0.0007 / 0.0007 | IBL:7 |
| NACA 2412 | 0.2 | 7/7 | 7/7 | 7/7 | 7 | 0.0034 / 0.0036 | 0.42 / 0.53 | 0.0008 / 0.0008 | IBL:6, IBL+NN:1 |
| NACA 2412 | 0.4 | 6/7 | 7/7 | 7/7 | 6 | 0.0042 / 0.0046 | 0.79 / 1.18 | 0.0009 / 0.0010 | IBL:7 |
| NACA 2412 | 0.6 | 7/7 | 6/7 | 7/7 | 6 | 0.0058 / 0.0067 | 1.10 / 1.69 | 0.0011 / 0.0012 | IBL:4, IBL+NN:2, AeroMoE:1 |
| NACA 8412 | 0.0 | 7/7 | 7/7 | 7/7 | 7 | 0.0048 / 0.0051 | 0.36 / 0.43 | 0.0011 / 0.0012 | IBL:6, IBL+NN:1 |
| NACA 8412 | 0.2 | 7/7 | 7/7 | 7/7 | 7 | 0.0052 / 0.0054 | 0.43 / 0.52 | 0.0012 / 0.0012 | IBL:5, IBL+NN:2 |
| NACA 8412 | 0.4 | 4/7 | 7/7 | 7/7 | 4 | 0.0043 / 0.0048 | 1.36 / 1.95 | 0.0010 / 0.0011 | IBL:6, IBL+NN:1 |
| NACA 8412 | 0.6 | 7/7 | 7/7 | 7/7 | 7 | 0.0141 / 0.0154 | 2.32 / 2.76 | 0.0027 / 0.0029 | IBL:3, IBL+NN:4 |

![Mach Compressibility Sweep](../comparison_plots/04_mach_compressibility.png)

## Suite D — Transition Modeling

Conditions: NACA 2412, $Re = 1\times 10^6$, $M = 0.0$, $\alpha \in [-2^\circ, +12^\circ]$ step `2°`. Verifies natural $e^N$ sensitivity ($N_{crit} \in \{3, 9, 12\}$), symmetric/asymmetric forced boundary-layer trips (`--xtr`), and environmental freestream turbulence/roughness (`-Tu` / `-ks`) mapping to effective $N_{crit}$.

| Case | Eff. $N_{crit}$ | XF Conv | SF Phys | Paired `n` | MAE / RMSE ($C_d$ cnt) | MAE ($X_{tr,u}$) | MAE ($X_{tr,l}$) | Solver Mix |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Ncrit = 3.0 (High Turb) | 3.000 | 8/8 | 8/8 | 8 | 0.71 / 0.97 | 0.0004 | 0.0068 | IBL:8 |
| Ncrit = 9.0 (Baseline) | 9.000 | 8/8 | 8/8 | 8 | 0.88 / 1.41 | 0.0006 | 0.0006 | IBL:7, IBL+NN:1 |
| Ncrit = 12.0 (Low Turb) | 12.000 | 8/8 | 8/8 | 8 | 0.84 / 1.51 | 0.0007 | 0.0045 | IBL:8 |
| Forced Trip Xtr=(0.30, 0.30) | 9.000 | 8/8 | 8/8 | 8 | 0.89 / 1.38 | 0.0007 | 0.0001 | IBL:8 |
| Asymmetric Trip Xtr=(0.05, 0.50) | 9.000 | 8/8 | 8/8 | 8 | 0.85 / 1.40 | 0.0001 | 0.0000 | IBL:8 |
| Env -Tu 0.002 -ks 0.0005 (N_eff=4.985) | 4.985 | 8/8 | 8/8 | 8 | 0.88 / 1.47 | 0.0006 | 0.0010 | IBL:8 |

![Transition Ncrit Trips Tu ks](../comparison_plots/05_transition_ncrit_trips_tu_ks.png)

## Suite E — Target-$C_l$ Mode & Inviscid Potential Flow

Target-$C_l$ sweeps prescribe $C_l \in [0.0, 1.25]$ (step `0.25`) at $Re = 10^6, M = 0.2, N_{crit} = 9.0$. Inviscid comparisons run `visc=False` across $\alpha \in [-8^\circ, +12^\circ]$ at $M = 0.0$.

| Mode / Airfoil | Targets | XF Conv | SF Phys | Paired `n` | MAE / RMSE ($\alpha$, °) | MAE ($C_l$) | MAE / RMSE ($C_d$ cnt) | MAE / RMSE ($C_m$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Target-$C_l$: NACA 2412 ($M=0.2$) | 0.0..1.25 | 6/6 | 6/6 | 6 | 0.0295 / 0.0346 | 0.00000 | 0.30 / 0.40 | 0.0007 / 0.0009 |
| Target-$C_l$: NACA 8412 ($M=0.2$) | 0.0..1.25 | 5/6 | 6/6 | 5 | 0.0704 / 0.0925 | 0.00000 | 62.15 / 137.81 | 0.0083 / 0.0168 |
| Inviscid: NACA 0012 | -8..+12° | 9/9 | 9/9 | 9 | 0.0000 / 0.0000 | 0.00014 | 0.00 / 0.00 | 0.00001 / 0.00001 |
| Inviscid: NACA 2412 | -8..+12° | 9/9 | 9/9 | 9 | 0.0000 / 0.0000 | 0.00021 | 0.00 / 0.00 | 0.00003 / 0.00005 |

![Target Cl and Inviscid](../comparison_plots/06_target_cl_and_inviscid.png)

## Suite F — Surface & Boundary-Layer Distributions

Nodal comparisons extracted via XFOIL `DUMP` + `CPWR` against SwiftFoil's post-processed surface/BL vectors ($C_p$, $C_f$, $H_k$, $\delta^*$).

| Case | SF Solver | SF $C_l$ / XF $C_l$ | SF $C_d$ / XF $C_d$ (cnt) | SF $C_m$ / XF $C_m$ | SF $X_{tr,u}$ / XF $X_{tr,u}$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **NACA 2412 (alpha=4, Re=1e6, M=0.2)** | `IBL` | 0.7369 / 0.7314 | 70.66 / 70.80 | -0.0590 / -0.0579 | 0.386 / 0.387 |
| **Eppler 387 (alpha=6, Re=2e5, M=0.0)** | `IBL` | 1.0597 / 1.0598 | 130.38 / 129.20 | -0.0797 / -0.0797 | 0.518 / 0.510 |

![BL Profiles and Summary](../comparison_plots/07_bl_profiles_and_summary.png)

## Accuracy & Convergence Analysis

- **Attached Core & Separation-Bubble Fidelity**: Across the attached polar core (`-4° <= α <= +10°`, `100` paired physics points), SwiftFoil achieves $\text{MAE}(C_l) = 0.0029$ (`RMSE = 0.0038`), $\text{MAE}(C_d) = 1.01$ counts (`RMSE = 2.47`), $\text{MAE}(C_m) = 0.0007$, and $\text{MAE}(X_{tr,u}) = 0.0017$ c. On **Eppler 387** (`Re = 2e5, α = 6°`), SwiftFoil resolves the laminar separation bubble displacement peak ($\delta^*$) with `Cl = 1.0597` (XF: `1.0598`), `Cd = 0.01304` (XF: `0.01292`), and `Xtr_u = 0.518` (XF: `0.510`).
- **Higher Stall & Cliff Convergence**: Across all `446` viscous sweep points, SwiftFoil converged **98.0% (437/446)** in coupled physics (`IBL`: `404`, `IBL+NN`: `33`) and **100.0% (446/446)** with `AeroMoE` fallback (`9` pts), versus **94.2% (420/446)** for XFOIL 6.99.
- **Transition, Forced-Trip & Environmental `-Tu`/`-ks` Parity**: Running SwiftFoil with `-Tu 0.002 -ks 0.0005` (`effective Ncrit = 4.985`) matched XFOIL at `N = 4.985` to **0.88 counts MAE($C_d$)** and **0.0006 c MAE($X_{tr,u}$)**. Symmetric (`0.30, 0.30`) and asymmetric (`0.05, 0.50`) forced trips matched to **0.89 / 0.85 counts MAE($C_d$)**, **0.0007 / 0.0001 c MAE($X_{tr,u}$)**, and **0.0001 / 0.0000 c MAE($X_{tr,l}$)**.
- **Target-$C_l$, Compressibility & Inviscid Parity**: `NACA 2412` target-$C_l$ (`0.0..1.25` at `M = 0.2`) achieved `MAE(α) = 0.0295°` and `MAE(Cd) = 0.30 counts`. Inviscid potential flow matched within `0.00014–0.00021 Cl` and `<= 0.00003 Cm`.
- **Zero-Lift Bifurcation Example**: On `NACA 8412` at `Re = 1e6, M = 0.0, Cl = 0.0`, SwiftFoil (`IBL`) settled at `α = -12.107°`, `Cd = 1164.56` cnt while XFOIL 6.99 settled at `α = -8.279°`, `Cd = 188.70` cnt.
- **Post-Stall / Bifurcation Outliers Driving Aggregate Drag RMSE** (10 paired points with $|\Delta C_d| > 100$ counts):
  - `Suite A` / **NACA 4412** at `α=-12°`: SF=`259.0` cnt vs. XF=`1165.2` cnt (`Δ=906.2` cnt, solver=`IBL`)
  - `Suite A` / **NACA 4412** at `α=-14°`: SF=`1433.2` cnt vs. XF=`926.6` cnt (`Δ=506.6` cnt, solver=`IBL`)
  - `Suite A` / **NACA 23012** at `α=-10°`: SF=`368.0` cnt vs. XF=`221.2` cnt (`Δ=146.8` cnt, solver=`IBL`)
  - `Suite A` / **NACA 23012** at `α=-12°`: SF=`1151.4` cnt vs. XF=`351.5` cnt (`Δ=799.9` cnt, solver=`IBL`)
  - `Suite A` / **Eppler 387** at `α=16°`: SF=`1134.2` cnt vs. XF=`1015.4` cnt (`Δ=118.8` cnt, solver=`IBL`)
  - `Suite B` / **NACA 8412 Re=1e+05** at `α=-4°`: SF=`597.0` cnt vs. XF=`699.9` cnt (`Δ=102.9` cnt, solver=`IBL`)
  - `Suite B` / **NACA 8412 Re=2e+05** at `α=-4°`: SF=`299.0` cnt vs. XF=`406.0` cnt (`Δ=107.0` cnt, solver=`IBL`)
  - `Suite B` / **NACA 8412 Re=5e+05** at `α=-6°`: SF=`518.7` cnt vs. XF=`405.1` cnt (`Δ=113.6` cnt, solver=`IBL+NN`)
  - `Suite B` / **NACA 8412 Re=1e+06** at `α=-6°`: SF=`118.7` cnt vs. XF=`490.6` cnt (`Δ=371.9` cnt, solver=`IBL`)
  - `Suite E` / **Target-Cl NACA8412** at `Cl=0.25`: SF=`428.3` cnt vs. XF=`120.1` cnt (`Δ=308.2` cnt, solver=`IBL`)

## Wall-Clock Runtime Notes

| Suite | SwiftFoil Total Wall Time (s) | XFOIL 6.99 Total Wall Time (s) |
| :--- | :---: | :---: |
| Suite A (10 Airfoils) | 217.45 | 59.12 |
| Suite B (Re Sweep) | 134.48 | 19.26 |
| Suite C (Mach Sweep) | 138.17 | 10.60 |
| Suite D (Transition) | 9.86 | 2.75 |
| Suite E (Target-Cl) | 25.55 | 2.55 |
| **Total (Suites A–E)** | **525.51** | **94.27** |

- On well-behaved Suite A airfoils (`NACA 0012`, `2412`, `CST Custom`, `NACA 0012 + Flap`), warmed SwiftFoil sweeps completed 15–33 point polars in **2.4–6.1 s** vs. native Fortran `xfoil.exe`'s **1.4–2.1 s**.
- Slowest Suite A polar: **NACA 8412** in **169.3 s** (driven by high-camber negative-stall bifurcation retries and continuation sub-stepping).

## Caveats, Limitations & Reference Behavior

> [!WARNING]
> **Multiple Equilibrium Branches Near Stall**: On high-camber airfoils (e.g., `NACA 8412` near `α = -8°` / `Cl = 0.0`, `NACA 4412` at `-12°..-14°`, `NACA 23012` at `-12°`), both attached and massively separated equilibria can exist. When SwiftFoil and XFOIL land on opposite branches, drag differs by hundreds of counts (`~100–190` vs. `~1100+` counts), dominating full-range `RMSE(Cd)` despite `<1–2` count agreement across attached conditions.

- **XFOIL 6.99 Reference Behavior**: `xfoil.exe` (XFOIL 6.99, © 2000 Mark Drela & Harold Youngren, GPL) is an external compiled Fortran reference binary — not a SwiftFoil runtime dependency. It prints `PACC` polars rounded to 7 columns, occasionally skips non-converging stall points or hits the `30 s` subprocess timeout, and restarts boundary layers with `INIT` when switching to the negative-`α` / negative-`Cl` branch.
- **Pure-IBL vs. Hybrid Solver Mode**: This report benchmarks SwiftFoil's **default hybrid mode** (`allow_amn=True`, `no_smart=False`), keeping `AeroMoE` fallback points strictly separated from coupled physics metrics (`IBL` / `IBL+NN`). When `AeroMoE_Net` is absent (or `--no-amn` is passed), SwiftFoil runs purely in `IBL` mode without neural pre-seeding or fallback.
- **Subsonic Compressibility Scope**: Suite C stops at `M = 0.6` (subsonic Kármán–Tsien compressibility); transonic shock-capturing is outside panel+IBL scope.
- **Exact-Zero Target Mapping**: Following `swiftfoil/cli.py`, exact `α = 0.0°` and `Cl = 0.0` sweep targets are perturbed to `0.001°` and `0.0001` respectively.
- **Single-Machine Timing**: Wall-clock timings reflect one local run (with Numba JIT warmed before Suite A) and include Python orchestration and `xfoil.exe` subprocess I/O overhead; they are not isolated microbenchmarks.

## Reproducing This Benchmark

```bash
# Full benchmark against local xfoil.exe (regenerates JSON, all 7 plots, and both Markdown reports)
python run_xfoil_benchmark.py

# Regenerate plots and Markdown reports from existing xfoil_benchmark_results.json (no xfoil.exe needed)
python run_xfoil_benchmark.py --replot

# Re-run only Suite D (transition/trip/-Tu/-ks) and refresh plots + reports
python run_xfoil_benchmark.py --refresh-suite-d
```

> [!TIP]
> Place `xfoil.exe` in the repository root (or ensure `xfoil` is on your `PATH`). `AeroMoE_Net` is optional; see [Installation Guide](INSTALLATION.md) for setup details.
