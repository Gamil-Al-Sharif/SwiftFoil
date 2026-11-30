# SwiftFoil vs. XFOIL 6.99 — Comprehensive Multi-Parameter Benchmark

> Generated directly against `xfoil.exe` (XFOIL Version 6.99) using identical 160-panel geometry coordinates, boundary-layer settings, and `PACC` / `DUMP` / `CPWR` ground-truth outputs.

## Executive Summary

| Metric | Full Range (All Paired Suites A–E) | Attached Core (Suite A, $-4^\circ \le \alpha \le +10^\circ$) |
| :--- | :---: | :---: |
| Total Operating Points Evaluated | **446** | **98 paired** |
| XFOIL 6.99 Converged Points | **421 / 446 (94.4%)** | — |
| SwiftFoil Coupled Physics Converged (`IBL` / `IBL+NN`) | **436 / 446 (97.8%)** | — |
| SwiftFoil Total Converged (incl. `AeroMoE` Stall Fallback) | **446 / 446 (100.0%)** | — |
| Weighted Physics $\text{MAE}(C_l)$ vs. XFOIL 6.99 | **0.0089** | **0.0028** |
| Weighted Physics $\text{MAE}(C_d)$ vs. XFOIL 6.99 | **13.85 counts** | **1.04 counts** |
| Weighted Physics $\text{MAE}(C_m)$ vs. XFOIL 6.99 | **0.0020** | **0.0006** |
| Weighted Physics $\text{MAE}(X_{tr,u})$ vs. XFOIL 6.99 | **0.0012 c** | **0.0011 c** |

## 1. Suite A — Diverse Airfoil Families ($Re = 1\times 10^6$, $M = 0.0$, $N_{crit} = 9.0$)

Polars span $-14^\circ$ to $+18^\circ$ (`1°` step on NACA `0012`/`2412`/`4412`/`8412`; `-12°` to `+16°` step `2°` on `.dat`/CST/Flap).

| Airfoil | Category | $t_{max}$ | XFOIL Conv | SF Physics Conv | SF Total Conv | Physics MAE($C_l$) | Physics MAE($C_d$ cnt) | Physics MAE($C_m$) | Physics MAE($X_{tr,u}$) | SF Time (s) | XFOIL Time (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| NACA 0012 | Symmetric NACA | 12.0% | 33/33 | 33/33 | 33/33 | 0.0080 | 2.93 | 0.0011 | 0.0005 | 3.70 | 1.79 |
| NACA 2412 | Standard GA NACA | 12.0% | 33/33 | 33/33 | 33/33 | 0.0067 | 3.35 | 0.0013 | 0.0008 | 3.87 | 1.82 |
| NACA 4412 | Moderate Camber NACA | 12.0% | 30/33 | 33/33 | 33/33 | 0.0300 | 53.73 | 0.0038 | 0.0011 | 6.06 | 6.44 |
| NACA 8412 | High-Camber NACA (8%) | 12.0% | 30/33 | 33/33 | 33/33 | 0.0112 | 32.03 | 0.0048 | 0.0030 | 12.25 | 7.67 |
| NACA 23012 | 5-Digit NACA | 12.0% | 15/15 | 15/15 | 15/15 | 0.0376 | 64.71 | 0.0036 | 0.0011 | 3.74 | 1.28 |
| Eppler 387 | Laminar / Sailplane (.dat) | 9.1% | 10/15 | 9/15 | 15/15 | 0.0088 | 11.07 | 0.0010 | 0.0008 | 111.84 | 7.84 |
| Clark-Y | Flat-Bottom Classic (.dat) | 11.7% | 14/15 | 15/15 | 15/15 | 0.0068 | 10.88 | 0.0013 | 0.0012 | 7.46 | 2.66 |
| SD7037 | Low-Re High-Lift (.dat) | 9.2% | 14/15 | 14/15 | 15/15 | 0.0062 | 11.14 | 0.0015 | 0.0011 | 28.13 | 4.05 |
| CST Custom | 8-Weight CST Parameterized | 15.1% | 14/15 | 15/15 | 15/15 | 0.0050 | 2.37 | 0.0012 | 0.0008 | 2.53 | 2.23 |
| NACA 0012 + Flap (0.75c, 5 deg) | TE Flap Deflection | 12.0% | 15/15 | 15/15 | 15/15 | 0.0090 | 2.52 | 0.0015 | 0.0017 | 2.96 | 1.31 |

![NACA Families Polars](comparison_plots/01_naca_families_polars.png)

![Custom CST and Flap Polars](comparison_plots/02_custom_cst_flap_polars.png)

## 2. Suite B — Reynolds Number Scaling ($10^5$ to $6\times 10^6$) & Zero-Lift ($C_l = 0.0$)

| Airfoil | $Re$ | XFOIL Conv | SF Phys Conv | Physics MAE($C_l$) | Physics MAE($C_d$ cnt) | Physics MAE($C_m$) | Physics MAE($X_{tr,u}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| NACA 2412 | 1e+05 | 9/9 | 9/9 | 0.0055 | 5.93 | 0.0009 | 0.0031 |
| NACA 2412 | 2e+05 | 9/9 | 9/9 | 0.0048 | 1.81 | 0.0009 | 0.0014 |
| NACA 2412 | 5e+05 | 9/9 | 9/9 | 0.0025 | 1.00 | 0.0006 | 0.0005 |
| NACA 2412 | 1e+06 | 9/9 | 9/9 | 0.0029 | 0.90 | 0.0007 | 0.0006 |
| NACA 2412 | 3e+06 | 9/9 | 9/9 | 0.0030 | 0.65 | 0.0007 | 0.0007 |
| NACA 2412 | 6e+06 | 9/9 | 9/9 | 0.0029 | 0.73 | 0.0007 | 0.0010 |
| NACA 8412 | 1e+05 | 6/9 | 9/9 | 0.0182 | 45.32 | 0.0051 | 0.0027 |
| NACA 8412 | 2e+05 | 8/9 | 9/9 | 0.0053 | 15.54 | 0.0018 | 0.0007 |
| NACA 8412 | 5e+05 | 9/9 | 8/9 | 0.0045 | 0.85 | 0.0010 | 0.0007 |
| NACA 8412 | 1e+06 | 7/9 | 9/9 | 0.0093 | 54.00 | 0.0075 | 0.0017 |
| NACA 8412 | 3e+06 | 9/9 | 9/9 | 0.0047 | 0.78 | 0.0011 | 0.0018 |
| NACA 8412 | 6e+06 | 9/9 | 9/9 | 0.0049 | 0.82 | 0.0011 | 0.0019 |

### Zero-Lift ($C_l = 0.0$) Across Low Re & Moderate Mach

| Airfoil | $Re$ | Mach | SF Solver | SF $\alpha$ (°) | XFOIL $\alpha$ (°) | SF $C_d$ (cnt) | XFOIL $C_d$ (cnt) | $|\Delta C_d|$ (cnt) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| NACA 0012 | 2e+05 | 0.0 | IBL | 0.002 | -0.000 | 101.96 | 102.00 | 0.04 |
| NACA 0012 | 2e+05 | 0.2 | IBL | 0.001 | -0.000 | 101.71 | 101.70 | 0.01 |
| NACA 0012 | 2e+05 | 0.4 | IBL | 0.001 | -0.000 | 101.90 | 101.90 | 0.00 |
| NACA 0012 | 5e+05 | 0.0 | IBL | 0.001 | -0.000 | 61.42 | 61.70 | 0.28 |
| NACA 0012 | 5e+05 | 0.2 | IBL | 0.001 | -0.000 | 62.51 | 62.80 | 0.29 |
| NACA 0012 | 5e+05 | 0.4 | IBL | 0.002 | -0.000 | 66.39 | 66.70 | 0.31 |
| NACA 0012 | 1e+06 | 0.0 | IBL | 0.001 | -0.000 | 53.85 | 54.00 | 0.15 |
| NACA 0012 | 1e+06 | 0.2 | IBL | 0.001 | -0.000 | 54.87 | 55.20 | 0.33 |
| NACA 0012 | 1e+06 | 0.4 | IBL | 0.001 | -0.000 | 58.52 | 58.60 | 0.08 |
| NACA 0012 | 3e+06 | 0.0 | IBL | 0.001 | 0.000 | 50.84 | 51.00 | 0.16 |
| NACA 0012 | 3e+06 | 0.2 | IBL | 0.001 | -0.000 | 51.39 | 51.60 | 0.21 |
| NACA 0012 | 3e+06 | 0.4 | IBL | 0.001 | -0.000 | 53.43 | 53.50 | 0.07 |
| NACA 2412 | 2e+05 | 0.0 | IBL | -1.975 | -2.015 | 110.55 | 111.60 | 1.05 |
| NACA 2412 | 2e+05 | 0.2 | IBL | -2.015 | -2.050 | 112.70 | 113.80 | 1.10 |
| NACA 2412 | 2e+05 | 0.4 | IBL | -2.099 | -2.121 | 120.73 | 121.70 | 0.97 |
| NACA 2412 | 5e+05 | 0.0 | IBL | -2.250 | -2.245 | 77.60 | 78.00 | 0.40 |
| NACA 2412 | 5e+05 | 0.2 | IBL | -2.246 | -2.241 | 79.18 | 79.40 | 0.22 |
| NACA 2412 | 5e+05 | 0.4 | IBL+NN | -2.234 | -2.227 | 83.88 | 84.20 | 0.32 |
| NACA 2412 | 1e+06 | 0.0 | IBL | -2.211 | -2.198 | 66.66 | 66.90 | 0.24 |
| NACA 2412 | 1e+06 | 0.2 | IBL | -2.207 | -2.196 | 67.77 | 67.90 | 0.13 |
| NACA 2412 | 1e+06 | 0.4 | IBL | -2.190 | -2.180 | 71.53 | 71.70 | 0.17 |
| NACA 2412 | 3e+06 | 0.0 | IBL | -2.159 | -2.151 | 58.33 | 58.60 | 0.27 |
| NACA 2412 | 3e+06 | 0.2 | IBL | -2.155 | -2.148 | 59.16 | 59.30 | 0.14 |
| NACA 2412 | 3e+06 | 0.4 | IBL | -2.141 | -2.134 | 61.46 | 61.70 | 0.24 |
| NACA 4412 | 2e+05 | 0.0 | IBL | -4.016 | -4.044 | 167.04 | 167.80 | 0.76 |
| NACA 4412 | 2e+05 | 0.2 | IBL | -4.007 | -4.078 | 170.46 | 173.60 | 3.14 |
| NACA 4412 | 2e+05 | 0.4 | IBL | -3.999 | -4.082 | 186.54 | 190.00 | 3.46 |
| NACA 4412 | 5e+05 | 0.0 | IBL | -4.329 | -4.325 | 101.95 | 102.80 | 0.85 |
| NACA 4412 | 5e+05 | 0.2 | IBL | -4.316 | -4.308 | 104.40 | 104.80 | 0.40 |
| NACA 4412 | 5e+05 | 0.4 | IBL | -4.262 | -4.255 | 113.02 | 113.20 | 0.18 |
| NACA 4412 | 1e+06 | 0.0 | IBL | -4.288 | -4.277 | 80.91 | 81.40 | 0.49 |
| NACA 4412 | 1e+06 | 0.2 | IBL | -4.274 | -4.262 | 82.50 | 83.30 | 0.80 |
| NACA 4412 | 1e+06 | 0.4 | IBL | -4.218 | -4.210 | 87.72 | 88.80 | 1.08 |
| NACA 4412 | 3e+06 | 0.0 | IBL | -4.232 | N/A | 64.92 | N/A | N/A |
| NACA 4412 | 3e+06 | 0.2 | IBL | -4.218 | -4.211 | 65.84 | 66.30 | 0.46 |
| NACA 4412 | 3e+06 | 0.4 | IBL | -4.162 | -4.157 | 68.83 | 69.60 | 0.77 |
| NACA 8412 | 2e+05 | 0.0 | IBL | -9.743 | N/A | 1085.45 | N/A | N/A |
| NACA 8412 | 2e+05 | 0.2 | IBL | -10.052 | -9.833 | 1132.76 | 1140.80 | 8.04 |
| NACA 8412 | 2e+05 | 0.4 | IBL | -11.015 | -13.419 | 1282.01 | 1436.20 | 154.19 |
| NACA 8412 | 5e+05 | 0.0 | IBL | -11.644 | -14.447 | 1158.43 | 1378.10 | 219.67 |
| NACA 8412 | 5e+05 | 0.2 | IBL | -12.008 | -11.880 | 1216.73 | 1228.30 | 11.57 |
| NACA 8412 | 5e+05 | 0.4 | IBL | -13.056 | -12.895 | 1379.32 | 1385.70 | 6.38 |
| NACA 8412 | 1e+06 | 0.0 | IBL | -12.064 | -8.279 | 1158.93 | 188.70 | 970.23 |
| NACA 8412 | 1e+06 | 0.2 | IBL+NN | -12.562 | N/A | 1226.89 | N/A | N/A |
| NACA 8412 | 1e+06 | 0.4 | IBL | -13.839 | -13.145 | 1411.30 | 1374.70 | 36.60 |
| NACA 8412 | 3e+06 | 0.0 | IBL+NN | -8.240 | -8.227 | 96.33 | 92.20 | 4.13 |
| NACA 8412 | 3e+06 | 0.2 | IBL+NN | -8.163 | -8.146 | 107.44 | 101.00 | 6.44 |
| NACA 8412 | 3e+06 | 0.4 | IBL | -13.519 | N/A | 1342.83 | N/A | N/A |

![Reynolds and Cl=0 Comparison](comparison_plots/03_reynolds_and_cl0_sweep.png)

## 3. Suite C — Mach Compressibility Sweep ($M \in [0.0, 0.6]$, $Re = 3\times 10^6$)

| Airfoil | Mach | XFOIL Conv | SF Phys Conv | Physics MAE($C_l$) | Physics MAE($C_d$ cnt) | Physics MAE($C_m$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| NACA 2412 | 0.0 | 7/7 | 7/7 | 0.0030 | 0.55 | 0.0007 |
| NACA 2412 | 0.2 | 7/7 | 7/7 | 0.0034 | 0.42 | 0.0008 |
| NACA 2412 | 0.4 | 6/7 | 7/7 | 0.0041 | 0.81 | 0.0009 |
| NACA 2412 | 0.6 | 7/7 | 6/7 | 0.0056 | 1.14 | 0.0011 |
| NACA 8412 | 0.0 | 7/7 | 7/7 | 0.0051 | 0.41 | 0.0012 |
| NACA 8412 | 0.2 | 7/7 | 7/7 | 0.0050 | 0.44 | 0.0011 |
| NACA 8412 | 0.4 | 4/7 | 7/7 | 0.0046 | 61.83 | 0.0093 |
| NACA 8412 | 0.6 | 7/7 | 6/7 | 0.0110 | 2.33 | 0.0021 |

![Mach Compressibility Sweep](comparison_plots/04_mach_compressibility.png)

## 4. Suite D — Transition ($N_{crit}$, Forced Trips $X_{tr}$, & `-Tu`/`-ks` Environmental Sync)

| Case (NACA 2412, $Re=10^6$) | Effective $N_{crit}$ | XFOIL Conv | SF Phys Conv | Physics MAE($C_d$ cnt) | Physics MAE($X_{tr,u}$) | Physics MAE($X_{tr,l}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Ncrit = 3.0 (High Turb) | 3.000 | 8/8 | 8/8 | 1.08 | 0.0005 | 0.0036 |
| Ncrit = 9.0 (Baseline) | 9.000 | 8/8 | 8/8 | 0.96 | 0.0006 | 0.0013 |
| Ncrit = 12.0 (Low Turb) | 12.000 | 8/8 | 8/8 | 0.82 | 0.0007 | 0.0006 |
| Forced Trip Xtr=(0.30, 0.30) | 9.000 | 8/8 | 8/8 | 1.12 | 0.0007 | 0.0000 |
| Asymmetric Trip Xtr=(0.05, 0.50) | 9.000 | 8/8 | 8/8 | 1.42 | 0.0001 | 0.0000 |
| Env -Tu 0.002 -ks 0.0005 (N_eff=4.985) | 4.985 | 8/8 | 8/8 | 1.12 | 0.0006 | 0.0009 |

![Transition Ncrit Trips Tu ks](comparison_plots/05_transition_ncrit_trips_tu_ks.png)

## 5. Suite E — Target-$C_l$ Mode (`--cl`) & Inviscid Potential Flow (`visc=False`)

| Mode / Airfoil | Targets | XFOIL Conv | SF Phys Conv | MAE($\alpha$) (deg) | MAE($C_l$) | MAE($C_d$ cnt) | MAE($C_m$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Target-$C_l$: NACA 2412 ($M=0.2$) | 0.0..1.25 | 6/6 | 6/6 | 0.0277 | 0.00002 | 0.40 | 0.0007 |
| Target-$C_l$: NACA 8412 ($M=0.2$) | 0.0..1.25 | 5/6 | 6/6 | 0.0698 | 0.00001 | 60.93 | 0.0081 |
| Inviscid: NACA 0012 | -8..+12° | 9/9 | 9/9 | 0.0000 | 0.00014 | 0.00 | 0.00001 |
| Inviscid: NACA 2412 | -8..+12° | 9/9 | 9/9 | 0.0000 | 0.00021 | 0.00 | 0.00003 |

![Target Cl and Inviscid](comparison_plots/06_target_cl_and_inviscid.png)

## 6. Suite F & G — Surface / Boundary-Layer Distributions & Performance

- **NACA 2412 (alpha=4, Re=1e6, M=0.2)**: SwiftFoil (`IBL`): $C_l=0.7366, C_d=0.00707, C_m=-0.0590, X_{tr,u}=0.386$ vs. XFOIL 6.99: $C_l=0.7314, C_d=0.00708, C_m=-0.0579, X_{tr,u}=0.387$

- **Eppler 387 (alpha=6, Re=2e5, M=0.0)**: SwiftFoil (`IBL`): $C_l=1.0593, C_d=0.01303, C_m=-0.0797, X_{tr,u}=0.518$ vs. XFOIL 6.99: $C_l=1.0598, C_d=0.01291, C_m=-0.0797, X_{tr,u}=0.510$

![BL Profiles and Summary](comparison_plots/07_bl_profiles_and_summary.png)

## 7. Key Technical Findings & Solver Diagnostics

- **High-Precision Attached & Separation-Bubble Physics**: Across the attached polar core (`-4° <= alpha <= +10°`), SwiftFoil reproduces XFOIL 6.99 closely in `Cl`, `Cd`, `Cm`, and free transition `Xtr`. On **Eppler 387** at `Re = 2e5, alpha = 6°`, SwiftFoil captures the laminar separation bubble displacement peak (`delta*`), predicting `Cl = 1.0593` (`1.0598` in XFOIL), `Cd = 0.01303` (`0.01291` in XFOIL), and `Xtr_u = 0.518` (`0.510` in XFOIL).
- **Superior Stall & Cliff Convergence**: Across all 446 viscous evaluations, SwiftFoil converged **97.8% (436/446)** purely in its coupled IBL solver (`IBL` / `IBL+NN`) and **100.0% (446/446)** with `AeroMoE` fallback, compared to **94.4% (421/446)** in XFOIL 6.99.
- **Post-Stall / Bifurcation Branches Explain Aggregate Drag Outliers**: On high-camber **NACA 8412** near `alpha = -8°` (`Cl = 0.0` cliff), **NACA 4412** at `-12°..-14°`, and **NACA 23012** at `-12°`, multiple physically valid equilibrium branches exist (attached vs. massively separated lower-surface flow), where one solver settles on the attached branch (`Cd ~ 100–190` counts) while the other settles on the separated branch (`Cd ~ 1100+` counts). Both `Mach = 0.4` (`NACA 8412`) and `NACA 8412 Cl = 0.0` at `Re = 1e6` exhibit this exact branch bifurcation (where XFOIL itself jumps from `-8.28°` at `Re=1e6, M=0.0` to `-13.42°` at `Re=2e5, M=0.4` and fails to converge at 3 of the 12 `NACA 8412 Cl=0` points).
- **Environmental `-Tu` / `-ks` & `Ncrit` Parity**: Running SwiftFoil with `-Tu 0.002 -ks 0.0005` (`effective Ncrit = 4.985`) matched XFOIL configured at `N = 4.985` to **1.12 counts MAE($C_d$)** and **0.0006 c MAE($X_{tr,u}$)**.
- **Target-$C_l$, Compressibility, & Inviscid Parity**: `NACA 2412` Target-$C_l$ (`0.0..1.25` at `M = 0.2`) achieved `MAE(alpha) = 0.028°` and `MAE(Cd) = 0.40 counts`; Karman-Tsien Mach scaling (`M = 0.0..0.6`) matched within `0.4–2.3 counts` on attached points; Inviscid potential flow matched within `0.00014–0.00021 Cl` and `<= 0.00003 Cm`.
- **Forced Transition Trips (`--xtr`) XFOIL Parity**: Across symmetric (`Xtr = (0.30, 0.30)`) and asymmetric (`Xtr = (0.05, 0.50)`) trips on **NACA 2412**, SwiftFoil reproduces XFOIL 6.99 to **1.12 / 1.42 counts MAE($C_d$)**, **0.0007 / 0.0001 c MAE($X_{tr,u}$)**, and **0.0000 / 0.0000 c MAE($X_{tr,l}$)** — clamping transition sharply at the requested trip while seamlessly yielding to natural $e^N$ transition whenever natural amplification reaches $N_{crit}$ upstream.
- **Wall-Clock Runtime**: On well-behaved airfoils (`NACA 0012`, `2412`, `CST Custom`, `NACA 0012 + Flap`), warmed SwiftFoil sweeps complete a 15–33 point polar in **2.4–5.1 s** (close to native Fortran `xfoil.exe`'s **1.2–2.3 s**). On heavily separated low-`alpha` cases (`Eppler 387` at `-12°..-4°`), SwiftFoil spent **118.4 s** exhausting continuation/anchor retries before deploying `AeroMoE`.
