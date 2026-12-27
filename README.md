<div align="center">

# SwiftFoil

### High-Performance Coupled Inviscid/Viscous Airfoil Panel & Integral Boundary-Layer Solver

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)
[![Numba JIT](https://img.shields.io/badge/Numba-JIT%20Accelerated-00A3E0?style=for-the-badge&logo=numba&logoColor=white)](https://numba.pydata.org/)
[![Tests](https://img.shields.io/badge/Tests-110%2F110%20Passing-2ea44f?style=for-the-badge&logo=pytest&logoColor=white)](docs/BENCHMARKS_AND_VALIDATION.md)
[![Pure-IBL](https://img.shields.io/badge/Pure--IBL%20Conv-90.77%25%20(610%2F672)-0969da?style=for-the-badge)](docs/benchmarks/IBL_FORMULA_IMPROVEMENTS.md)
[![Streamlit App](https://img.shields.io/badge/Web%20App-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](docs/WEB_APP_GUIDE.md)
[![AeroMoE_Net Optional](https://img.shields.io/badge/AeroMoE__Net-Optional%20Hybrid-8957e5?style=for-the-badge)](https://github.com/Gamil-Al-Sharif/AeroMoE_Net)

*XFOIL-parity subsonic & compressible airfoil analysis in modular Python + Numba — with discrete coupled adjoint sensitivities, an interactive Streamlit dashboard, 2,240 bundled `.dat` airfoils, and optional pure-NumPy neural warm-starting via AeroMoE\_Net.*

[Quick Start](#quick-start) · [Documentation Map](#documentation-map) · [Benchmarks](#validation--benchmarks) · [Credits & Attribution](#credits-attribution--tools-used) · [License](#license--authors)

</div>

---

## Table of Contents

- [What is SwiftFoil?](#what-is-swiftfoil)
- [Architecture Overview](#architecture-overview)
- [Installation](#installation)
- [Quick Start](#quick-start)
  - [Command Line Interface (CLI)](#command-line-interface-cli)
  - [Interactive Streamlit Web App](#interactive-streamlit-web-app)
  - [Python API](#python-api)
- [Validation & Benchmarks](#validation--benchmarks)
  - [Pure-IBL Stress Matrix (`cand16` / `cand19`)](#pure-ibl-stress-matrix-cand16--cand19)
  - [XFOIL 6.99 Validation](#xfoil-699-validation)
  - [Comparison Plots](#comparison-plots)
- [Documentation Map](#documentation-map)
- [Credits, Attribution & Tools Used](#credits-attribution--tools-used)
- [Project Structure](#project-structure)
- [Contributing, Security & Citation](#contributing-security--citation)
- [License & Authors](#license--authors)

---

## What is SwiftFoil?

**SwiftFoil** is a fast, modular, open-source Python aerodynamic analysis engine that tightly couples a linear-vortex **inviscid panel method** with an **integral boundary-layer (IBL)** Newton–Raphson solver. Built on the MIT-licensed `mfoil.py` formulation with Numba JIT-compiled kernels and smoothed $C^\infty$ boundary-layer closures, SwiftFoil targets XFOIL 6.99 physical fidelity while adding modern engineering workflows: discrete coupled adjoint sensitivities, multi-dimensional parametric sweeps, adaptive mesh refinement, an interactive Plotly/Streamlit web dashboard, and optional hybrid integration with **AeroMoE\_Net** (a pure-NumPy neural solver/initializer with zero PyTorch dependency).

### Key Capabilities

| Capability | Details |
| :--- | :--- |
| **Coupled Panel + IBL Physics** | Linear-vortex panel method with predictor-corrector wake, mass-transpiration viscous-inviscid coupling, and exact Kármán–Tsien compressibility (`0 <= Ma < 1.0`). |
| **Smooth $C^\infty$ Closures** | Numba `@njit(cache=True)` BL kernels with directional softplus separation upwinding (`cand19`), smooth wall-slip cap (`0.995`), hyperbolic floors, and **17/17 analytical Jacobians** verified `< 1e-6` vs. central FD. |
| **Transition & Roughness** | $e^N$ amplification tracking, Mack's turbulence intensity (`-Tu`) relation, equivalent sand-grain roughness (`-ks`), and XFOIL-parity forced trips (`--xtr TOP BOT`). |
| **Geometry & Mesh Tools** | NACA 4/5-digit generator, 8-weight Kulfan CST parameterization, Selig/Lednicer/MSES `.dat` parser with auto-healing, trailing-edge flaps (`--flap`), curvature/Cp adaptive refinement (`--adapt`), and **2,240 `.dat` airfoils** (2,242 files incl. 2 PDFs) in `Airfoils/`. |
| **Smart Continuation & Sweeps** | Automated `--aseq`, `--cseq`, `--rseq`, and `--mseq` sweeps (combinable into multi-D grids), center-outward ordering, Pass-2 neighbor warm-start, closed-form envelope & Stratford separation early-warning (`stratford.py`), and `--cores` multiprocessing. |
| **Coupled Adjoint Sensitivities** | Exact Schur-complement discrete adjoint (`swiftfoil/adjoint.py`) computing $d(C_l, C_d, C_m, L/D)/d(\alpha, \text{Re}, M, \text{CST}, n_i)$ in a single solve. |
| **Optional AeroMoE\_Net Hybrid** | Pure-NumPy neural BL initialization (`IBL+NN`) and intractable-regime fallback (`AeroMoE`), with granular controls (`--no-amn`, `--no-amn-fallback`, `--full-amn`, `--amn-tier`) using the three export checkpoints (`export_AeroMoE_Net_master_{128,256,512}.npz`) plus `AeroMoE_Net_unified_scalers.npz`. |
| **Interactive Web App & Exports** | Streamlit + Plotly dashboard (`app.py` / `swiftfoil --gui`) with 3D wing view, PROFOIL-style diagnostics, Biot–Savart flow probe, and CSV/JSON polar & nodal exports. |

---

## Architecture Overview

```mermaid
flowchart TD
    subgraph Input["Geometry & Operating Inputs"]
        G1["NACA 4/5-digit"]
        G2["CST (8 weights)"]
        G3[".dat / Airfoils/ (2,240)"]
        OP["Alpha / Cl, Re, Mach, Ncrit / Tu / ks, xtr"]
    end

    subgraph Geom["Geometry & Paneling (geometry.py)"]
        PAN["Auto-Heal + Curvature Spline\n(Monotone PCHIP fallback)"]
        FLAP["Flap Kinematics & Adaptive Refinement"]
    end

    subgraph Core["Coupled Solver Engine (core.py + Numba JIT)"]
        INV["Inviscid Panel Method\n(inviscid.py: AIC, Wake, ue_m)"]
        STRAT["Envelope & Stratford Predictor\n(stratford.py)"]
        VISC["IBL Newton-Raphson Solver\n(viscous.py + boundary_layer.py)"]
        AMN["Optional AeroMoE_Net\n(neural_init.py: IBL+NN / AeroMoE)"]
    end

    subgraph Out["Post-Processing & Interfaces"]
        POST["Forces, Cp, Cf, Hk, Theta, Biot-Savart\n(postprocess.py)"]
        ADJ["Discrete Coupled Adjoint\n(adjoint.py)"]
        UI["CLI (cli.py) · Python API · Streamlit (app.py)"]
    end

    G1 & G2 & G3 --> PAN --> FLAP --> INV
    OP --> STRAT & INV
    INV --> VISC
    STRAT -.->|"Step cap & stall anchor"| VISC
    AMN -.->|"Optional BL warm-start / fallback"| VISC
    VISC <-->|"Mass transpiration"| INV
    VISC --> POST & ADJ
    POST & ADJ --> UI
```

---

## Installation

### Requirements

- **Python** `>= 3.10` (tested on Python 3.13)
- Core dependencies (auto-installed): `numpy>=1.24`, `scipy>=1.10`, `numba>=0.58`, `matplotlib>=3.7`, `colorama>=0.4`

### Standard Editable Install

```bash
git clone https://github.com/Gamil-Al-Sharif/SwiftFoil.git
cd SwiftFoil

# Core solver + CLI
pip install -e .

# With interactive Streamlit web dashboard
pip install -e ".[app]"

# With pytest developer test suite
pip install -e ".[dev]"

# With HDF5 dataset/formula-discovery script dependencies
pip install -e ".[scripts]"

# Combine extras as needed
pip install -e ".[app,dev]"
```

Verify the installation:

```bash
swiftfoil --help
# or
python -m swiftfoil --help
```

### Optional: AeroMoE\_Net Hybrid Acceleration

SwiftFoil runs **100% standalone** in Pure-IBL mode without AeroMoE\_Net. To enable optional neural boundary-layer initialization (`IBL+NN`) and deep-stall surrogate fallback (`AeroMoE`, valid for `8e3 <= Re <= 3.5e7`, `0 <= Mach <= 0.80`), `swiftfoil/neural_init.py` discovers AeroMoE\_Net in this order:

1. **Installed Python package** (`aeromoe-net`):
   ```bash
   pip install -e ".[amn]"
   # or directly:
   pip install git+https://github.com/Gamil-Al-Sharif/AeroMoE_Net.git
   ```
2. **Environment variable**: Set `AEROMOE_NET_DIR` to your local AeroMoE\_Net clone path.
3. **Path configuration file**: Copy `AeroMoE_Net_path.example.txt` to `AeroMoE_Net_path.txt` (gitignored) and put the path to your local AeroMoE\_Net checkout inside.
4. **Sibling checkout**: Clone AeroMoE\_Net beside SwiftFoil (`../AeroMoE_Net/`).

If AeroMoE\_Net is not installed, SwiftFoil runs pure coupled physics automatically — or pass `--no-amn` explicitly to disable all neural hooks.

> [!NOTE]
> The first run compiles Numba `@njit(cache=True)` kernels and caches them locally; subsequent runs start in milliseconds. See [docs/INSTALLATION.md](docs/INSTALLATION.md) for Windows UTF-8 notes and detailed troubleshooting.

---

## Quick Start

### Command Line Interface (CLI)

Every command works with either `swiftfoil` or `python -m swiftfoil`.

```bash
# 1. Single-point viscous analysis (NACA 2412, alpha=5 deg, Re=3M)
swiftfoil -n 2412 -a 5 -r 3e6 -v

# 2. Custom airfoil alpha sweep with CSV/JSON polar export and solver summary
swiftfoil -f Airfoils/e387.dat --aseq -4 14 1 -r 5e5 --polar polar.csv --json-polar polar.json --summary

# 3. Target Cl sweep with sequence-ordered output table
swiftfoil -n 2412 --cseq 0.0 1.2 0.2 -r 1e6 --rearrange --summary

# 4. Multi-dimensional parametric grid (Mach x Reynolds x Cl) across 4 CPU cores
swiftfoil -n 2412 --mseq 0.0 0.4 0.2 --rseq 1e6 3e6 2e6 --cseq 0.0 1.0 0.5 --cores 4

# 5. CST(4,4) airfoil + trailing-edge flap + adaptive mesh refinement + plot
swiftfoil --cst 0.1 0.2 0.2 0.1 -0.1 -0.2 -0.2 -0.1 --flap 0.75 10 -a 4 -r 1e6 --adapt 2 --plot

# 6. Forced transition trips, turbulence intensity (Mack's relation), & surface roughness
swiftfoil -n 2412 -a 3 -r 1e6 --xtr 0.05 0.10 -Tu 0.01 -ks 0.0005

# 7. Discrete coupled adjoint sensitivities (alpha, Re, Mach, and CST gradients)
swiftfoil --cst 0.18 0.22 0.18 0.12 -0.18 -0.22 -0.18 -0.12 -a 4 -r 1e6 --sensitivities -e adj.json

# 8. Solver & AeroMoE_Net mode controls
swiftfoil -n 2412 -a 8 -r 1e6 --no-amn --no-smart --relax 0.7 --rtol 1e-5
swiftfoil -n 8412 --aseq -16 18 1 -r 3e6 --no-amn-fallback --rearrange --summary
swiftfoil -n 4412 --aseq -8 16 0.5 -r 2e6 --full-amn --amn-tier 128 --summary
```

See [docs/CLI_GUIDE.md](docs/CLI_GUIDE.md) for the complete flag reference (`--sweep-order`, `--no-pass2`, `--no-gmres`, `--solver-verb`, `--vel`, `-o/--output`, `-e/--export`, etc.).

### Interactive Streamlit Web App

Launch the full web dashboard with interactive Plotly charts, geometry builders, sweep tools, PROFOIL diagnostics, Biot–Savart flow probing, and multi-airfoil comparisons:

```bash
streamlit run app.py
# or
swiftfoil --gui
```

See [docs/WEB_APP_GUIDE.md](docs/WEB_APP_GUIDE.md) for a visual walkthrough.

### Python API

```python
from swiftfoil import SwiftFoil, compute_sensitivities

# 1. Create an airfoil (NACA, coords array, or CST weights)
foil = SwiftFoil(naca="2412", npanel=160)
foil.oper.allow_amn = False  # Optional: enforce Pure-IBL mode

# 2. Configure operating point and solve
foil.setoper(alpha=5.0, Re=3e6, Ma=0.15, visc=True)
foil.solve(smart_step=True)

print(f"Converged={foil.glob.conv} | Solver={foil.post.solver_source}")
print(f"Cl={foil.post.cl:.4f}  Cd={foil.post.cd:.5f}  Cm={foil.post.cm:.4f}  L/D={foil.post.cl/foil.post.cd:.2f}")

# 3. Compute exact discrete coupled adjoint sensitivities
sens = compute_sensitivities(foil, include_flow=True)
print("dCl/dalpha =", sens["alpha"]["cl"])

# 4. Run an alpha sweep & export nodal data
results = foil.run_alpha_sweep(range(-2, 11, 2), verbose=False)
foil.export_results("naca2412_nodes.csv")
```

See [docs/PYTHON_API_GUIDE.md](docs/PYTHON_API_GUIDE.md) for flaps, CST fitting, adaptive refinement, batch scripting, and `AeroMoE_Net` tier control.

---

## Validation & Benchmarks

SwiftFoil is continuously validated through three layers: analytical Jacobian verification, a 672-point multi-regime stress matrix, and direct XFOIL 6.99 polar parity comparisons.

- **Automated Test Suite (`python -m pytest tests/ -v`):** **`110/110` passed** (`0` failures, `0` skipped, verified with `PYTHONUTF8=0`).
- **Analytical `@njit` Jacobians (`python -m pytest tests/test_jacobians.py -v`):** **`17/17` passed** (`rel_err < 1e-6` vs. central finite differences at `eps = 1e-7` across 500 stratified physical states).

### Pure-IBL Stress Matrix (`cand16` / `cand19`)

Evaluated across **12 airfoils × 4 physical regimes = 672 operating points** against `baseline_ibl.json` (source data: [`work_data/cand16_final_ibl.json`](work_data/cand16_final_ibl.json), [`work_data/cand19_dir_shift_ibl.json`](work_data/cand19_dir_shift_ibl.json), full report: [docs/benchmarks/IBL_FORMULA_IMPROVEMENTS.md](docs/benchmarks/IBL_FORMULA_IMPROVEMENTS.md)):

| Artifact / Stage | Converged | Conv % | Mean Iters | Mean ms | Median ms | Cl MAE | Cd MAE (cnt) | Cm MAE | Matched $N$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`baseline_ibl.json` (Before)** | `578/672` | `86.01%` | `186.84` | `12690.5` | `2628.6` | `0.01284` | `15.78` | `0.00276` | `527` |
| `cand16_final_ibl.json` (old ramp) | **`614/672`** | **`91.37%`** | **`191.74`** | `7640.9` | `1220.7` | **`0.01256`** | **`15.44`** | **`0.00268`** | **`559`** |
| **`cand19_dir_shift_ibl.json` (Active)** | `610/672` | `90.77%` | `218.47` | **`6055.9`** | **`839.4`** | `0.01298` | `17.35` | `0.00282` | `556` |
| `cand7_final_hybrid.json` (Hybrid prev.) | `663/672` | `98.66%` | `254.08` | `12223.2` | `1871.9` | `0.02585` | `24.85` | `0.01042` | `589` |
| **`cand19_hybrid.json` (Hybrid latest)*** | **`671/672`** | **`99.85%`** | **`207.46`** | **`6466.3`** | **`904.6`** | `0.02636` | `24.95` | `0.01042` | **`593`** |

\* *Latest hybrid breakdown (`cand19_hybrid.json`): **`516` pure `IBL`**, `101` `IBL+NN`, `54` `AeroMoE` fallback (`1` timeout: `s1223` `compressible`); `low_re` `168/168`, `cruise` `168/168`, `forced_trip` `168/168`, `compressible` `167/168` (`99.40%`). Median latency dropped **`51.7%`** vs. `cand7_final_hybrid.json` (`1871.9 → 904.6 ms`).*

**Active Pure-IBL Regime Breakdown (`cand19_dir_shift_ibl.json`):**

| Regime | Conditions | Converged | Conv % | Mean Iters | Median ms |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`low_re`** | `Re = 1.5e5, M = 0.05` | `168/168` | **`100.00%`** | `98.69` | `752.8` |
| **`cruise`** | `Re = 2.0e6, M = 0.15` | `164/168` | **`97.62%`** | `117.49` | `1332.6` |
| **`compressible`** | `Re = 6.0e6, M = 0.55` | `111/168` | **`66.07%`** | `628.20` | `12124.1` |
| **`forced_trip`** | `Re = 1.0e6, M = 0.10, xtr = 0.05/0.10` | `167/168` | **`99.40%`** | `29.49` | `491.4` |

### XFOIL 6.99 Validation

Evaluated directly against **XFOIL 6.99** on commit `b528468` (`npanel = 160`, Hybrid mode: `allow_amn=True`, `no_smart=False`, `AeroMoE_Net` active) via `python run_xfoil_benchmark.py` (see [`xfoil_benchmark_results.json`](xfoil_benchmark_results.json) and [docs/XFOIL_COMPARISON.md](docs/XFOIL_COMPARISON.md)):

- **Overall Viscous Sweeps (Suites A–E, 446 points):** XFOIL **`420/446 (94.2%)`** · SwiftFoil Physics **`444/446 (99.6%)`** · SwiftFoil Total **`446/446 (100.0%)`** — Solver mix: `IBL: 417`, `IBL+NN: 27`, `AeroMoE: 2`.
- **Paired Coupled Physics (`n = 418`):** `MAE/RMSE(Cl) = 0.0077 / 0.0270` · `Cd = 9.68 / 56.36 cnt` · `Cm = 0.0017 / 0.0052` · `Xtr_u = 0.0014 / 0.0038 c`.
- **Paired All incl. `AeroMoE` (`n = 420`):** `MAE/RMSE(Cl) = 0.0086 / 0.0318` · `Cd = 10.08 / 56.76 cnt` · `Cm = 0.0022 / 0.0103` · `Xtr_u = 0.0015 / 0.0040 c`.
- **Attached Core (Suite A, `-4° <= α <= +10°`, `n = 100` paired physics):** `MAE/RMSE(Cl) = 0.0030 / 0.0038` · `Cd = 0.95 / 2.42 cnt` · `Cm = 0.0007 / 0.0008` · `Xtr_u = 0.0018 / 0.0062 c`.

| Suite | Points | XF Conv | SF Phys Conv | Paired $n$ | `Cl` MAE / RMSE | `Cd` MAE / RMSE (cnt) | `Cm` MAE / RMSE | `Xtr_u` MAE | Solver Mix |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **A — 10 Airfoil Families** | `222` | `207/222 (93.2%)` | `222/222 (100.0%)` | `207` | `0.0106 / 0.0377` | `13.68 / 72.78` | `0.0019 / 0.0047` | `0.0016` | `IBL:218, IBL+NN:4` |
| **B — Reynolds Sweep** | `108` | `102/108 (94.4%)` | `108/108 (100.0%)` | `102` | `0.0055 / 0.0088` | `11.14 / 47.61` | `0.0023 / 0.0079` | `0.0016` | `IBL:101, IBL+NN:7` |
| **C — Mach Sweep** | `56` | `52/56 (92.9%)` | `54/56 (96.4%)` | `50` | `0.0056 / 0.0069` | `0.65 / 1.05` | `0.0012 / 0.0014` | `0.0012` | `IBL:41, IBL+NN:13, AeroMoE:2` |
| **D — Transition / Trips / Tu / ks** | `48` | `48/48 (100.0%)` | `48/48 (100.0%)` | `48` | `0.0036 / 0.0043` | `0.74 / 1.18` | `0.0008 / 0.0010` | `0.0005` | `IBL:45, IBL+NN:3` |
| **E — Target-Cl** | `12` | `11/12 (91.7%)` | `12/12 (100.0%)` | `11` | `0.0000 / 0.0000` | `1.14 / 2.78` | `0.0008 / 0.0009` | `0.0007` | `IBL:12` |
| **Suites A–E Total (Physics)** | **`446`** | **`420/446 (94.2%)`** | **`444/446 (99.6%)`** | **`418`** | **`0.0077 / 0.0270`** | **`9.68 / 56.36`** | **`0.0017 / 0.0052`** | **`0.0014`** | `IBL:417, IBL+NN:27, AeroMoE:2` |

*Auxiliary checks (excluded from the 446-point total):* Suite E Inviscid (`18/18` converged, `Cl MAE/RMSE = 0.00017 / 0.00020`, `Cm = 0.00002 / 0.00003`); Suite B Zero-Lift `Cl = 0` (`48/48` SF Phys vs `44/48` XF; NACA 0012/2412/4412 `n=35`: `Cd = 0.45 / 0.89 cnt`, `MAE(α) = 0.011°`); Suite F Nodal (`IBL`) NACA 2412 `α=4°, M=0.2`: `Cl = 0.7369` vs `0.7314`, `Cd = 70.67` vs `70.80 cnt`, `Xtr_u = 0.386` vs `0.387`; Eppler 387 `α=6°, Re=2e5`: `Cl = 1.0595` vs `1.0598`, `Cd = 130.31` vs `129.20 cnt`, `Xtr_u = 0.518` vs `0.510`.

Full report: [docs/XFOIL_COMPARISON.md](docs/XFOIL_COMPARISON.md) · Root summary: [XFOIL_COMPARISON.md](XFOIL_COMPARISON.md)

### Comparison Plots

| NACA Families Polars | Custom, CST & Flap Polars |
| :---: | :---: |
| ![NACA Families Polars](comparison_plots/01_naca_families_polars.png) | ![Custom CST Flap Polars](comparison_plots/02_custom_cst_flap_polars.png) |

| Reynolds & `Cl = 0` Sweep | Mach Compressibility |
| :---: | :---: |
| ![Reynolds and Cl=0 Sweep](comparison_plots/03_reynolds_and_cl0_sweep.png) | ![Mach Compressibility](comparison_plots/04_mach_compressibility.png) |

| Transition, `Ncrit`, Trips, `Tu` & `ks` | Boundary-Layer Profiles & Summary |
| :---: | :---: |
| ![Transition Ncrit Trips Tu ks](comparison_plots/05_transition_ncrit_trips_tu_ks.png) | ![BL Profiles and Summary](comparison_plots/07_bl_profiles_and_summary.png) |

*(Also available: [06_target_cl_and_inviscid.png](comparison_plots/06_target_cl_and_inviscid.png).)*

---

## Documentation Map

| Guide | Purpose |
| :--- | :--- |
| [docs/INDEX.md](docs/INDEX.md) | Documentation hub and recommended reading paths |
| [docs/INSTALLATION.md](docs/INSTALLATION.md) | Installation, optional AeroMoE\_Net setup, Numba caching, and Windows UTF-8 notes |
| [docs/CLI_GUIDE.md](docs/CLI_GUIDE.md) | Complete CLI flag reference, sweeps, trips/roughness, adjoints, and worked examples |
| [docs/WEB_APP_GUIDE.md](docs/WEB_APP_GUIDE.md) | Interactive Streamlit dashboard (`app.py`) walkthrough |
| [docs/PYTHON_API_GUIDE.md](docs/PYTHON_API_GUIDE.md) | `SwiftFoil` class, `Oper`/`Param`/`Post`/`Geom`, CST/flaps, adjoint, and batch scripting |
| [docs/ARCHITECTURE_AND_PHYSICS.md](docs/ARCHITECTURE_AND_PHYSICS.md) | Coupled IBL + panel theory, Kármán–Tsien, smooth closures, Stratford predictor, and adjoint |
| [docs/AIRFOILS_AND_DATA.md](docs/AIRFOILS_AND_DATA.md) | Bundled `Airfoils/` database (2,240 `.dat` + 2 `.pdf`), `.dat` parsers, NACA/CST, and export schemas |
| [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) | Convergence tuning, `AeroMoE_Net` discovery issues, Numba warmup, and FAQ |
| [docs/BENCHMARKS_AND_VALIDATION.md](docs/BENCHMARKS_AND_VALIDATION.md) | Validation hub summarizing tests, Jacobians, stress matrix, and XFOIL parity |
| [docs/XFOIL_COMPARISON.md](docs/XFOIL_COMPARISON.md) | Detailed Suite A–F XFOIL 6.99 comparison report with embedded plots |
| [docs/benchmarks/IBL_FORMULA_IMPROVEMENTS.md](docs/benchmarks/IBL_FORMULA_IMPROVEMENTS.md) | Formula discovery, derivatives, zero-leakage audit, `cand1–cand22` & coupling ablations |

---

## Credits, Attribution & Tools Used

SwiftFoil stands on the shoulders of seminal open-source aerodynamic software and the Python scientific ecosystem:

### Core Aerodynamic Foundations & Companion Projects

- **[`mfoil.py`](https://websites.umich.edu/~kfid/codes.html)** — *Krzysztof J. Fidkowski (v 2023-06-28, MIT License)*: SwiftFoil's core coupled panel/IBL solver architecture (`__init__.py`, `core.py`, `inviscid.py`, `viscous.py`, `boundary_layer.py`, `geometry.py`, `postprocess.py`, `utils.py`) was originally derived from and refactored for speed and modularity from `mfoil.py`.
- **XFOIL 6.99** — *Mark Drela & Harold Youngren (MIT License)*: Foundational theory for coupled interactive boundary-layer equations, $e^N$ transition, `DSLIM` shape-parameter floor, `XICALC` wake gap, `XIFSET` forced transition, `MRCHUE` scaling, and `BLSYS` stagnation equations — and the independent external reference solver used for benchmark validation (`xfoil.exe` is not distributed as part of SwiftFoil's source code).
- **[AeroMoE\_Net](https://github.com/Gamil-Al-Sharif/AeroMoE_Net)** — *Gamil Abdullah Al-Sharif*: Companion pure-NumPy neural airfoil solver and boundary-layer initializer optionally integrated through `swiftfoil/neural_init.py`.

### Classical Methods & References Implemented in Code

- **Thwaites (1949) & Falkner–Skan** laminar boundary-layer initialization and stagnation similarity (`viscous.py`, `neural_init.py`).
- **Kármán–Tsien** compressibility correction with exact $M^2$ parity and edge-velocity acoustic ceiling (`boundary_layer.py`, `viscous.py`).
- **Mack's empirical relation** mapping freestream turbulence intensity (`-Tu`) to critical amplification factor $N_{\text{crit}}$ (`cli.py`, `core.py`).
- **Stratford separation criterion** combined with closed-form logistic/Huber trailing-edge & laminar-bubble early-warning predictors (`stratford.py`).
- **Kulfan CST (Class Shape Transformation)** parameterization (`geometry.py`, `adjoint.py`).
- **Selig, Lednicer, and MSES** coordinate file formats (`geometry.py`, `cli.py`).
- **PROFOIL-style** geometric diagnostics including leading-edge circle fitting (`geometry.py`, `cli.py`, `app.py`).
- **Analytical Biot–Savart** off-body velocity evaluation (`postprocess.py`, `cli.py`, `app.py`).

### Airfoil Database

- **UIUC Airfoil Data Site** & standard NACA profiles: The bundled `Airfoils/` directory contains **2,240 `.dat` airfoil coordinate files** (plus 2 reference `.pdf` sheets, 2,242 files total) for immediate analysis and comparison.

### Python Scientific & UI Stack

- **Core:** [NumPy](https://numpy.org/), [SciPy](https://scipy.org/), [Numba](https://numba.pydata.org/), [Matplotlib](https://matplotlib.org/), [Colorama](https://github.com/tartley/colorama)
- **Web App (`[app]`):** [Streamlit](https://streamlit.io/), [Plotly](https://plotly.com/python/), [Pandas](https://pandas.pydata.org/)
- **Testing (`[dev]`):** [pytest](https://docs.pytest.org/)
- **Research Scripts (`[scripts]`):** [h5py](https://www.h5py.org/)

### Academic Institution

- **Department of Mechanical Engineering, Sana'a University**, Sana'a, Yemen.

---

## Project Structure

```text
SwiftFoil/
├── swiftfoil/                    # Core Python + Numba aerodynamic solver package
│   ├── __init__.py               # Public exports (SwiftFoil, compute_sensitivities)
│   ├── __main__.py               # python -m swiftfoil entry point
│   ├── core.py                   # SwiftFoil orchestrator, Oper/Param/Post/Geom, sweeps
│   ├── inviscid.py               # Panel method AIC, wake, and transpiration coupling
│   ├── boundary_layer.py         # Numba @njit IBL closures & analytical Jacobians
│   ├── viscous.py                # Coupled Newton-Raphson solver & transition tracking
│   ├── adjoint.py                # Discrete coupled Schur-complement adjoint solver
│   ├── geometry.py               # NACA 4/5, CST, .dat parser, flaps, adaptive paneling
│   ├── stratford.py              # Closed-form separation & bubble early-warning
│   ├── neural_init.py            # Optional external AeroMoE_Net discovery & overlay
│   ├── postprocess.py            # Force integration, Biot-Savart probe, plots, exports
│   ├── utils.py                  # Numba math helpers & verbosity utilities
│   └── cli.py                    # Comprehensive command-line interface
├── app.py                        # Interactive Streamlit + Plotly web dashboard
├── Airfoils/                     # 2,240 .dat airfoil files (+ 2 PDFs = 2,242)
├── tests/                        # Automated test suite (110/110 passing)
│   ├── test_adjoint.py           # Discrete adjoint sensitivity verification
│   ├── test_app.py               # Streamlit dashboard helpers & UI logic tests
│   ├── test_cli_workflows.py     # End-to-end CLI workflow & sweep tests
│   ├── test_jacobians.py         # 17/17 @njit analytical vs. FD Jacobian tests
│   ├── test_numerics_and_ncrit.py
│   ├── test_qa_parameter_ranges.py
│   └── test_solver_physics.py
├── docs/                         # Detailed guides, architecture, & benchmark reports
│   └── benchmarks/
│       └── IBL_FORMULA_IMPROVEMENTS.md
├── comparison_plots/             # XFOIL 6.99 comparison figures (01..07_*.png)
├── scripts/                      # Benchmark & formula-discovery scripts
│   ├── benchmark_ibl_suite.py
│   ├── discover_separation_formula.py
│   ├── fit_envelope_formulas.py
│   └── mine_hdf5_diagnostics.py
├── work_data/                    # Retained benchmark artifacts (cand16, cand19, hybrid, refs)
├── run_xfoil_benchmark.py        # Reproducible XFOIL 6.99 comparison harness
├── XFOIL_COMPARISON.md           # Concise root pointer to docs/XFOIL_COMPARISON.md
├── baseline_ibl.json             # Baseline Pure-IBL benchmark snapshot
├── pyproject.toml                # Package metadata, dependencies, & optional extras
├── pytest.ini                    # Pytest configuration
└── LICENSE                       # MIT License & third-party attribution notice
```

---

## Contributing, Security & Citation

- **Contributing:** See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup, test commands, and PR guidelines.
- **Security:** See [SECURITY.md](SECURITY.md) for vulnerability reporting instructions.
- **Changelog:** See [CHANGELOG.md](CHANGELOG.md) for release history and solver milestones.
- **Citation:** If you use SwiftFoil in academic research or engineering work, please cite it using [CITATION.cff](CITATION.cff).

---

## License & Authors

Released under the **MIT License** — see [LICENSE](LICENSE) for full terms and third-party attribution notices (including `mfoil.py` by Krzysztof J. Fidkowski).

**Authors:**
- **Gamil Abdullah Al-Sharif** — Department of Mechanical Engineering, Sana'a University, Yemen
- **Yahya Abdullah Al-Wazir** — Department of Mechanical Engineering, Sana'a University, Yemen

**Contact:** [mely104haja@gmail.com](mailto:mely104haja@gmail.com)
