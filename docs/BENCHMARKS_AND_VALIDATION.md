# Benchmarks & Validation Hub

[← Back to Documentation Index](INDEX.md)

SwiftFoil is continuously validated across three independent layers: analytical Jacobian verification, an end-to-end 110-test pytest suite, a 672-point Pure-IBL & Hybrid stress benchmark matrix, and automated Suite A–F parity testing against **XFOIL 6.99**.

---

## 1. Deep-Dive Reports

| Report | Scope |
| :--- | :--- |
| **[XFOIL_COMPARISON.md](XFOIL_COMPARISON.md)** | Automated comparison against external **XFOIL 6.99** across Suites A–F (NACA families, CST/flaps, Reynolds & `Cl=0` sweeps, Mach compressibility, transition/`Ncrit`/trips/`Tu`/`ks`, target `Cl` & inviscid, BL profiles) with 7 embedded plots in `../comparison_plots/` |
| **[benchmarks/IBL_FORMULA_IMPROVEMENTS.md](benchmarks/IBL_FORMULA_IMPROVEMENTS.md)** | Mathematical derivations of $C^\infty$ softplus/hyperbolic IBL closures, `stratford.py` calibration (zero-leakage 85/15 CST split), envelope estimator, directional bubble upwinding (`cand19`), `neural_init` Karman–Tsien overlay guard, rejected ablations, and `baseline` → `cand19` progression |

---

## 2. Analytical Jacobian Verification (`tests/test_jacobians.py`)

`tests/test_jacobians.py` checks **17/17 `@njit` boundary-layer kernels** against central finite differences (`eps = 1e-7`) across 500 stratified physical states (`Minf ∈ [0, 0.65]`, `Hk ∈ [1.06, 9.0]`, `Re_theta ∈ [30, 2e5]`, `Ctau ∈ [1e-4, 0.25]`):

- **Result:** **17/17 passed** (`rel_err < 1e-6`).
- **Run command:**

```bash
python -m pytest tests/test_jacobians.py -v
```

---

## 3. Automated Test Suite (110 Tests)

Verified with `python -m pytest tests/ --collect-only` and full runs under `PYTHONUTF8=0`:

| Test Module | Tests | Focus |
| :--- | :---: | :--- |
| `tests/test_solver_physics.py` | **51** | Core panel/IBL physics, stall, flaps, wake, transition, compressibility, `AeroMoE_Net` discovery |
| `tests/test_jacobians.py` | **17** | Analytical vs central FD Jacobians for `boundary_layer.py` `@njit` kernels |
| `tests/test_numerics_and_ncrit.py` | **16** | `Ncrit` / `Tu` / `ks` sync, sweep generation, numeric edge cases |
| `tests/test_app.py` | **10** | Streamlit `app.py` helpers, config save/load validation, plots, execution wrappers |
| `tests/test_cli_workflows.py` | **9** | CLI flags, sweeps, center-outward/Pass-2, exports, UTF-8 safety, `--sensitivities` |
| `tests/test_qa_parameter_ranges.py` | **5** | Input bounds and error handling across extreme parameter ranges |
| `tests/test_adjoint.py` | **2** | Coupled adjoint gradients vs finite differences |
| **Total** | **110** | **110/110 verified (`0` failed, `0` skipped)** |

Run the complete suite:

```bash
python -m pytest tests/ -v
```

---

## 4. 672-Point Stress Benchmark (`scripts/benchmark_ibl_suite.py`)

Evaluates **12 airfoils × 4 flow regimes × 14 angles of attack (`-10°` to `+16°`, step `2°`) = 672 points** at `npanel = 160` (`timeout = 4.0s` per Newton call):

- **Airfoils:** `NACA 0012`, `0021`, `2412`, `4412`, `7412`, `8412`, `4412 Flap (+10°)`, `e387.dat`, `clarky.dat`, `sd7037.dat`, `s1223.dat`, `rg15.dat`
- **Regimes:**
  - `low_re`: `Re = 1.5e5`, `M = 0.05`, free transition
  - `cruise`: `Re = 2.0e6`, `M = 0.15`, free transition
  - `compressible`: `Re = 6.0e6`, `M = 0.55`, free transition
  - `forced_trip`: `Re = 1.0e6`, `M = 0.10`, `xtr = 0.05 / 0.10`

### Overall Progression

Metrics verified directly from `baseline_ibl.json`, `work_data/cand7_final_ibl.json`, `work_data/cand7_final_hybrid.json`, `work_data/cand15_final_ibl.json`, `work_data/cand16_final_ibl.json`, and [benchmarks/IBL_FORMULA_IMPROVEMENTS.md](benchmarks/IBL_FORMULA_IMPROVEMENTS.md):

| Artifact | Mode | Conv % (Count) | Mean Iters | Median ms | Mean ms | Cl MAE | Cd MAE (cnt) | Cm MAE | Matched XFOIL $N$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_ibl.json` | Pure-IBL | `86.01%` (`578/672`) | `186.84` | `2628.6` | `12690.5` | `0.01284` | `15.78` | `0.00276` | `527` |
| `work_data/cand7_final_ibl.json` | Pure-IBL | `89.14%` (`599/672`) | `222.89` | `1618.5` | `8257.9` | `0.01271` | `15.49` | `0.00274` | `545` |
| `work_data/cand15_final_ibl.json` | Pure-IBL | `91.67%` (`616/672`) | `197.56` | `1124.7` | `7686.1` | `0.01256` | `15.42` | `0.00268` | `559` |
| `work_data/cand16_final_ibl.json` | Pure-IBL (old ramp) | `91.37%` (`614/672`) | **`191.74`** | `1220.7` | `7640.9` | **`0.01256`** | `15.44` | **`0.00268`** | **`559`** |
| **`work_data/cand19_dir_shift_ibl.json`** | **Pure-IBL (active default)** | `90.77%` (`610/672`) | `218.47` | **`839.4`** | **`6055.9`** | `0.01298` | `17.35` | `0.00282` | `556` |
| `work_data/cand7_final_hybrid.json` | Hybrid (previous) | `98.66%` (`663/672`) | `254.08` | `1871.9` | `12223.2` | `0.02585`* | `24.85`* | `0.01042`* | `589` |
| **`work_data/cand19_hybrid.json`** | **Hybrid (`+AeroMoE_Net`, latest)** | **`99.85%` (`671/672`)** | **`207.46`** | **`904.6`** | **`6466.3`** | `0.02636`* | `24.95`* | `0.01042`* | **`593`** |

\* *Latest hybrid (`cand19_hybrid.json`) sources: **`516` `IBL`** (`+54` vs `cand7_final_hybrid`), `101` `IBL+NN`, `54` `AeroMoE` fallback (`1` timeout: `s1223` `compressible`). `low_re`, `cruise`, and `forced_trip` all hit **`100.00%` (`168/168`)** and `compressible` hits **`99.40%` (`167/168`)**. See [benchmarks/IBL_FORMULA_IMPROVEMENTS.md](benchmarks/IBL_FORMULA_IMPROVEMENTS.md) for full details.*

### Active Pure-IBL Regime Breakdown (`work_data/cand19_dir_shift_ibl.json`)

| Regime | Converged | Conv % | Mean Iters | P95 Iters | Median ms | Mean ms |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `low_re` (`Re=1.5e5, M=0.05`) | `168/168` | **`100.00%`** | `98.69` | `374.85` | `752.8` | `2884.4` |
| `cruise` (`Re=2.0e6, M=0.15`) | `164/168` | **`97.62%`** | `117.49` | `329.60` | `1332.6` | `3468.7` |
| `compressible` (`Re=6.0e6, M=0.55`) | `111/168` | **`66.07%`** | `628.20` | `1796.00` | `12124.1` | `16706.4` |
| `forced_trip` (`Re=1.0e6, M=0.10`) | `167/168` | **`99.40%`** | `29.49` | `87.15` | `491.4` | `1164.1` |
| **All Regimes** | **`610/672`** | **`90.77%`** | **`218.47`** | **`1306.00`** | **`839.4`** | **`6055.9`** |

Remaining Pure-IBL failures (`62/672`): `limit-cycle = 23`, `stagnation = 18`, `timeout = 17` (`-58.5%` vs `cand16`'s `41`), `NaN = 3`, `Jacobian singularity = 1`. Compared with `cand16_final_ibl.json`, directional bubble upwinding (`cand19`) resolves `NACA 8412 -7.5°..-8.5°`, `NACA 7412 -9.5°`, and `NACA 9412 -7.0°` in pure `IBL` and cuts median wall-clock time by `31.2%` (`1220.7 → 839.4 ms`).

### Reproducing Benchmarks

```bash
# Pure-IBL 672-point stress benchmark (saves JSON artifact)
python scripts/benchmark_ibl_suite.py --save-baseline work_data/my_ibl_run.json

# Compare a new run against the baseline JSON
python scripts/benchmark_ibl_suite.py --compare baseline_ibl.json --save-baseline work_data/my_ibl_run.json

# Full Hybrid (SwiftFoil + AeroMoE_Net) stress benchmark
python scripts/benchmark_ibl_suite.py --hybrid --save-baseline work_data/my_hybrid_run.json

# XFOIL 6.99 Suites A-F comparison (requires xfoil.exe)
python run_xfoil_benchmark.py
```

Key `scripts/benchmark_ibl_suite.py` options: `--save-baseline`, `--compare`, `--current`, `--timeout` (default `4.0`), `--npanel` (default `160`), `--no-smart-step`, `--workers` (default `6`), `--xfoil-ref` (default `work_data/xfoil_ref.json`), `--quiet`, `--hybrid`.

> [!NOTE]
> For full XFOIL 6.99 Suite A–F tables, MAE/RMSE distributions, and generated figures (`../comparison_plots/01_...` through `07_...`), open **[XFOIL_COMPARISON.md](XFOIL_COMPARISON.md)**.
