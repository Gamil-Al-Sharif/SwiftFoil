# SwiftFoil vs. XFOIL 6.99 — Benchmark Summary

> **Full report moved to [`docs/XFOIL_COMPARISON.md`](docs/XFOIL_COMPARISON.md).** This root summary is kept for backwards compatibility with existing links and references.

Benchmarked on commit `1145dea` against XFOIL `6.99` (`xfoil.exe`) using identical 160-panel coordinates (`Hybrid (AeroMoE_Net Active)`, `2026-12-19 02:11 UTC`).

## Headline Metrics (Suites A–E Viscous Sweeps)

| Metric | Full Range (All Paired Suites A–E) | Attached Core (Suite A, $-4^\circ \le \alpha \le +10^\circ$) |
| :--- | :---: | :---: |
| Operating Points Evaluated | **446** | **100 paired** |
| XFOIL 6.99 Converged | **420/446 (94.2%)** | — |
| SwiftFoil Physics Converged (`IBL` / `IBL+NN`) | **437/446 (98.0%)** | — |
| SwiftFoil Total Converged (incl. `AeroMoE`) | **446/446 (100.0%)** | — |
| $\text{MAE}(C_l)$ / $\text{RMSE}(C_l)$ | **0.0091** / 0.0355 | **0.0029** / 0.0038 |
| $\text{MAE}(C_d)$ / $\text{RMSE}(C_d)$ (counts) | **12.01** / 70.72 | **1.01** / 2.47 |
| $\text{MAE}(C_m)$ / $\text{RMSE}(C_m)$ | **0.0017** / 0.0049 | **0.0007** / 0.0008 |
| $\text{MAE}(X_{tr,u})$ / $\text{RMSE}(X_{tr,u})$ (c) | **0.0013** / 0.0035 | **0.0017** / 0.0057 |

### Quick Links
- [Full Multi-Parameter Benchmark Report (`docs/XFOIL_COMPARISON.md`)](docs/XFOIL_COMPARISON.md)
- [Pure-IBL Formula Improvements (`docs/benchmarks/IBL_FORMULA_IMPROVEMENTS.md`)](docs/benchmarks/IBL_FORMULA_IMPROVEMENTS.md)
- [Benchmarks & Validation Hub (`docs/BENCHMARKS_AND_VALIDATION.md`)](docs/BENCHMARKS_AND_VALIDATION.md)
- [Raw Benchmark Data (`xfoil_benchmark_results.json`)](xfoil_benchmark_results.json)

### Comparison Plots

![NACA Families Polars](comparison_plots/01_naca_families_polars.png)

- [01 — NACA Families Polars](comparison_plots/01_naca_families_polars.png)
- [02 — Custom CST, .dat, and Flapped Airfoils](comparison_plots/02_custom_cst_flap_polars.png)
- [03 — Reynolds Number & Zero-Lift Sweep](comparison_plots/03_reynolds_and_cl0_sweep.png)
- [04 — Mach Compressibility Sweep](comparison_plots/04_mach_compressibility.png)
- [05 — Transition, Forced Trips & `-Tu`/`-ks` Sync](comparison_plots/05_transition_ncrit_trips_tu_ks.png)
- [06 — Target-$C_l$ Mode & Inviscid Parity](comparison_plots/06_target_cl_and_inviscid.png)
- [07 — Boundary-Layer Profiles & Runtime Summary](comparison_plots/07_bl_profiles_and_summary.png)

```bash
python run_xfoil_benchmark.py
```
