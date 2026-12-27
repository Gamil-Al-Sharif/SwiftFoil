# Changelog

All notable changes to **SwiftFoil** are documented in this file.
Entries are grounded in the repository's Git history.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and SwiftFoil aims to follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Repository packaging and GitHub-readiness files: `LICENSE` (with `mfoil.py` attribution), `requirements.txt`, `AeroMoE_Net_path.example.txt`, `CONTRIBUTING.md`, `CHANGELOG.md`, `CITATION.cff`, `SECURITY.md`, `.github/workflows/ci.yml`, and `.github/ISSUE_TEMPLATE/`.
- Expanded `.gitignore` for virtual environments, IDE/OS files, local secrets, and `AeroMoE_Net_path.txt`.
- Expanded `pyproject.toml` metadata (authors, license, keywords, classifiers, URLs, and `[scripts]` optional extra for `h5py`).

### Changed
- Refreshed 672-point Hybrid benchmark (`work_data/cand19_hybrid.json`): **`671/672 (99.85%)`** convergence (`IBL: 516`, `IBL+NN: 101`, `AeroMoE: 54`, `1` timeout), cutting median latency **`51.7%`** (`1871.9 -> 904.6 ms`) and mean iterations **`254.08 -> 207.46`** vs. `cand7_final_hybrid.json`; `100%` on `low_re`, `cruise`, and `forced_trip`, `99.40%` on `compressible`.
- Hardened `tests/test_adjoint.py::test_coupled_adjoint_alpha_flow_and_cst_sensitivities` to run perturbed CST FD checks with `smart_step=True` and assert `Mf.glob.conv and not Mf.post.is_neural_result` (all **110/110** tests verified).
- Updated static pure-IBL note in `run_xfoil_benchmark.py` / `docs/XFOIL_COMPARISON.md` to reference both `cand19` (`610/672 = 90.77%`) and `cand16` (`614/672 = 91.37%`).
- Removed all `AeroMoE_Net` weight-variant/version options (`--amn-variant`, `amn_variant`, `set_model_variant`, `get_model_variant`, `swa`/`best`) to align with the external `AeroMoE_Net` export checkpoints (`export_AeroMoE_Net_master_{128,256,512}.npz` + `AeroMoE_Net_unified_scalers.npz`) (`b528468`).
- Refreshed XFOIL 6.99 benchmark (`b528468`): coupled physics convergence jumped from `437/446 (98.0%)` to **`444/446 (99.6%)`** (`IBL: 417`, `IBL+NN: 27`, `AeroMoE: 2`), `MAE(Cl) = 0.0077`, `MAE(Cd) = 9.68 cnt` (`0.95 cnt` on attached core), with `100%` physics convergence on Suites A, B, D, and E (Target-`Cl` `Cd MAE` fell `28.42 -> 1.14 cnt`).
- Clipped `neural_init.py` `ue_bal` overlay to `_kt_max_ue(0.90)` for `Minf > 0.0` (`ba83c58`), added directional separation-bubble upwinding (`cand19`, `3965e77`, `07d9c45`), clamped 64→N neural `PchipInterpolator` queries, widened `CL` fallback brackets to `[-25, 25]`, and fixed `AeroMoE+IBL` near-wake/stagnation seeding (`843296c`).
- Fixed `README.md` adjoint quickstart key (`sens["alpha"]["cl"]`) and refreshed docs to reflect `cand19` + `_kt_max_ue(0.90)`.
- Removed direct `pillow` entry from `[project.optional-dependencies].app` (not directly imported by `app.py`; installed transitively by Streamlit).

## [1.0.0] - 2026-12-19

### Added
- **External `AeroMoE_Net` decoupling (`1145dea`):** Removed the legacy bundled `AeroMoE_Net/` directory (9 files) and added optional `[project.optional-dependencies].amn` in `pyproject.toml`.
- **Compressible continuation guard (`1145dea`):** Extracted `_kt_max_ue(param, uk_frac=0.90)` in `swiftfoil/viscous.py` and applied Karman–Tsien `Ue` clipping in `init_boundary_layer` and `core.py::_run_continuation_loop`; updated `_estimate_envelope` for flapped geometries and added low-AoA backup seeding in `_smart_step_alpha`. Recorded benchmark `work_data/cand16_final_ibl.json` (`614/672` = `91.37%` Pure-IBL convergence vs `578/672` = `86.01%` baseline; `low_re` `100.00%`, `cruise` `97.62%`, `compressible` `68.45%`, `forced_trip` `99.40%`).
- **External discovery & attribution standardization (`c69b295`):** Externalized `AeroMoE_Net` discovery (installed `aeromoe-net`, `AeroMoE_Net_path.txt`, or sibling `../AeroMoE_Net/`) with graceful `--no-amn` guidance, refreshed XFOIL comparison benchmarks, and standardized MIT/`mfoil.py` attribution headers across source, test, and script files.
- **Coupled adjoint sensitivities & Pure-IBL convergence leap (`0d20dce`):** Added `swiftfoil/adjoint.py` (`compute_sensitivities`) and `tests/test_adjoint.py`, aligned `app.py` and CLI defaults, and reached `91.67%` (`616/672`) Pure-IBL convergence in `work_data/cand15_final_ibl.json` (with monotone PCHIP fallback in `spline_curvature`, clamped acoustic derivative, Karman–Tsien `Ue` ceiling, and stuck high-Mach transition-interval advance).
- **IBL physics upgrades & `AeroMoE_Net` v3 controls (`090bb7c`):** Upgraded boundary-layer closures and `swiftfoil/stratford.py`, added `baseline_ibl.json`, `docs/benchmarks/IBL_FORMULA_IMPROVEMENTS.md`, `run_xfoil_benchmark.py`, offline analysis scripts in `scripts/`, and expanded CLI/dashboard help and tests.
- **Packaging & domain gating (`1bec37f`):** Added `pyproject.toml`, fixed extreme-Re IBL physics, strictly gated `AeroMoE_Net` training domain, and polished dashboard sweep consistency.
- **Analytical Jacobian tests & continuation hardening (`9a05f49`, `e094fcb`, `dbdd728`):** Added `tests/test_jacobians.py` (17/17 analytical vs finite-difference checks), fixed turbulent `Cf` laminar floor, added continuation rollback, isolated physics sweep continuation, added post-cliff recovery, and optimized cliff-leap budgets with stall-wall caching.
- **QA audit & XFOIL-exact forced trips (`ca1ec7b`, `6c5c48e`):** Implemented forced transition trips (`--xtr`) matching XFOIL behavior, updated comparison benchmarks, and resolved QA findings across geometry, CLI, thermo/solver bounds, exports, and `app.py`.
- **Dashboard & solver cleanup (`a82cb32`, `c02c66f`, `ae1b8bd`):** Removed the legacy empirical engine and dead scratch files, added `.gitignore`, stabilized `Cl = 0.0` solves, optimized the viscous solver, and expanded `app.py` UI controls and tests.
- **Initial `AeroMoE_Net` integration & multi-sweep CLI (`b5ef4f6`):** Integrated optional neural initialization, pipeline optimizations, multi-sweep CLI (`--aseq`/`--cseq`/`--mseq`/`--rseq`), and `Ncrit` synchronization.

### History Notes
- `2026-09-17` (`e538b1d`) and `2026-07-27` (`3478960`): Early initial repository commits.
