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
