# SwiftFoil Documentation Hub

Welcome to the **SwiftFoil** documentation — a high-performance coupled inviscid/viscous airfoil panel and Integral Boundary Layer (IBL) solver written in Python with Numba JIT acceleration, optional `AeroMoE_Net` neural warm-starting, a discrete coupled adjoint engine, a full CLI, and an interactive Streamlit web dashboard.

> [!NOTE]
> Looking for the project overview and quick start? Return to the root [README.md](../README.md).

---

## Documentation Map

| Guide | What You Will Find |
| :--- | :--- |
| [INSTALLATION.md](INSTALLATION.md) | Standard `pip` install, optional extras (`app`, `dev`, `scripts`, `amn`), `AeroMoE_Net` discovery (`AeroMoE_Net_path.txt`, sibling checkout, `AEROMOE_NET_DIR`), Numba JIT cache warmup, and Windows UTF-8 setup |
| [CLI_GUIDE.md](CLI_GUIDE.md) | Every CLI flag and default, single-point and multi-dimensional sweeps (`--aseq`, `--cseq`, `--rseq`, `--mseq`), center-outward ordering & Pass-2 recovery, `AeroMoE_Net` mode flags, transition trips / `Tu` / `ks`, flaps, CST, `--adapt`, `--sensitivities`, exports, and worked recipes |
| [WEB_APP_GUIDE.md](WEB_APP_GUIDE.md) | Interactive Streamlit dashboard (`app.py`): geometry & mesh controls, flow physics, solver strategy panel, single-point & multi-dim sweeps, adjoint sensitivities tab, Biot-Savart probe, 3D wing extrapolation, comparisons, project save/load, and exports |
| [PYTHON_API_GUIDE.md](PYTHON_API_GUIDE.md) | `SwiftFoil` class reference, `Oper` / `Param` / `Post` / `Geom` containers, CST / flap / adaptive refinement, `AeroMoE_Net` programmatic controls, `compute_sensitivities`, `run_alpha_sweep`, and batch scripting patterns |
| [ARCHITECTURE_AND_PHYSICS.md](ARCHITECTURE_AND_PHYSICS.md) | Coupled linear-vortex panel + IBL formulation, Karman–Tsien compressibility, Drela/`mfoil` closures, $C^\infty$ softplus/hyperbolic regularizations, `stratford.py` early-warning predictor, `AeroMoE_Net` hybrid orchestration, coupled adjoint Schur-complement solver, and Mermaid flow diagrams |
| [AIRFOILS_AND_DATA.md](AIRFOILS_AND_DATA.md) | Bundled `Airfoils/` database (2,240 `.dat` files + 2 `.pdf` sheets), `.dat` parsing (Selig, Lednicer, MSES), NACA 4/5-digit generation, CST(4,4) weights, smooth C² flaps, curvature paneling, and CSV/JSON polar & nodal export schemas |
| [TROUBLESHOOTING.md](TROUBLESHOOTING.md) | Convergence recovery tips (`niglob`, `relax`, `rtol`, `--no-smart`), `AeroMoE_Net` not-found diagnostics, Numba JIT warmup, Windows terminal encoding (`PYTHONUTF8=0`), and FAQ |
| [BENCHMARKS_AND_VALIDATION.md](BENCHMARKS_AND_VALIDATION.md) | Validation hub summarizing `tests/test_jacobians.py` (17/17), full pytest suite (110/110), pure-IBL & hybrid stress benchmarks (`cand16_final_ibl.json` / `cand19_dir_shift_ibl.json`), and links to deep-dive reports |
| [XFOIL_COMPARISON.md](XFOIL_COMPARISON.md) | Full automated benchmark comparison against XFOIL 6.99 (Suites A–F, MAE/RMSE tables, and plots in `../comparison_plots/`) |
| [benchmarks/IBL_FORMULA_IMPROVEMENTS.md](benchmarks/IBL_FORMULA_IMPROVEMENTS.md) | Technical audit of smooth IBL formula modifications, `stratford.py` calibration, envelope estimator, directional bubble upwinding (`cand19`), rejected ablations, and `baseline` → `cand19` progression |

---

## Reading Paths

```mermaid
flowchart LR
    Start["New to SwiftFoil"] --> Install["INSTALLATION.md"]
    Install --> Choose{"Preferred Workflow?"}
    Choose -->|Terminal / Automation| CLI["CLI_GUIDE.md"]
    Choose -->|Interactive GUI| Web["WEB_APP_GUIDE.md"]
    Choose -->|Python Scripts / Opt| API["PYTHON_API_GUIDE.md"]
    CLI --> Data["AIRFOILS_AND_DATA.md"]
    Web --> Data
    API --> Arch["ARCHITECTURE_AND_PHYSICS.md"]
    Data --> Troub["TROUBLESHOOTING.md"]
    Arch --> Bench["BENCHMARKS_AND_VALIDATION.md"]
    Bench --> XFOIL["XFOIL_COMPARISON.md"]
    Bench --> IBL["benchmarks/IBL_FORMULA_IMPROVEMENTS.md"]
```

### By Role

- **Aerodynamics Engineer (First Run)**
  1. [INSTALLATION.md](INSTALLATION.md) — install `swiftfoil` (and `.[app]` if using the GUI).
  2. [CLI_GUIDE.md](CLI_GUIDE.md) or [WEB_APP_GUIDE.md](WEB_APP_GUIDE.md) — run a NACA 2412 viscous polar.
  3. [AIRFOILS_AND_DATA.md](AIRFOILS_AND_DATA.md) — pick from the 2,240 bundled `.dat` airfoils or load your own.
- **Optimization / Python Developer**
  1. [INSTALLATION.md](INSTALLATION.md) — editable install (`pip install -e ".[dev]"`).
  2. [PYTHON_API_GUIDE.md](PYTHON_API_GUIDE.md) — script `SwiftFoil`, CST parameterization, and coupled adjoint gradients.
  3. [ARCHITECTURE_AND_PHYSICS.md](ARCHITECTURE_AND_PHYSICS.md) — understand Schur-complement adjoint equations and solver modes.
- **Researcher / Validator**
  1. [BENCHMARKS_AND_VALIDATION.md](BENCHMARKS_AND_VALIDATION.md) — overview of automated verification and stress suites.
  2. [XFOIL_COMPARISON.md](XFOIL_COMPARISON.md) — Suite A–F XFOIL 6.99 parity results.
  3. [benchmarks/IBL_FORMULA_IMPROVEMENTS.md](benchmarks/IBL_FORMULA_IMPROVEMENTS.md) — mathematical derivations and regression history.

---

## Project Governance & Metadata

- **License:** [MIT License](../LICENSE) — Copyright (c) 2022–2026 Gamil Abdullah Al-Sharif & Yahya Abdullah Al-Wazir
- **Contributing:** [CONTRIBUTING.md](../CONTRIBUTING.md)
- **Changelog:** [CHANGELOG.md](../CHANGELOG.md)
- **Citation:** [CITATION.cff](../CITATION.cff)
- **Security Policy:** [SECURITY.md](../SECURITY.md)

> [!TIP]
> Hit a convergence snag or unexpected error message? Jump straight to [TROUBLESHOOTING.md](TROUBLESHOOTING.md) for step-by-step diagnostics.
