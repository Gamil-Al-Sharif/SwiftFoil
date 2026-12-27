# Contributing to SwiftFoil

Thank you for your interest in contributing to **SwiftFoil**. Contributions spanning physics fixes, numerical convergence improvements, tests, documentation, and dashboard UX are all welcome.

## Development Setup

1. **Fork and clone** the repository:
   ```bash
   git clone https://github.com/Gamil-Al-Sharif/SwiftFoil.git
   cd SwiftFoil
   ```

2. **Create a virtual environment** (Python 3.10–3.13) and install SwiftFoil in editable mode with developer (and optional web app) dependencies:
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # Linux/macOS:
   source .venv/bin/activate

   python -m pip install -U pip
   python -m pip install -e ".[dev,app]"
   ```

3. **Optional `AeroMoE_Net` integration:**
   SwiftFoil runs fully standalone in Pure-IBL mode (`--no-amn` or automatically when `AeroMoE_Net` is absent). If you also work with the external `AeroMoE_Net` package, either install it via `pip install -e ".[amn]"`, place it at `../AeroMoE_Net/`, or copy `AeroMoE_Net_path.example.txt` to `AeroMoE_Net_path.txt` (gitignored) and point it to your local checkout.

## Running Tests & Validation

Use `python -m pytest` so the repository root is always importable (required for `app.py` tests):

```bash
# Fast analytical vs. finite-difference Jacobian verification (17 tests)
python -m pytest tests/test_jacobians.py -v

# Coupled adjoint sensitivity tests
python -m pytest tests/test_adjoint.py -v

# CLI smoke check (including non-UTF-8 console compatibility on Windows)
PYTHONUTF8=0 python -m swiftfoil --help
swiftfoil --help

# Full automated test suite (110 tests; takes several minutes due to full sweeps)
PYTHONUTF8=0 python -m pytest tests/ -v
```

On Windows PowerShell, set `PYTHONUTF8=0` with:
```powershell
$env:PYTHONUTF8="0"; python -m swiftfoil --help
```

### Physics & Benchmark Checks

When modifying boundary-layer closures (`swiftfoil/boundary_layer.py`), viscous coupling (`swiftfoil/viscous.py`), or continuation logic (`swiftfoil/core.py`):

- **Always verify analytical Jacobians** via `python -m pytest tests/test_jacobians.py -v` (all 17 checks must stay `< 1e-6` relative error).
- **Do not commit large `.npz` datasets, `xfoil.exe`, or personal `AeroMoE_Net_path.txt` files.** Keep local scratch files covered by `.gitignore`.
- **Compare against the Pure-IBL frontier** using `scripts/benchmark_ibl_suite.py` and document any trade-offs against `baseline_ibl.json`, `work_data/cand16_final_ibl.json`, and `work_data/cand19_dir_shift_ibl.json`.

## Coding Guidelines

- Keep `swiftfoil/*.py` modular, typed where helpful, and compatible with Python `>=3.10`.
- Preserve Numba `@njit` compatibility and avoid introducing PyTorch or heavy dependencies into the core `swiftfoil` package.
- Keep MIT license and upstream attribution headers (especially `mfoil.py` attribution where adapted).
- Avoid hardcoding machine-specific local paths (such as `C:\Users\...`) anywhere in tracked code, configs, or documentation.
- Write concise, descriptive commit messages summarizing *why* a change was made and which tests/benchmarks were verified.

## Submitting a Pull Request

1. Create a feature or fix branch from `master`:
   ```bash
   git checkout -b fix/short-description
   ```
2. Make focused changes and add/update tests in `tests/`.
3. Verify `tests/test_jacobians.py`, relevant targeted test files, and CLI `--help`.
4. Open a pull request describing the motivation, behavior changes, and verification output.
