# Troubleshooting & FAQ

[← Back to Documentation Index](INDEX.md)

Practical fixes for convergence issues, optional `AeroMoE_Net` setup, Numba JIT caching, Windows encoding, and common questions.

---

## 1. Convergence Troubleshooting

### Quick Diagnostic Table

| Symptom | Likely Cause | Recommended Fix |
| :--- | :--- | :--- |
| Deep stall or high-camber point fails in pure IBL | Large separation bubble / cliff bifurcation | Keep smart stepping enabled (omit `--no-smart`), use center-outward `--aseq` (default), or allow `IBL+NN` (`--no-amn-fallback`) |
| Point hits iteration limit before residual settles | Default budget exhausted on stiff compressible/separated state | Increase `--iter` (e.g., `250`–`400`) and `--timeout` (e.g., `300`) |
| Newton oscillates / limit-cycles near transition or separation | Step size overshooting across transition | Lower under-relaxation: `--relax 0.5` or `--relax 0.4` |
| Very tight `1e-10` tolerance stalls near `1e-7` | High-Mach or noisy `.dat` residual floor | Relax tolerance slightly: `--rtol 1e-6` or `--rtol 1e-5` |
| High-Mach (`M >= 0.5`) divergence | Compressible suction peak near sonic limit | Reduce `alpha` range, check `M < 0.65` for pure IBL, increase panels (`-p 200`), or enable hybrid `AeroMoE_Net` |
| GMRES inner linear solve hangs/warns | Ill-conditioned preconditioned block | Try disabling GMRES fallback with `--no-gmres` (forces direct solve) |
| Custom `.dat` produces jagged `Cp` or fails | Duplicate points, fish-hooks, or sharp TE | Verify file follows Selig/Lednicer format; try `-p 160` or `-p 200`; inspect geometry via `analyze_geometry()` |

### Useful CLI Combinations

```bash
# More iterations, softer relaxation, slightly looser tolerance (pure IBL)
swiftfoil -f Airfoils/s1223.dat -a 10 -r 2e5 --no-amn --iter 300 --relax 0.45 --rtol 1e-6 --solver-verb 2

# Diagnose exactly where Newton stalls
swiftfoil -n 8412 -a 12 -r 3e6 --no-amn --solver-verb 2

# Strict physics sweep using center-outward order + Pass-2 recovery + IBL+NN warm-starts
swiftfoil -n 8412 --aseq -16 18 1 -r 3e6 --no-amn-fallback --rearrange --summary
```

> [!TIP]
> Remember the difference between `--no-smart` and `--no-amn`:
> - `--no-smart` disables continuation and envelope stepping, **but still allows `AeroMoE_Net`** init/fallback unless `--no-amn` is also passed.
> - `--no-amn` disables `AeroMoE_Net` completely (pure IBL physics only).
> - `--no-amn-fallback` allows `IBL+NN` initialization **while forbidding pure `AeroMoE` surrogate fallback**.

---

## 2. `AeroMoE_Net` Not Found

If you see:

```text
[!] AeroMoE_Net was not found (checked Python package import and 'AeroMoE_Net_path.txt'). ...
```

This is a **non-fatal warning** (except with `--full-amn`, which exits because the surrogate is required).

1. **If you want standalone Pure-IBL mode:** Simply pass `--no-amn` (or select **Strict Pure IBL (No AeroMoE)** in `app.py`) to silence the warning.
2. **If you want `AeroMoE_Net` enabled:** Follow one of the options in [INSTALLATION.md §3](INSTALLATION.md#3-optional-aeromoe_net-setup--discovery):
   - `pip install -e ".[amn]"`
   - Copy `AeroMoE_Net_path.example.txt` → `AeroMoE_Net_path.txt` with the path to your local clone
   - Place `AeroMoE_Net/` as a sibling directory (`../AeroMoE_Net`)
   - Set `AEROMOE_NET_DIR` environment variable
3. Confirm detection:

```bash
python -c "from swiftfoil import neural_init as ni; print(ni.is_aeromoe_available(), ni.Neural_DIR, ni.MODELS_DIR)"
```

---

## 3. Numba JIT Warmup & Cache Issues

- **Slow first run (5–20 s):** Expected — Numba compiles `@njit(cache=True)` kernels into `swiftfoil/__pycache__/*.nbc` and `*.nbi`. Subsequent runs load from disk almost instantly.
- **Slow first interaction in Streamlit:** Wait for the initial `warmup_numba()` call on server start to finish.
- **Errors after upgrading Python or Numba:** Delete `swiftfoil/__pycache__/` and re-run to regenerate clean LLVM caches.
- **Parallel sweep memory / CPU spikes:** Pass an explicit `--cores N` rather than relying on auto-scaling for `> 100`-point sweeps. Each worker automatically sets `numba.set_num_threads(1)`.

---

## 4. Windows Terminal Encoding (`UnicodeEncodeError` / Garbled Banner)

`swiftfoil/cli.py` reconfigures `stdout`/`stderr` to UTF-8 (`errors="replace"`) and falls back to an ASCII banner on `UnicodeEncodeError`, so it runs safely even under `PYTHONUTF8=0`. If your shell shows garbled symbols anyway:

```powershell
$env:PYTHONUTF8 = "1"
chcp 65001
```

Or pass `-q` / `--quiet` to suppress the banner in CI logs and scripts.

---

## 5. FAQ

### Why does `--sensitivities` print a warning?
`--sensitivities` requires a **single-point** (`-a` or `-c`) converged **physics** solution (`IBL`, `IBL+NN`, or `Inviscid`). It is not supported on sweeps (`--aseq`, `--cseq`, etc.) or on pure `AeroMoE` surrogate outputs (`--full-amn` or fallback rows).

### Why is `alpha = 0` displayed as `0.001` (or `Cl = 0` as `0.0001`) internally?
Both `cli.py` and `app.py` apply a tiny shift (`0.001 deg` or `0.0001`) to avoid exact mathematical stagnation symmetry singularities during initialization. Sweep table display snaps values with `|val| < 1e-4` back to `0.0`.

### Why does `Param.niglob` default to `100` in Python but `150` in CLI/GUI?
The core data class `Param` sets `self.niglob = 100`. Both `cli.py` (`--iter`) and `app.py` (`max_iter`) set a slightly more generous default of `150` for interactive convenience.

### Does SwiftFoil require PyTorch or a GPU?
No. Core SwiftFoil runs purely on CPU with NumPy, SciPy, and Numba. Even the optional `AeroMoE_Net` inference engine is pure NumPy/SciPy with zero PyTorch dependency.

### Can I reproduce transonic shock waves (`M > 0.8`)?
SwiftFoil uses a subsonic **Karman–Tsien** compressibility correction with a hard CLI/core guard of `0.0 <= Mach < 1.0`. It does **not** solve the Euler/RANS equations with shocks. For strong transonic shock effects (`M > 0.70`–`0.75`), treat inviscid/IBL results as qualitative subsonic approximations (see [BENCHMARKS_AND_VALIDATION.md](BENCHMARKS_AND_VALIDATION.md)).

### Why did my `Cl` sweep jump to a different angle than expected near stall?
Near stall, two angles of attack can share the same `Cl` (attached vs separated branch). SwiftFoil prefers the **lowest-drag (attached) branch** during pre-seeding and bracketing. If a target `Cl` exceeds `Cl_max`, physics bracketing exits and either fails (under `--no-amn` / `--no-amn-fallback`) or uses `AeroMoE` fallback (if within `0.15` of target `Cl`).

### Where are the unit and verification tests?
Run them with `pytest` (requires `pip install -e ".[dev]"`):

```bash
# Fast Jacobian verification (~18s)
python -m pytest tests/test_jacobians.py -v

# Full 110-test suite
python -m pytest tests/ -v
```
