# Command-Line Interface (CLI) Guide

[← Back to Documentation Index](INDEX.md)

The SwiftFoil CLI exposes single-point analyses, 1D and multi-dimensional parametric sweeps, geometry generation, trailing-edge flaps, adaptive mesh refinement, transition modeling, `AeroMoE_Net` hybrid controls, Newton tuning, coupled adjoint sensitivities, plotting, and data exports.

Invoke it via either entry point:

```bash
swiftfoil [OPTIONS]
python -m swiftfoil [OPTIONS]
```

---

## 1. Global Mode

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--gui` | `False` | Launch the interactive Streamlit web dashboard (`streamlit run app.py`). No other flags required. |

---

## 2. Complete Flag Reference

All flags and defaults below are verified directly against `create_parser()` in [`swiftfoil/cli.py`](../swiftfoil/cli.py).

### Geometry Definition

Choose **one** mutually exclusive geometry source (`-n`, `-f`, or `--cst`):

| Flag | Arguments / Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `-n`, `--naca` | `STR` | — | Generate a NACA 4- or 5-digit profile (e.g., `2412`, `23012`; `NACA` prefix allowed). |
| `-f`, `--file` | `PATH` | — | Load custom airfoil coordinates from `.dat` or `.txt` (Selig, Lednicer, or MSES). |
| `--cst` | `U0 U1 U2 U3 L0 L1 L2 L3` (8 floats) | — | Generate an airfoil from 8 Class Shape Transformation weights (4 upper, 4 lower). |
| `-p`, `--panels` | `INT` (`>= 4`) | `160` | Number of initial surface panels. Recommended: `160`–`300`. |
| `--flap` | `X_HINGE DEF_DEG` (2 floats) | — | Deploy a C² quintic-blended trailing-edge flap. `X_HINGE` in `[0.0, 1.0]`; positive `DEF_DEG` = TE down. |
| `--adapt` | `CYCLES` (`INT >= 0`) | `0` | Adaptive Mesh Refinement cycles after initial convergence (clusters panels at high curvature and Cp gradients). Disabled when `--full-amn` is active. |

### Operating Target (Single-Point Mode)

Mutually exclusive:

| Flag | Arguments / Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `-a`, `--alpha` | `FLOAT` | — | Target angle of attack in degrees. (`0.0` is shifted internally to `0.001` to avoid exact stagnation singularity.) |
| `-c`, `--cl` | `FLOAT` | — | Target lift coefficient `Cl`. Solver adjusts `alpha` iteratively. (`0.0` is shifted internally to `0.0001`.) |

### Parametric Sweeps

Combine any flags below for multi-dimensional grids (note: `--aseq` and `--cseq` are mutually exclusive):

| Flag | Arguments / Type | Description |
| :--- | :--- | :--- |
| `--aseq` | `START END STEP` (3 floats) | Angle of attack sweep (degrees). |
| `--cseq` | `START END STEP` (3 floats) | Target lift coefficient sweep (`Cl`). |
| `--mseq` | `START END STEP` (3 floats) | Freestream Mach number sweep (values must lie in `[0.0, 1.0)`). |
| `--rseq` | `START END STEP` (3 floats) | Chord Reynolds number sweep (values must be `> 0`). |

> [!NOTE]
> Sweep generation uses `generate_sweep_values(..., max_points=5000)` in `swiftfoil/utils.py`. Step signs are automatically aligned with travel direction, and endpoints are included when not exactly divisible by `STEP`.

### Flow Physics & Boundary Layer

| Flag | Arguments / Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `-r`, `--re` | `FLOAT` (`>= 0`) | `0.0` | Chord-based Reynolds number. Setting `-r > 0` automatically enables viscous mode. (`AeroMoE_Net` domain: `8e3`–`3.5e7`.) |
| `-m`, `--mach` | `FLOAT` (`[0.0, 1.0)`) | `0.0` | Freestream Mach number for Karman–Tsien compressibility. (`AeroMoE_Net` domain: `[0.0, 0.80]`.) |
| `-v`, `--viscous` | flag | `False` | Force viscous IBL equations on (defaults to `Re = 1e5` if `-r` is omitted and no positive `--rseq` is given). |
| `--ncrit` | `FLOAT` (`> 0`) | `9.0` | Critical `e^N` amplification factor (`9.0` = clean wind tunnel, `4.0` = turbulent air). |
| `-Tu`, `--turbulence` | `FLOAT` (`>= 0`) | `0.0` | Freestream turbulence intensity (e.g., `0.005` for 0.5%). When `> 0`, dynamically computes `Ncrit` via Mack's relation. |
| `-ks`, `--roughness` | `FLOAT` (`>= 0`) | `0.0` | Equivalent sand-grain roughness height ratio (`ks/c`, e.g., `0.001`). Reduces effective `Ncrit` by `3.0 * (ks / 0.001)`. |
| `--xtr` | `TOP BOTTOM` (2 floats in `[0.0, 1.0]`) | `1.0 1.0` | Forced transition trip locations (`x/c`). `1.0` = free natural transition. |

Effective `Ncrit` formula (`swiftfoil/core.py::compute_effective_ncrit`):

```python
eff = float(ncrit)
if Tu > 0.0:
    eff = max(1.0, float(-8.43 - 2.4 * np.log(Tu)))
if ks > 0.0:
    eff = max(1.0, eff - 3.0 * (float(ks) / 0.001))
```

### Solver Optimization & `AeroMoE_Net` Controls

| Flag | Arguments / Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `-i`, `--iter` | `INT` (`>= 1`) | `150` | Maximum global Newton-Raphson iterations per solve step (overrides `Param.niglob` default of `100`). |
| `--timeout` | `FLOAT` (`> 0`) | `180` | Maximum wall-clock seconds per operating point before aborting. |
| `--cores` | `INT` (`>= 1`) | `1` | CPU core count for Numba threading and multiprocessing sweeps. Sweeps with `> 100` points auto-scale to `os.cpu_count() // 2` when `--cores 1` and `--full-amn` is not set. |
| `--no-smart` | flag | `False` | Disable smart continuation/envelope stepping. Note: still allows `AeroMoE_Net` initialization/fallback unless `--no-amn` is also set. |
| `--no-amn` | flag | `False` | Disable `AeroMoE_Net` completely (no `IBL+NN` initialization and no `AeroMoE` surrogate fallback). Cannot combine with `--full-amn`. |
| `--no-amn-fallback` | flag | `False` | Allow `AeroMoE_Net` BL initialization (`IBL+NN`) but **forbid** pure `AeroMoE` surrogate fallback. Cannot combine with `--full-amn`. |
| `--full-amn` | flag | `False` | Evaluate all viscous points directly via `AeroMoE_Net` surrogate (requires `AeroMoE_Net` to be installed). |
| `--amn-tier` | `128 \| 256 \| 512 \| ensemble` | `None` (module default: `512`) | Select `AeroMoE_Net` capacity tier. |
| `--amn-variant` | `swa \| npz \| best` | `None` (module default: `swa`) | Select `AeroMoE_Net` checkpoint variant. |
| `--sweep-order` | `auto \| sequential \| center-outward` | `auto` | Sweep ordering strategy: `auto` uses center-outward for `alpha`/`cl` sweeps with `>= 3` points (unless `--no-smart` or `--full-amn`). |
| `--no-pass2` | flag | `False` | Disable Pass-2 neighbor warm-start recovery on single-axis sweeps. |
| `--relax` | `FLOAT` (`(0.0, 2.0]`) | `None` (core default: `0.7`) | Override Newton under-relaxation factor. |
| `--rtol` | `FLOAT` (`> 0`) | `None` (core default: `1e-10`) | Override Newton residual convergence tolerance. |
| `--no-gmres` | flag | `False` | Disable GMRES linear-solver fallback inside Newton updates. |
| `--solver-verb` | `0 \| 1 \| 2 \| 3` | `None` (CLI default: `1`, or `0` with `-q`) | Internal Newton solver verbosity (`0`=silent, `1`=normal, `2`=iter, `3`=debug). |
| `-q`, `--quiet` | flag | `False` | Suppress banner, diagnostics, and non-essential terminal output. |

### Output, Diagnostics & Export

| Flag | Arguments / Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--vel` | `X Z` (2 floats) | — | Compute induced Biot–Savart off-body velocity `[Vx, Vz]` and `|V|` at `(X, Z)` (single-point mode). |
| `--sensitivities` | flag | `False` | Compute discrete coupled adjoint gradients `d(Cl, Cd, Cm, L/D)/d(alpha, Re, Mach, CST)` on single-point physics solves. |
| `--plot` | flag | `False` | Display Matplotlib figures (Cp curve, geometry + BL thickness, or 3-panel polar plot for sweeps). |
| `-o`, `--output` | `FILENAME` | — | Save Matplotlib plot quietly to file (e.g., `result.png`, `polar.pdf`). |
| `-e`, `--export` | `FILENAME` | — | Export single-point globals and nodal distributions (`Cp`, `Cpi`, `Cf`, `Theta`, `DeltaStar`, `Ue`, `Hk`) to `.csv` or `.json` (includes `sensitivities` in JSON when computed). |
| `--polar` | `FILENAME` | — | Export sweep results to a structured CSV polar file. |
| `--json-polar` | `FILENAME` | — | Export sweep results to a structured JSON polar file. |
| `--rearrange` | flag | `False` | Reprint the full polar table in exact input sequence order after center-outward solving. |
| `--summary` | flag | `False` | Print a compact one-line breakdown (`Total`, `IBL`, `IBL+NN`, `AeroMoE`, `Failed`, `Time`) after sweeps. |

---

## 3. Solver Modes & Attribution

Every row and export reports which solver produced the point:

| Tag | Meaning |
| :--- | :--- |
| `Inviscid` | Potential-flow linear-vortex panel solution (no boundary layer). |
| `IBL` | Pure coupled panel + integral boundary-layer Newton–Raphson solution. |
| `IBL+NN` | Coupled IBL Newton solution warm-started with `AeroMoE_Net` BL initialization. |
| `AeroMoE` | Fast pure neural surrogate evaluation (no coupled Newton solve). |

### How `--sweep-order` and Pass-2 Recovery Work

```mermaid
flowchart LR
    A["Input Sweep<br/>e.g. -16..+18 deg"] --> B{"--sweep-order"}
    B -->|auto / center-outward| C["Branch 1: 0+ → +18<br/>(warm BL continuation)"]
    C --> D["Restore anchor near 0°<br/>Branch 2: -1 → -16"]
    B -->|sequential| E["March start → end"]
    D --> F{"Any failed or AeroMoE<br/>points & no --no-pass2?"}
    E --> F
    F -->|Yes| G["Pass 2 (up to 2 rounds):<br/>warm-start from converged<br/>±1 or ±2 physics neighbors"]
    F -->|No| H["Optional --rearrange<br/>table & CSV/JSON export"]
    G --> H
```

> [!TIP]
> On difficult high-camber airfoils, combining `--no-amn-fallback --rearrange --summary` keeps every converged point strictly physics-solved while still letting `AeroMoE_Net` help jump past stall cliffs.

---

## 4. Worked Examples

### Single-Point Viscous & Inviscid Runs

```bash
# Inviscid NACA 0012 at alpha = 4 deg
swiftfoil -n 0012 -a 4

# Viscous NACA 2412 at Re = 3e6, Mach = 0.15, alpha = 5 deg
swiftfoil -n 2412 -a 5 -r 3e6 -m 0.15

# Target lift coefficient (Cl = 0.8) with forced viscous mode (defaults to Re = 1e5 if -r omitted)
swiftfoil -n 2412 -c 0.8 -v

# Single point with off-body Biot-Savart velocity probe and PNG plot
swiftfoil -n 2412 -a 4 -r 1e6 --vel 0.5 0.15 -o naca2412_cp.png
```

### Parametric Sweeps (1D & Multi-Dimensional)

```bash
# Custom .dat alpha sweep with CSV/JSON exports, rearranged table, and summary
swiftfoil -f Airfoils/clarky.dat --aseq -4 14 1 -r 5e5 --polar clarky.csv --json-polar clarky.json --rearrange --summary

# Target Cl sweep at cruise Reynolds and Mach
swiftfoil -n 4412 --cseq -0.2 1.2 0.1 -r 2e6 -m 0.15 --summary

# Reynolds number sweep at fixed alpha
swiftfoil -n 0012 -a 4 --rseq 1e5 1e6 3e5 --polar re_sweep.csv

# Mach compressibility sweep at fixed alpha
swiftfoil -n 2412 -a 2 -r 3e6 --mseq 0.0 0.6 0.1 --polar mach_sweep.csv

# Multi-dimensional grid: Mach x Reynolds x Target Cl on 4 cores
swiftfoil -n 2412 --mseq 0.0 0.4 0.2 --rseq 1e6 3e6 2e6 --cseq 0.0 1.0 0.5 --cores 4 --polar grid.csv --summary
```

### Pure-IBL, Hybrid, and Fast Surrogate Control

```bash
# Strict coupled physics (allow IBL+NN init, forbid AeroMoE surrogate fallback)
swiftfoil -n 8412 --aseq -16 18 1 -r 3e6 --no-amn-fallback --rearrange --summary

# Strict pure IBL with no neural network and no smart continuation
swiftfoil -n 2412 -a 8 -r 1e6 --no-amn --no-smart --relax 0.7 --rtol 1e-5

# High-speed pure AeroMoE_Net sweep selecting tier 128 and 'best' checkpoint
swiftfoil -n 4412 --aseq -8 16 0.5 -r 2e6 --full-amn --amn-tier 128 --amn-variant best --summary

# Sequential sweep without Pass-2 recovery
swiftfoil -n 0012 --aseq -6 10 2 -r 1e6 --sweep-order sequential --no-pass2
```

### Transition Trips, Turbulence Intensity & Roughness

```bash
# Forced transition trips (5% upper, 10% lower)
swiftfoil -n 2412 -a 4 -r 1e6 --xtr 0.05 0.10

# Freestream turbulence intensity (0.2%) + sand-grain roughness (ks/c = 0.0005)
swiftfoil -n 2412 -a 4 -r 1e6 -Tu 0.002 -ks 0.0005

# Lower Ncrit for turbulent/open-jet wind tunnel
swiftfoil -n 0012 --aseq 0 12 1 -r 3e5 --ncrit 4.0
```

### CST Geometry, Flaps, Adaptive Mesh & Adjoint Sensitivities

```bash
# CST(4,4) airfoil + TE flap (hinge 0.75c, +10 deg) + 2 AMR cycles + plot
swiftfoil --cst 0.18 0.22 0.18 0.12 -0.18 -0.22 -0.18 -0.12 --flap 0.75 10 -a 4 -r 1e6 --adapt 2 --plot

# Coupled adjoint sensitivities (alpha, Re, Mach, and 8 CST shape gradients) exported to JSON
swiftfoil --cst 0.18 0.22 0.18 0.12 -0.18 -0.22 -0.18 -0.12 -a 4 -r 1e6 --sensitivities -e adj.json

# Export nodal distributions (Cp, Cpi, Cf, Theta, DeltaStar, Ue, Hk) to CSV
swiftfoil -f Airfoils/e387.dat -a 3 -r 2e5 -e e387_nodes.csv
```

> [!WARNING]
> `--sensitivities` requires a converged **physics** solution (`IBL`, `IBL+NN`, or `Inviscid`) on a **single-point** solve (`-a` or `-c`). It is skipped with a warning on sweeps and when `--full-amn` or pure `AeroMoE` fallback is active.

---

## 5. Related Guides

- [PYTHON_API_GUIDE.md](PYTHON_API_GUIDE.md) — run the exact same workflows programmatically
- [AIRFOILS_AND_DATA.md](AIRFOILS_AND_DATA.md) — export schemas and `.dat` formatting
- [TROUBLESHOOTING.md](TROUBLESHOOTING.md) — tuning `--iter`, `--relax`, `--rtol`, and `--no-gmres`
