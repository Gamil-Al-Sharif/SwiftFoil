# Python API Guide

[← Back to Documentation Index](INDEX.md)

SwiftFoil exposes a clean, modular Python API centered on the `SwiftFoil` orchestrator class in [`swiftfoil/core.py`](../swiftfoil/core.py) and `compute_sensitivities` in [`swiftfoil/adjoint.py`](../swiftfoil/adjoint.py).

Top-level package exports (`swiftfoil/__init__.py`):

```python
from swiftfoil import SwiftFoil, compute_sensitivities
import swiftfoil

print(swiftfoil.__version__)  # "1.0.0"
```

---

## 1. Quick Start

```python
from swiftfoil import SwiftFoil

foil = SwiftFoil(naca="2412", npanel=160)
foil.setoper(alpha=4.0, Re=2e6, Ma=0.15, visc=True)
foil.solve(smart_step=True)

print(f"Converged: {foil.glob.conv} | Solver: {foil.post.solver_source}")
print(f"Cl = {foil.post.cl:.4f}, Cd = {foil.post.cd:.5f}, Cm = {foil.post.cm:.4f}")
print(f"Cdp = {foil.post.cdp:.5f}, Cdf = {foil.post.cdf:.5f}")
print(f"Xtr_upper = {foil.vsol.Xt[1, 1]:.4f}, Xtr_lower = {foil.vsol.Xt[0, 1]:.4f}")
```

---

## 2. `SwiftFoil` Constructor & Core Methods

### Constructor

```python
SwiftFoil(coords=None, naca="0012", npanel=160, cst_u=None, cst_l=None)
```

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `coords` | array-like `(2, N)` or `(N, 2)` | `None` | Custom airfoil coordinates (sanitized and TE-blunted via `set_coords`) |
| `naca` | `str` | `"0012"` | 4- or 5-digit NACA designation (`"2412"`, `"23012"`) |
| `npanel` | `int` (`>= 4`) | `160` | Initial panel count around the airfoil contour |
| `cst_u`, `cst_l` | sequence of floats | `None` | Upper and lower CST weights (both must be provided to activate CST generation) |

Precedence: `coords` → `cst_u` & `cst_l` → `naca`.

### Methods

| Method | Signature | Description |
| :--- | :--- | :--- |
| `setoper` | `setoper(alpha=None, cl=None, Re=None, Ma=None, visc=None, Mach=None)` | Set operating state. Passing `Re` automatically enables `viscous=True`. `Mach` is an alias for `Ma`. Changing `visc` clears the prior solution. |
| `solve` | `solve(smart_step=True)` | Solve inviscid or viscous coupled flow. `smart_step=True` runs warm-start, direct Newton, optional `IBL+NN` initialization, envelope-anchored continuation, cliff leaps, and optional `AeroMoE` fallback. |
| `solve_pure_amn` | `solve_pure_amn() -> bool` | Evaluate purely via `AeroMoE_Net` surrogate without IBL/Newton (respects `oper.allow_amn` and domain `[8e3, 3.5e7] x [0, 0.80]`). |
| `geom_flap` | `geom_flap(xzhinge: np.ndarray, eta: float)` | Deploy C² quintic-blended trailing-edge flap (default blend zone `±0.02c`). Positive `eta` (deg) deflects TE down. |
| `geom_addcamber` | `geom_addcamber(zcamb: np.ndarray)` | Add camber offset spline `zcamb` with shape `(2, K)` (`[x, dz]`) and re-panel. |
| `geom_derotate` | `geom_derotate()` | Rotate airfoil chord line (LE → TE midpoint) to horizontal and re-panel. |
| `refine_panels_adaptive` | `refine_panels_adaptive(max_cycles=2, tol=1e-3, use_pressure_gradient=True)` | Iteratively redistribute panels using curvature and optional `Cp`-gradient weights with 3-tier Newton recovery. |
| `compute_sensitivities` | `compute_sensitivities(**kwargs) -> Dict[str, Any]` | Compute discrete coupled adjoint gradients (delegates to `swiftfoil.adjoint.compute_sensitivities`). |
| `run_alpha_sweep` | `run_alpha_sweep(alpha_seq, *, verify=True, max_interp_iters=30, verbose=True)` | Two-pass alpha sweep: Pass 1 solves sequentially with warm continuation; Pass 2 fills failed points via cubic/linear neighbor spline interpolation and optional Newton verification (`max_interp_iters`). |
| `export_results` | `export_results(filepath: str)` | Write globals and nodal distributions (`Cp`, `Cpi`, `Cf`, `Theta`, `DeltaStar`, `Ue`, `Hk`) to `.csv` or `.json`. |

---

## 3. Data Containers (`Oper`, `Param`, `Post`, `Geom`, `Glob`, `Vsol`)

### `foil.oper` (`Oper`)

| Attribute | Default | Description |
| :--- | :--- | :--- |
| `alpha` | `0.0` | Angle of attack (degrees) |
| `cltgt` | `0.0` | Target lift coefficient when `givencl=True` |
| `givencl` | `False` | `True` to solve for target `Cl` instead of fixed `alpha` |
| `viscous` | `False` | Enable coupled IBL equations |
| `Re` | `1e5` | Chord Reynolds number |
| `Ma` (alias `Mach`) | `0.0` | Freestream Mach number (`[0.0, 1.0)`) |
| `initbl` | `True` | Re-initialize boundary layer from stagnation similarity |
| `redowake` | `False` | Rebuild wake geometry on warm starts |
| `allow_amn` | `True` | Master switch for `AeroMoE_Net` (init and fallback) |
| `allow_amn_fallback` | `True` | Allow pure `AeroMoE` surrogate fallback if physics Newton fails |
| `full_amn` | `False` | Route all viscous solves directly to `AeroMoE_Net` |
| `use_neural` | `False` | Internal flag requesting `IBL+NN` initialization on next `solve_viscous` call |

### `foil.param` (`Param`)

| Attribute | Default | Description |
| :--- | :--- | :--- |
| `verb` | `0` | Verbosity (`0`=silent, `1`=normal, `2`=iter, `3`=debug) |
| `rtol` | `1e-10` | Global Newton residual tolerance |
| `niglob` | `100` | Maximum global Newton iterations per solve (`cli.py` / `app.py` override to `150`) |
| `relax` | `0.7` | Base Newton under-relaxation factor |
| `use_gmres` | `True` | Allow GMRES fallback inside linear Newton solves |
| `timeout` | `None` | Wall-clock timeout in seconds per solve (`cli.py` / `app.py` override to `180`) |
| `ncrit` | `9.0` | Base `e^N` critical amplification factor |
| `Tu` | `0.0` | Freestream turbulence intensity (overrides `ncrit` via Mack's relation when `> 0`) |
| `ks` | `0.0` | Equivalent sand-grain roughness ratio `ks/c` |
| `xtr_upper`, `xtr_lower` | `1.0`, `1.0` | Forced transition trip locations (`x/c`) |
| `doplot` | `False` | Automatically show/save Matplotlib plot at end of `solve()` |

### `foil.post` (`Post`)

| Attribute | Type | Description |
| :--- | :--- | :--- |
| `cl`, `cd`, `cm` | `float` | Lift, total viscous drag, and quarter-chord pitching moment coefficients |
| `cdp`, `cdf`, `cdpi` | `float` | Pressure drag, skin-friction drag, and inviscid pressure drag |
| `ch` | `float` | Flap hinge moment coefficient (when `geom.xzhinge` is set) |
| `cl_alpha` | `float` | Analytical inviscid lift-curve slope term (`1/deg`) |
| `cp`, `cpi` | `np.ndarray` | Viscous and inviscid pressure coefficient distributions |
| `cf`, `th`, `ds`, `ue`, `uei`, `Hk`, `Ret`, `sa` | `np.ndarray` | Nodal skin friction, momentum thickness `θ`, displacement thickness `δ*`, edge velocity, kinematic shape factor `Hk`, `Re_θ`, and shear/amplification state |
| `is_neural_result` | `bool` | `True` when result came from pure `AeroMoE` surrogate fallback or `solve_pure_amn()` |
| `solver_source` | `str` | `"IBL"`, `"IBL+NN"`, `"AeroMoE"`, or `"Inviscid"` |
| `sensitivities` | `Optional[dict]` | Cached output of the last `compute_sensitivities()` call |
| `rfile` | `Optional[str]` | Output path when saving Matplotlib figures via `plot_results()` |

### `foil.geom` (`Geom`) & `foil.vsol` (`Vsol`)

- `foil.geom`: `name`, `chord` (`1.0`), `wakelen` (`1.0`), `npoint`, `xpoint` (`(2, npoint)`), `xref` (`[0.25, 0.0]`), `xzhinge`.
- `foil.vsol`: `Xt` (`Xt[1, 1]` = upper transition `x/c`, `Xt[0, 1]` = lower transition `x/c`), `Is` (index lists for lower, upper, wake), `turb` (boolean array).
- `foil.glob`: `conv` (`bool`), `Nsys` (`int`), `U` (`(4, Nsys)` state `[θ, δ*, ñ or √Cτ, Ue]`), `R` (residual vector).

---

## 4. Common Recipes

### Load a Custom `.dat` File & Inspect Geometry

```python
from pathlib import Path
from swiftfoil import SwiftFoil
from swiftfoil.geometry import analyze_geometry, parse_coordinate_text

text = Path("Airfoils/s1223.dat").read_text(encoding="utf-8", errors="replace")
coords = parse_coordinate_text(text)

foil = SwiftFoil(coords=coords, npanel=180)
foil.geom.name = "S1223"
print(analyze_geometry(foil))
# {'t_max': ..., 'x_t_max': ..., 'c_max': ..., 'x_c_max': ..., 'le_radius': ...}
```

### CST Airfoil, Smooth TE Flap & Adaptive Refinement

```python
import numpy as np
from swiftfoil import SwiftFoil

cst_u = [0.18, 0.22, 0.18, 0.12]
cst_l = [-0.18, -0.22, -0.18, -0.12]

foil = SwiftFoil(cst_u=cst_u, cst_l=cst_l, npanel=160)
foil.geom_flap(np.array([0.75, 0.0]), eta=8.0)  # +8 deg TE down at x/c = 0.75
foil.setoper(alpha=3.0, Re=1.5e6, Ma=0.10, visc=True)
foil.param.xtr_upper = 0.10
foil.solve(smart_step=True)

foil.refine_panels_adaptive(max_cycles=2, tol=1e-3, use_pressure_gradient=True)
print(f"Cl={foil.post.cl:.4f}, Cd={foil.post.cd:.5f}, Ch={foil.post.ch:.4f}")
```

### Programmatic `AeroMoE_Net` Control

```python
from swiftfoil import SwiftFoil
from swiftfoil import neural_init as ni

print("AeroMoE available:", ni.is_aeromoe_available())
if ni.is_aeromoe_available():
    ni.set_model_tier("512")      # '128', '256', '512', or 'ensemble'

foil = SwiftFoil(naca="8412", npanel=160)
# Strict Pure IBL (disable AeroMoE completely):
foil.oper.allow_amn = False
# Or allow IBL+NN warm-start but forbid pure surrogate fallback:
# foil.oper.allow_amn = True
# foil.oper.allow_amn_fallback = False

foil.setoper(alpha=6.0, Re=3e6, Ma=0.15, visc=True)
foil.solve(smart_step=True)
```

> [!NOTE]
> `set_model_tier()` controls the module-level predictor cache in `swiftfoil/neural_init.py`, loading `export_AeroMoE_Net_master_{128,256,512}.npz` plus `AeroMoE_Net_unified_scalers.npz`. Check `ni.is_neural_domain(Re, Mach)` to confirm whether `(Re, Mach)` falls in `[8e3, 3.5e7] x [0.0, 0.80]`.

### Coupled Discrete Adjoint Sensitivities

Exact signature in [`swiftfoil/adjoint.py`](../swiftfoil/adjoint.py):

```python
compute_sensitivities(
    M: SwiftFoil,
    *,
    include_flow: bool = True,
    include_cst: Optional[bool] = None,
    include_normal: bool = False,
    cst_u: Optional[Sequence[float]] = None,
    cst_l: Optional[Sequence[float]] = None,
    cst_eps: float = 1e-5,
    normal_eps: float = 1e-6,
) -> Dict[str, Any]
```

Example:

```python
from swiftfoil import SwiftFoil

foil = SwiftFoil(
    cst_u=[0.18, 0.22, 0.18, 0.12],
    cst_l=[-0.18, -0.22, -0.18, -0.12],
    npanel=160,
)
foil.setoper(alpha=4.0, Re=1e6, Ma=0.15, visc=True)
foil.solve()

sens = foil.compute_sensitivities(include_flow=True, include_normal=False)
print("dCl/dAlpha:", sens["alpha"]["cl"])
print("dCd/dRe:   ", sens["re"]["cd"])
print("dCl/dMach: ", sens["mach"]["cl"])
print("dCd/dCST_u:", sens["cst_u"]["cd"])
print("d(L/D)/dCST_l:", sens["cst_l"]["l_d"])
```

Returned dictionary keys: `viscous`, `cl`, `cd`, `cm`, `alpha` (each gradient dict contains `cl`, `cd`, `cm`, and `l_d` when `|cd| > 1e-12`), plus optional `re`, `mach`, `cst_u`, `cst_l`, and `normal` (`x`, `z`, `cl`, `cd`, `cm`).

### Separation Early-Warning Diagnostics & Off-Body Velocity

```python
from swiftfoil import SwiftFoil
from swiftfoil.stratford import predict_separation_diagnostics
from swiftfoil.postprocess import get_offbody_velocity

foil = SwiftFoil(naca="2412", npanel=160)
foil.setoper(alpha=8.0, Re=5e5, visc=True)
foil.solve()

diag = predict_separation_diagnostics(foil)
print(diag)  # {'sep_flag', 'sep_x', 'sep_side', 'sep_risk', 'bubble_risk', 'te_sep_risk'}

vx, vz = get_offbody_velocity(foil, target_x=0.5, target_z=0.15)
print(f"Off-body velocity: Vx={vx:.4f}, Vz={vz:.4f}")
```

### Batch Alpha Sweep & Export

```python
import numpy as np
from swiftfoil import SwiftFoil

foil = SwiftFoil(naca="2412", npanel=160)
foil.setoper(Re=1e6, Ma=0.10, visc=True)
foil.oper.allow_amn_fallback = False  # strict physics IBL / IBL+NN

rows = foil.run_alpha_sweep(np.arange(-4.0, 13.0, 1.0), verify=True, verbose=True)
for r in rows:
    print(f"a={r['alpha']:5.1f}  Cl={r['cl']:7.4f}  Cd={r['cd']:.5f}  src={r['source']}")

# Export last converged nodal distribution
foil.export_results("naca2412_nodes.json")
```

> [!TIP]
> For multi-core batch sweeps across many airfoils or conditions, call `numba.set_num_threads(1)` inside each worker process (matching `cli.py::_sweep_worker`) to prevent thread oversubscription.
