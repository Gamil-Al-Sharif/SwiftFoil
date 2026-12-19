# Interactive Web App Guide (`app.py`)

[← Back to Documentation Index](INDEX.md)

SwiftFoil includes **SwiftFoil Pro**, an interactive Plotly + Streamlit dashboard built in [`app.py`](../app.py). It wraps the same core coupled solver, `AeroMoE_Net` controls, adaptive mesh refinement, and discrete coupled adjoint engine as the CLI.

---

## 1. Launching the Dashboard

Ensure the `app` extra is installed (`pip install -e ".[app]"`), then launch via either command:

```bash
streamlit run app.py
# or via the CLI shortcut:
swiftfoil --gui
```

The theme is preconfigured in [`.streamlit/config.toml`](../.streamlit/config.toml) (`primaryColor = "#00BFFF"` aerospace blue). On startup, `warmup_numba()` pre-compiles the primary Numba JIT kernels once per server session.

---

## 2. Dashboard Views

Use the **🖥️ Dashboard View** radio selector at the top of the sidebar to switch between three views:

| View | Purpose |
| :--- | :--- |
| **Run Analysis** | Configure geometry, physics, sweeps, solver controls, execute analyses, inspect interactive charts, and export data |
| **Compare Saved Runs** | Overlay multiple saved single-point or sweep runs on shared Drag Polar (`Cl vs Cd`) and Lift Curve (`Cl vs Alpha`) plots |
| **Help & Documentation** | Built-in quick-reference tabs (`Solver Modes`, `Physics & Transition`, `Geometry & Probes`, `CLI Reference`) |

---

## 3. Sidebar Controls (`Run Analysis`)

### 📁 Project State Management
- **Import Settings (`.json`):** Upload a previously saved configuration JSON. Values are validated and clamped to widget bounds (`apply_project_config`) before widgets instantiate so malformed JSON cannot crash the UI.
- **Export Settings (`.json`):** Download the live sidebar state (version `1.2.0`, including all 8 CST weights) as `swiftfoil_project.json`.

### 📐 Geometry & Mesh Definition
- **Geometry Source:**
  - `NACA 4/5 Digit` — default `0012` (validated via `validate_naca_code`).
  - `CST Weights` — 8 sliders (`Upper w0..w3` in `[0.0, 1.0]`, `Lower w0..w3` in `[-1.0, 0.0]`; default `[0.18, 0.22, 0.18, 0.12]` / `[-0.18, -0.22, -0.18, -0.12]`).
  - `Upload Coordinates (.dat)` — accepts `.dat` or `.txt` (Selig, Lednicer, or MSES via `parse_coordinate_text`).
- **Surface Panels:** `60`–`400` (step `20`, default `160`).
- **Deploy TE Flap:** checkbox enabling `Hinge (x/c)` (`0.05`–`0.95`, default `0.75`) and `Deflection (°)` (`-40.0`–`40.0`, default `5.0`). Computes flap hinge moment `Ch`.

> [!NOTE]
> `app.py` caches geometry templates and pre-factorized `AIC` matrices via `@st.cache_resource(max_entries=8)`, cloning only mutable vectors per solve (`clone_geometry_template`) for snappy interactive sweeps.

### 🌬️ Flow Physics & Environment
- **Enable Viscous Boundary Layer:** toggle (default `True`).
- **Base Ncrit (e^N):** slider `1.0`–`15.0` (step `0.5`, default `9.0`).
- **Turbulence `Tu`:** `0.0`–`0.2` (default `0.0`).
- **Roughness `ks/c`:** `0.0`–`0.01` (default `0.0`). When `Tu > 0` or `ks > 0`, the UI displays the live synced `Effective Ncrit`.
- **Trip Upper / Trip Lower:** `0.0`–`1.0` (step `0.05`, default `1.0`).

### ⚙️ Execution Configuration (1D & Multi-Dimensional)

| Dimension | Modes | Bounds / Defaults |
| :--- | :--- | :--- |
| **1. Alpha / Cl** | `Single Point (Alpha)`, `Single Point (Target Cl)`, `Alpha Sweep`, `Cl Sweep` | Default single `0.0`; sweep `-4.0` to `15.0`, step `1.0` |
| **2. Mach** | `Single Point (Mach)`, `Mach Sweep` | `0.0`–`0.85` (default single `0.0`; sweep `0.0`–`0.4`, step `0.1`) |
| **3. Reynolds** | `Single Point (Reynolds)`, `Reynolds Sweep` | `1.0e3`–`1.0e9` (default single `1.0e5`; sweep `5.0e5`–`3.0e6`, step `5.0e5`) |

When all three dimensions are set to Single Point, additional options appear:
- **Adaptive Mesh Cycles (`--adapt`):** `0`–`5` (default `0`).
- **Deep Stall Continuation:** ramp `alpha` outward from `0°` in viscous steps before solving deep angles.
- **Compute Adjoint Sensitivities (`--sensitivities`):** evaluate `d(Cl, Cd, Cm, L/D)/d(Alpha, Re, Mach, CST)` after IBL convergence.
- **Include Surface Normal Map (`dJ/dn`):** optional nodewise outward-normal sensitivity distributions across upper and lower contours.

### 🔧 Solver & AeroMoE Controls

Expanded on demand inside Execution Configuration:

| Control | Options / Range | Default | CLI Equivalent |
| :--- | :--- | :--- | :--- |
| **Solver Strategy** | `Auto Hybrid (IBL + AeroMoE)`, `No AMN Fallback (IBL + IBL+NN)`, `Strict Pure IBL (No AeroMoE)`, `Full AeroMoE Surrogate (Fast)` | `Auto Hybrid (IBL + AeroMoE)` | *(default)*, `--no-amn-fallback`, `--no-amn`, `--full-amn` |
| **AMN Tier** | `512`, `256`, `128`, `ensemble` | `512` | `--amn-tier` |
| **AMN Variant** | `swa`, `npz`, `best` | `swa` | `--amn-variant` |
| **Smart Stepping & Continuation** | checkbox | `True` | omit / `--no-smart` |
| **Max Newton Iter** | `1`–`500` | `150` | `--iter` |
| **Relax (`0=Default 0.7`)** | `0.0`–`2.0` (`0.0` keeps core default `0.7`) | `0.0` | `--relax` |
| **Residual Tol** | `Default (1e-10)`, `1e-5 (Tight)`, `1e-6 (Ultra)`, `1e-3 (Loose)` | `Default (1e-10)` | `--rtol` |
| **Timeout (s)** | `1.0`–`3600.0` | `180.0` | `--timeout` |
| **GMRES Fallback** | checkbox | `True` | omit / `--no-gmres` |

> [!WARNING]
> If `AeroMoE_Net` is not installed, the sidebar displays a clear warning inside **Solver & AeroMoE Controls** and blocks `Full AeroMoE Surrogate (Fast)` execution. All other strategies continue to work in pure coupled IBL mode.

---

## 4. Results & Interactive Tabs

### Single-Point View

Top KPI cards display **`Cl`**, **`Cd`**, **`Cm`**, **`Alpha`**, **`L/D`**, and **`Solver`** (`IBL` / `IBL+NN` / `AeroMoE` / `Inviscid`), followed by viscous diagnostics (`Cd Pressure`, `Cd Friction`, `Xtr Upper`, `Xtr Lower`, `Effective Ncrit`, and `Flap Hinge Ch` when a flap is deployed) and PROFOIL-style geometry metrics (`Max Thickness`, `Max Camber`, `Leading Edge Radius`).

Six interactive tabs are provided:

| Tab | Contents |
| :--- | :--- |
| **📊 Pressure Distribution** | Upper/lower viscous `Cp` vs inviscid `Cpi` (dotted) and wake `Cp`, inverted y-axis |
| **🌊 Boundary Layer** | 2×3 diagnostic subplot: `Cf`, `Hk`, `Ue/Vinf`, `δ*`, `θ`, and `Re_θ` (upper, lower, wake) |
| **📐 Geometry & Flow Probe** | Airfoil with viscous displacement envelope (`δ*`) plus live Biot–Savart off-body velocity probe (`Vx`, `Vz`, `|V|/Vinf`, local `Cp`) |
| **✈️ 3D Wing Estimation** | Prandtl lifting-line extrapolation with adjustable Aspect Ratio (`4.0`–`30.0`) and Oswald efficiency (`0.6`–`1.0`), plus top-down 3D planform view |
| **📋 Data & Export** | Aligned airfoil + wake nodal table with **CSV**, **JSON**, and sanitized **HTML Report** downloads |
| **🎯 Adjoint Sensitivities** | Operating-point gradient metrics (`dCl/dAlpha`, `dCd/dAlpha`, `dCm/dAlpha`, `d(L/D)/dAlpha`), `Mach`/`Re` gradient table, 8-weight CST grouped bar chart, optional `dJ/dn` plot, and **Sensitivities JSON** download |

### Sweep View

Multi-point runs display:
- Solver breakdown caption (`IBL`, `IBL+NN`, `AeroMoE`, and `Inviscid` counts) with a warning banner whenever any point used the `AeroMoE` surrogate.
- **6-panel Plotly matrix:** Lift Curve, Drag Polar (`Cl vs Cd`), Moment Curve, Efficiency (`L/D`), Transition Locations (`Xtr_Top`/`Xtr_Bot`), and Drag Breakdown (`Cd_p`/`Cd_f`), automatically grouped by `Mach` and `Reynolds`.
- Interactive dataframe and download buttons: **Polar CSV**, **Polar JSON**, and **HTML Report**.
- **Save to Comparisons** button to overlay multiple airfoils or flow conditions in **Compare Saved Runs**.

---

## 5. Multi-Airfoil Comparison Workflow

1. Run an airfoil polar (e.g., `NACA 2412`) and click **💾 Save to Comparisons** with a descriptive name.
2. Change geometry (e.g., upload `Airfoils/clarky.dat` or deploy a flap), run again, and save.
3. Switch **Dashboard View** to **Compare Saved Runs** to select and overlay any subset of saved runs on shared Drag Polar and Lift Curve axes, or inspect their raw tables in expanders.
