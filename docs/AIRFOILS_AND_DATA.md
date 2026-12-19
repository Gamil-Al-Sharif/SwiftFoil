# Airfoils Database, Geometry & Export Formats

[← Back to Documentation Index](INDEX.md)

SwiftFoil bundles a large library of real-world airfoil coordinates in [`Airfoils/`](../Airfoils/), supports analytical NACA 4/5-digit and CST(4,4) parameterization, performs automatic coordinate healing and trailing-edge blunting, and exports structured CSV, JSON, and HTML outputs.

---

## 1. Bundled `Airfoils/` Database

| Metric | Verified Count |
| :--- | :---: |
| Total files in `Airfoils/` | **2,242** |
| Coordinate files (`.dat`) | **2,240** |
| Reference PDF sheets (`.pdf`) | **2** (`ah93w174_results.pdf`, `ah93w215_results.pdf`) |

Examples of well-known airfoils included in `Airfoils/`:
- General aviation & classic sections: `clarky.dat`, `naca0012.dat`, `naca2412.dat`, `naca4412.dat`
- Low-Reynolds & RC gliders: `e387.dat`, `sd7037.dat`, `rg15.dat`, `ag03.dat`–`ag24.dat`
- High-lift sections: `s1223.dat`

Use any bundled file directly with the CLI or Python API:

```bash
swiftfoil -f Airfoils/clarky.dat --aseq -4 14 1 -r 5e5 --polar clarky.csv
```

> [!NOTE]
> Many bundled `.dat` files originate from the UIUC Airfoil Coordinates Database (Selig and Lednicer formats).

---

## 2. Supported Coordinate File Formats

`parse_coordinate_text()` in [`swiftfoil/geometry.py`](../swiftfoil/geometry.py) accepts `.dat` and `.txt` files in three formats:

| Format | Structure | Handling |
| :--- | :--- | :--- |
| **Selig** | Optional header line, then `(x, z)` from upper TE → LE → lower TE (continuous wrap) | Accepted directly |
| **Lednicer** | Optional header line, count line `(n_up, n_lo)`, then upper LE → TE and lower LE → TE blocks | Count header automatically stripped; jump split detected when `dx < -0.4` |
| **MSES / 3-column** | May contain `#` comments, 4-float domain headers, or 3-column `(x, y, z)` lines | `#` comments, non-numeric annotations, and 4-column rows ignored; first 2 columns extracted |

### Sample `.dat` Input (Selig Format)

```text
E387
   1.00000  0.00000
   0.99677  0.00043
   0.98729  0.00180
   ...
```

### Automatic Coordinate Healing (`set_coords`)

Every airfoil (`.dat`, NACA, or CST) passes through `set_coords()` in `swiftfoil/geometry.py`:
1. **Chord normalization:** Scales strictly to `x ∈ [0.0, 1.0]`.
2. **Surface splitting & orientation:** Splits at the leading edge (handling both Lednicer jumps and Selig wraps), forces LE → TE order on each branch, removes duplicate/fish-hook points (`dist <= 1e-5` or `x < max_x - 1e-4`), and identifies upper vs lower via mean `y`.
3. **Smooth TE blunter:** Ensures minimum trailing-edge gap `0.002c` using a C¹ smoothstep blend over `x/c > 0.7` to prevent trailing-edge singularity crashes.
4. **Canonical contour assembly:** Stores points strictly **clockwise**: `TE_lower → LE → TE_upper`, with trailing-edge `x` aligned vertically to satisfy the Kutta condition.

---

## 3. Parametric Geometry Sources

### NACA 4-Digit & 5-Digit (`naca_points`)

Validated by `validate_naca_code()` (`NACA` prefix allowed):
- **4-digit:** e.g., `0012` (symmetric 12%), `2412` (2% camber at 40%, 12% thick). Thickness digits must be `> 00`; if camber digit `> 0`, position digit must be `1`–`9`.
- **5-digit:** e.g., `23012`. Second digit must be `1`–`5` (supported standard reflex/non-reflex mean lines in `mv = [0.058, 0.126, 0.2025, 0.29, 0.391]`).

### CST(4,4) Class Shape Transformation (`cst_points`)

Evaluates the Bernstein-weighted class-shape curve with class exponents `n1 = 0.5`, `n2 = 1.0` on a 500-point cosine grid:

$$y(x) = x^{0.5}(1 - x)^{1.0} \sum_{i=0}^{n} \binom{n}{i} x^i (1 - x)^{n - i} w_i \pm \frac{\Delta z_{\text{TE}}}{2} x$$

CLI takes 8 weights: `--cst U0 U1 U2 U3 L0 L1 L2 L3` (typically positive `U*` and negative `L*`, e.g. `0.18 0.22 0.18 0.12 -0.18 -0.22 -0.18 -0.12`).

### Smooth Trailing-Edge Flap (`mgeom_flap`)

Rotates coordinates behind hinge `x_h` by `eta` degrees (positive = TE down) using a **C²-continuous quintic smoothstep** blend (`6t^5 - 15t^4 + 10t^3`) over `x_h ± blend_zone` (default `blend_zone = 0.02`). Passing `blend_zone <= 1e-5` reverts to a rigid hinge slice.

### Curvature & Adaptive Paneling

- **Initial paneling (`make_panels`):** Cubic spline arc-length parameterization with curvature and trailing-edge clustering (`spline_curvature`). Automatically falls back to monotone **`PchipInterpolator`** if cubic interpolation overshoots (`np.diff(s) <= 1e-12`) on noisy or sharply clustered `.dat` files such as `e387.dat`.
- **Adaptive refinement (`refine_panels_adaptive`):** Clusters panels using $\sqrt{w_{\text{curv}} \cdot w_{C_p}}$ where $w_{\text{curv}}$ tracks local curvature $\kappa$ and $w_{C_p}$ tracks pressure-gradient magnitude $|dC_p/ds|$.

---

## 4. Export Schemas

### Single-Point Nodal Export (`-e` / `foil.export_results()`)

Supports `.csv` and `.json` (unknown extensions fall back to `.csv` with a warning).

**Global metadata fields:**
`Airfoil`, `Solver`, `Nodes_Airfoil`, `Nodes_Wake`, `Alpha_deg`, `Mach`, `Viscous`, `Re`, `Cl`, `Cd`, `Cm`, `Cdp`, `Cdf`, `Xt_upper`, `Xt_lower`, `Converged`

**Nodal distribution columns (airfoil + wake when viscous):**
`x`, `z`, `Cp`, `Cpi`, `Cf`, `Theta`, `DeltaStar`, `Ue`, `Hk`

In **JSON** format:

```json
{
  "globals": { "Airfoil": "NACA 2412", "Solver": "IBL", "Cl": 0.654321, "..." : "..." },
  "distributions": {
    "x": [1.0, 0.99, "..."],
    "z": [0.001, "..."],
    "Cp": ["..."],
    "Cpi": ["..."],
    "Cf": ["..."],
    "Theta": ["..."],
    "DeltaStar": ["..."],
    "Ue": ["..."],
    "Hk": ["..."]
  },
  "sensitivities": { "...": "included when compute_sensitivities() has been run" }
}
```

### Sweep Polar Export (`--polar` / `--json-polar`)

- **CSV (`--polar`):** Header comment rows `# SWIFTFOIL AERODYNAMIC POLAR` and `# Airfoil: <name>`, blank line, then columns:
  - Single-axis sweep: `sweep_var`, `alpha`, `cl`, `cd`, `cm`, *(optional `ch`)*, *(viscous: `l_d`, `xt_up`, `xt_lo`)*, `solver`
  - Multi-dim sweep: `re`, `mach`, `alpha`, `cl`, `cd`, `cm`, *(optional `ch`)*, *(viscous: `l_d`, `xt_up`, `xt_lo`)*, `solver`
- **JSON (`--json-polar`):**

```json
{
  "airfoil": "NACA 2412",
  "count": 20,
  "points": [
    {
      "sweep_var": -4.0,
      "alpha": -4.0,
      "cl": -0.1842,
      "cd": 0.00741,
      "cm": -0.0512,
      "l_d": -24.86,
      "xt_up": 0.985,
      "xt_lo": 0.142,
      "solver": "IBL"
    }
  ]
}
```

### Streamlit Web App Exports (`app.py`)

- **Single-point:** Nodal CSV (`x/c`, `z/c`, `Cp`, `Cpi`, `Cf`, `Theta`, `DeltaStar`, `Ue/Vinf`, `Hk`), Nodal JSON, HTML Report, and Sensitivities JSON.
- **Sweeps:** Polar CSV/JSON (`Target_Alpha_Cl`, `Mach`, `Reynolds`, `Alpha`, `Cl`, `Cd`, `Cm`, `Cd_p`, `Cd_f`, `L/D`, `Xtr_Top`, `Xtr_Bot`, optional `Ch`, `Solver`) and HTML Report.
- **Project settings:** `swiftfoil_project.json` (version `1.2.0`) capturing all sidebar widgets and CST weights.
