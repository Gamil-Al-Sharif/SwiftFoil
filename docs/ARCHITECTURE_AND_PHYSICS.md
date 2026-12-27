# Architecture & Physics Reference

[← Back to Documentation Index](INDEX.md)

SwiftFoil couples a higher-order **linear-vortex panel method** with a two-equation **Integral Boundary Layer (IBL)** formulation solved via a global **Newton–Raphson** loop with exact analytical Jacobians, Numba `@njit` kernels, closed-form separation/envelope predictors, optional **`AeroMoE_Net`** warm-starting, and a **discrete coupled adjoint** solver.

Its core panel and Drela IBL equations derive from **`mfoil.py` (v 2023-06-28)** by Krzysztof J. Fidkowski (MIT License), extended with XFOIL 6.99 parity fixes, smooth $C^\infty$ regularization, Karman–Tsien compressibility parity, and SwiftFoil's hybrid orchestration and adjoint engines.

---

## 1. System Architecture

```mermaid
flowchart TB
    subgraph Interfaces["User Interfaces"]
        CLI["swiftfoil/cli.py<br/>CLI & Parallel Sweeps"]
        WEB["app.py<br/>Streamlit + Plotly Pro"]
        API["Python API<br/>SwiftFoil & compute_sensitivities"]
    end

    subgraph Orchestrator["Core Orchestration (swiftfoil/core.py)"]
        SF["SwiftFoil"]
        ENV["_estimate_envelope()<br/>alpha_0, dCl/dalpha, alpha_stall"]
        CONT["_smart_step_alpha / _smart_step_cl<br/>Continuation & Cliff Leaps"]
    end

    subgraph Geometry["Geometry (swiftfoil/geometry.py)"]
        GEO["NACA 4/5-digit | CST(4,4) | .dat Parser<br/>TE Blunter & C2 Quintic Flap<br/>Curvature / Adaptive Paneling"]
    end

    subgraph Physics["Coupled Physics Engine (Numba @njit)"]
        INV["inviscid.py<br/>Linear-Vortex AIC, LU, Wake, ue_m"]
        STRAT["stratford.py<br/>Closed-Form Separation & Bubble Radar"]
        BL["boundary_layer.py<br/>Smooth C^inf Closures & Analytical Jacobians"]
        VISC["viscous.py<br/>Global Newton-Raphson + Schur / GMRES"]
    end

    subgraph Optional["Optional Hybrid Engine (neural_init.py)"]
        AMN["AeroMoE_Net (Pure NumPy)<br/>IBL+NN Warm-Start / Surrogate Fallback"]
    end

    subgraph Outputs["Post-Processing & Gradients"]
        POST["postprocess.py<br/>Forces, Cp, Cf, Wake, Biot-Savart, Exports"]
        ADJ["adjoint.py<br/>Discrete Coupled Schur-Complement Adjoint"]
    end

    CLI --> SF
    WEB --> SF
    API --> SF
    SF --> GEO
    SF --> ENV
    SF --> CONT
    CONT --> INV
    INV --> STRAT
    CONT --> VISC
    BL --> VISC
    INV --> VISC
    CONT -.->|optional| AMN
    AMN -.->|Ue_bal, theta, H| VISC
    VISC --> POST
    VISC --> ADJ
```

---

## 2. Module Responsibilities

| Module | Role |
| :--- | :--- |
| `swiftfoil/core.py` | Data containers (`Geom`, `Panel`, `Oper`, `Isol`, `Vsol`, `Glob`, `Post`, `Param`), `SwiftFoil` orchestrator, `compute_effective_ncrit`, closed-form envelope estimator, smart stepping, and continuation loops |
| `swiftfoil/geometry.py` | NACA 4/5-digit generation, CST(4,4) evaluation (`_cst_eval`), Selig/Lednicer/MSES `.dat` parsing, coordinate auto-healing & TE blunting, C² quintic flap blending, curvature & adaptive paneling (`spline_curvature`, `make_panels_adaptive`), `analyze_geometry` |
| `swiftfoil/inviscid.py` | Numba linear-vortex & constant-source panel influence functions, AIC matrix construction & cached LU solve, stagnation finding, surface splitting, predictor-corrector wake builder, transpiration matrix `ue_m` |
| `swiftfoil/boundary_layer.py` | Numba IBL closure relations (`H`, `Hw`, `uk`, `M^2`, `Hk`, `Hss`, `de`, `rho`, `Ret`, `Hs`, `cf`, `Us`, `cteq`, `cttr`, `uq`, `upw`, `damp`, `cfxt`, `cDixt`) with exact analytical Jacobians |
| `swiftfoil/viscous.py` | Global coupled system assembly (`build_glob_sys`), Schur-complement partitioning (`_partition_ru_njit`), sparse/GMRES linear solve (`solve_glob`), Karman–Tsien edge-velocity ceiling (`_kt_max_ue`), `update_state`, `e^N` transition tracking (`update_transition`), and Thwaites/Falkner–Skan initialization |
| `swiftfoil/stratford.py` | Closed-form `@njit` separation and laminar-bubble early-warning predictor (`predict_separation_diagnostics`, `stratford_check`) |
| `swiftfoil/neural_init.py` | Decoupled `AeroMoE_Net` loader, tier cache (`128`, `256`, `512`, `ensemble` over `export_AeroMoE_Net_master_{128,256,512}.npz` + `AeroMoE_Net_unified_scalers.npz`), batch inference (`run_neural_inference`), and viscous-decambered `Ue_bal` overlay (`apply_neural_overlay`) |
| `swiftfoil/adjoint.py` | Discrete coupled transpose Schur-complement adjoint solver (`solve_coupled_adjoint`, `compute_sensitivities`) for `alpha`, `Re`, `Mach`, CST weights, and surface normals |
| `swiftfoil/postprocess.py` | Compressible `Cp` (`_get_cp_njit`), panel force/hinge integration (`_calc_panel_forces_njit`), wake momentum drag & skin friction, nodal distributions, off-body Biot–Savart velocity, Matplotlib plotting, CSV/JSON export |
| `swiftfoil/utils.py` | `njit` trig/norm helpers, `vprint`, and shared inclusive `generate_sweep_values` |
| `swiftfoil/cli.py` | Full argument parser, center-outward single-axis sweeps with Pass-2 recovery, multiprocessing workers, multi-dimensional grids, CSV/JSON polar writers |

---

## 3. Inviscid Panel Method & Karman–Tsien Compressibility

1. **Panel formulation:** Airfoil contour runs clockwise from lower TE → LE → upper TE with linear-vortex panels (`_panel_linvortex_stream_njit`) and a constant-source trailing-edge gap closure (`_panel_constsource_stream_njit`), satisfying the Kutta condition.
2. **Transpiration coupling:** Boundary-layer displacement thickness $\delta^*$ couples back into outer edge velocity through the dense mass-influence matrix $\mathbf{u}_{e,m}$:
   $$R_{u_e} = \mathbf{u}_e - \left(\mathbf{u}_{e,\text{inv}} + \mathbf{u}_{e,m}\,(\boldsymbol{\delta}^* \odot \mathbf{u}_e)\right) = 0$$
3. **Karman–Tsien compressibility:** For $M_\infty > 0$, edge velocity is mapped to compressible speed $u_k$ and local $M^2$:
   $$u_k = U_e \frac{1 - \text{KT}_l}{\max\!\left(1 - \text{KT}_l (U_e / V_\infty)^2,\, 10^{-6}\right)}, \qquad
     c^2 = \max\!\left((\gamma - 1)\left(H_0 - \tfrac{1}{2}u_k^2\right),\, 10^{-6}\right), \qquad
     M^2 = \frac{u_k^2}{c^2}$$
   Pressure coefficient uses the Karman–Tsien rule (`_get_cp_njit`), and `_kt_max_ue(param, uk_frac=0.90)` guards both Newton updates and continuation extrapolations so $u_k$ cannot drive $c^2 \to 10^{-6}$.

---

## 4. Coupled IBL Newton Flow & Smooth Closures

At every station $i \in \{0, \dots, N_{\text{sys}}-1\}$ (lower surface, upper surface, and wake), the state vector is $\mathbf{U}_i = [\theta_i, \delta^*_i, \tilde{n}_i \text{ or } \sqrt{C_{\tau i}}, U_{ei}]^\top$.

```mermaid
flowchart TD
    Start["solve_viscous(M)"] --> Inv["solve_inviscid(M)<br/>+ stratford_check(M)"]
    Inv --> Init["init_thermo() → build_wake()<br/>stagpoint_find() → identify_surfaces()<br/>set_wake_gap() → calc_ue_m()"]
    Init --> BLInit["init_boundary_layer()<br/>(Falkner-Skan / Thwaites /<br/>or AeroMoE apply_neural_overlay)"]
    BLInit --> Stag["stagpoint_move()"]
    Stag --> Loop["Newton Iteration (solve_coupled)"]
    Loop --> Asm["build_glob_sys(): assemble 3*Nsys<br/>BL residuals & analytical Jacobians"]
    Asm --> Schur["Schur Complement Solve (solve_glob)<br/>Partition A, B, C, D → SPLU / GMRES"]
    Schur --> Upd["update_state() with relax & _kt_max_ue()<br/>update_transition() + stagpoint_move()"]
    Upd --> Conv{"||R|| < rtol?"}
    Conv -->|No & iter < niglob| Loop
    Conv -->|Yes| Post["calc_force() & get_distributions()"]
```

### Key $C^\infty$ Smooth Modifications (`swiftfoil/boundary_layer.py`)

To eliminate piecewise derivative kinks that stalled Newton near separation and transition (detailed in [benchmarks/IBL_FORMULA_IMPROVEMENTS.md](benchmarks/IBL_FORMULA_IMPROVEMENTS.md)):

| Kernel | Modification | Benefit |
| :--- | :--- | :--- |
| `_get_upw_njit` | Softplus ramp at $H_{k2} = 2.8$ ($s = 0.20$) blended down to $C_{\text{fall}} = 2.0$ on steep reattaching laminar bubbles ($d_0 = 0.80, w_0 = 0.20$, `cand19`) | Smooth upwinding gradients across separation onset without over-upwinding bubble reattachment |
| `_get_Us_njit` | Softplus wall-slip cap toward $u_{\text{cap}} = 0.995$ ($s_u = 0.010$) | Preserves attached identity while keeping non-zero Jacobian near separation |
| `_get_cteq_njit` | Hyperbolic lower-bound floor $\phi_\varepsilon(H_{kc}; 0.01)$ ($\varepsilon = 2\times 10^{-3}$) | Smooth derivative around equilibrium clamp |
| `_get_Hs_njit` | Hyperbolic floors $\phi_{10}(Re_\theta; 400)$ and $\phi_5(Re_\theta; 200)$ | Smooth low-Re shape-factor derivatives |
| `_get_damp_njit` | Fixed $a_f$ derivative (`-2.0 exp(-20 Hmi)`) + cancellation-free $1+\tanh(n_x)$ | Exact Jacobian verified to `< 1e-6` across `nx < 0` |
| `_get_Mach2_njit` | `c2_uk = 0.0` when `c2_raw <= 1e-6` + exact Karman–Tsien parity in `update_state` | Exact high-Mach Jacobians without acoustic singularity blow-up |

All **17/17 `@njit` kernels** in `boundary_layer.py` are verified against central finite differences (`eps = 1e-7`, `rel_err < 1e-6`) in [`tests/test_jacobians.py`](../tests/test_jacobians.py).

---

## 5. Closed-Form Predictors

### Separation & Laminar-Bubble Early Warning (`swiftfoil/stratford.py`)

Evaluated in `@njit` from inviscid $C_p(x/c)$ and $(Re, M)$:
- Computes binomial-smoothed $C_p$, normalized recovery $\overline{C}_p$, Stratford group $S(x)$, and Thwaites pressure-gradient proxy $-\lambda(x)$.
- Predicts trailing-edge separation probability $P_{\text{te}}$, laminar-bubble probability $P_{\text{bub}}$, combined risk $P_{\text{sep}} = 1 - (1 - P_{\text{te}})(1 - P_{\text{bub}})$ (threshold `0.335`), and estimated separation location $x_{\text{sep}} \in [0.01, 1.0]$.
- Calibrated strictly on 12,000 training samples and validated on 6,000 disjoint held-out geometries (`F1 = 0.8901`, `AUROC = 0.8629`, `x_sep MAE = 0.1445`).

### Aerodynamic Envelope Estimator (`swiftfoil/core.py::_estimate_envelope`)

Predicts zero-lift angle $\alpha_0$, lift slope $dC_l/d\alpha$, and positive/negative stall angles $\alpha_{\text{stall},\pm}$ from $(t_{\max}, c_{\max}, x_{c,\max}, r_{\text{LE}}, Re, M)$ (plus thin-airfoil flap zero-lift shift when a flap is deployed). Used by `_smart_step_alpha` to choose attached stall anchors and by `_run_continuation_loop` to cap step sizes smoothly near stall cliffs.

---

## 6. Hybrid `AeroMoE_Net` Orchestration

When `oper.allow_amn=True` and `(Re, Ma)` lies inside `[8e3, 3.5e7] x [0.0, 0.80]`, `_smart_step_alpha` and `_smart_step_cl` follow a strict **physics-first** ladder:

1. **Phase 1 / 1.5:** Warm-start from a previously converged physics state (if $|\Delta\alpha| < 1.5^\circ$ and same `(Re, Ma, Ncrit)`), else direct pure-math coupled Newton (`IBL`).
2. **Phase 2 (`IBL+NN`):** If direct Newton fails, `apply_neural_overlay()` solves the safe transpiration system for viscous-decambered `Ue_bal` (clipped to `_kt_max_ue(M.param, 0.90)` for `Minf > 0.0`), shifts `Istag`, marches Falkner–Skan/laminar/wake BLs, and injects neural `(theta, H, Ctau_eq)` wherever transition/separation marching stalls — then converges the full **exact coupled Newton solver**.
3. **Phase 3 (Continuation & Cliff Leaps):** Envelope-anchored alpha continuation with quadratic/linear Lagrangian state predictors, `_kt_max_ue` clipping, and bifurcation cliff leaps (`_leap_alpha_cliff`).
4. **Phase 4 (`AeroMoE` Fallback):** Only if physics is exhausted and `oper.allow_amn_fallback=True`, populates forces and distributions from pure `AeroMoE_Net` and marks `post.is_neural_result = True` and `post.solver_source = "AeroMoE"`.

---

## 7. Discrete Coupled Adjoint Solver (`swiftfoil/adjoint.py`)

Given a converged coupled state $(\mathbf{U}_{0:2}, \mathbf{u}_e)$ satisfying $\mathbf{R}_{\text{BL}}(\mathbf{U}, \mathbf{x}, \mathbf{p}) = 0$ and $\mathbf{R}_{u_e}(\mathbf{U}, \mathbf{x}, \mathbf{p}) = 0$, `solve_coupled_adjoint()` solves the exact transpose Schur-complement system for all three functionals $J = [C_l, C_d, C_m]$ simultaneously:

$$
\begin{bmatrix} A^\top & C^\top \\ B^\top & D^\top \end{bmatrix}
\begin{bmatrix} \boldsymbol{\lambda}_1 \\ \boldsymbol{\lambda}_2 \end{bmatrix}
= -
\begin{bmatrix} \partial J / \partial \mathbf{U}_{0:2} \\ \partial J / \partial \mathbf{u}_e \end{bmatrix}
$$

- Eliminating $\boldsymbol{\lambda}_1$ forms the $N_{\text{sys}} \times N_{\text{sys}}$ adjoint Schur complement $S^\top = D^\top - B^\top A^{-\top} C^\top$, factored directly via `splu(A.T)` and `np.linalg.solve`.
- **Total sensitivity:** $\frac{dJ}{dp} = \frac{\partial J}{\partial p} + \boldsymbol{\lambda}_1^\top \frac{\partial \mathbf{R}_{\text{BL}}}{\partial p} + \boldsymbol{\lambda}_2^\top \frac{\partial \mathbf{R}_{u_e}}{\partial p}$.
- `alpha` uses the exact analytical derivative of `ueinvref`; `Re`, `Mach`, CST(4,4) weights, and optional outward surface normals `n_hat` evaluate central finite differences of the **fixed-state residuals** (zero re-solves of the nonlinear system).

> [!IMPORTANT]
> The coupled adjoint leaves `M.glob.U` untouched and requires a converged physics solution (`IBL` or `IBL+NN`). For inviscid cases, `compute_sensitivities()` uses direct central finite differences on `alpha` via `rebuild_isol`.
