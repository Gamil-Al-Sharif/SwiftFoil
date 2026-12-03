"""
core.py: Defines the foundational data structures and the main SwiftFoil orchestrator class.
Strict type hinting is utilized to ensure memory safety and maintainability.
"""

import numpy as np
from typing import List, Tuple, Optional, Any
from .geometry import (
    make_panels,
    mgeom_flap,
    mgeom_addcamber,
    mgeom_derotate,
    set_coords,
    naca_points,
)


class Geom:
    def __init__(self):
        self.chord: float = 1.0
        self.wakelen: float = 1.0
        self.npoint: int = 1
        self.name: str = "noname"
        self.xpoint: np.ndarray = np.array([])
        self.xref: np.ndarray = np.array([0.25, 0.0])
        self.xzhinge: Optional[np.ndarray] = None


class Panel:
    def __init__(self):
        self.N: int = 0
        self.x: np.ndarray = np.array([])
        self.s: np.ndarray = np.array([])
        self.t: np.ndarray = np.array([])


class Oper:
    def __init__(self):
        self.Vinf: float = 1.0
        self.alpha: float = 0.0
        self.rho: float = 1.0
        self.cltgt: float = 0.0
        self.givencl: bool = False
        self.initbl: bool = True
        self.viscous: bool = False
        self.redowake: bool = False
        self.Re: float = 1e5
        self.Ma: float = 0.0
        self.use_neural: bool = False

    @property
    def Mach(self) -> float:
        return self.Ma

    @Mach.setter
    def Mach(self, val: float):
        self.Ma = float(val)


class Isol:
    def __init__(self):
        self.AIC: np.ndarray = np.array([])
        self.gamref: np.ndarray = np.array([])
        self.gam: np.ndarray = np.array([])
        self.sstag: float = 0.0
        self.sstag_g: np.ndarray = np.zeros(2)
        self.sstag_ue: np.ndarray = np.zeros(2)
        self.Istag: List[int] = [0, 0]
        self.sgnue: np.ndarray = np.array([])
        self.xi: np.ndarray = np.array([])
        self.uewi: np.ndarray = np.array([])
        self.uewiref: np.ndarray = np.array([])
        self.AIC_lu: Optional[Tuple[np.ndarray, np.ndarray]] = None


class Vsol:
    def __init__(self):
        self.th: np.ndarray = np.array([])
        self.ds: np.ndarray = np.array([])
        self.Is: List[range] = []
        self.wgap: np.ndarray = np.array([])
        self.ue_m: Any = []
        self.sigma_m: Any = []
        self.ue_sigma: Any = []
        self.turb: np.ndarray = np.array([])
        self.xt: float = 0.0
        self.Xt: np.ndarray = np.zeros((2, 2))
        self.ueinv_prev: np.ndarray = np.array([])


class Glob:
    def __init__(self):
        self.Nsys: int = 0
        self.U: np.ndarray = np.array([])
        self.dU: np.ndarray = np.array([])
        self.dalpha: float = 0.0
        self.conv: bool = True
        self.R: np.ndarray = np.array([])
        self.R_U: Any = []
        self.R_x: Any = []
        self.R_V: Any = []
        self.realloc: bool = False


class Post:
    def __init__(self):
        self.cp: np.ndarray = np.array([])
        self.cpi: np.ndarray = np.array([])
        self.cl: float = 0.0
        self.cl_ue: np.ndarray = np.array([])
        self.cl_alpha: float = 0.0
        self.cm: float = 0.0
        self.ch: float = 0.0
        self.cdpi: float = 0.0
        self.cd: float = 0.0
        self.cd_U: np.ndarray = np.array([])
        self.cdf: float = 0.0
        self.cdp: float = 0.0
        self.rfile: Optional[str] = None
        self.th: np.ndarray = np.array([])
        self.ds: np.ndarray = np.array([])
        self.sa: np.ndarray = np.array([])
        self.ue: np.ndarray = np.array([])
        self.uei: np.ndarray = np.array([])
        self.cf: np.ndarray = np.array([])
        self.Ret: np.ndarray = np.array([])
        self.Hk: np.ndarray = np.array([])
        # FIX 8: Transparency flag — marks results obtained from neural fallback
        # GUI/CLI can display a warning when this is True
        self.is_neural_result: bool = False
        self.solver_source: str = "IBL"


class Param:
    def __init__(self):
        self.verb: int = 0
        self.rtol: float = 1e-10
        self.niglob: int = 100
        self.relax: float = 0.7
        self.doplot: bool = False
        self.axplot: Any = []
        self.use_gmres: bool = True
        self.ncrit: float = 9.0
        self.Tu: float = 0.0
        self.ks: float = 0.0
        self._ncrit_base: Optional[float] = None
        self._ncrit_applied: Optional[float] = None
        self.xtr_upper: float = 1.0
        self.xtr_lower: float = 1.0
        self.Cuq: float = 1.0
        self.Dlr: float = 0.9
        self.SlagK: float = 5.6
        self.CtauC: float = 1.8
        self.CtauE: float = 3.3
        self.GA: float = 6.7
        self.GB: float = 0.75
        self.GC: float = 18.0
        self.Minf: float = 0.0
        self.timeout: Optional[float] = None
        self.Vinf: float = 0.0
        self.muinf: float = 0.0
        self.mu0: float = 0.0
        self.rho0: float = 1.0
        self.H0: float = 0.0
        self.Tsrat: float = 0.35
        self.gam: float = 1.4
        self.KTb: float = 1.0
        self.KTl: float = 0.0
        self.cps: float = 0.0
        self.simi: bool = False
        self.turb: bool = False
        self.wake: bool = False


def compute_effective_ncrit(ncrit: float, Tu: float = 0.0, ks: float = 0.0) -> float:
    """Compute effective e^N critical amplification factor from turbulence intensity and roughness."""
    eff = float(ncrit)
    if Tu > 0.0:
        eff = max(1.0, float(-8.43 - 2.4 * np.log(Tu)))
    if ks > 0.0:
        eff = max(1.0, eff - 3.0 * (float(ks) / 0.001))
    return eff


class SwiftFoil:
    def __init__(self, coords=None, naca="0012", npanel=160, cst_u=None, cst_l=None):
        self.version = "1.0.0-SwiftFoil"
        self.geom, self.foil, self.wake = Geom(), Panel(), Panel()
        self.oper, self.isol, self.vsol = Oper(), Isol(), Vsol()
        self.glob, self.post, self.param = Glob(), Post(), Param()
        self._neural_geo_cache = {}
        self._last_conv_alpha: Optional[float] = None
        self._exhausted_cliff_dirs: dict = {}
        self._exhausted_cliff_leaps: set = set()

        from .geometry import set_coords, naca_points, cst_points

        if coords is not None:
            set_coords(self, coords)
        elif cst_u is not None and cst_l is not None:
            cst_points(self, cst_u, cst_l)
        else:
            naca_points(self, naca)

        make_panels(self, npanel, None)

    def setoper(self, alpha=None, cl=None, Re=None, Ma=None, visc=None, Mach=None):
        if Mach is not None:
            self.oper.Ma = Mach
        if alpha is not None:
            self.oper.alpha, self.oper.givencl = alpha, False
        if cl is not None:
            self.oper.cltgt, self.oper.givencl = cl, True
        if Re is not None:
            self.oper.Re, self.oper.viscous = Re, True
        if Ma is not None:
            self.oper.Ma = Ma
        if visc is not None:
            if visc is not self.oper.viscous:
                self._clear_solution()
            self.oper.viscous = visc

    def _apply_pure_neural_fallback(self, target_alpha):
        """When Newton mathematically diverges, seamlessly inject Pure Neural Deep Learning predictions."""
        from .neural_init import run_neural_inference

        self.oper.alpha = target_alpha
        res = run_neural_inference(
            self.oper.alpha,
            self.oper.Re,
            self.oper.Ma,
            self.param.ncrit,
            self.param.xtr_upper,
            self.param.xtr_lower,
            self.foil.x[0, :],
            self.foil.x[1, :],
            force_fallback=True,
            _geo_cache=self._neural_geo_cache,
        )
        if res is None:
            return False

        self.post.cl = float(res["CL"][0])
        self.post.cd = float(res["CD"][0])
        self.post.cm = float(res["CM"][0])
        self.post.cdp = float(res["Cdp"][0]) if "Cdp" in res else self.post.cd * 0.85
        self.post.cdf = float(res["Cdf"][0]) if "Cdf" in res else self.post.cd * 0.15
        self.post.xtr_upper = float(res["xtr_upper"][0])
        self.post.xtr_lower = float(res["xtr_lower"][0])
        if hasattr(self, "vsol") and hasattr(self.vsol, "Xt") and self.vsol.Xt.shape == (2, 2):
            self.vsol.Xt[1, 1] = self.post.xtr_upper
            self.vsol.Xt[0, 1] = self.post.xtr_lower
        # FIX 8: Mark this as a neural result so callers can flag it
        self.post.is_neural_result = True
        self.post.solver_source = "AeroMoE"
        self.glob.conv = True
        self._last_conv_alpha = None
        return True

    def _apply_pure_neural_cl_fallback(self, target_cl: float) -> bool:
        """Find alpha where AeroMoE_Net matches target_cl and populate pure neural solution."""
        from .neural_init import run_neural_inference

        alphas_grid = np.linspace(-20.0, 22.0, 169)
        res_grid = run_neural_inference(
            alphas_grid,
            self.oper.Re,
            self.oper.Ma,
            self.param.ncrit,
            self.param.xtr_upper,
            self.param.xtr_lower,
            self.foil.x[0, :],
            self.foil.x[1, :],
            force_fallback=True,
            _geo_cache=self._neural_geo_cache,
        )
        if res_grid is None:
            return False

        cls = np.asarray(res_grid["CL"], dtype=float)
        cds = np.asarray(res_grid["CD"], dtype=float)
        diff = cls - float(target_cl)

        # Find all sign-change brackets and prefer the lowest-drag (attached) branch
        candidates = []
        for i in range(len(alphas_grid) - 1):
            if diff[i] == 0.0:
                candidates.append((float(cds[i]), float(alphas_grid[i]), float(alphas_grid[i])))
            elif diff[i] * diff[i + 1] <= 0.0:
                avg_cd = 0.5 * (float(cds[i]) + float(cds[i + 1]))
                candidates.append((avg_cd, float(alphas_grid[i]), float(alphas_grid[i + 1])))

        if candidates:
            candidates.sort(key=lambda item: item[0])
            _, a_lo, a_hi = candidates[0]
            # Refine root via secant/bisection inside the bracket
            if a_hi > a_lo:
                idx_lo = int(np.argmin(np.abs(alphas_grid - a_lo)))
                cl_lo = float(cls[idx_lo])
                for _ in range(12):
                    a_mid = 0.5 * (a_lo + a_hi)
                    r_mid = run_neural_inference(
                        a_mid, self.oper.Re, self.oper.Ma, self.param.ncrit,
                        self.param.xtr_upper, self.param.xtr_lower,
                        self.foil.x[0, :], self.foil.x[1, :],
                        force_fallback=True,
                        _geo_cache=self._neural_geo_cache,
                    )
                    if r_mid is None:
                        break
                    cl_mid = float(r_mid["CL"][0])
                    if abs(cl_mid - target_cl) < 1e-4:
                        a_lo = a_hi = a_mid
                        break
                    if (cl_lo - target_cl) * (cl_mid - target_cl) <= 0.0:
                        a_hi = a_mid
                    else:
                        a_lo = a_mid
                        cl_lo = cl_mid
                best_alpha = 0.5 * (a_lo + a_hi)
            else:
                best_alpha = a_lo
        else:
            best_alpha = float(alphas_grid[int(np.argmin(np.abs(diff)))])

        ok = self._apply_pure_neural_fallback(best_alpha)
        if not ok or abs(float(self.post.cl) - float(target_cl)) > 0.15:
            self.glob.conv = False
            return False
        return True

    def solve(self, smart_step=True):
        ma_val = float(self.oper.Ma)
        if not (np.isfinite(ma_val) and 0.0 <= ma_val < 1.0):
            raise ValueError(f"Mach number {ma_val} is outside valid subsonic range [0.0, 1.0).")
        if self.oper.viscous and not (np.isfinite(float(self.oper.Re)) and float(self.oper.Re) > 0.0):
            raise ValueError(f"Reynolds number must be > 0 in viscous mode (got {self.oper.Re}).")
        if not (np.isfinite(float(self.param.ncrit)) and float(self.param.ncrit) > 0.0):
            raise ValueError(f"Ncrit must be > 0 (got {self.param.ncrit}).")
        if float(self.param.Tu) < 0.0 or float(self.param.ks) < 0.0:
            raise ValueError("Turbulence intensity Tu and roughness ks must be non-negative.")
        if not (0.0 <= float(self.param.xtr_upper) <= 1.0 and 0.0 <= float(self.param.xtr_lower) <= 1.0):
            raise ValueError("Transition trip locations xtr_upper and xtr_lower must lie within [0.0, 1.0].")

        # Apply Environmental Bypass Transition (Dynamic Ncrit) idempotently across sweeps
        base_ncrit = (
            self.param._ncrit_base
            if getattr(self.param, "_ncrit_applied", None) == self.param.ncrit
            and getattr(self.param, "_ncrit_base", None) is not None
            else self.param.ncrit
        )
        self.param._ncrit_base = float(base_ncrit)
        eff_ncrit = compute_effective_ncrit(
            base_ncrit,
            getattr(self.param, "Tu", 0.0),
            getattr(self.param, "ks", 0.0),
        )
        self.param.ncrit = eff_ncrit
        self.param._ncrit_applied = eff_ncrit
            
        from .inviscid import solve_inviscid
        from .viscous import solve_viscous
        from .postprocess import plot_results

        if not self.oper.viscous:
            self.post.is_neural_result = False
            self.post.solver_source = "Inviscid"
            if self.oper.givencl:
                # -------------------------------------------------------------
                # FAST SECANT SOLVER FOR INVISCID TARGET CL
                # -------------------------------------------------------------
                self.oper.alpha = 0.0
                solve_inviscid(self)
                cl0, a0 = self.post.cl, 0.0

                self.oper.alpha = 1.0
                solve_inviscid(self)
                cl1, a1 = self.post.cl, 1.0

                for _ in range(25):
                    if abs(cl1 - self.oper.cltgt) < 1e-5:
                        break
                    dcl = cl1 - cl0
                    if abs(dcl) < 1e-8:
                        break

                    a_new = max(-85.0, min(85.0, a1 + (self.oper.cltgt - cl1) * (a1 - a0) / dcl))
                    a0, cl0 = a1, cl1
                    a1 = a_new
                    self.oper.alpha = a1
                    solve_inviscid(self)
                    cl1 = self.post.cl
                self.glob.conv = bool(abs(self.post.cl - self.oper.cltgt) < 1e-3)
            else:
                solve_inviscid(self)
        else:
            if smart_step:
                if self.oper.givencl:
                    self._smart_step_cl()
                else:
                    self._smart_step_alpha()
            else:
                solve_viscous(self)

        if self.param.doplot:
            plot_results(self)

    def _get_cst_cache(self):
        """Pre-computes and caches CST weights for fast Neural Inference during sweeps."""
        if hasattr(self.oper, "_cst_cache") and self.oper._cst_cache is not None:
            return self.oper._cst_cache

        from .neural_init import CST_Engine
        import numpy as np

        # Minimal normalization to get rot_ang
        x, y = self.foil.x[0, :], self.foil.x[1, :]
        x_te = (x[0] + x[-1]) / 2.0
        y_te = (y[0] + y[-1]) / 2.0
        distances = np.sqrt((x - x_te) ** 2 + (y - y_te) ** 2)
        le_idx = np.argmax(distances)
        scale_fac = 1.0 / distances[le_idx]
        x_norm = (x - x[le_idx]) * scale_fac
        y_norm = (y - y[le_idx]) * scale_fac
        x_te_n = (x_norm[0] + x_norm[-1]) / 2.0
        y_te_n = (y_norm[0] + y_norm[-1]) / 2.0
        rot_ang_deg = -np.degrees(np.arctan2(y_te_n, x_te_n))

        # Re-normalize for CST fitting (simplified)
        cos_r, sin_r = (
            np.cos(np.radians(-rot_ang_deg)),
            np.sin(np.radians(-rot_ang_deg)),
        )
        xn = x_norm * cos_r - y_norm * sin_r
        yn = x_norm * sin_r + y_norm * cos_r

        engine = CST_Engine(8, 8)
        self.oper._cst_cache = {
            "cst_w": engine.fit_airfoil(xn, yn),
            "rot_ang_deg": rot_ang_deg,
            "scale_fac": scale_fac,
        }
        return self.oper._cst_cache

    def export_results(self, filepath: str):
        from .postprocess import export_results

        export_results(self, filepath)

    def refine_panels_adaptive(
        self, max_cycles=2, tol=1e-3, use_pressure_gradient=True
    ):
        from .geometry import make_panels_adaptive, compute_curvature_weight
        from .inviscid import compute_cp_gradient, solve_inviscid

        was_viscous = self.oper.viscous

        # FAST PATH: Skip the initial solve if we already have a converged solution.
        # The CLI always runs foil.solve() before calling refine_panels_adaptive,
        # so re-solving here wastes an entire solver cycle (~10-30s).
        if not self.glob.conv:
            self.solve(smart_step=True)
            if not self.glob.conv:
                return

        # Track previous aero coefficients for early convergence exit
        prev_cl, prev_cd = self.post.cl, self.post.cd

        for cycle in range(max_cycles):
            X, s = self.foil.x, self.foil.s
            w_curv = compute_curvature_weight(s, X[0, :], X[1, :])

            if use_pressure_gradient and self.oper.viscous and self.glob.conv:
                try:
                    # PERF: Cache Cp gradient — was being computed twice before
                    dcp = compute_cp_gradient(self)
                    w_cp = 0.1 + 0.9 * (dcp / (np.max(dcp) + 1e-12))
                except Exception:
                    w_cp = np.ones_like(w_curv)
            else:
                w_cp = np.ones_like(w_curv)

            weights = np.sqrt(w_curv * w_cp)

            if (
                self.oper.viscous
                and self.glob.U.ndim == 2
                and self.glob.U.shape[0] == 4
                and self.glob.U.shape[1] > 0
            ):
                old_U, old_turb, old_s, old_Is = (
                    self.glob.U.copy(),
                    self.vsol.turb.copy(),
                    self.foil.s.copy(),
                    [list(Is) for Is in self.vsol.Is],
                )
            else:
                old_U, old_turb, old_s, old_Is = None, None, None, None

            make_panels_adaptive(self, self.foil.N - 1, weights)
            solve_inviscid(self)

            self.oper.viscous = was_viscous
            if not was_viscous:
                break

            if old_U is not None:
                try:
                    self._interpolate_bl(old_U, old_turb, old_s, old_Is)
                except Exception:
                    self.oper.initbl = True
            else:
                self.oper.initbl = True

            self.oper.redowake = True

            # During refinement, we already have a very good interpolated guess.
            from .viscous import solve_viscous

            orig_relax, orig_niglob = self.param.relax, self.param.niglob

            # TIER 1: Direct Solver (80 iterations)
            self.param.relax = 0.6
            self.param.niglob = 80
            try:
                solve_viscous(self)
            except:
                self.glob.conv = False

            # TIER 2: Neural Nudge (40 iterations, keep interpolated state)
            if not self.glob.conv:
                self.oper.use_neural = True
                self.param.niglob = 40
                self.param.relax = 0.5
                try:
                    solve_viscous(self)
                except:
                    pass
                self.oper.use_neural = False

            # TIER 3: Full Neural Reset (Full budget, initbl=True)
            if not self.glob.conv:
                self.oper.use_neural = True
                self.oper.initbl = True
                self.param.niglob = orig_niglob
                self.param.relax = 0.5
                try:
                    solve_viscous(self)
                except:
                    pass
                self.oper.use_neural = False

            self.param.relax, self.param.niglob = orig_relax, orig_niglob

            if not self.glob.conv:
                break

            # EARLY CONVERGENCE EXIT: If Cl and Cd barely changed from
            # the previous cycle, the mesh is already adequate — stop early.
            dcl = abs(self.post.cl - prev_cl)
            dcd = abs(self.post.cd - prev_cd)
            prev_cl, prev_cd = self.post.cl, self.post.cd

            if cycle > 0 and dcl < tol and dcd < tol * 0.1:
                break

    def _interpolate_bl(self, old_U, old_turb, old_s, old_Is):
        from scipy.interpolate import interp1d
        from .inviscid import stagpoint_find, identify_surfaces

        stagpoint_find(self)
        identify_surfaces(self)

        new_s = self.foil.s
        new_U = np.zeros((4, self.glob.Nsys))
        new_turb = np.zeros(self.glob.Nsys, dtype=bool)

        for si in range(3):
            Is_old, Is_new = np.array(old_Is[si]), self.vsol.Is[si]
            if len(Is_old) < 2 or len(Is_new) == 0:
                continue

            s_old_side = old_s[Is_old]
            s_old_norm = (s_old_side - s_old_side[0]) / (
                s_old_side[-1] - s_old_side[0] + 1e-12
            )
            s_new_norm = (new_s[Is_new] - new_s[Is_new][0]) / (
                new_s[Is_new][-1] - new_s[Is_new][0] + 1e-12
            )

            for k in range(4):
                interp = interp1d(
                    s_old_norm,
                    old_U[k, Is_old],
                    kind="linear",
                    fill_value="extrapolate",
                    bounds_error=False,
                )
                new_U[k, Is_new] = interp(s_new_norm)

            interp_turb = interp1d(
                s_old_norm,
                old_turb[Is_old].astype(float),
                kind="nearest",
                fill_value="extrapolate",
            )
            new_turb[Is_new] = interp_turb(s_new_norm) > 0.5

        self.glob.U, self.vsol.turb = new_U, new_turb
        from .viscous import set_wake_gap, rebuild_ue_m

        set_wake_gap(self)
        rebuild_ue_m(self)

    def _smart_step_alpha(self):
        from .viscous import solve_viscous

        target_alpha = self.oper.alpha
        orig_conv = self.glob.conv
        orig_verb = self.param.verb
        orig_niglob = self.param.niglob
        orig_relax = self.param.relax

        # Capture any valid pre-existing physics BL state BEFORE Phase 1 resets U
        has_sol = (
            orig_conv
            and not getattr(self.post, "is_neural_result", False)
            and self.glob.U.ndim == 2
            and self.glob.U.shape[1] == (self.foil.N + self.wake.N)
            and getattr(self, "_last_conv_alpha", None) is not None
        )
        cur_cond = (float(self.oper.Re), float(self.oper.Ma), float(self.param.ncrit))
        same_cond = getattr(self, "_last_conv_cond", None) == cur_cond
        saved_state = (
            (
                float(self._last_conv_alpha),
                self.glob.U.copy(),
                self.vsol.turb.copy(),
                self.vsol.Xt.copy(),
                self.vsol.ueinv_prev.copy() if hasattr(self.vsol, "ueinv_prev") else None,
            )
            if (has_sol and same_cond)
            else None
        )

        # -------------------------------------------------------------
        # PHASE 1.5: WARM-START FROM PREVIOUS CONVERGED BL STATE
        # -------------------------------------------------------------
        if saved_state is not None and abs(saved_state[0] - target_alpha) < 1.5:
            prev_alpha_s, prev_U_s, prev_turb_s, prev_Xt_s, prev_ueinv_s = saved_state
            self.oper.initbl = False
            self.oper.redowake = True
            self.oper.use_neural = False
            self.param.verb = 0
            for relax_w, n_iter in [(0.6, max(60, orig_niglob // 2)), (0.45, max(70, orig_niglob // 2))]:
                self.glob.U = prev_U_s.copy()
                self.vsol.turb = prev_turb_s.copy()
                self.vsol.Xt = prev_Xt_s.copy()
                if prev_ueinv_s is not None:
                    self.vsol.ueinv_prev = prev_ueinv_s.copy()
                self.oper.alpha = target_alpha
                self.param.relax = relax_w
                self.param.niglob = n_iter
                try:
                    solve_viscous(self)
                    if self.glob.conv:
                        self.param.verb, self.param.niglob, self.param.relax = orig_verb, orig_niglob, orig_relax
                        return
                except Exception:
                    pass
            self.param.verb, self.param.niglob, self.param.relax = orig_verb, orig_niglob, orig_relax

        # -------------------------------------------------------------
        # PHASE 1: PURE MATH DIRECT SOLVE
        # Extremely fast for attached flows (alpha < 7 deg)
        # -------------------------------------------------------------
        self.oper.use_neural = False
        verb_backup = self.param.verb
        self.param.verb = 0
        try:
            self.oper.initbl = True
            solve_viscous(self)
            if self.glob.conv:
                self.param.verb = verb_backup
                return
        except Exception:
            pass
        self.param.verb = verb_backup

        # -------------------------------------------------------------
        # PHASE 2: NEURAL-ASSISTED BOUNDARY LAYER INITIALIZATION SOLVE
        # When pure math direct solve fails, the trained AeroMoE_Net
        # Initializer supplies viscous Ue_bal, stagnation shift, and
        # separated turbulent states to help the Newton solver converge.
        # -------------------------------------------------------------
        from .neural_init import is_neural_domain, run_neural_inference

        in_nn = is_neural_domain(self.oper.Re, self.oper.Ma)
        if in_nn:
            self.oper.use_neural = True
            self.param.verb = 0

            # Try with adaptive relaxations while respecting user iteration budget
            for relax_val, max_iter in [(0.65, max(100, orig_niglob)), (0.45, max(110, orig_niglob))]:
                self.param.relax = relax_val
                self.param.niglob = max_iter
                try:
                    self.oper.initbl = True
                    solve_viscous(self)
                    if self.glob.conv:
                        (
                            self.oper.use_neural,
                            self.param.verb,
                            self.param.niglob,
                            self.param.relax,
                        ) = False, orig_verb, orig_niglob, orig_relax
                        if orig_verb > 0:
                            print(
                                f"[+] Neural-Initialized Newton Solve Converged at {target_alpha} deg!"
                            )
                        return
                except Exception:
                    pass

        (
            self.oper.use_neural,
            self.param.verb,
            self.param.niglob,
            self.param.relax,
        ) = False, orig_verb, orig_niglob, orig_relax

        # -------------------------------------------------------------
        # PHASE 3: ORCHESTRATED SWEEP STRATEGY
        # For the "Danger Zone" / Stall Cliffs
        # -------------------------------------------------------------
        if abs(target_alpha) < 0.1:
            local_seeds = [1.0, 0.5, 2.0, -0.5, 0.1, -0.1]
            backup_seeds = []
        else:
            deltas = [0.25, 0.5, 1.0] if abs(target_alpha) <= 10.5 else [1.0]
            sign_alpha = np.sign(target_alpha) if target_alpha != 0 else 1.0
            local_seeds = []
            for d in deltas:
                local_seeds.append(target_alpha - sign_alpha * d)
                local_seeds.append(target_alpha + sign_alpha * d)
            local_seeds = list(dict.fromkeys(round(float(s), 4) for s in local_seeds))

            # VECTORIZED Neural Scoring: Rank local seeds in ONE forward pass when in domain
            if in_nn:
                try:
                    batch_alphas = np.array([target_alpha] + local_seeds)
                    batch_res = run_neural_inference(
                        batch_alphas,
                        self.oper.Re,
                        self.oper.Ma,
                        self.param.ncrit,
                        self.param.xtr_upper,
                        self.param.xtr_lower,
                        self.foil.x[0, :],
                        self.foil.x[1, :],
                        force_fallback=True,
                        _geo_cache=self._neural_geo_cache,
                    )
                    if batch_res is not None:
                        target_cl = batch_res["CL"][0]
                        seed_cls = batch_res["CL"][1:]
                        local_seeds = [
                            x[0]
                            for x in sorted(
                                [(s, abs(seed_cls[i] - target_cl)) for i, s in enumerate(local_seeds)],
                                key=lambda x: x[1],
                            )
                        ]
                except Exception:
                    pass

            if abs(target_alpha) > 5.0:
                same_side_attach = round(float(np.sign(target_alpha) * 4.0), 3)
                backup_seeds = [target_alpha / 2.0, same_side_attach, 0.0]
            else:
                backup_seeds = []

        max_local = 4 if abs(target_alpha) <= 10.5 else 2
        local_seeds = [
            s for s in local_seeds if abs(s - target_alpha) > 0.005 and abs(s) <= 30.0
        ][:max_local]
        backup_seeds = [
            s
            for s in backup_seeds
            if abs(s - target_alpha) > 0.005 and abs(s) <= 30.0 and s not in local_seeds
        ]

        if orig_verb > 0:
            print(
                f"[!] Direct solve failed. Activating Sweep Strategy to {target_alpha} deg..."
            )

        base_established = False
        self.param.verb = 0
        seed_niglob = max(orig_niglob, 90)
        self.param.niglob = seed_niglob
        anchor_alpha = None

        def _try_seed_list(seed_list):
            for seed in seed_list:
                if in_nn:
                    order = [True, False] if abs(seed) >= 6.5 else [False, True]
                else:
                    order = [False]
                for use_neural in order:
                    self.oper.alpha, self.oper.use_neural, self.oper.initbl = (
                        seed,
                        use_neural,
                        True,
                    )
                    self.param.verb, self.param.relax = 0, 0.7 if use_neural else orig_relax
                    try:
                        solve_viscous(self)
                        if self.glob.conv:
                            return seed
                    except Exception:
                        pass
            return None

        def _cliff_key(a_val: float):
            return (
                round(float(self.oper.Re), 1),
                round(float(self.oper.Ma), 4),
                round(float(self.param.ncrit), 3),
                round(float(self.param.xtr_upper), 4),
                round(float(self.param.xtr_lower), 4),
                1 if a_val >= 0.0 else -1,
            )

        ckey = _cliff_key(target_alpha)
        prev_wall = self._exhausted_cliff_dirs.get(ckey)
        wall_exhausted = (
            prev_wall is not None
            and abs(target_alpha) > abs(prev_wall) + 1.0
            and (target_alpha * prev_wall >= 0.0)
        )

        anchor_alpha = _try_seed_list(local_seeds)
        if anchor_alpha is not None:
            self._exhausted_cliff_dirs.pop(ckey, None)
            base_established = True
        elif wall_exhausted:
            # Earlier sweep point hit a bifurcation wall; attempt a one-time leap past prev_wall
            leap_tried = getattr(self, "_exhausted_cliff_leaps", None)
            if leap_tried is None:
                self._exhausted_cliff_leaps = set()
                leap_tried = self._exhausted_cliff_leaps
            if ckey not in leap_tried:
                leap_a = self._leap_alpha_cliff(prev_wall, target_alpha, orig_niglob, orig_relax)
                if leap_a is not None:
                    self._exhausted_cliff_dirs.pop(ckey, None)
                    anchor_alpha = leap_a
                    base_established = True
                else:
                    leap_tried.add(ckey)
                    base_established = False
            else:
                base_established = False
        elif (
            saved_state is not None
            and abs(saved_state[0] - target_alpha) < abs(target_alpha) + 0.5
        ):
            # Reuse already-converged physical state rather than cold-starting from 0 deg
            prev_alpha_s, prev_U_s, prev_turb_s, prev_Xt_s, prev_ueinv_s = saved_state
            self.glob.U = prev_U_s.copy()
            self.vsol.turb = prev_turb_s.copy()
            self.vsol.Xt = prev_Xt_s.copy()
            if prev_ueinv_s is not None:
                self.vsol.ueinv_prev = prev_ueinv_s.copy()
            self.oper.alpha = prev_alpha_s
            self.glob.conv = True
            self.post.is_neural_result = False
            anchor_alpha = prev_alpha_s
            base_established = True
        elif backup_seeds:
            anchor_alpha = _try_seed_list(backup_seeds)
            base_established = anchor_alpha is not None

        # --- Continuation Logic ---
        if not base_established:
            if orig_verb > 0:
                print(
                    f"[!] Anchor search failed. Activating Pure Neural Network Fallback for {target_alpha} deg."
                )
            if self._apply_pure_neural_fallback(target_alpha):
                if orig_verb > 0:
                    print(f"[+] Deployed Pure Neural Fallback for {target_alpha} deg.")
                self.oper.use_neural, self.param.verb, self.param.niglob, self.param.relax = (
                    False,
                    orig_verb,
                    orig_niglob,
                    orig_relax,
                )
                return

            current_alpha = target_alpha
        else:
            if orig_verb > 0 and abs(target_alpha) >= 10.0:
                print(
                    f"[+] Successfully anchored at {anchor_alpha} deg. Stepping backwards..."
                )
            # Restore original parameters and run continuation
            self.param.relax, self.param.verb, self.oper.use_neural = (
                orig_relax,
                orig_verb,
                False,
            )
            step = 2.0 if target_alpha > anchor_alpha else -2.0
            min_step = 0.01
            max_step = 7.5
            self.param.niglob = orig_niglob

            current_alpha = self._run_continuation_loop(
                anchor_alpha, target_alpha, step, min_step, max_step
            )

        self.oper.use_neural, self.param.verb, self.param.niglob, self.param.relax, self.oper.alpha = (
            False,
            orig_verb,
            orig_niglob,
            orig_relax,
            current_alpha,
        )

    def _snapshot_viscous_state(self):
        """Capture viscous BL, transition, and stagnation-panel state for exact rollback."""
        ue_p = self.vsol.ueinv_prev.copy() if len(self.vsol.ueinv_prev) else None
        return (
            self.glob.U.copy(),
            self.vsol.turb.copy(),
            self.vsol.Xt.copy(),
            float(self.oper.alpha),
            list(self.isol.Istag),
            self.isol.sgnue.copy(),
            self.isol.xi.copy(),
            float(self.isol.sstag),
            [list(s) for s in self.vsol.Is],
            ue_p,
        )

    def _restore_viscous_state(self, ckpt) -> float:
        """Restore a viscous checkpoint, rebuilding ue_m only when Istag shifted."""
        from .inviscid import rebuild_ue_m

        u_c, t_c, xt_c, a_c, istag_c, sgn_c, xi_c, sstag_c, is_c, uep_c = ckpt
        istag_changed = list(self.isol.Istag) != istag_c
        self.glob.U = u_c.copy()
        self.vsol.turb = t_c.copy()
        self.vsol.Xt = xt_c.copy()
        self.isol.Istag = list(istag_c)
        self.isol.sgnue = sgn_c.copy()
        self.isol.xi = xi_c.copy()
        self.isol.sstag = sstag_c
        self.vsol.Is = [list(s) for s in is_c]
        if uep_c is not None:
            self.vsol.ueinv_prev = uep_c.copy()
        if istag_changed:
            rebuild_ue_m(self)
            self.glob.realloc = True
        return a_c

    def _bracket_and_polish_cl(
        self,
        target_cl: float,
        anchor_alpha: float,
        anchor_cl: float,
        orig_niglob: int,
        orig_relax: float,
        leap_hint: Optional[float] = None,
    ) -> bool:
        """March in well-conditioned alpha-space to bracket target_cl, then polish in givencl mode."""
        import time
        from .viscous import solve_viscous

        cur_a, cur_cl = float(anchor_alpha), float(anchor_cl)
        cur_ckpt = self._snapshot_viscous_state()
        cur_nn = getattr(self, "_nn_init_applied", False)

        direction = 1.0 if target_cl > cur_cl else -1.0
        step_a = direction * (1.0 if abs(cur_a) >= 5.0 else 2.0)
        min_step_a = 0.5
        hit_cliff = False
        t0 = time.time()

        def _polish(a_guess: float, ckpt, used_nn: bool) -> bool:
            for rlx in (0.6, 0.45):
                self._restore_viscous_state(ckpt)
                self.oper.givencl = True
                self.oper.cltgt = target_cl
                self.oper.alpha = a_guess
                self.oper.initbl = False
                self.oper.redowake = True
                self.oper.use_neural = False
                self._nn_init_applied = used_nn
                self.param.niglob = max(150, orig_niglob)
                self.param.relax = rlx
                try:
                    solve_viscous(self)
                    if self.glob.conv and abs(self.post.cl - target_cl) <= 1e-3:
                        return True
                except Exception:
                    pass
            return False

        steps_done = 0
        cold_leaps = 0
        for _ in range(36):
            if (time.time() - t0) > 30.0:
                break
            leaped = False
            eff_min_step = 0.2 if abs(cur_cl - target_cl) < 0.08 else min_step_a
            if abs(step_a) < eff_min_step:
                # Try leaping across a separation/bubble cliff (warm from cur_ckpt first, then cold/NN)
                if cold_leaps >= 5:
                    break
                cold_leaps += 1
                leap_targets = [
                    cur_a + direction * 1.0,
                    cur_a + direction * 1.5,
                    cur_a + direction * 2.0,
                    float(round(cur_a + direction * 2.0)),
                    cur_a + direction * 3.0,
                ]
                if abs(cur_a) < 3.0 and direction < 0:
                    leap_targets.append(cur_a + direction * 5.0)
                if leap_hint is not None and (leap_hint - cur_a) * direction >= 1.5:
                    leap_targets.append(float(leap_hint))
                if direction < 0 and target_cl <= 0.15 and cold_leaps >= 2:
                    for neg_anc in (-12.0, -13.0, -14.5, -16.0):
                        if neg_anc < cur_a - 0.5:
                            leap_targets.append(neg_anc)
                leap_targets = list(dict.fromkeys(round(max(-20.0, min(24.0, a)), 3) for a in leap_targets if abs(a - cur_a) >= 0.5))
                leap_attempts = [(False, False), (True, False), (True, True)]
                for init_b, use_nn in leap_attempts:
                    for leap_a in leap_targets:
                        if not init_b:
                            self._restore_viscous_state(cur_ckpt)
                        self.oper.givencl = False
                        self.oper.alpha = 0.001 if abs(leap_a) < 1e-5 else leap_a
                        self.oper.initbl = init_b
                        self.oper.redowake = True
                        self.oper.use_neural = use_nn
                        self.param.niglob = max(110, orig_niglob) if not init_b else (90 if not use_nn else 65)
                        self.param.relax = 0.55 if not init_b else (orig_relax if not use_nn else 0.5)
                        try:
                            solve_viscous(self)
                        except Exception:
                            self.glob.conv = False
                        self.oper.use_neural = False
                        if self.glob.conv:
                            next_a = leap_a
                            step_used_nn = use_nn
                            leaped = True
                            break
                    if leaped:
                        break
                if not leaped:
                    self._restore_viscous_state(cur_ckpt)
                    break
                step_a = direction * 1.0
            else:
                next_a = max(-20.0, min(24.0, cur_a + step_a))
                if abs(next_a - cur_a) < 1e-4:
                    break

                self._restore_viscous_state(cur_ckpt)
                self.oper.givencl = False
                self.oper.alpha = 0.001 if abs(next_a) < 1e-5 else next_a
                self.oper.initbl = False
                self.oper.redowake = True
                self.oper.use_neural = False
                self.param.niglob = 90
                self.param.relax = orig_relax
                try:
                    solve_viscous(self)
                except Exception:
                    self.glob.conv = False

                step_used_nn = cur_nn
                if not self.glob.conv:
                    self._restore_viscous_state(cur_ckpt)
                    self.oper.alpha = cur_a
                    hit_cliff = True
                    step_a *= 0.5
                    continue

            new_cl = float(self.post.cl)
            new_ckpt = self._snapshot_viscous_state()
            steps_done += 1

            bracketed = (cur_cl - target_cl) * (new_cl - target_cl) <= 0.0 or abs(new_cl - target_cl) < 1e-3
            if bracketed:
                dcl = new_cl - cur_cl
                frac = float(np.clip((target_cl - cur_cl) / dcl, 0.0, 1.0)) if abs(dcl) > 1e-9 else 0.5
                a_star = cur_a + frac * (next_a - cur_a)
                cur_U = cur_ckpt[0]
                new_U = new_ckpt[0]
                U_blend = cur_U + frac * (new_U - cur_U)
                U_blend[0, :] = np.maximum(U_blend[0, :], 1e-6)
                U_blend[1, :] = np.maximum(U_blend[1, :], 1.05 * U_blend[0, :])
                U_blend[2, :] = np.maximum(U_blend[2, :], 1e-5)
                blend_ckpt = (U_blend,) + new_ckpt[1:]

                candidates = (
                    ((next_a, new_ckpt, step_used_nn),)
                    if abs(next_a - cur_a) > 2.5
                    else (
                        (a_star, blend_ckpt, step_used_nn or cur_nn),
                        (next_a, new_ckpt, step_used_nn),
                        (cur_a, cur_ckpt, cur_nn),
                    )
                )
                for ag, ck, un in candidates:
                    if _polish(ag, ck, un):
                        self.param.niglob, self.param.relax = orig_niglob, orig_relax
                        return True
                # If a wide leap jumped across a stall cliff into the opposite Cl side,
                # walk from the new side toward target_cl rather than aborting.
                if abs(next_a - cur_a) <= 2.5:
                    break

            # Detect post-stall Cl reversal so unreachable Cl exits promptly to fallback
            if (not leaped) and steps_done >= 3 and abs(next_a) > 10.0 and (new_cl - cur_cl) * direction < -0.05:
                break

            cur_a, cur_cl = next_a, new_cl
            cur_ckpt, cur_nn = new_ckpt, step_used_nn
            direction = 1.0 if target_cl > cur_cl else -1.0
            max_step_a = 0.5 if abs(cur_cl - target_cl) < 0.08 else (1.0 if (hit_cliff or abs(cur_a) >= 5.0) else 2.0)
            step_a = direction * min(max(abs(step_a), 0.25 if abs(cur_cl - target_cl) < 0.08 else 0.5) * (1.25 if not hit_cliff else 1.5), max_step_a)

        self.param.niglob, self.param.relax = orig_niglob, orig_relax
        return False

    def _smart_step_cl(self):
        from .viscous import solve_viscous
        from .inviscid import solve_inviscid

        target_cl = self.oper.cltgt
        orig_conv = self.glob.conv
        orig_verb, orig_niglob, orig_relax = (
            self.param.verb,
            self.param.niglob,
            self.param.relax,
        )

        # -------------------------------------------------------------
        # PHASE 0: CONVERGENCE GUARD
        # -------------------------------------------------------------
        has_sol = (
            self.glob.U.ndim == 2
            and self.glob.U.shape[1] == (self.foil.N + self.wake.N)
            and not getattr(self.post, "is_neural_result", False)
        )
        cur_cond = (float(self.oper.Re), float(self.oper.Ma), float(self.param.ncrit))
        same_cond = getattr(self, "_last_conv_cond", None) == cur_cond
        if orig_conv and has_sol and same_cond and self.oper.givencl and abs(self.post.cl - target_cl) < 0.001:
            return

        saved_state = (
            (self.oper.alpha, self.post.cl, self.glob.U.copy(), self.vsol.turb.copy(), self.vsol.Xt.copy())
            if (orig_conv and has_sol and same_cond and not self.oper.initbl)
            else None
        )

        self.oper.use_neural = False
        self.param.verb = 0

        # ---------------------------------------------------------------
        # PRE-SEED: Inviscid secant + AeroMoE_Net lowest-drag crossing
        # ---------------------------------------------------------------
        try:
            self.oper.givencl = False
            self.oper.alpha = 0.0
            solve_inviscid(self)
            cl0, a0 = self.post.cl, 0.0

            self.oper.alpha = 2.0
            solve_inviscid(self)
            cl1, a1 = self.post.cl, 2.0

            for _ in range(20):
                dcl = cl1 - cl0
                if abs(dcl) < 1e-8:
                    break
                a_new = max(-20.0, min(30.0, a1 + (target_cl - cl1) * (a1 - a0) / dcl))
                a0, cl0 = a1, cl1
                a1 = a_new
                self.oper.alpha = a1
                solve_inviscid(self)
                cl1 = self.post.cl
                if abs(cl1 - target_cl) < 1e-4:
                    break
            alpha_seed = float(a1)
        except Exception:
            alpha_seed = 0.0

        alpha_guess = alpha_seed
        from .neural_init import is_neural_domain, run_neural_inference

        in_nn = is_neural_domain(self.oper.Re, self.oper.Ma)
        if in_nn:
            try:
                test_alphas = np.linspace(-18.0, 22.0, 161)
                res_batch = run_neural_inference(
                    test_alphas,
                    self.oper.Re,
                    self.oper.Ma,
                    self.param.ncrit,
                    self.param.xtr_upper,
                    self.param.xtr_lower,
                    self.foil.x[0, :],
                    self.foil.x[1, :],
                    force_fallback=True,
                    cst_w_cache=self._get_cst_cache(),
                    _geo_cache=self._neural_geo_cache,
                )
                if res_batch is not None:
                    test_cls = np.asarray(res_batch["CL"], dtype=float)
                    test_cds = np.asarray(res_batch["CD"], dtype=float)
                    diff_cl = test_cls - target_cl
                    brackets = []
                    for ii in range(len(test_alphas) - 1):
                        if diff_cl[ii] * diff_cl[ii + 1] <= 0.0:
                            avg_cd = 0.5 * (test_cds[ii] + test_cds[ii + 1])
                            a_b = (
                                np.interp(0.0, [diff_cl[ii], diff_cl[ii + 1]], [test_alphas[ii], test_alphas[ii + 1]])
                                if diff_cl[ii] != diff_cl[ii + 1]
                                else test_alphas[ii]
                            )
                            brackets.append((avg_cd, float(a_b)))
                    if brackets:
                        brackets.sort(key=lambda x: x[0])
                        alpha_guess = brackets[0][1]
                    else:
                        alpha_guess = float(test_alphas[int(np.argmin(np.abs(diff_cl)))])
            except Exception:
                pass

        # -------------------------------------------------------------
        # PHASE 1: Direct coupled IBL in givencl=True mode
        # -------------------------------------------------------------
        self.oper.givencl = True
        self.oper.cltgt = target_cl
        self.oper.use_neural = False
        self.param.niglob = 45
        try_order = (
            [round(alpha_guess, 4), round(alpha_seed, 4)]
            if abs(target_cl) < 0.25
            else [round(alpha_seed, 4), round(alpha_guess, 4)]
        )
        for a_try in dict.fromkeys(try_order):
            self.oper.alpha = a_try
            self.oper.initbl = True
            try:
                solve_viscous(self)
                if self.glob.conv and abs(self.post.cl - target_cl) < 1e-3:
                    self.param.verb, self.param.niglob, self.param.relax = orig_verb, orig_niglob, orig_relax
                    return
            except Exception:
                pass

        # -------------------------------------------------------------
        # PHASE 1.5: Neural-initialized direct Newton in givencl=True mode
        # -------------------------------------------------------------
        if in_nn:
            self.oper.givencl = True
            self.oper.cltgt = target_cl
            self.oper.use_neural = True
            self.param.niglob = 45
            self.param.relax = 0.5
            self.oper.alpha = round(alpha_guess, 4)
            self.oper.initbl = True
            try:
                solve_viscous(self)
                if self.glob.conv and abs(self.post.cl - target_cl) < 1e-3:
                    self.oper.use_neural = False
                    self.param.verb, self.param.niglob, self.param.relax = orig_verb, orig_niglob, orig_relax
                    return
            except Exception:
                pass
            self.oper.use_neural = False
            self.param.relax = orig_relax

        if orig_verb > 0:
            print(f"[!] Direct solve failed. Activating Warm Alpha-Space Bracketing to Cl = {target_cl}...")

        # -------------------------------------------------------------
        # PHASE 2: WARM ALPHA-SPACE BRACKETING + GIVENCL POLISH
        # Always step in well-conditioned alpha-space across separation
        # cliffs, then polish at the bracketed Cl in givencl=True mode.
        # -------------------------------------------------------------
        if saved_state is not None:
            anc_a, anc_cl, anc_U, anc_turb, anc_Xt = saved_state
            self.glob.U, self.vsol.turb, self.vsol.Xt = anc_U.copy(), anc_turb.copy(), anc_Xt.copy()
            self._nn_init_applied = False
            if self._bracket_and_polish_cl(target_cl, anc_a, anc_cl, orig_niglob, orig_relax, leap_hint=alpha_guess):
                self.oper.use_neural = False
                self.param.verb, self.param.niglob, self.param.relax = orig_verb, orig_niglob, orig_relax
                return

        anchor_ok = False
        if alpha_seed < -3.0:
            anchor_seeds = [-6.0, -5.0, 0.001, -2.0, 2.0, 4.0]
        else:
            anchor_seeds = [0.001, 2.0, -2.0, 4.0, -4.0]
        nn_modes = (False, True) if in_nn else (False,)
        for use_nn in nn_modes:
            for seed in anchor_seeds:
                self.oper.viscous = True
                self.oper.givencl = False
                self.oper.alpha = 0.001 if abs(seed) < 1e-5 else seed
                self.oper.initbl = True
                self.oper.use_neural = use_nn
                self.param.niglob = max(orig_niglob, 80)
                self.param.relax = orig_relax if not use_nn else 0.5
                try:
                    solve_viscous(self)
                    if self.glob.conv:
                        anchor_ok = True
                        break
                except Exception:
                    pass
            if anchor_ok:
                break
        self.oper.use_neural = False

        if anchor_ok:
            if self._bracket_and_polish_cl(target_cl, self.oper.alpha, self.post.cl, orig_niglob, orig_relax, leap_hint=alpha_guess):
                self.oper.use_neural = False
                self.param.verb, self.param.niglob, self.param.relax = orig_verb, orig_niglob, orig_relax
                return

        # -------------------------------------------------------------
        # PHASE 3: Pure AeroMoE_Net Surrogate Fallback (when physics exhausted)
        # -------------------------------------------------------------
        if self._apply_pure_neural_cl_fallback(target_cl):
            if orig_verb > 0:
                print(f"[+] Deployed AeroMoE_Net Fallback for Cl = {target_cl} (alpha={self.oper.alpha:.3f} deg).")
        elif orig_verb > 0:
            print("[!] Fatal: Could not establish base or fallback solution for Cl continuation.")
        self.oper.use_neural = False
        self.param.verb, self.param.niglob, self.param.relax = orig_verb, orig_niglob, orig_relax
        # self.param.verb, self.param.niglob, self.param.relax = orig_verb, orig_niglob, orig_relax


    def _leap_alpha_cliff(
        self,
        current_val: float,
        target_val: float,
        orig_niglob: int,
        orig_relax: float,
    ) -> Optional[float]:
        """Try hopping across a stall bifurcation onto an equilibrium branch beyond current_val."""
        from .neural_init import is_neural_domain
        from .viscous import solve_viscous

        direction = 1.0 if target_val > current_val else -1.0
        dist = abs(target_val - current_val)
        max_leap = max(dist + 1.5, 2.5)
        candidates = []
        for off in (0.75, 1.0, 1.25, 1.5, 2.0, 2.5):
            snapped = round((current_val + direction * off) * 4.0) / 4.0
            delta = (snapped - current_val) * direction
            if 0.6 <= delta <= max_leap and abs(snapped) <= 25.0:
                candidates.append(float(snapped))
        candidates = list(dict.fromkeys(candidates))[:5]

        leap_niglob = max(orig_niglob, 120)
        in_nn = is_neural_domain(self.oper.Re, self.oper.Ma)
        saved_verb = self.param.verb
        has_warm = (
            self.glob.U.ndim == 2
            and self.wake.N > 0
            and self.glob.U.shape[1] == (self.foil.N + self.wake.N)
        )
        warm_ckpt = self._snapshot_viscous_state() if has_warm else None
        self.param.verb = 0
        try:
            nn_modes = (True, False) if in_nn else (False,)
            for use_nn in nn_modes:
                for leap_a in candidates:
                    test_a = 0.001 if abs(leap_a) < 1e-4 else leap_a
                    # For pure IBL leaps try warm continuation across the cliff before cold init
                    init_modes = (False, True) if ((not use_nn) and warm_ckpt is not None) else (True,)
                    for initbl in init_modes:
                        if (not initbl) and warm_ckpt is not None:
                            self._restore_viscous_state(warm_ckpt)
                        self.oper.givencl = False
                        self.oper.alpha = test_a
                        self.oper.initbl = initbl
                        self.oper.redowake = True
                        self.oper.use_neural = use_nn
                        self.param.niglob = leap_niglob
                        self.param.relax = 0.7 if use_nn else orig_relax
                        try:
                            solve_viscous(self)
                        except Exception:
                            self.glob.conv = False
                        self.oper.use_neural = False
                        if self.glob.conv:
                            return float(test_a)
        finally:
            self.param.verb = saved_verb
            self.oper.use_neural = False
        return None

    def _run_continuation_loop(
        self, current_val, target_val, step, min_step, max_step, mode="alpha"
    ):
        """Optimized physics checkpoint loop without redundant re-solves, with Secant Predictor."""
        import time
        from .viscous import solve_viscous
        from .utils import vprint

        orig_niglob, orig_relax = self.param.niglob, self.param.relax
        self.fail_count = 0

        # Establish Checkpoint
        best_ckpt = self._snapshot_viscous_state()
        best_U = best_ckpt[0]
        best_alpha = best_ckpt[3]

        prev_U = None
        prev_val = None
        prev_alpha = None
        
        prev_prev_U = None
        prev_prev_val = None
        prev_prev_alpha = None

        _loop_start = time.time()
        _MAX_LOOP_TIME = 45.0
        _MAX_ITERS = 120
        _loop_iter = 0
        _wall_hits = 0
        _total_fails = 0
        _cliff_leaps = 0
        _last_wall_val = current_val

        while abs(current_val - target_val) > 1e-4:
            _loop_iter += 1
            if _loop_iter > _MAX_ITERS:
                vprint(
                    self.param.verb,
                    1,
                    f"[!] Continuation: max iterations ({_MAX_ITERS}) reached at {current_val:.4f}, target={target_val:.4f}.",
                )
                break
            if (time.time() - _loop_start) > _MAX_LOOP_TIME:
                vprint(
                    self.param.verb,
                    1,
                    f"[!] Continuation: wall-clock limit ({_MAX_LOOP_TIME:.0f}s) reached at {current_val:.4f}, target={target_val:.4f}.",
                )
                break
            if abs(target_val - current_val) < abs(step):
                step = target_val - current_val
            next_val = current_val + step

            if mode == "alpha":
                self.oper.alpha = next_val
            else:
                self.oper.cltgt = next_val

            self.oper.initbl, self.oper.redowake = False, True

            if abs(step) < 0.2:
                self.param.niglob, self.param.relax = max(150, orig_niglob), 0.4
            else:
                self.param.niglob, self.param.relax = orig_niglob, orig_relax

            # --- HIGHER-ORDER PREDICTOR (LINEAR / QUADRATIC EXTRAPOLATION) ---
            if self.fail_count == 0 and prev_U is not None and abs(current_val - prev_val) > 1e-6:
                if prev_prev_U is not None and abs(prev_val - prev_prev_val) > 1e-6:
                    # Quadratic Lagrangian Extrapolation
                    x0, x1, x2 = prev_prev_val, prev_val, current_val
                    y0, y1, y2 = prev_prev_U, prev_U, best_U
                    x3 = next_val

                    L0 = ((x3 - x1) * (x3 - x2)) / ((x0 - x1) * (x0 - x2))
                    L1 = ((x3 - x0) * (x3 - x2)) / ((x1 - x0) * (x1 - x2))
                    L2 = ((x3 - x0) * (x3 - x1)) / ((x2 - x0) * (x2 - x1))

                    U_guess = L0 * y0 + L1 * y1 + L2 * y2
                    
                    if mode == "cl" and prev_prev_alpha is not None:
                        a0, a1, a2 = prev_prev_alpha, prev_alpha, best_alpha
                        self.oper.alpha = L0 * a0 + L1 * a1 + L2 * a2
                else:
                    # Fallback to Linear Extrapolation
                    extrap_factor = (next_val - current_val) / (current_val - prev_val)
                    U_guess = best_U + (best_U - prev_U) * extrap_factor
                    
                    if mode == "cl" and prev_alpha is not None:
                        self.oper.alpha = best_alpha + (best_alpha - prev_alpha) * extrap_factor

                # Apply physical guardrails to extrapolated U
                U_guess[0, :] = np.maximum(U_guess[0, :], 1e-6)  # Theta must be positive
                U_guess[1, :] = np.maximum(U_guess[1, :], 1.05 * U_guess[0, :])  # H > 1.05
                U_guess[2, :] = np.maximum(U_guess[2, :], 1e-5)  # CT must be positive

                self.glob.U = U_guess
            else:
                self.glob.U = best_U.copy()
                if mode == "cl":
                    self.oper.alpha = best_alpha

            try:
                solve_viscous(self)
            except:
                self.glob.conv = False

            if self.glob.conv:
                # Detect large displacement jump (stall cliff) so we don't extrapolate across it
                cliff_jump = float(np.max(np.abs(self.glob.U[1, :] - best_U[1, :]))) > 0.03
                if cliff_jump:
                    prev_prev_val = prev_val = None
                    prev_prev_U = prev_U = None
                    prev_prev_alpha = prev_alpha = None
                else:
                    # SUCCESS: Advance checkpoint and expand step
                    prev_prev_val = prev_val
                    prev_val = current_val
                    prev_prev_U = prev_U
                    prev_U = best_U.copy()
                    if mode == "cl":
                        prev_prev_alpha = prev_alpha
                        prev_alpha = best_alpha

                current_val = next_val
                best_ckpt = self._snapshot_viscous_state()
                best_U = best_ckpt[0]
                best_alpha = best_ckpt[3]
                if cliff_jump:
                    step = np.sign(step) * min(abs(step), 0.75)
                else:
                    step = np.sign(step) * min(abs(step) * 1.5, max_step)
                self.fail_count = 0  # Reset fail count on success
            else:
                # FAILED: Restore full checkpoint (including Istag/Xt/Is) and shrink step
                best_alpha = self._restore_viscous_state(best_ckpt)
                best_U = best_ckpt[0]

                if mode == "alpha":
                    self.oper.alpha = current_val
                else:
                    self.oper.cltgt = current_val
                    self.oper.alpha = best_alpha

                step *= 0.5
                
                if not hasattr(self, 'fail_count'):
                    self.fail_count = 0
                self.fail_count += 1
                
                _total_fails += 1
                if abs(current_val - _last_wall_val) < 0.35:
                    _wall_hits += 1
                else:
                    _wall_hits = 1
                    _last_wall_val = current_val

                # Fast Fail / Cliff Leap: Try leaping past a hard stall wall before deploying AeroMoE.
                at_wall = (self.fail_count >= 4 and abs(step) < 0.25) or (_wall_hits >= 3 and abs(target_val - current_val) > 1.0)
                if (self.fail_count >= 4 and abs(step) < 0.25) or (_wall_hits >= 5 and abs(target_val - current_val) > 1.0) or (_total_fails >= 6 and abs(target_val - current_val) > 1.0):
                    if mode == "alpha" and at_wall and _cliff_leaps == 0 and abs(target_val - current_val) > 0.05:
                        _cliff_leaps += 1
                        leap_a = self._leap_alpha_cliff(current_val, target_val, orig_niglob, orig_relax)
                        if leap_a is not None:
                            current_val = leap_a
                            best_ckpt = self._snapshot_viscous_state()
                            best_U = best_ckpt[0]
                            best_alpha = best_ckpt[3]
                            prev_U = prev_val = prev_prev_U = prev_prev_val = None
                            prev_alpha = prev_prev_alpha = None
                            _wall_hits = 0
                            _total_fails = 0
                            _last_wall_val = current_val
                            self.fail_count = 0
                            step = (1.0 if target_val > current_val else -1.0) * min(0.5, abs(target_val - current_val))
                            continue
                    if mode == "alpha" and self._apply_pure_neural_fallback(target_val):
                        if at_wall and hasattr(self, "_exhausted_cliff_dirs"):
                            ckey = (
                                round(float(self.oper.Re), 1),
                                round(float(self.oper.Ma), 4),
                                round(float(self.param.ncrit), 3),
                                round(float(self.param.xtr_upper), 4),
                                round(float(self.param.xtr_lower), 4),
                                1 if target_val >= 0.0 else -1,
                            )
                            self._exhausted_cliff_dirs[ckey] = float(current_val)
                        if self.param.verb > 0:
                            print(f"[!] Bisection stalled at {current_val:.2f} deg. Deploying AeroMoE_Net Fallback for {target_val} deg.")
                        current_val = target_val
                    break

                if abs(step) < min_step:
                    # End of the line.
                    # If we have a bounding state, apply Interpolation/Extrapolation Correction Method.
                    # ONLY apply if the distance to target is microscopic (prevent unphysical extrapolation explosions)
                    interp_applied = False
                    if (
                        prev_U is not None
                        and prev_val is not None
                        and abs(current_val - prev_val) > 1e-6
                        and abs(target_val - current_val) < 0.05
                    ):
                        if self.param.verb > 0:
                            print(
                                f"[+] Applying interpolation correction for mathematically singular point at {target_val} deg"
                            )

                        interp_factor = (target_val - current_val) / (
                            prev_val - current_val
                        )
                        self.glob.U = best_U + (prev_U - best_U) * interp_factor

                        if mode == "alpha":
                            self.oper.alpha = target_val
                        else:
                            self.post.cl = target_val

                        self.glob.conv = True
                        from .postprocess import calc_force, get_distributions

                        calc_force(self)
                        get_distributions(self)
                        current_val = target_val
                        interp_applied = True

                    if not interp_applied or abs(current_val - target_val) > 1e-3:
                        # Force failure of the 'anchor' convergence state to trigger fallback
                        self.glob.conv = False

                        # Try one final viscous solve at target.
                        self.oper.alpha = (
                            target_val if mode == "alpha" else self.oper.alpha
                        )
                        self.oper.cltgt = (
                            target_val if mode == "cl" else self.oper.cltgt
                        )
                        self.oper.initbl = True
                        try:
                            solve_viscous(self)
                        except:
                            pass

                        if (
                            not self.glob.conv
                            or abs(
                                (self.oper.alpha if mode == "alpha" else self.post.cl)
                                - target_val
                            )
                            > 1e-3
                        ):
                            if mode == "alpha" and self._apply_pure_neural_fallback(
                                target_val
                            ):
                                if self.param.verb > 0:
                                    print(
                                        f"[+] Deployed Pure Neural Fallback for mathematically intractable point at {target_val} deg"
                                    )
                                current_val = target_val
                    break

        self.param.niglob, self.param.relax = orig_niglob, orig_relax
        return current_val

    def geom_flap(self, xzhinge: np.ndarray, eta: float):
        self.geom.xzhinge = xzhinge
        mgeom_flap(self, xzhinge, eta)

    def geom_addcamber(self, zcamb: np.ndarray):
        mgeom_addcamber(self, zcamb)

    def geom_derotate(self):
        mgeom_derotate(self)

    def run_alpha_sweep(
        self,
        alpha_seq,
        *,
        verify: bool = True,
        max_interp_iters: int = 30,
        verbose: bool = True,
    ):
        """Two-pass parametric alpha sweep with neighbor interpolation for failed points.

        Pass 1: Solve each alpha normally.  Failures are marked "pending" — the sweep
                continues rather than stopping.
        Pass 2: For each pending point, collect up to 3 converged neighbors on each side
                and fit a cubic spline.  Optionally verify with a short Newton solve.

        Parameters
        ----------
        alpha_seq       : iterable of alpha values (degrees)
        verify          : if True, warm-start Newton (max_interp_iters) from spline state
        max_interp_iters: Newton iteration budget for physics verification
        verbose         : print pass-1/pass-2 progress

        Returns
        -------
        results : list of dicts, one per alpha, with keys:
            alpha, cl, cd, cm, cdp, cdf, xtr_upper, xtr_lower,
            conv (bool), source ('physics'|'interpolated'|'neural'|'failed')
        """
        from .viscous import solve_viscous
        from .postprocess import calc_force, get_distributions
        import copy

        alpha_list = list(alpha_seq)
        n = len(alpha_list)

        # ── Pass 1: forward solve ──────────────────────────────────────────────
        # cache[i] = dict with result + solver state, or None if failed
        cache = [None] * n

        if verbose:
            print(f"\n{'='*72}")
            print(f"  PASS 1 / 2  —  Solving {n} points in alpha sweep")
            print(f"{'='*72}")

        prev_physics = False
        for i, alpha in enumerate(alpha_list):
            self.oper.alpha  = float(alpha)
            self.oper.givencl = False
            self.oper.initbl  = (i == 0) or (not prev_physics)
            self.oper.redowake = prev_physics

            try:
                self.solve(smart_step=True)
            except Exception:
                self.glob.conv = False

            prev_physics = bool(self.glob.conv and not getattr(self.post, "is_neural_result", False))

            if self.glob.conv:
                entry = {
                    "alpha":     float(alpha),
                    "cl":        self.post.cl,
                    "cd":        self.post.cd,
                    "cm":        self.post.cm,
                    "cdp":       self.post.cdp,
                    "cdf":       self.post.cdf,
                    "xtr_upper": getattr(self.post, "xtr_upper", self.vsol.Xt[1, 1] if hasattr(self, 'vsol') and hasattr(self.vsol, 'Xt') else 1.0),
                    "xtr_lower": getattr(self.post, "xtr_lower", self.vsol.Xt[0, 1] if hasattr(self, 'vsol') and hasattr(self.vsol, 'Xt') else 1.0),
                    "conv":      True,
                    "source":    "neural" if getattr(self.post, "is_neural_result", False)
                                          else "physics",
                    # Save full BL state for neighbour interpolation
                    "_U":        self.glob.U.copy()    if self.glob.U.ndim == 2 else None,
                    "_turb":     self.vsol.turb.copy() if hasattr(self.vsol, "turb") else None,
                    "_alpha_act": self.oper.alpha,
                }
                cache[i] = entry
                if verbose:
                    src = "*" if entry["source"] == "neural" else " "
                    print(f"  {src} [{i+1:3d}/{n}]  Alpha={alpha:8.3f} deg  Cl={entry['cl']:8.4f}"
                          f"  Cd={entry['cd']:.5f}  src={entry['source']}")
            else:
                if verbose:
                    print(f"  ! [{i+1:3d}/{n}]  Alpha={alpha:8.3f} deg  → FAILED (pending interpolation)")

        # ── Pass 2: neighbour interpolation for failed points ─────────────────
        pending = [i for i in range(n) if cache[i] is None]
        if pending and verbose:
            print(f"\n{'='*72}")
            print(f"  PASS 2 / 2  —  Filling {len(pending)} failed points via neighbour interpolation")
            print(f"{'='*72}")

        for i in pending:
            alpha_tgt = alpha_list[i]
            interp_result = self._interp_from_neighbors(
                i, alpha_list, cache,
                verify=verify,
                max_interp_iters=max_interp_iters,
            )
            if interp_result is not None:
                cache[i] = interp_result
                if verbose:
                    src = interp_result["source"]
                    print(f"  + [{i+1:3d}/{n}]  Alpha={alpha_tgt:8.3f} deg  Cl={interp_result['cl']:8.4f}"
                          f"  Cd={interp_result['cd']:.5f}  src={src}")
            else:
                # Last resort: neural surrogate
                fell_back = self._apply_pure_neural_fallback(alpha_tgt)
                if fell_back:
                    cache[i] = {
                        "alpha":     alpha_tgt,
                        "cl":        self.post.cl,
                        "cd":        self.post.cd,
                        "cm":        self.post.cm,
                        "cdp":       self.post.cdp,
                        "cdf":       self.post.cdf,
                        "xtr_upper": getattr(self.post, "xtr_upper", 1.0),
                        "xtr_lower": getattr(self.post, "xtr_lower", 1.0),
                        "conv":      True,
                        "source":    "neural",
                        "_U": None, "_turb": None, "_alpha_act": alpha_tgt,
                    }
                    if verbose:
                        print(f"  ~ [{i+1:3d}/{n}]  Alpha={alpha_tgt:8.3f} deg  Cl={self.post.cl:8.4f}"
                              f"  → neural fallback")
                else:
                    cache[i] = {
                        "alpha": alpha_tgt, "cl": 0.0, "cd": 0.0, "cm": 0.0,
                        "cdp": 0.0, "cdf": 0.0, "xtr_upper": 1.0, "xtr_lower": 1.0,
                        "conv": False, "source": "failed",
                        "_U": None, "_turb": None, "_alpha_act": alpha_tgt,
                    }
                    if verbose:
                        print(f"  x [{i+1:3d}/{n}]  Alpha={alpha_tgt:8.3f} deg  → FAILED")

        return cache

    def _interp_from_neighbors(
        self,
        idx: int,
        alpha_list: list,
        cache: list,
        *,
        verify: bool = True,
        max_interp_iters: int = 30,
        n_neighbors: int = 3,
    ):
        """Cubic spline interpolation of aerodynamic quantities and BL state from neighbours.

        Parameters
        ----------
        idx            : index of the failed point in alpha_list / cache
        alpha_list     : full list of alpha values
        cache          : full cache list (None where not yet converged)
        verify         : warm-start Newton after interpolation to verify physics
        max_interp_iters: Newton budget for verification
        n_neighbors    : number of converged points to collect on each side (default 3)

        Returns
        -------
        dict or None if not enough neighbours
        """
        from scipy.interpolate import CubicSpline, interp1d
        from .viscous import solve_viscous

        alpha_tgt = float(alpha_list[idx])

        # ── Collect converged neighbours ───────────────────────────────────────
        left_ok  = [(j, cache[j]) for j in range(idx-1, -1, -1)   if cache[j] is not None and cache[j]["conv"]]
        right_ok = [(j, cache[j]) for j in range(idx+1, len(cache)) if cache[j] is not None and cache[j]["conv"]]

        left_ok  = left_ok[:n_neighbors]   # closest first
        right_ok = right_ok[:n_neighbors]

        # Need at least 2 total data points; prefer ≥2 on each side for cubic spline
        all_ok = sorted(left_ok + right_ok, key=lambda x: x[0])
        if len(all_ok) < 2:
            return None   # not enough data

        # ── Build spline over scalar aerodynamic outputs ───────────────────────
        a_pts  = np.array([cache[j]["alpha"]     for j, _ in all_ok])
        cl_pts = np.array([cache[j]["cl"]        for j, _ in all_ok])
        cd_pts = np.array([cache[j]["cd"]        for j, _ in all_ok])
        cm_pts = np.array([cache[j]["cm"]        for j, _ in all_ok])
        cdp_pts = np.array([cache[j]["cdp"]      for j, _ in all_ok])
        cdf_pts = np.array([cache[j]["cdf"]      for j, _ in all_ok])
        xtu_pts = np.array([cache[j]["xtr_upper"] for j, _ in all_ok])
        xtl_pts = np.array([cache[j]["xtr_lower"] for j, _ in all_ok])

        # Use CubicSpline when ≥4 points, linear otherwise
        kind = "cubic" if len(a_pts) >= 4 else "linear"
        interp_kw = dict(kind=kind, fill_value="extrapolate", bounds_error=False)

        def _spl(pts):
            return float(interp1d(a_pts, pts, **interp_kw)(alpha_tgt))

        cl_est  = _spl(cl_pts)
        cd_est  = max(_spl(cd_pts),  1e-6)
        cm_est  = _spl(cm_pts)
        cdp_est = max(_spl(cdp_pts), 0.0)
        cdf_est = max(_spl(cdf_pts), 0.0)
        xtu_est = float(np.clip(_spl(xtu_pts), 0.0, 1.0))
        xtl_est = float(np.clip(_spl(xtl_pts), 0.0, 1.0))

        # ── Interpolate BL state vector U ──────────────────────────────────────
        # Only possible if all neighbours stored their U arrays
        U_candidates = [(j, c) for j, c in all_ok if c["_U"] is not None]
        U_interp = None
        turb_interp = None

        if len(U_candidates) >= 2:
            try:
                a_u  = np.array([c["alpha"] for _, c in U_candidates])
                Nsys = U_candidates[0][1]["_U"].shape[1]
                U_stack = np.stack([c["_U"] for _, c in U_candidates], axis=0)  # (m, 4, Nsys)

                # Interpolate row by row for each of the 4 BL variables
                U_interp = np.zeros((4, Nsys))
                for row in range(4):
                    row_data = U_stack[:, row, :]   # (m, Nsys)
                    for j in range(Nsys):
                        col_pts = row_data[:, j]
                        U_interp[row, j] = float(
                            interp1d(a_u, col_pts, kind="linear",
                                     fill_value="extrapolate", bounds_error=False)(alpha_tgt)
                        )

                # Physical guardrails
                U_interp[0, :] = np.maximum(U_interp[0, :], 1e-8)            # theta > 0
                U_interp[1, :] = np.maximum(U_interp[1, :], 1.05 * U_interp[0, :])  # H > 1.05
                U_interp[2, :] = np.maximum(U_interp[2, :], 1e-5)            # CT > 0
                U_interp[3, :] = np.where(np.abs(U_interp[3, :]) < 1e-10,
                                          1e-10, U_interp[3, :])             # ue nonzero

                # Turb: nearest-neighbour in alpha
                nearest_idx = np.argmin(np.abs(a_u - alpha_tgt))
                turb_interp = U_candidates[nearest_idx][1]["_turb"]
            except Exception:
                U_interp = None

        # ── Optional physics verification via warm-start Newton ────────────────
        if verify and U_interp is not None:
            # Inject interpolated state
            self.oper.alpha   = alpha_tgt
            self.oper.givencl = False
            self.oper.initbl  = False
            self.oper.redowake = True
            self.glob.U       = U_interp.copy()
            if turb_interp is not None:
                self.vsol.turb = turb_interp.copy()

            saved_niglob = self.param.niglob
            saved_relax  = self.param.relax
            self.param.niglob = max_interp_iters
            self.param.relax  = 0.6

            try:
                from .viscous import solve_viscous
                solve_viscous(self)
            except Exception:
                self.glob.conv = False

            self.param.niglob = saved_niglob
            self.param.relax  = saved_relax

            if self.glob.conv:
                return {
                    "alpha":     alpha_tgt,
                    "cl":        self.post.cl,
                    "cd":        self.post.cd,
                    "cm":        self.post.cm,
                    "cdp":       self.post.cdp,
                    "cdf":       self.post.cdf,
                    "xtr_upper": getattr(self.post, "xtr_upper", self.vsol.Xt[1, 1] if hasattr(self, 'vsol') and hasattr(self.vsol, 'Xt') else 1.0),
                    "xtr_lower": getattr(self.post, "xtr_lower", self.vsol.Xt[0, 1] if hasattr(self, 'vsol') and hasattr(self.vsol, 'Xt') else 1.0),
                    "conv":      True,
                    "source":    "interpolated+physics",
                    "_U":        self.glob.U.copy(),
                    "_turb":     self.vsol.turb.copy(),
                    "_alpha_act": self.oper.alpha,
                }

        # ── Accept spline result without Newton verification ───────────────────
        return {
            "alpha":     alpha_tgt,
            "cl":        cl_est,
            "cd":        cd_est,
            "cm":        cm_est,
            "cdp":       cdp_est,
            "cdf":       cdf_est,
            "xtr_upper": xtu_est,
            "xtr_lower": xtl_est,
            "conv":      True,
            "source":    "interpolated",
            "_U":        U_interp,
            "_turb":     turb_interp,
            "_alpha_act": alpha_tgt,
        }

    def _clear_solution(self):

        self._last_conv_alpha = None
        if hasattr(self, "_exhausted_cliff_dirs") and isinstance(self._exhausted_cliff_dirs, dict):
            self._exhausted_cliff_dirs.clear()
        if hasattr(self, "_neural_geo_cache") and isinstance(self._neural_geo_cache, dict):
            self._neural_geo_cache.clear()
        if hasattr(self.oper, "_cst_cache"):
            self.oper._cst_cache = None
        self.isol, self.vsol, self.glob, self.post = Isol(), Vsol(), Glob(), Post()
        self.wake.N, self.wake.x, self.wake.s, self.wake.t = (
            0,
            np.array([]),
            np.array([]),
            np.array([]),
        )
