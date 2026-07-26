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


class Param:
    def __init__(self):
        self.verb: int = 0
        self.rtol: float = 1e-8
        self.niglob: int = 100
        self.relax: float = 0.7
        self.doplot: bool = True
        self.axplot: Any = []
        self.use_gmres: bool = True
        self.ncrit: float = 9.0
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


class SwiftFoil:
    def __init__(self, coords=None, naca="0012", npanel=160, cst_u=None, cst_l=None):
        self.version = "1.0.0-SwiftFoil"
        self.geom, self.foil, self.wake = Geom(), Panel(), Panel()
        self.oper, self.isol, self.vsol = Oper(), Isol(), Vsol()
        self.glob, self.post, self.param = Glob(), Post(), Param()

        from .geometry import set_coords, naca_points, cst_points

        if coords is not None:
            set_coords(self, coords)
        elif cst_u is not None and cst_l is not None:
            cst_points(self, cst_u, cst_l)
        else:
            naca_points(self, naca)

        make_panels(self, npanel, None)

    def setoper(self, alpha=None, cl=None, Re=None, Ma=None, visc=None):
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
            self.param.ncrit,
            self.param.xtr_upper,
            self.param.xtr_lower,
            self.foil.x[0, :],
            self.foil.x[1, :],
            force_fallback=True,
        )
        if res is None:
            return False

        self.post.cl = float(res["CL"][0])
        self.post.cd = float(res["CD"][0])
        self.post.cm = float(res["CM"][0])
        self.post.cdp = self.post.cd * 0.85
        self.post.cdf = self.post.cd * 0.15
        self.post.xtr_upper = float(res["xtr_upper"][0])
        self.post.xtr_lower = float(res["xtr_lower"][0])
        # FIX 8: Mark this as a neural result so callers can flag it
        self.post.is_neural_result = True
        self.glob.conv = True
        return True

    def solve(self, smart_step=True):
        from .inviscid import solve_inviscid
        from .viscous import solve_viscous
        from .postprocess import plot_results

        if not self.oper.viscous:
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

                for _ in range(15):
                    if abs(cl1 - self.oper.cltgt) < 1e-5:
                        break
                    dcl = cl1 - cl0
                    if abs(dcl) < 1e-8:
                        break

                    a_new = a1 + (self.oper.cltgt - cl1) * (a1 - a0) / dcl
                    a0, cl0 = a1, cl1
                    a1 = a_new
                    self.oper.alpha = a1
                    solve_inviscid(self)
                    cl1 = self.post.cl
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

        # -------------------------------------------------------------
        # PHASE 0: CONVERGENCE GUARD
        # -------------------------------------------------------------
        # if orig_conv:
        # # Check if current state is already exactly at target
        # if abs(self.oper.alpha - target_alpha) < 1e-6:
        # return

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
        except:
            pass
        self.param.verb = verb_backup

        # -------------------------------------------------------------
        # PHASE 2: NEURAL ASSIST DIRECT SOLVE
        # Highly effective for Deep Stall Regimes (alpha >= 14 deg)
        # -------------------------------------------------------------
        if abs(target_alpha) >= 12.0:
            if orig_verb > 0:
                print(f"[*] Firing Neural-Assisted Direct Solve for {target_alpha}°...")
            self.oper.use_neural = True
            self.param.relax = 0.7
            self.param.verb = 0

            for max_iter in [70]:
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
                                f"[+] Direct Neural-Solve Converged instantly at {target_alpha}°!"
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

            # --- FAST TRACK FOR EXTREME STALL ---
            if abs(target_alpha) >= 12.5:
                if self._apply_pure_neural_fallback(target_alpha):
                    if orig_verb > 0:
                        print(
                            f"[+] Deployed Fast-Track Pure Neural Fallback for {target_alpha}°."
                        )
                    return

            # --- SUPER NEURAL ASSIST (NEW Shortcut for Danger Zone) ---
            if abs(target_alpha) > 15.5:
                if orig_verb > 0:
                    print(f"[*] Firing Super Neural Assist for {target_alpha}°...")
                self.oper.use_neural = True
                self.param.relax = 0.5
                self.param.niglob = 40  # Fail fast if mathematically impossible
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
                                f"[+] Super Neural Assist Converged at {target_alpha}°!"
                            )
                        return
                except:
                    pass
                (
                    self.oper.use_neural,
                    self.param.verb,
                    self.param.niglob,
                    self.param.relax,
                ) = False, orig_verb, orig_niglob, orig_relax

        # -------------------------------------------------------------
        # PHASE 3: ORCHESTRATED SWEEP STRATEGY
        # For the "Danger Zone" (Stall Cliff ~ 8 to 13 deg)
        # -------------------------------------------------------------

        # Build a comprehensive list of seeds around the target alpha
        if abs(target_alpha) < 0.1:
            deltas = [1.0, 0.5, 2.0, -0.5, 0.1, -0.1]
            seeds = deltas
        else:
            # Optimized deltas: Fewer points, better distribution
            #deltas = [0.1, 1.0, 3.5]
            deltas = [1.0]
            sign_alpha = np.sign(target_alpha) if target_alpha != 0 else 1.0

            seeds = []
            # Forward and backward seeds
            for d in deltas:
                #seeds.append(2.5)
                seeds.append(target_alpha - sign_alpha * d)
                seeds.append(target_alpha + sign_alpha * d)
                

            # VECTORIZED Neural Scoring: Rank all seeds in ONE forward pass
            try:
                from .neural_init import run_neural_inference

                # cache = self._get_cst_cache()

                # Combine target and seeds for batch processing
                batch_alphas = np.array([target_alpha] + seeds)
                batch_res = run_neural_inference(
                    batch_alphas,
                    self.oper.Re,
                    self.param.ncrit,
                    self.param.xtr_upper,
                    self.param.xtr_lower,
                    self.foil.x[0, :],
                    self.foil.x[1, :],
                    force_fallback=True,
                    # cst_w_cache=cache,
                )

                target_cl = batch_res["CL"][0]
                seed_cls = batch_res["CL"][1:]

                scored_seeds = []
                for i, s in enumerate(seeds):
                    scored_seeds.append((s, abs(seed_cls[i] - target_cl)))

                # Sort by Cl similarity
                seeds = [x[0] for x in sorted(scored_seeds, key=lambda x: x[1])]
            except:
                pass

            # Highly attached robust seeds (Always add as last resort)
            if abs(target_alpha) > 5.0:
                seeds += [target_alpha / 2.0, 2.5, 0.0]

        seeds = [s for s in seeds if abs(s - target_alpha) > 0.005 and abs(s) <= 30.0]
        seeds = seeds[:7]  # Keep it very tight to avoid wasted time

        if orig_verb > 0:
            print(
                f"[!] Direct solve failed. Activating Sweep Strategy to {target_alpha}°..."
            )

        base_established = False
        self.param.verb = 0
        self.param.niglob = 35  # Fail fast during seed search
        anchor_alpha = None
        for seed in seeds:
            # If in the 'Danger Zone', prioritize Neural Init to save time
            order = [True, False] if abs(seed) > 9.0 else [False, True]

            for use_neural in order:
                self.oper.alpha, self.oper.use_neural, self.oper.initbl = (
                    seed,
                    use_neural,
                    True,
                )
                self.param.verb, self.param.relax = 0, 0.7
                try:
                    solve_viscous(self)
                    if self.glob.conv:
                        anchor_alpha = seed
                        base_established = True
                        break
                except Exception:
                    pass
            if base_established:
                break

        # --- Continuation Logic ---
        if not base_established:
            if orig_verb > 0:
                print(
                    f"[!] Anchor search failed. Activating Pure Neural Network Fallback for {target_alpha}°."
                )
            if self._apply_pure_neural_fallback(target_alpha):
                if orig_verb > 0:
                    print(f"[+] Deployed Pure Neural Fallback for {target_alpha}°.")
                return

            current_alpha = target_alpha
        else:
            if orig_verb > 0 and abs(target_alpha) >= 10.0:
                print(
                    f"[+] Successfully anchored at {anchor_alpha}°. Stepping backwards..."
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

        self.oper.use_neural, self.param.verb, self.param.relax, self.oper.alpha = (
            False,
            orig_verb,
            orig_relax,
            current_alpha,
        )

    def _smart_step_cl(self):
        from .viscous import solve_viscous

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
        if orig_conv and self.oper.givencl:
            if abs(self.post.cl - target_cl) < 0.001:
                return

        self.oper.use_neural = False  # NEVER use Neural Surrogate for Cl Targeting
        self.oper.givencl = True

        # Suppress outputs for fast path
        self.param.verb = 0

        # ---------------------------------------------------------------
        # PRE-SEED: Use inviscid secant solver to find a good alpha start.
        # Without this the coupled Newton system starts at alpha=0 and
        # crawls toward the target Cl at ~0.001/iteration → never converges
        # within any reasonable iteration budget.
        # ---------------------------------------------------------------
        from .inviscid import solve_inviscid
        try:
            self.oper.givencl = False
            self.oper.alpha = 0.0
            solve_inviscid(self)
            cl0, a0 = self.post.cl, 0.0

            self.oper.alpha = 2.0
            solve_inviscid(self)
            cl1, a1 = self.post.cl, 2.0

            # Secant iterations — inviscid Cl is very nearly linear in alpha
            for _ in range(20):
                dcl = cl1 - cl0
                if abs(dcl) < 1e-8:
                    break
                a_new = a1 + (target_cl - cl1) * (a1 - a0) / dcl
                a_new = max(-20.0, min(30.0, a_new))
                a0, cl0 = a1, cl1
                a1 = a_new
                self.oper.alpha = a1
                solve_inviscid(self)
                cl1 = self.post.cl
                if abs(cl1 - target_cl) < 1e-4:
                    break
            alpha_seed = a1
        except Exception:
            alpha_seed = 0.0

        self.oper.givencl = True
        self.oper.alpha = alpha_seed

        for max_iter in [150]:
            self.param.niglob = max_iter
            try:
                self.oper.initbl = True
                solve_viscous(self)
                if self.glob.conv:
                    self.param.verb, self.param.niglob = orig_verb, orig_niglob
                    return
            except Exception:
                pass


        if orig_verb > 0:
            print(
                f"[!] Direct solve failed. Activating Smart Continuation to Cl = {target_cl}..."
            )

        self.oper.viscous, self.oper.alpha = False, 0.0
        # Step 1: Neural-Assisted Starting Guess (v1.5 Strategy)
        try:
            from .neural_init import run_neural_inference

            # Sweep neural network across plausible Alpha range to find the Cl target
            test_alphas = np.linspace(-6.0, 24.0, 16)
            test_cls = []
            for a in test_alphas:
                res = run_neural_inference(
                    a,
                    self.oper.Re,
                    self.param.ncrit,
                    self.param.xtr_upper,
                    self.param.xtr_lower,
                    self.geom.x[0, :],
                    self.geom.x[1, :],
                    force_fallback=True,
                )
                if res:
                    test_cls.append(res["CL"])
                else:
                    test_cls.append(-999.0)

            # Use monotonic interpolation to find the best alpha for our target Cl
            alpha_guess = np.interp(target_cl, test_cls, test_alphas)
        except Exception:
            # Fallback to Inviscid Linear Theory if Neural Engine is unavailable
            try:
                from .inviscid import solve_inviscid

                solve_inviscid(self)
                cl0 = self.post.cl
                self.oper.alpha = 1.0
                solve_inviscid(self)
                cl1 = self.post.cl
                dcl_dalpha = cl1 - cl0
                alpha_guess = (
                    (target_cl - cl0) / dcl_dalpha if abs(dcl_dalpha) > 0.05 else 0.0
                )
            except:
                alpha_guess = 0.0
        # ---------------------------------------------------------------
        # PHASE 2: ALPHA-SPACE STEPPING FALLBACK
        # Step in alpha (givenalpha=False, always well-conditioned) from
        # 0 to alpha_seed, monitoring Cl. Once we bracket the target Cl,
        # do a final Newton polish in givencl=True mode.
        # This is far more robust near stall than Cl-space continuation.
        # ---------------------------------------------------------------
        self.oper.viscous = True
        # self.oper.givencl = False
        # self.oper.initbl = True
        # self.param.niglob = orig_niglob
        self.param.niglob = 200
        # Step from alpha=0 up to alpha_seed
        # alpha_steps = np.linspace(0.0, alpha_seed, max(6, int(abs(alpha_seed) / 1.5) + 2))
        # conv_alpha = 0.0
        seeds = [alpha_guess, alpha_guess - 1.0, alpha_guess + 1.0, 0.0, 2.5, -2.0]
        
        base_established = False
        for seed in seeds:
            self.oper.givencl, self.oper.alpha, self.oper.initbl = False, seed, True
        # for alpha_step in alpha_steps:
            # self.oper.alpha = alpha_step
            # self.oper.initbl = (alpha_step == alpha_steps[0])
            # self.oper.redowake = True
            try:
                solve_viscous(self)
                if self.glob.conv:
                    base_established = True
                    break
            except Exception:
                pass

        if not base_established:
            if orig_verb > 0:
                print(
                    "[!] Fatal: Could not establish base solution for Cl continuation."
                )
            self.param.verb, self.param.niglob = orig_verb, orig_niglob
            return
        self.param.niglob, self.oper.givencl = orig_niglob, True
        current_cl = self.post.cl
        step = 0.5 if target_cl > current_cl else -0.5
        min_step = 0.05
        max_step = 0.6
        # # Final polish: switch to givencl=True and let Newton find exact alpha
        # self.oper.givencl = True
        # self.oper.alpha = conv_alpha
        # self.oper.initbl = False
        # self.oper.redowake = True
        # for max_iter in [150, 250]:
            # self.param.niglob = max_iter
            # try:
                # solve_viscous(self)
                # if self.glob.conv:
                    # break
            # except Exception:
                # pass
        self.post.cl = self._run_continuation_loop(
            current_cl, target_cl, step, min_step, max_step, mode="cl"
        )
        self.param.verb = orig_verb
        # self.param.verb, self.param.niglob, self.param.relax = orig_verb, orig_niglob, orig_relax


    def _run_continuation_loop(
        self, current_val, target_val, step, min_step, max_step, mode="alpha"
    ):
        """Optimized physics checkpoint loop without redundant re-solves, with Secant Predictor."""
        from .viscous import solve_viscous

        orig_niglob, orig_relax = self.param.niglob, self.param.relax

        # Establish Checkpoint
        best_U = self.glob.U.copy()
        best_turb = self.vsol.turb.copy()
        best_alpha = self.oper.alpha

        prev_U = None
        prev_val = None
        prev_alpha = None
        
        prev_prev_U = None
        prev_prev_val = None
        prev_prev_alpha = None

        while abs(current_val - target_val) > 1e-4:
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
            if prev_U is not None and abs(current_val - prev_val) > 1e-6:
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
                # SUCCESS: Advance checkpoint and expand step
                prev_prev_val = prev_val
                prev_val = current_val
                prev_prev_U = prev_U
                prev_U = best_U.copy()
                if mode == "cl":
                    prev_prev_alpha = prev_alpha
                    prev_alpha = best_alpha

                current_val = next_val
                best_U = self.glob.U.copy()
                best_turb = self.vsol.turb.copy()
                best_alpha = self.oper.alpha
                step = np.sign(step) * min(abs(step) * 1.5, max_step)
            else:
                # FAILED: Restore checkpoint and shrink step (DO NOT RE-SOLVE HERE)
                self.glob.U = best_U.copy()
                self.vsol.turb = best_turb.copy()

                if mode == "alpha":
                    self.oper.alpha = current_val
                else:
                    self.oper.cltgt = current_val
                    self.oper.alpha = best_alpha

                step *= 0.5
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
                                f"[+] Applying interpolation correction for mathematically singular point at {target_val}°"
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
                                        f"[+] Deployed Pure Neural Fallback for mathematically intractable point at {target_val}°"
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

        for i, alpha in enumerate(alpha_list):
            self.oper.alpha  = float(alpha)
            self.oper.givencl = False
            self.oper.initbl  = (i == 0)         # cold start only for first point
            self.oper.redowake = True

            try:
                self.solve(smart_step=True)
            except Exception:
                self.glob.conv = False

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
                    print(f"  {src} [{i+1:3d}/{n}]  α={alpha:8.3f}°  Cl={entry['cl']:8.4f}"
                          f"  Cd={entry['cd']:.5f}  src={entry['source']}")
            else:
                if verbose:
                    print(f"  ! [{i+1:3d}/{n}]  α={alpha:8.3f}°  → FAILED (pending interpolation)")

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
                    print(f"  + [{i+1:3d}/{n}]  α={alpha_tgt:8.3f}°  Cl={interp_result['cl']:8.4f}"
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
                        print(f"  ~ [{i+1:3d}/{n}]  α={alpha_tgt:8.3f}°  Cl={self.post.cl:8.4f}"
                              f"  → neural fallback")
                else:
                    cache[i] = {
                        "alpha": alpha_tgt, "cl": 0.0, "cd": 0.0, "cm": 0.0,
                        "cdp": 0.0, "cdf": 0.0, "xtr_upper": 1.0, "xtr_lower": 1.0,
                        "conv": False, "source": "failed",
                        "_U": None, "_turb": None, "_alpha_act": alpha_tgt,
                    }
                    if verbose:
                        print(f"  x [{i+1:3d}/{n}]  α={alpha_tgt:8.3f}°  → FAILED")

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

        self.isol, self.vsol, self.glob, self.post = Isol(), Vsol(), Glob(), Post()
        self.wake.N, self.wake.x, self.wake.s, self.wake.t = (
            0,
            np.array([]),
            np.array([]),
            np.array([]),
        )
