"""
==============================================================================
FILE: viscous.py
PROJECT: SwiftFoil — High-Performance Coupled Aerodynamic Solver
DEVELOPER: Gamil Abdullah Al-Sharif & Yahya Abdullah Al-Wazer
DEPARTMENT: Mechanical Engineering, Sana'a, Yemen
CONTACT: mely104haja@gmail.com
==============================================================================
MIT License
Copyright (c) 2022-2026 Gamil Abdullah Al-Sharif & Yahya Abdullah Al-Wazir
Based on mfoil.py (v 2023-06-28) by Krzysztof J. Fidkowski (MIT License)
Reference: https://websites.umich.edu/~kfid/codes.html
==============================================================================
DESCRIPTION:
    Interactive Boundary Layer (IBL) Newton-Raphson Solver.
    Manages the coupled viscous-inviscid global system, boundary layer initialization,
    transition tracking, and sparse Jacobian assembly.
==============================================================================
"""
from __future__ import annotations
import numpy as np
from scipy import sparse
from numba import njit
from scipy.sparse.linalg import spilu, LinearOperator, gmres
from typing import TYPE_CHECKING, Tuple, List
from .utils import norm2, vprint, cosd, sind
from .inviscid import (
    build_wake,
    stagpoint_find,
    identify_surfaces,
    calc_ue_m,
    rebuild_isol,
    get_ueinv,
    get_ueinvref,
    rebuild_ue_m,
)
from .boundary_layer import (
    _get_Hk_njit,
    _get_cteq_njit,
    _get_cttr_njit,
    get_H,
    get_Hw,
    get_Hk,
    get_Hss,
    get_de,
    get_cf,
    get_cteq,
    get_cttr,
    get_Us,
    get_damp,
    get_uq,
    get_upw,
    upwind,
    get_Mach2,
    get_cfxt,
    get_cDixt,
)

if TYPE_CHECKING:
    from .core import SwiftFoil, Param

def solve_viscous(M: SwiftFoil):
    from .inviscid import solve_inviscid
    from .postprocess import calc_force, get_distributions

    # 1. Run inviscid pass
    solve_inviscid(M)

    # NEW: Stratford's Separation Predictor (Early Warning Radar)
    try:
        from .stratford import stratford_check
        M.glob.stratford_sep, M.glob.stratford_x = stratford_check(M)
    except:
        pass

    # 2. Reset solver state for viscous pass
    M.oper.viscous = True
    M.glob.conv = False
    M.post.is_neural_result = False
    M.post.solver_source = "IBL+NN" if getattr(M.oper, "use_neural", False) else "IBL"

    try:
        init_thermo(M)

        needs_full_init = M.oper.initbl or (M.glob.U.ndim != 2) or (M.wake.N == 0) or (M.glob.U.shape[1] != M.foil.N + M.wake.N)

        if needs_full_init:
            build_wake(M)
            stagpoint_find(M)
            identify_surfaces(M)
            set_wake_gap(M)
            calc_ue_m(M)
            init_boundary_layer(M)

        else:
            if M.oper.redowake:
                build_wake(M)
                set_wake_gap(M)
                calc_ue_m(M)
            init_boundary_layer(M)

        stagpoint_move(M)

        # 3. Solve non-linear system
        solve_coupled(M)

        if M.glob.conv:
            M._last_conv_alpha = float(M.oper.alpha)
            M._last_conv_cond = (float(M.oper.Re), float(M.oper.Ma), float(M.param.ncrit))
            M.post.solver_source = "IBL+NN" if getattr(M, "_nn_init_applied", False) else "IBL"
            M._nn_init_applied = False
            calc_force(M)
            get_distributions(M)
        else:
            M._nn_init_applied = False
            calc_force(M)
            get_distributions(M)

    except Exception as e:
        vprint(M.param.verb, 1, f"[!] Viscous solver initialization aborted: {e}")
        M.glob.conv = False
        try:
            calc_force(M)
            get_distributions(M)
        except:
            pass

def init_thermo(M: SwiftFoil):
    g = M.param.gam
    gmi = g - 1.0
    rhoinf = M.oper.rho
    Vinf = M.oper.Vinf
    M.param.Vinf = Vinf

    if M.oper.Re > 0.0:
        M.param.muinf = rhoinf * Vinf * M.geom.chord / M.oper.Re
    else:
        M.param.muinf = 0.0

    Minf = float(M.oper.Ma)
    if Minf < 0.0 or Minf >= 1.0:
        raise ValueError(f"Mach number {Minf} is outside valid subsonic range [0.0, 1.0).")
    M.param.Minf = Minf

    if Minf > 0.0:
        M.param.KTb = np.sqrt(1.0 - Minf**2)
        M.param.KTl = Minf**2 / (1.0 + M.param.KTb) ** 2
        M.param.H0 = (1.0 + 0.5 * gmi * Minf**2) * Vinf**2 / (gmi * Minf**2)
        Tr = 1.0 - 0.5 * Vinf**2 / M.param.H0
        finf = Tr**1.5 * (1.0 + M.param.Tsrat) / (Tr + M.param.Tsrat)
        M.param.cps = (
            2.0
            / (g * Minf**2)
            * (((1.0 + 0.5 * gmi * Minf**2) / (1.0 + 0.5 * gmi)) ** (g / gmi) - 1.0)
        )
    else:
        M.param.KTb = 1.0
        M.param.KTl = 0.0
        M.param.H0 = 0.0
        M.param.cps = 0.0
        finf = 1.0

    M.param.mu0 = M.param.muinf / finf
    M.param.rho0 = rhoinf * (1.0 + 0.5 * gmi * Minf**2) ** (1.0 / gmi)

def set_wake_gap(M: SwiftFoil):
    from .geometry import TE_info
    _, hTE, dtdx, _, _ = TE_info(M.foil.x)
    hTE = max(float(hTE), 0.0)

    wgap = np.zeros(M.wake.N, dtype=np.float64)
    if hTE > 1e-12 and M.wake.N > 0:
        # XFOIL XICALC smooth C^1 positive cubic wake gap: strictly >= 0.0
        # Prevents negative wake displacement gaps on blunt cambered trailing edges.
        flen = 2.5
        crosp = max(-0.999999, min(0.999999, float(dtdx)))
        dwdxte = crosp / np.sqrt(max(1.0 - crosp * crosp, 1e-6))
        dwdxte = max(-3.0 / flen, min(3.0 / flen, dwdxte))
        aa = 3.0 + flen * dwdxte
        bb = -2.0 - flen * dwdxte
        dx = M.isol.xi[M.foil.N:] - M.isol.xi[M.foil.N]
        zn = 1.0 - dx / (flen * hTE)
        mask = zn >= 0.0
        wgap[mask] = hTE * (aa + bb * zn[mask]) * (zn[mask] ** 2)

    M.vsol.wgap = wgap

def stagpoint_move(M: SwiftFoil, iNewton: int = 100):
    N = M.foil.N
    I = M.isol.Istag
    ue = M.glob.U[3, :]
    newpanel = False

    # Leash: Only allow moving ONE panel per iteration to prevent BL history destruction
    if ue[I[1]] < 0.0 and I[1] < N - 1:
        ue[I[1]] *= -1.0
        I[0], I[1] = I[1], I[1] + 1
        newpanel = True
    elif ue[I[0]] < 0.0 and I[0] > 0:
        ue[I[0]] *= -1.0
        I[0], I[1] = I[0] - 1, I[0]
        newpanel = True

    ues = ue[I]
    S = M.foil.s[I]
    
    # Absolute failsafe against zero division
    ues[0] = max(ues[0], 1e-12)
    ues[1] = max(ues[1], 1e-12)

    den = ues[0] + ues[1] + 1e-12
    w1 = ues[1] / den
    w2 = ues[0] / den
    M.isol.sstag = w1 * S[0] + w2 * S[1]
    M.isol.xstag = M.foil.x[:, I[0]] * w1 + M.foil.x[:, I[1]] * w2
    M.isol.sstag_ue = np.array([ues[1], -ues[0]]) * (S[1] - S[0]) / (den**2)

    M.isol.xi = np.concatenate(
        (np.abs(M.foil.s - M.isol.sstag), M.wake.s - M.isol.sstag)
    )

    if newpanel:
        M.isol.Istag = I
        for i in range(I[0] + 1):
            M.isol.sgnue[i] = -1.0
        for i in range(I[0] + 1, N):
            M.isol.sgnue[i] = 1.0
        
        from .inviscid import identify_surfaces, rebuild_ue_m
        identify_surfaces(M)
        M.glob.U[3, :] = ue
        M.glob.realloc = True
        
        # ADVANCED FIX: Reset the Boundary Layer on the new stagnation panels
        # Prevents negative thickness crashes caused by reversing flow direction
        from .viscous import thwaites_init
        nu = M.param.mu0 / M.param.rho0
        
        if M.isol.xi[I[0]] > 1e-8:
            K0 = max(ues[0] / M.isol.xi[I[0]], 1e-4)
            th, ds = thwaites_init(K0, nu)
            M.glob.U[0, I[0]], M.glob.U[1, I[0]] = th, ds
            
        if M.isol.xi[I[1]] > 1e-8:
            K1 = max(ues[1] / M.isol.xi[I[1]], 1e-4)
            th, ds = thwaites_init(K1, nu)
            M.glob.U[0, I[1]], M.glob.U[1, I[1]] = th, ds
            
        rebuild_ue_m(M)




def solve_coupled(M: SwiftFoil):
    import time

    start_time = time.time()
    nNewton = M.param.niglob
    M.glob.conv = False
    M.glob.realloc = True

    # Per-solve timeout: use param.timeout if set, otherwise default to 8s
    _timeout = M.param.timeout if M.param.timeout is not None else 8.0

    # Reset per-solve transition oscillation tracking (prevents 1-station flip-flops at extreme Re)
    M._tran_locked = [False, False]
    M._tran_reversals = [0, 0]
    M._tran_last_dir = [0, 0]

    # Limit-cycle / stagnation detection
    _prev_Rnorms: list = []
    _STAG_WINDOW = 5
    _STAG_TOL = 1e-9   # absolute change in Rnorm to declare stagnation

    # Restrict early dead-end abort strictly to Phase-1 direct solves before Phase-2 neural init
    is_p1_direct = (
        (not getattr(M.oper, "use_neural", False))
        and M.oper.initbl
        and (not M.oper.givencl)
    )
    min_Rnorm = np.inf
    non_impr_steps = 0
    steps_since_jac = 999
    prev_turb = None
    prev_Rnorm = np.inf

    from .postprocess import calc_force
    from .inviscid import get_ueinv

    for iNewton in range(nNewton):
        if (time.time() - start_time) > _timeout:
            vprint(M.param.verb, 1,
                   f"[!] Newton iteration timed out after {_timeout:.1f}s.")
            M.glob.conv = False
            break
        try:
            build_glob_sys(M)
            if M.oper.givencl:
                calc_force(M, cl_only=True)

            Rnorm = norm2(M.glob.R)
            if np.isnan(Rnorm) or np.isinf(Rnorm):
                raise ValueError("NaN/Inf in residual")

            # ── Primary convergence test ─────────────────────────────────────
            rms_res = Rnorm / np.sqrt(3.0 * max(M.glob.Nsys, 1))
            cl_ok = (not M.oper.givencl) or (abs(M.post.cl - M.oper.cltgt) < 5e-4)

            # Verify coupled inviscid-viscous ue consistency alongside BL residuals
            # so low-Re / initial-ueinv states with small R_bl cannot declare false convergence.
            ue_ok = False
            if cl_ok and (Rnorm < M.param.rtol * 50 or rms_res < 3.5e-4 or iNewton == 20):
                ueinv = get_ueinv(M)
                r_ue_vec = M.glob.U[3, :] - (ueinv + M.vsol.ue_m @ (M.glob.U[1, :] * M.glob.U[3, :]))
                r_ue_rms = norm2(r_ue_vec) / np.sqrt(max(M.glob.Nsys, 1))
                ue_ok = r_ue_rms < 5e-4 * max(M.oper.Vinf, 1e-4)

            if cl_ok and ue_ok and (Rnorm < M.param.rtol or rms_res < 1.8e-4):
                M.glob.conv = True
                break

            # ── Adaptive budget: after 20 iters on an easy case, bail early ──
            if cl_ok and ue_ok and iNewton == 20 and Rnorm < M.param.rtol * 50:
                # Already very close — give it 20 more and declare converged
                nNewton = min(nNewton, iNewton + 20)

            # ── Limit-cycle / stagnation detector ────────────────────────────
            _prev_Rnorms.append(Rnorm)
            if len(_prev_Rnorms) > _STAG_WINDOW:
                _prev_Rnorms.pop(0)
            if len(_prev_Rnorms) == _STAG_WINDOW and cl_ok:
                spread = max(_prev_Rnorms) - min(_prev_Rnorms)
                # Accept machine stagnation or physical limit-cycle near convergence
                if ue_ok and ((spread < _STAG_TOL and Rnorm < M.param.rtol * 5) or (spread < 0.008 and rms_res < 3.5e-4 and iNewton >= 25)):
                    M.glob.conv = True
                    vprint(M.param.verb, 1,
                           f"[+] Stagnation accepted: Rnorm={Rnorm:.2e} (spread={spread:.2e})")
                    break
                if is_p1_direct and iNewton >= 40 and spread < 1e-4 and Rnorm > 0.5:
                    M.glob.conv = False
                    break

            if is_p1_direct and iNewton >= 32:
                if Rnorm < min_Rnorm * 0.99:
                    min_Rnorm = Rnorm
                    non_impr_steps = 0
                else:
                    non_impr_steps += 1
                if non_impr_steps >= 18 and Rnorm > 1.0:
                    M.glob.conv = False
                    break

            turb_changed = (prev_turb is None) or (not np.array_equal(M.vsol.turb, prev_turb))
            if turb_changed:
                prev_turb = M.vsol.turb.copy()

            rebuild_jac = (
                (steps_since_jac >= 3)
                or M.glob.realloc
                or turb_changed
                or (Rnorm > 0.05)
                or (Rnorm > 0.75 * prev_Rnorm)
            )
            steps_since_jac = 0 if rebuild_jac else (steps_since_jac + 1)
            prev_Rnorm = Rnorm

            solve_glob(M, rebuild_jac)
            update_state(M)

            M.glob.realloc = False
            stagpoint_move(M, iNewton)
            update_transition(M)
        except Exception as e:
            vprint(M.param.verb, 1, f"[!] Newton iteration dynamically aborted: {e}")
            M.glob.conv = False
            break


@njit(cache=True)
def _partition_ru_njit(
    ru_row: np.ndarray,
    ru_col: np.ndarray,
    ru_data: np.ndarray,
    A_row: np.ndarray,
    A_col: np.ndarray,
    A_data: np.ndarray,
    B: np.ndarray,
) -> int:
    """Partition R_U COO entries into BL-state sparse matrix A (012) and dense coupling B (ue)."""
    n = len(ru_row)
    B.fill(0.0)
    kA = 0
    for i in range(n):
        r = ru_row[i]
        c = ru_col[i]
        val = ru_data[i]
        st = c >> 2
        v = c & 3
        if v < 3:
            A_row[kA] = r
            A_col[kA] = 3 * st + v
            A_data[kA] = val
            kA += 1
        else:
            B[r, st] += val
    return kA


@njit(cache=True)
def _solve_lu_dense_rhs_njit(
    L_indptr: np.ndarray,
    L_indices: np.ndarray,
    L_data: np.ndarray,
    U_indptr: np.ndarray,
    U_indices: np.ndarray,
    U_data: np.ndarray,
    inv_pr: np.ndarray,
    inv_pc: np.ndarray,
    RHS: np.ndarray,
    X_out: np.ndarray,
):
    """Solve L * U * P_c X = P_r RHS using CSR triangular factors across multi-column RHS."""
    m = len(inv_pr)
    ncols = RHS.shape[1]
    Y = np.empty((m, ncols), dtype=np.float64)
    for i in range(m):
        src = inv_pr[i]
        for j in range(ncols):
            Y[i, j] = RHS[src, j]
    for i in range(m):
        p0 = L_indptr[i]
        p1 = L_indptr[i + 1]
        for p in range(p0, p1):
            col = L_indices[p]
            if col < i:
                fac = L_data[p]
                for j in range(ncols):
                    Y[i, j] -= fac * Y[col, j]
            elif col == i:
                diag = L_data[p]
                if diag != 1.0:
                    invd = 1.0 / diag
                    for j in range(ncols):
                        Y[i, j] *= invd
    for i in range(m - 1, -1, -1):
        p0 = U_indptr[i]
        p1 = U_indptr[i + 1]
        diag = 1.0
        for p in range(p0, p1):
            col = U_indices[p]
            if col > i:
                fac = U_data[p]
                for j in range(ncols):
                    Y[i, j] -= fac * Y[col, j]
            elif col == i:
                diag = U_data[p]
        invd = 1.0 / diag
        for j in range(ncols):
            Y[i, j] *= invd
    for i in range(m):
        dst = inv_pc[i]
        for j in range(ncols):
            X_out[dst, j] = Y[i, j]


def _ensure_schur_buffers(M: SwiftFoil, Nsys: int, max_nnz: int):
    """Allocate or resize reusable Schur-complement work buffers on M.glob."""
    n_bl = 3 * Nsys
    if (
        getattr(M.glob, "_schur_Nsys", -1) != Nsys
        or getattr(M.glob, "_schur_max_nnz", 0) < max_nnz
    ):
        M.glob._schur_Nsys = Nsys
        M.glob._schur_max_nnz = max_nnz
        M.glob._schur_A_row = np.empty(max_nnz, dtype=np.int32)
        M.glob._schur_A_col = np.empty(max_nnz, dtype=np.int32)
        M.glob._schur_A_data = np.empty(max_nnz, dtype=np.float64)
        M.glob._schur_B = np.empty((n_bl, Nsys), dtype=np.float64, order="C")
        M.glob._schur_rhs_all = np.empty((n_bl, 1 + Nsys), dtype=np.float64, order="C")
        M.glob._schur_sol_all = np.empty((n_bl, 1 + Nsys), dtype=np.float64, order="C")
        M.glob._schur_rhs_1 = np.empty((n_bl, 1), dtype=np.float64, order="C")
        M.glob._schur_sol_1 = np.empty((n_bl, 1), dtype=np.float64, order="C")
        M.glob._schur_dU = np.empty((4, Nsys), dtype=np.float64)


def solve_glob(M: SwiftFoil, rebuild_jac: bool = True):
    Nsys = M.glob.Nsys
    docl = 1 if M.oper.givencl else 0
    n_bl = 3 * Nsys

    ue = M.glob.U[3, :].copy()
    ds = M.glob.U[1, :]
    uemax = np.max(np.abs(ue))
    ue = np.maximum(ue, 1e-10 * uemax)

    ueinv = get_ueinv(M)
    R_ue = ue - (ueinv + M.vsol.ue_m @ (ds * ue))

    cache = getattr(M.glob, "_schur_cache", None)
    if rebuild_jac or cache is None or cache[0] != Nsys or cache[1] != docl:
        if hasattr(M.glob, "R_U_coo") and M.glob.R_U_coo is not None:
            ru_row, ru_col, ru_data = M.glob.R_U_coo
        else:
            R_U_coo = M.glob.R_U.tocoo()
            ru_row, ru_col, ru_data = R_U_coo.row, R_U_coo.col, R_U_coo.data

        _ensure_schur_buffers(M, Nsys, len(ru_row))
        A_row = M.glob._schur_A_row
        A_col = M.glob._schur_A_col
        A_data = M.glob._schur_A_data
        B = M.glob._schur_B

        kA = _partition_ru_njit(ru_row, ru_col, ru_data, A_row, A_col, A_data, B)
        A_csc = sparse.coo_matrix(
            (A_data[:kA], (A_row[:kA], A_col[:kA])), shape=(n_bl, n_bl)
        ).tocsc()

        from scipy.sparse.linalg import splu

        try:
            lu_A = splu(A_csc, diag_pivot_thresh=0.05)
        except Exception:
            reg = 1e-8 * sparse.eye(n_bl, format="csc")
            lu_A = splu(A_csc + reg, diag_pivot_thresh=0.05)

        L_csr = lu_A.L.tocsr()
        U_csr = lu_A.U.tocsr()
        inv_pr = np.empty(n_bl, dtype=np.int32)
        inv_pc = np.empty(n_bl, dtype=np.int32)
        inv_pr[lu_A.perm_r] = np.arange(n_bl, dtype=np.int32)
        inv_pc[lu_A.perm_c] = np.arange(n_bl, dtype=np.int32)

        rhs_all = M.glob._schur_rhs_all
        sol_all = M.glob._schur_sol_all
        rhs_all[:, 0] = -M.glob.R
        rhs_all[:, 1:] = B

        _solve_lu_dense_rhs_njit(
            L_csr.indptr, L_csr.indices, L_csr.data,
            U_csr.indptr, U_csr.indices, U_csr.data,
            inv_pr, inv_pc, rhs_all, sol_all,
        )

        Ainv_r = sol_all[:, 0]
        Ainv_B = sol_all[:, 1:]
        Ainv_B_ds = np.ascontiguousarray(Ainv_B[1::3, :])
        C_ds = np.ascontiguousarray(-M.vsol.ue_m * ue[None, :])

        S_ue = np.ascontiguousarray(-M.vsol.ue_m * ds[None, :])
        S_ue.flat[:: Nsys + 1] += 1.0
        S_ue -= C_ds @ Ainv_B_ds

        rhs_ue = -R_ue - C_ds @ Ainv_r[1::3]
        if docl:
            _, Ru_alpha, Rcla_U = clalpha_residual(M)
            S_sys = np.zeros((Nsys + 1, Nsys + 1), dtype=np.float64)
            S_sys[:Nsys, :Nsys] = S_ue
            S_sys[:Nsys, Nsys] = Ru_alpha
            S_sys[Nsys, : M.foil.N] = Rcla_U[3 : 4 * M.foil.N : 4]
            S_sys[Nsys, Nsys] = Rcla_U[-1]
            rhs_u = np.empty(Nsys + 1, dtype=np.float64)
            rhs_u[:Nsys] = rhs_ue
            rhs_u[Nsys] = -(M.post.cl - M.oper.cltgt)
        else:
            S_sys = S_ue
            rhs_u = rhs_ue

        M.glob._schur_cache = (
            Nsys, docl,
            L_csr.indptr, L_csr.indices, L_csr.data,
            U_csr.indptr, U_csr.indices, U_csr.data,
            inv_pr, inv_pc, Ainv_B, C_ds, S_sys,
        )
    else:
        (
            _, _,
            L_ip, L_ix, L_dt,
            U_ip, U_ix, U_dt,
            inv_pr, inv_pc, Ainv_B, C_ds, S_sys,
        ) = cache
        _ensure_schur_buffers(M, Nsys, 0)
        rhs_1 = M.glob._schur_rhs_1
        sol_1 = M.glob._schur_sol_1
        rhs_1[:, 0] = -M.glob.R
        _solve_lu_dense_rhs_njit(
            L_ip, L_ix, L_dt, U_ip, U_ix, U_dt, inv_pr, inv_pc, rhs_1, sol_1
        )
        Ainv_r = sol_1[:, 0]
        rhs_ue = -R_ue - C_ds @ Ainv_r[1::3]
        if docl:
            rhs_u = np.empty(Nsys + 1, dtype=np.float64)
            rhs_u[:Nsys] = rhs_ue
            rhs_u[Nsys] = -(M.post.cl - M.oper.cltgt)
        else:
            rhs_u = rhs_ue

    try:
        sol_u = np.linalg.solve(S_sys, rhs_u)
    except np.linalg.LinAlgError:
        S_reg = S_sys.copy()
        S_reg.flat[:: S_reg.shape[0] + 1] += 1e-8
        sol_u = np.linalg.solve(S_reg, rhs_u)

    d_ue = sol_u[:Nsys]
    d_012 = Ainv_r - Ainv_B @ d_ue

    if np.any(np.isnan(d_ue)) or np.any(np.isnan(d_012)):
        raise ValueError("NaN in linear solution.")

    dU = M.glob._schur_dU
    dU[0:3, :] = np.reshape(d_012, (3, Nsys), order="F")
    dU[3, :] = d_ue
    M.glob.dU = dU.copy()
    M.glob.dalpha = float(sol_u[Nsys]) if docl else 0.0


def clalpha_residual(M: SwiftFoil) -> Tuple[float, np.ndarray, np.ndarray]:
    Nsys = M.glob.Nsys
    N = M.foil.N
    alpha = M.oper.alpha

    if M.oper.givencl:
        Rcla = M.post.cl - M.oper.cltgt
        Rcla_U = np.zeros(4 * Nsys + 1)
        Rcla_U[-1] = M.post.cl_alpha
        Rcla_U[3 : 4 * N : 4] = M.post.cl_ue

        cs = np.array([-sind(alpha), cosd(alpha)]) * np.pi / 180.0
        ueinvref = get_ueinvref(M)
        if np.any(np.isnan(ueinvref)):
            Ru_alpha = np.zeros(Nsys)
        else:
            Ru_alpha = -ueinvref @ cs
    else:
        Rcla = 0.0
        Ru_alpha = np.zeros(Nsys)
        Rcla_U = np.zeros(4 * Nsys + 1)
        Rcla_U[-1] = 1.0

    return Rcla, Ru_alpha, Rcla_U


def _kt_max_ue(param, uk_frac: float = 0.90) -> float:
    """Invert the Karman-Tsien speed law for uk <= uk_frac*sqrt(2*H0) so c^2 stays strictly positive."""
    uk_max = float(np.sqrt(2.0 * param.H0) * uk_frac)
    if float(param.Minf) <= 0.0:
        return uk_max
    KTl = float(param.KTl)
    vinf = max(float(param.Vinf), 1e-12)
    if KTl > 1e-12:
        qa = KTl * uk_max / (vinf * vinf)
        b = 1.0 - KTl
        return float(2.0 * uk_max / (b + np.sqrt(b * b + 4.0 * qa * uk_max)))
    return uk_max


def update_state(M: SwiftFoil):
    It = np.nonzero(M.vsol.turb)[0]
    I_lam = np.nonzero(~M.vsol.turb)[0]
    omega = 1.0

    for k in range(2):
        f_vals = M.glob.dU[k, :] / np.maximum(np.abs(M.glob.U[k, :]), 1e-14)
        fmin = np.min(f_vals)
        if fmin < -0.5:
            omega = min(omega, -0.5 / fmin)

    if len(It) > 0:
        u2_abs = np.abs(M.glob.U[2, It])
        d2 = M.glob.dU[2, It]
        # Prevent negative collapse using true denominator, while scaling upward growth
        # by max(|U[2]|, 0.005) so tiny post-transition Ctau cannot choke global theta/ds/Ue steps.
        fmin_ct = np.min(d2 / np.maximum(u2_abs, 1e-14))
        if fmin_ct < -0.8:
            omega = min(omega, -0.8 / fmin_ct)
        fmax_ct = np.max(np.abs(d2) / np.maximum(u2_abs, 1e-14))
        if fmax_ct > 0.4:
            omega = min(omega, 0.4 / fmax_ct)

    dumax_ue = np.max(np.abs(M.glob.dU[3, :]))
    vinf_safe = max(M.oper.Vinf, 1e-4)
    if dumax_ue > 0.25 * vinf_safe:
        omega = min(omega, 0.25 * vinf_safe / dumax_ue)

    if M.oper.givencl:
        if abs(M.glob.dalpha) > 1.5:
            omega = min(omega, 1.5 / abs(M.glob.dalpha))
    else:
        if abs(M.glob.dalpha) > 2.0:
            omega = min(omega, 2.0 / abs(M.glob.dalpha))

    # Removed unphysical 40% relative step limiters on delta* and theta.
    # In deep stall, delta* must be allowed to grow rapidly; choking omega
    # prevents the separated boundary layer from reaching its physical thickness.

    omega = min(omega, M.param.relax)

    if len(I_lam) > 0:
        # Do not let large laminar amplification changes choke (th, ds, ue, ctau) updates
        # at extreme Re; bound laminar n increment independently.
        dn_max = np.max(np.abs(M.glob.dU[2, I_lam]))
        om_n = min(omega, 2.5 / dn_max) if dn_max > 2.5 else omega
        M.glob.U[0, :] += omega * M.glob.dU[0, :]
        M.glob.U[1, :] += omega * M.glob.dU[1, :]
        M.glob.U[3, :] += omega * M.glob.dU[3, :]
        if len(It) > 0:
            M.glob.U[2, It] += omega * M.glob.dU[2, It]
        M.glob.U[2, I_lam] += om_n * M.glob.dU[2, I_lam]
    else:
        M.glob.U += omega * M.glob.dU
    M.oper.alpha += omega * M.glob.dalpha

    if M.param.Minf > 0.0:
        max_ue = _kt_max_ue(M.param, 0.90)
        M.glob.U[3, :] = np.clip(M.glob.U[3, :], -max_ue, max_ue)
    # Issue 7 fix: Vectorized Hk post-update bounds correction.
    # Note: Removed unphysical RFOIL Hkmax limiter (10.0) which incorrectly
    # suppressed deep stall separation at high angles of attack.
    Minf = M.param.Minf
    for si in range(3):
        Hkmin = 1.00005 if si == 2 else 1.02
        Is = np.array(M.vsol.Is[si])
        if len(Is) == 0:
            continue
        U_s = M.glob.U[:, Is]          # shape (4, N_s)
        H = U_s[1] / np.maximum(U_s[0], 1e-14)  # delta*/theta
        if Minf > 0.0:
            # Exact Karman-Tsien compressibility correction matching _get_Mach2_njit
            vinf = max(float(M.param.Vinf), 1e-12)
            u_rat2 = (U_s[3] / vinf) ** 2
            uk_s = U_s[3] * (1.0 - M.param.KTl) / np.maximum(1.0 - M.param.KTl * u_rat2, 1e-6)
            c2_s = np.maximum((M.param.gam - 1.0) * (M.param.H0 - 0.5 * uk_s ** 2), 1e-6)
            M2 = (uk_s ** 2) / c2_s
            Hk = (H - 0.29 * M2) / (1.0 + 0.113 * M2)
        else:
            Hk = H
        
        # Correction: adjust delta* to enforce Hk minimum bound only
        lo = Hk < Hkmin
        if np.any(lo):
            M.glob.U[1, Is[lo]] += 2.0 * (Hkmin - Hk[lo]) * U_s[0, lo]
            
        # Physical floor guards
        M.glob.U[0, Is] = np.maximum(M.glob.U[0, Is], 1e-10)
        M.glob.U[1, Is] = np.maximum(M.glob.U[1, Is], 1e-10)
        # Physical turbulent shear stress guard: sqrt(Ctau) in [1e-4, 0.35]
        turb_mask = M.vsol.turb[Is]
        if np.any(turb_mask):
            M.glob.U[2, Is[turb_mask]] = np.clip(M.glob.U[2, Is[turb_mask]], 1e-4, 0.35)

    for i in range(len(M.glob.U[3, :])):
        if abs(M.glob.U[3, i]) < 1e-10:
            M.glob.U[3, i] = 1e-10 if M.glob.U[3, i] >= 0 else -1e-10

    if abs(omega * M.glob.dalpha) > 1e-10:
        rebuild_isol(M)


@njit(cache=True)
def _build_station_block_njit(
    param_tuple,
    xi: np.ndarray,
    U: np.ndarray,
    Aux: np.ndarray,
    turb: np.ndarray,
    wake_flag: bool,
    Is_arr: np.ndarray,
    i0: int,
    N: int,
    R: np.ndarray,
    RU_row: np.ndarray,
    RU_col: np.ndarray,
    RU_data: np.ndarray,
    ru_idx_arr: np.ndarray,
    Rx_row: np.ndarray,
    Rx_col: np.ndarray,
    Rx_data: np.ndarray,
    rx_idx_arr: np.ndarray,
    xt_arr: np.ndarray,
    tran_idx_arr: np.ndarray,
    tran_count_arr: np.ndarray,
    xi_trip: float = np.inf,
):
    ru_idx = ru_idx_arr[0]
    rx_idx = rx_idx_arr[0]
    tran_count = tran_count_arr[0]

    xi_Ip = np.empty(2, dtype=np.float64)
    U_Ip = np.empty((4, 2), dtype=np.float64)
    Aux_Ip = np.empty(2, dtype=np.float64)

    for i in range(i0 + 1, N):
        xi_Ip[0] = xi[i - 1]
        xi_Ip[1] = xi[i]
        Aux_Ip[0] = Aux[i - 1]
        Aux_Ip[1] = Aux[i]
        for row_u in range(4):
            U_Ip[row_u, 0] = U[row_u, i - 1]
            U_Ip[row_u, 1] = U[row_u, i]

        tran = turb[i - 1] ^ turb[i]

        if tran:
            Ri, Ri_U, Ri_x, xt = _residual_transition_njit(
                param_tuple, xi_Ip, U_Ip, Aux_Ip, wake_flag, xi_trip
            )
            xt_arr[tran_count] = xt
            tran_idx_arr[tran_count] = i
            tran_count += 1
        else:
            turb_flag = turb[i]
            Ri, Ri_U, Ri_x = _residual_station_njit(
                param_tuple, xi_Ip, U_Ip, Aux_Ip, turb_flag, wake_flag, False
            )

        Ig_start = 3 * Is_arr[i]
        for j in range(3):
            R[Ig_start + j] += Ri[j]

        is_prev = Is_arr[i - 1]
        is_curr = Is_arr[i]
        cb1, cb2 = 4 * is_prev, 4 * is_curr

        k = ru_idx
        for r in range(3):
            row_idx = Ig_start + r
            for c in range(4):
                RU_row[k + c] = row_idx
                RU_col[k + c] = cb1 + c
                RU_data[k + c] = Ri_U[r, c]
            for c in range(4):
                RU_row[k + 4 + c] = row_idx
                RU_col[k + 4 + c] = cb2 + c
                RU_data[k + 4 + c] = Ri_U[r, 4 + c]
            k += 8
        ru_idx += 24

        k = rx_idx
        for r in range(3):
            row_idx = Ig_start + r
            Rx_row[k] = row_idx
            Rx_col[k] = is_prev
            Rx_data[k] = Ri_x[r, 0]
            Rx_row[k + 1] = row_idx
            Rx_col[k + 1] = is_curr
            Rx_data[k + 1] = Ri_x[r, 1]
            k += 2
        rx_idx += 6

    ru_idx_arr[0] = ru_idx
    rx_idx_arr[0] = rx_idx
    tran_count_arr[0] = tran_count


@njit(cache=True)
def _write_2node_jac_block(
    Ig_start: int,
    j0: int,
    j1: int,
    RU_block: np.ndarray,
    Rx_block: np.ndarray,
    RU_row: np.ndarray,
    RU_col: np.ndarray,
    RU_data: np.ndarray,
    ru_idx: int,
    Rx_row: np.ndarray,
    Rx_col: np.ndarray,
    Rx_data: np.ndarray,
    rx_idx: int,
):
    """Write a 3x8 RU and 3x2 Rx block for two global stations into preallocated COO arrays."""
    cb1 = 4 * j0
    cb2 = 4 * j1
    k = ru_idx
    kx = rx_idx
    for r in range(3):
        row_r = Ig_start + r
        for c in range(4):
            RU_row[k + c] = row_r
            RU_col[k + c] = cb1 + c
            RU_data[k + c] = RU_block[r, c]
        for c in range(4):
            RU_row[k + 4 + c] = row_r
            RU_col[k + 4 + c] = cb2 + c
            RU_data[k + 4 + c] = RU_block[r, 4 + c]
        k += 8
        Rx_row[kx] = row_r
        Rx_col[kx] = j0
        Rx_data[kx] = Rx_block[r, 0]
        Rx_row[kx + 1] = row_r
        Rx_col[kx + 1] = j1
        Rx_data[kx + 1] = Rx_block[r, 1]
        kx += 2


def build_glob_sys(M: SwiftFoil):
    Nsys = M.glob.Nsys
    if not isinstance(M.glob.R, np.ndarray) or M.glob.R.shape != (3 * Nsys,):
        M.glob.R = np.zeros(3 * Nsys, dtype=np.float64)
    else:
        M.glob.R.fill(0.0)

    param = M.param
    param_tuple = (
        param.Minf,
        param.KTl,
        param.Vinf,
        param.H0,
        param.gam,
        param.rho0,
        param.mu0,
        param.Tsrat,
        param.GB,
        param.GA,
        param.GC,
        param.CtauC,
        param.CtauE,
        param.ncrit,
        param.Cuq,
        param.Dlr,
        param.SlagK,
    )

    max_ru = 60 * Nsys
    max_rx = 20 * Nsys
    if getattr(M.glob, "_buf_Nsys", -1) != Nsys:
        M.glob._buf_Nsys = Nsys
        M.glob._RU_row = np.empty(max_ru, dtype=np.int32)
        M.glob._RU_col = np.empty(max_ru, dtype=np.int32)
        M.glob._RU_data = np.empty(max_ru, dtype=np.float64)
        M.glob._Rx_row = np.empty(max_rx, dtype=np.int32)
        M.glob._Rx_col = np.empty(max_rx, dtype=np.int32)
        M.glob._Rx_data = np.empty(max_rx, dtype=np.float64)
        M.glob._R_st = np.empty(3 * Nsys, dtype=np.float64)
        M.glob._xt_arr = np.zeros(10, dtype=np.float64)
        M.glob._tran_idx_arr = np.zeros(10, dtype=np.int32)
        M.glob._ru_idx_arr = np.zeros(1, dtype=np.int32)
        M.glob._rx_idx_arr = np.zeros(1, dtype=np.int32)
        M.glob._tran_count_arr = np.zeros(1, dtype=np.int32)
        M.glob._Aux_buf = np.empty(Nsys, dtype=np.float64)
        M.glob._xst_pair = np.empty(2, dtype=np.float64)
        M.glob._Ust_pair = np.empty((4, 2), dtype=np.float64)
        M.glob._Aux_st_pair = np.empty(2, dtype=np.float64)
        M.glob._x_st_buf = np.empty(Nsys, dtype=np.float64)

    RU_row = M.glob._RU_row
    RU_col = M.glob._RU_col
    RU_data = M.glob._RU_data
    ru_idx_arr = M.glob._ru_idx_arr
    ru_idx_arr[0] = 0

    Rx_row = M.glob._Rx_row
    Rx_col = M.glob._Rx_col
    Rx_data = M.glob._Rx_data
    rx_idx_arr = M.glob._rx_idx_arr
    rx_idx_arr[0] = 0

    xt_arr = M.glob._xt_arr
    tran_idx_arr = M.glob._tran_idx_arr
    tran_count_arr = M.glob._tran_count_arr
    Aux_buf = M.glob._Aux_buf
    xst_pair = M.glob._xst_pair
    Ust_pair = M.glob._Ust_pair
    Aux_st_pair = M.glob._Aux_st_pair

    for si in range(3):
        Is = np.asarray(M.vsol.Is[si], dtype=np.int32)
        xi = M.isol.xi[Is]
        N = len(Is)
        U = M.glob.U[:, Is]
        Aux = Aux_buf[:N]
        turb = M.vsol.turb[Is]
        wake_flag = si == 2

        if wake_flag:
            Aux[:] = M.vsol.wgap
        else:
            Aux.fill(0.0)

        i0 = 1 if si < 2 and xi[0] < 1e-8 * xi[-1] else 0

        if si < 2:
            # Evaluate stagnation similarity equation directly at Is[i0] (XFOIL BLSYS parity)
            # instead of extrapolating back to virtual xst=1e-6, which destabilizes low-Re BLs.
            xst = max(float(xi[i0]), 1e-12)
            xst_pair[0] = xst
            xst_pair[1] = xst
            Ust_pair[:, 0] = U[:, i0]
            Ust_pair[:, 1] = U[:, i0]
            Aux_st_pair[0] = Aux[i0]
            Aux_st_pair[1] = Aux[i0]
            R1, R1_Ut, R1_x = _residual_station_njit(
                param_tuple,
                xst_pair,
                Ust_pair,
                Aux_st_pair,
                False,
                False,
                True,
            )
            R1_U = np.zeros((3, 8), dtype=np.float64)
            R1_U[:, 0:4] = R1_Ut[:, 0:4] + R1_Ut[:, 4:8]
            R1_x_comp = np.zeros((3, 2), dtype=np.float64)
            R1_x_comp[:, 0] = R1_x[:, 0] + R1_x[:, 1]
            j0, j1 = int(Is[i0]), int(Is[i0 + 1])

            if i0 == 1:
                Ig_start = 3 * int(Is[0])
                M.glob.R[Ig_start : Ig_start + 3] = U[0:3, 0] - U[0:3, 1]

                ru_idx = ru_idx_arr[0]
                cb0 = 4 * int(Is[0])
                for r in range(3):
                    RU_row[ru_idx + r] = Ig_start + r
                    RU_col[ru_idx + r] = cb0 + r
                    RU_data[ru_idx + r] = 1.0
                ru_idx += 3
                ident_U = np.zeros((3, 8), dtype=np.float64)
                for r in range(3):
                    ident_U[r, r] = -1.0
                ident_x = np.zeros((3, 2), dtype=np.float64)
                _write_2node_jac_block(
                    Ig_start, j0, j1, ident_U, ident_x,
                    RU_row, RU_col, RU_data, ru_idx,
                    Rx_row, Rx_col, Rx_data, rx_idx_arr[0],
                )
                ru_idx_arr[0] = ru_idx + 24
                rx_idx_arr[0] += 6
        else:
            R1, R1_U, J = wake_sys(M, M.param)
            R1_x_comp = None

        Ig_start = 3 * int(Is[i0])
        M.glob.R[Ig_start : Ig_start + 3] = R1

        ru_idx = ru_idx_arr[0]
        rx_idx = rx_idx_arr[0]

        if si < 2:
            _write_2node_jac_block(
                Ig_start, j0, j1, R1_U, R1_x_comp,
                RU_row, RU_col, RU_data, ru_idx,
                Rx_row, Rx_col, Rx_data, rx_idx,
            )
            ru_idx_arr[0] = ru_idx + 24
            if R1_x_comp is not None and len(R1_x_comp) > 0:
                rx_idx_arr[0] = rx_idx + 6
        else:
            for j_idx, j_val in enumerate(J):
                cb = 4 * int(j_val)
                k = ru_idx
                for r in range(3):
                    row_r = Ig_start + r
                    src_off = 4 * j_idx
                    RU_row[k : k + 4] = row_r
                    RU_col[k] = cb
                    RU_col[k + 1] = cb + 1
                    RU_col[k + 2] = cb + 2
                    RU_col[k + 3] = cb + 3
                    RU_data[k : k + 4] = R1_U[r, src_off : src_off + 4]
                    k += 4
                ru_idx = k
            ru_idx_arr[0] = ru_idx

        xi_trip = _surface_trip_xi(M, si, xi)
        tran_count_arr[0] = 0
        _build_station_block_njit(
            param_tuple,
            xi,
            U,
            Aux,
            turb,
            wake_flag,
            Is,
            i0,
            N,
            M.glob.R,
            RU_row,
            RU_col,
            RU_data,
            ru_idx_arr,
            Rx_row,
            Rx_col,
            Rx_data,
            rx_idx_arr,
            xt_arr,
            tran_idx_arr,
            tran_count_arr,
            xi_trip,
        )

        for k in range(tran_count_arr[0]):
            tran_i = tran_idx_arr[k]
            M.vsol.xt = xt_arr[k]
            store_transition(M, si, tran_i)

    x_st = M.glob._x_st_buf
    n_foil = M.foil.N
    x_st[:n_foil] = -M.isol.sgnue
    x_st[n_foil:] = -1.0
    R_st = M.glob._R_st
    R_st.fill(0.0)
    rx_idx = rx_idx_arr[0]
    ru_idx = ru_idx_arr[0]

    np.add.at(R_st, Rx_row[:rx_idx], Rx_data[:rx_idx] * x_st[Rx_col[:rx_idx]])

    Ist, st_ue = M.isol.Istag, M.isol.sstag_ue
    nz_indices = np.nonzero(R_st)[0]
    n_nz = len(nz_indices)

    if n_nz > 0:
        Iue0 = 3 + 4 * Ist[0]
        Iue1 = 3 + 4 * Ist[1]

        idx_next = ru_idx + 2 * n_nz
        RU_row[ru_idx : ru_idx + n_nz] = nz_indices
        RU_col[ru_idx : ru_idx + n_nz] = Iue0
        RU_data[ru_idx : ru_idx + n_nz] = R_st[nz_indices] * st_ue[0]

        RU_row[ru_idx + n_nz : idx_next] = nz_indices
        RU_col[ru_idx + n_nz : idx_next] = Iue1
        RU_data[ru_idx + n_nz : idx_next] = R_st[nz_indices] * st_ue[1]
        ru_idx = idx_next

    M.glob.R_U_coo = (RU_row[:ru_idx], RU_col[:ru_idx], RU_data[:ru_idx])


@njit(cache=True)
def _stagnation_state_njit(
    U: np.ndarray, x: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    U1, U2, x1, x2 = U[:, 0], U[:, 1], x[0], x[1]
    dx = x2 - x1
    dx_x = np.array([-1.0, 1.0])
    rx = x2 / x1
    rx_x = np.array([-rx, 1.0]) / x1

    w1 = x2 / dx
    w1_x = -w1 / dx * dx_x + np.array([0.0, 1.0]) / dx
    w2 = -x1 / dx
    w2_x = -w2 / dx * dx_x + np.array([-1.0, 0.0]) / dx
    Ust = U1 * w1 + U2 * w2

    wk1 = rx / dx
    wk1_x = rx_x / dx - wk1 / dx * dx_x
    wk2 = -1.0 / (rx * dx)
    wk2_x = -wk2 * (rx_x / rx + dx_x / dx)
    K = wk1 * U1[3] + wk2 * U2[3]

    K_U = np.array([0.0, 0.0, 0.0, wk1, 0.0, 0.0, 0.0, wk2])
    K_x = U1[3] * wk1_x + U2[3] * wk2_x

    xst = 1e-6
    Ust[3] = K * xst

    Ust_U = np.zeros((4, 8))
    for i in range(3):
        Ust_U[i, i] = w1
        Ust_U[i, 4 + i] = w2
    Ust_U[3, :] = K_U * xst

    Ust_x = np.zeros((4, 2))
    for i in range(3):
        Ust_x[i, 0] = U1[i] * w1_x[0] + U2[i] * w2_x[0]
        Ust_x[i, 1] = U1[i] * w1_x[1] + U2[i] * w2_x[1]
    Ust_x[3, :] = K_x * xst

    return Ust, Ust_U, Ust_x, xst


def stagnation_state(
    U: np.ndarray, x: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    return _stagnation_state_njit(U, x)


def thwaites_init(K: float, nu: float) -> Tuple[float, float]:
    th = np.sqrt(0.45 * nu / (6.0 * K))
    ds = 2.2 * th
    return th, ds


from .boundary_layer import (
    _get_uk_njit,
    _get_upw_njit,
    _get_H_njit,
    _get_Hs_njit,
    _get_Hw_njit,
)
from .boundary_layer import (
    _get_de_njit,
    _get_Us_njit,
    _get_Hk_njit,
    _get_Ret_njit,
    _get_cf_njit,
)
from .boundary_layer import (
    _get_uq_njit,
    _get_cteq_njit,
    _upwind_njit,
    _get_damp_njit,
    _get_Mach2_njit,
)
from .boundary_layer import (
    _get_cfxt_njit,
    _get_cDixt_njit,
    _get_Hss_njit,
    _get_cttr_njit,
)


@njit(cache=True)
def _residual_station_njit(
    param_tuple: Tuple[
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
    ],
    x: np.ndarray,
    U: np.ndarray,
    Aux: np.ndarray,
    turb: bool,
    wake: bool,
    simi: bool,
):
    (
        Minf,
        KTl,
        Vinf,
        H0,
        gam,
        rho0,
        mu0,
        Tsrat,
        GB,
        GA,
        GC,
        CtauC,
        CtauE,
        ncrit,
        Cuq,
        Dlr,
        SlagK,
    ) = param_tuple

    U_work = U.copy()
    U_work[1, :] -= Aux

    U1, U2 = U_work[:, 0], U_work[:, 1]
    Um = 0.5 * (U1 + U2)
    th, ds, sa = U_work[0, :], U_work[1, :], U_work[2, :]

    uk1, uk1_u = _get_uk_njit(U1[3], Minf, KTl, Vinf)
    uk2, uk2_u = _get_uk_njit(U2[3], Minf, KTl, Vinf)

    th0_s = abs(th[0]) if abs(th[0]) > 1e-12 else 1e-12
    th1_s = abs(th[1]) if abs(th[1]) > 1e-12 else 1e-12
    th0_g = th[0] if abs(th[0]) > 1e-12 else 1e-12 * (1.0 if th[0] >= 0 else -1.0)
    th1_g = th[1] if abs(th[1]) > 1e-12 else 1e-12 * (1.0 if th[1] >= 0 else -1.0)

    thlog = np.log(th1_s / th0_s)
    thlog_U = np.array([-1.0 / th0_g, 0.0, 0.0, 0.0, 1.0 / th1_g, 0.0, 0.0, 0.0])

    uk1_s = abs(uk1) if abs(uk1) > 1e-12 else 1e-12
    uk2_s = abs(uk2) if abs(uk2) > 1e-12 else 1e-12
    uk1_g = uk1 if abs(uk1) > 1e-12 else 1e-12 * (1.0 if uk1 >= 0 else -1.0)
    uk2_g = uk2 if abs(uk2) > 1e-12 else 1e-12 * (1.0 if uk2 >= 0 else -1.0)

    uelog = np.log(uk2_s / uk1_s)
    uelog_U = np.array([0.0, 0.0, 0.0, -uk1_u / uk1_g, 0.0, 0.0, 0.0, uk2_u / uk2_g])

    x0_s = abs(x[0]) if abs(x[0]) > 1e-12 else 1e-12
    x1_s = abs(x[1]) if abs(x[1]) > 1e-12 else 1e-12
    x0_g = x[0] if abs(x[0]) > 1e-12 else 1e-12 * (1.0 if x[0] >= 0 else -1.0)
    x1_g = x[1] if abs(x[1]) > 1e-12 else 1e-12 * (1.0 if x[1] >= 0 else -1.0)

    xlog = np.log(x1_s / x0_s)
    xlog_x = np.array([-1.0 / x0_g, 1.0 / x1_g])

    dx = x[1] - x[0]
    dx_x = np.array([-1.0, 1.0])

    upw, upw_U = _get_upw_njit(U1, U2, Minf, KTl, Vinf, H0, gam, wake)

    H1, H1_U1 = _get_H_njit(U1)
    H2, H2_U2 = _get_H_njit(U2)
    H = 0.5 * (H1 + H2)
    H_U = np.zeros(8)
    H_U[:4] = 0.5 * H1_U1
    H_U[4:] = 0.5 * H2_U2

    Hs1, Hs1_U1 = _get_Hs_njit(
        U1, Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat, turb, wake
    )
    Hs2, Hs2_U2 = _get_Hs_njit(
        U2, Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat, turb, wake
    )
    Hs, Hs_U = _upwind_njit(0.5, np.zeros(8), Hs1, Hs1_U1, Hs2, Hs2_U2)

    Hs1_s = abs(Hs1) if abs(Hs1) > 1e-12 else 1e-12
    Hs2_s = abs(Hs2) if abs(Hs2) > 1e-12 else 1e-12
    Hs1_g = Hs1 if abs(Hs1) > 1e-12 else 1e-12 * (1.0 if Hs1 >= 0 else -1.0)
    Hs2_g = Hs2 if abs(Hs2) > 1e-12 else 1e-12 * (1.0 if Hs2 >= 0 else -1.0)

    Hslog = np.log(Hs2_s / Hs1_s)
    Hslog_U = np.zeros(8)
    Hslog_U[:4] = -1.0 / Hs1_g * Hs1_U1
    Hslog_U[4:] = 1.0 / Hs2_g * Hs2_U2

    if simi:
        thlog, thlog_U = 0.0, np.zeros(8)
        Hslog, Hslog_U = 0.0, np.zeros(8)
        uelog, uelog_U = 1.0, np.zeros(8)
        xlog, xlog_x = 1.0, np.zeros(2)
        dx, dx_x = 0.5 * (x[0] + x[1]), np.array([0.5, 0.5])

    Hw1, Hw1_U1 = _get_Hw_njit(U1, Aux[0])
    Hw2, Hw2_U2 = _get_Hw_njit(U2, Aux[1])
    Hw = 0.5 * (Hw1 + Hw2)
    Hw_U = np.zeros(8)
    Hw_U[:4] = 0.5 * Hw1_U1
    Hw_U[4:] = 0.5 * Hw2_U2

    if turb:
        sa0_s = abs(sa[0]) if abs(sa[0]) > 1e-12 else 1e-12
        sa1_s = abs(sa[1]) if abs(sa[1]) > 1e-12 else 1e-12
        sa0_g = sa[0] if abs(sa[0]) > 1e-12 else 1e-12 * (1.0 if sa[0] >= 0 else -1.0)
        sa1_g = sa[1] if abs(sa[1]) > 1e-12 else 1e-12 * (1.0 if sa[1] >= 0 else -1.0)
        salog = np.log(sa1_s / sa0_s)
        salog_U = np.array([0.0, 0.0, -1.0 / sa0_g, 0.0, 0.0, 0.0, 1.0 / sa1_g, 0.0])

        de1, de1_U1 = _get_de_njit(U1, Minf, KTl, Vinf, H0, gam)
        de2, de2_U2 = _get_de_njit(U2, Minf, KTl, Vinf, H0, gam)
        de, de_U = _upwind_njit(0.5, np.zeros(8), de1, de1_U1, de2, de2_U2)

        Us1, Us1_U1 = _get_Us_njit(
            U1, Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat, turb, wake, GB
        )
        Us2, Us2_U2 = _get_Us_njit(
            U2, Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat, turb, wake, GB
        )
        Us, Us_U = _upwind_njit(0.5, np.zeros(8), Us1, Us1_U1, Us2, Us2_U2)

        Hk1, Hk1_U1 = _get_Hk_njit(U1, Minf, KTl, Vinf, H0, gam)
        Hk2, Hk2_U2 = _get_Hk_njit(U2, Minf, KTl, Vinf, H0, gam)
        Hk, Hk_U = _upwind_njit(upw, upw_U, Hk1, Hk1_U1, Hk2, Hk2_U2)

        Ret1, Ret1_U1 = _get_Ret_njit(U1, Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat)
        Ret2, Ret2_U2 = _get_Ret_njit(U2, Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat)
        Ret, Ret_U = _upwind_njit(0.5, np.zeros(8), Ret1, Ret1_U1, Ret2, Ret2_U2)

        cf1, cf1_U1 = _get_cf_njit(
            U1, Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat, turb, wake
        )
        cf2, cf2_U2 = _get_cf_njit(
            U2, Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat, turb, wake
        )
        cf, cf_U = _upwind_njit(upw, upw_U, cf1, cf1_U1, cf2, cf2_U2)

        dsa = 0.5 * (ds[0] + ds[1])
        dsa_U = np.array([0.0, 0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0])

        uq, uq_U = _get_uq_njit(
            dsa, dsa_U, cf, cf_U, Hk, Hk_U, Ret, Ret_U, wake, GA, GB, GC, Dlr
        )

        cteq1, cteq1_U1 = _get_cteq_njit(
            U1, Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat, turb, wake, GA, GB, GC
        )
        cteq2, cteq2_U2 = _get_cteq_njit(
            U2, Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat, turb, wake, GA, GB, GC
        )
        cteq, cteq_U = _upwind_njit(upw, upw_U, cteq1, cteq1_U1, cteq2, cteq2_U2)

        saa, saa_U = _upwind_njit(
            upw,
            upw_U,
            sa[0],
            np.array([0.0, 0.0, 1.0, 0.0]),
            sa[1],
            np.array([0.0, 0.0, 1.0, 0.0]),
        )

        Clag = SlagK / GB * 1.0 / (1.0 + Us)
        Clag_U = -Clag / (1.0 + Us) * Us_U

        ald = Dlr if wake else 1.0

        Rlag = (
            Clag * (cteq - ald * saa) * dx
            - 2.0 * de * salog
            + 2.0 * de * (uq * dx - uelog) * Cuq
        )
        Rlag_U = (
            Clag_U * (cteq - ald * saa) * dx
            + Clag * (cteq_U - ald * saa_U) * dx
            - 2.0 * de_U * salog
            - 2.0 * de * salog_U
            + 2.0 * de_U * (uq * dx - uelog) * Cuq
            + 2.0 * de * (uq_U * dx - uelog_U) * Cuq
        )
        Rlag_x = Clag * (cteq - ald * saa) * dx_x + 2.0 * de * uq * dx_x

    else:
        if simi:
            Rlag = sa[0] + sa[1]
            Rlag_U = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
            Rlag_x = np.zeros(2)
        else:
            damp1, damp1_U1 = _get_damp_njit(
                U1, Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat, ncrit
            )
            damp2, damp2_U2 = _get_damp_njit(
                U2, Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat, ncrit
            )
            damp, damp_U = _upwind_njit(
                0.5, np.zeros(8), damp1, damp1_U1, damp2, damp2_U2
            )

            Rlag = sa[1] - sa[0] - damp * dx
            Rlag_U = np.array([0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0]) - damp_U * dx
            Rlag_x = -damp * dx_x

    Ms1, Ms1_U1 = _get_Mach2_njit(U1, Minf, KTl, Vinf, H0, gam)
    Ms2, Ms2_U2 = _get_Mach2_njit(U2, Minf, KTl, Vinf, H0, gam)
    Ms, Ms_U = _upwind_njit(0.5, np.zeros(8), Ms1, Ms1_U1, Ms2, Ms2_U2)

    cfxt1, cfxt1_U1, cfxt1_x1 = _get_cfxt_njit(
        U1, x[0], Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat, turb, wake
    )
    cfxt2, cfxt2_U2, cfxt2_x2 = _get_cfxt_njit(
        U2, x[1], Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat, turb, wake
    )
    cfxtm, cfxtm_Um, cfxtm_xm = _get_cfxt_njit(
        Um, 0.5 * (x[0] + x[1]), Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat, turb, wake
    )

    cfxt = 0.25 * cfxt1 + 0.5 * cfxtm + 0.25 * cfxt2
    cfxt_U = np.zeros(8)
    cfxt_U[:4] = 0.25 * (cfxt1_U1 + cfxtm_Um)
    cfxt_U[4:] = 0.25 * (cfxtm_Um + cfxt2_U2)
    cfxt_x = np.array([0.25 * (cfxt1_x1 + cfxtm_xm), 0.25 * (cfxtm_xm + cfxt2_x2)])

    Rmom = thlog + (2.0 + H + Hw - Ms) * uelog - 0.5 * xlog * cfxt
    Rmom_U = (
        thlog_U
        + (H_U + Hw_U - Ms_U) * uelog
        + (2.0 + H + Hw - Ms) * uelog_U
        - 0.5 * xlog * cfxt_U
    )
    Rmom_x = -0.5 * xlog_x * cfxt - 0.5 * xlog * cfxt_x

    cDixt1, cDixt1_U1, cDixt1_x1 = _get_cDixt_njit(
        U1, x[0], Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat, turb, wake, GB
    )
    cDixt2, cDixt2_U2, cDixt2_x2 = _get_cDixt_njit(
        U2, x[1], Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat, turb, wake, GB
    )
    cDixt, cDixt_U = _upwind_njit(upw, upw_U, cDixt1, cDixt1_U1, cDixt2, cDixt2_U2)
    cDixt_x = np.array([(1.0 - upw) * cDixt1_x1, upw * cDixt2_x2])

    cfxtu, cfxtu_U = _upwind_njit(upw, upw_U, cfxt1, cfxt1_U1, cfxt2, cfxt2_U2)
    cfxtu_x = np.array([(1.0 - upw) * cfxt1_x1, upw * cfxt2_x2])

    Hss1, Hss1_U1 = _get_Hss_njit(U1, Minf, KTl, Vinf, H0, gam)
    Hss2, Hss2_U2 = _get_Hss_njit(U2, Minf, KTl, Vinf, H0, gam)
    Hss, Hss_U = _upwind_njit(0.5, np.zeros(8), Hss1, Hss1_U1, Hss2, Hss2_U2)

    Rshape = (
        Hslog + (2.0 * Hss / Hs + 1.0 - H - Hw) * uelog + xlog * (0.5 * cfxtu - cDixt)
    )
    Rshape_U = (
        Hslog_U
        + (2.0 * Hss_U / Hs - 2.0 * Hss / Hs**2 * Hs_U - H_U - Hw_U) * uelog
        + (2.0 * Hss / Hs + 1.0 - H - Hw) * uelog_U
        + xlog * (0.5 * cfxtu_U - cDixt_U)
    )
    Rshape_x = xlog_x * (0.5 * cfxtu - cDixt) + xlog * (0.5 * cfxtu_x - cDixt_x)

    R = np.array([Rmom, Rshape, Rlag])

    R_U = np.zeros((3, 8))
    R_U[0, :] = Rmom_U
    R_U[1, :] = Rshape_U
    R_U[2, :] = Rlag_U

    R_x = np.zeros((3, 2))
    R_x[0, :] = Rmom_x
    R_x[1, :] = Rshape_x
    R_x[2, :] = Rlag_x

    return R, R_U, R_x


def residual_station(
    param,
    x: np.ndarray,
    U: np.ndarray,
    Aux: np.ndarray,
    turb: bool,
    wake: bool,
    simi: bool,
):
    param_tuple = (
        param.Minf,
        param.KTl,
        param.Vinf,
        param.H0,
        param.gam,
        param.rho0,
        param.mu0,
        param.Tsrat,
        param.GB,
        param.GA,
        param.GC,
        param.CtauC,
        param.CtauE,
        param.ncrit,
        param.Cuq,
        param.Dlr,
        param.SlagK,
    )
    return _residual_station_njit(param_tuple, x, U, Aux, turb, wake, simi)

@njit(cache=True)
def _residual_transition_njit(
    param_tuple: Tuple[
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
    ],
    x: np.ndarray,
    U: np.ndarray,
    Aux: np.ndarray,
    wake: bool,
    xi_trip: float = np.inf,
):
    (
        Minf,
        KTl,
        Vinf,
        H0,
        gam,
        rho0,
        mu0,
        Tsrat,
        GB,
        GA,
        GC,
        CtauC,
        CtauE,
        ncrit,
        Cuq,
        Dlr,
        SlagK,
    ) = param_tuple

    U1 = U[:, 0]
    U2 = U[:, 1]
    sa = U[2, :]

    Z = np.zeros(4)

    x1 = x[0]
    x2 = x[1]
    dx = x2 - x1

    damp1, damp1_U1 = _get_damp_njit(
        U1, Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat, ncrit
    )

    # Check whether a geometric forced trip fires upstream of natural e^N transition
    forced = False
    sa_t = ncrit
    xt = x1 + 0.5 * dx
    if xi_trip < 1e29 and xi_trip < x2:
        xt_f = max(x1 + 1e-4 * dx, min(x2 - 1e-4 * dx, xi_trip))
        w2_f = (xt_f - x1) / dx
        w1_f = 1.0 - w2_f
        Ut_f = w1_f * U1 + w2_f * U2
        sa_t = w1_f * sa[0] + w2_f * sa[1]
        if sa_t > ncrit:
            sa_t = ncrit - 0.1
        Ut_f[2] = sa_t
        dxt_f = xt_f - x1
        for _ in range(8):
            dampt_f, dampt_f_Ut = _get_damp_njit(
                Ut_f, Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat, ncrit
            )
            ramp = sa_t - sa[0] - 0.5 * dxt_f * (damp1 + dampt_f)
            if abs(ramp) < 1e-11:
                break
            dramp = 1.0 - 0.5 * dxt_f * dampt_f_Ut[2]
            if abs(dramp) < 1e-12:
                dramp = 1e-12 if dramp >= 0.0 else -1e-12
            sa_t -= ramp / dramp
            Ut_f[2] = sa_t
        if sa_t < ncrit:
            forced = True
            xt = xt_f

    if forced:
        w2 = (xt - x1) / dx
        w1 = 1.0 - w2
        Ut = w1 * U1 + w2 * U2
        xt_U1 = Z.copy()
        xt_U2 = Z.copy()
        # Geometric trip moves rigidly with the stagnation coordinate shift (xt = w1*x1 + w2*x2)
        xt_x1 = w1
        xt_x2 = w2
        Ut_x1 = Z.copy()
        Ut_x2 = Z.copy()
        Ut_U1 = np.zeros((4, 4))
        Ut_U2 = np.zeros((4, 4))
        for i in range(4):
            Ut_U1[i, i] = w1
            Ut_U2[i, i] = w2

        Utl = Ut.copy()
        Utl_U1 = Ut_U1.copy()
        Utl_U2 = Ut_U2.copy()
        Utl_x1 = Ut_x1.copy()
        Utl_x2 = Ut_x2.copy()
        Utl[2] = sa_t
        Utl_U1[2, :] = Z
        Utl_U2[2, :] = Z
        Utl_x1[2], Utl_x2[2] = 0.0, 0.0
    else:
        nNewton = 30
        for iNewton in range(nNewton):
            w2 = (xt - x1) / dx
            w1 = 1.0 - w2
            Ut = w1 * U1 + w2 * U2
            Ut_xt = (U2 - U1) / dx
            Ut[2] = ncrit
            Ut_xt[2] = 0.0

            dampt, dampt_Ut = _get_damp_njit(
                Ut, Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat, ncrit
            )
            dampt_Ut[2] = 0.0

            Rxt = ncrit - sa[0] - 0.5 * (xt - x1) * (damp1 + dampt)
            Rxt_xt = -0.5 * (damp1 + dampt) - 0.5 * (xt - x1) * np.dot(dampt_Ut, Ut_xt)
            denom_xt = Rxt_xt if abs(Rxt_xt) > 1e-10 else (-1e-10 if Rxt_xt <= 0 else 1e-10)
            dxt = -Rxt / denom_xt

            dmax = 0.2 * dx * (1.1 - iNewton / nNewton)
            if abs(dxt) > dmax:
                dxt = dxt * dmax / abs(dxt)
            if abs(Rxt) < 1e-10:
                break
            if iNewton < nNewton:
                xt += dxt
                xt = max(x1 + 1e-4 * dx, min(x2 - 1e-4 * dx, xt))

        Rxt_U_temp = (
            -0.5 * (xt - x1) * np.concatenate((damp1_U1 + dampt_Ut * w1, dampt_Ut * w2))
        )
        Rxt_U = np.zeros(8)
        for i in range(8):
            Rxt_U[i] = Rxt_U_temp[i]
        Rxt_U[2] -= 1.0

        Ut_x1 = (U2 - U1) * (w2 - 1.0) / dx
        Ut_x2 = (U2 - U1) * (-w2) / dx
        Ut_x1[2] = 0.0
        Ut_x2[2] = 0.0

        Rxt_x1 = 0.5 * (damp1 + dampt) - 0.5 * (xt - x1) * np.dot(dampt_Ut, Ut_x1)
        Rxt_x2 = -0.5 * (xt - x1) * np.dot(dampt_Ut, Ut_x2)

        denom_xt = Rxt_xt if abs(Rxt_xt) > 1e-10 else (-1e-10 if Rxt_xt <= 0 else 1e-10)
        xt_U = -Rxt_U / denom_xt
        xt_U1, xt_U2 = xt_U[:4], xt_U[4:]
        xt_x1, xt_x2 = -Rxt_x1 / denom_xt, -Rxt_x2 / denom_xt

        w2 = (xt - x1) / dx
        w1 = 1.0 - w2
        Ut_x1 = (U2 - U1) * (w2 - 1.0) / dx
        Ut_x2 = (U2 - U1) * (-w2) / dx
        Ut_x1[2], Ut_x2[2] = 0.0, 0.0
        Ut_x1 += Ut_xt * xt_x1
        Ut_x2 += Ut_xt * xt_x2

        Ut_U1 = np.zeros((4, 4))
        for i in range(4):
            Ut_U1[i, i] = w1
        Ut_U1 += np.outer((U2 - U1), xt_U1) / dx

        Ut_U2 = np.zeros((4, 4))
        for i in range(4):
            Ut_U2[i, i] = w2
        Ut_U2 += np.outer((U2 - U1), xt_U2) / dx

        Utl = Ut.copy()
        Utl_U1 = Ut_U1.copy()
        Utl_U2 = Ut_U2.copy()
        Utl_x1 = Ut_x1.copy()
        Utl_x2 = Ut_x2.copy()

        Utl[2] = ncrit
        Utl_U1[2, :] = Z
        Utl_U2[2, :] = Z
        Utl_x1[2], Utl_x2[2] = 0.0, 0.0

    Utt = Ut.copy()
    Utt_U1 = Ut_U1.copy()
    Utt_U2 = Ut_U2.copy()
    Utt_x1 = Ut_x1.copy()
    Utt_x2 = Ut_x2.copy()

    cttr, cttr_Ut = _get_cttr_njit(
        Ut, Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat, GA, GB, GC, CtauC, CtauE
    )
    Utt[2] = cttr
    Utt_U1[2, :] = np.dot(cttr_Ut, Ut_U1)
    Utt_U2[2, :] = np.dot(cttr_Ut, Ut_U2)
    Utt_x1[2] = np.dot(cttr_Ut, Ut_x1)
    Utt_x2[2] = np.dot(cttr_Ut, Ut_x2)

    U_l_arr = np.zeros((4, 2))
    U_l_arr[:, 0] = U1
    U_l_arr[:, 1] = Utl
    x_l_arr = np.array([x1, xt])
    Rl, Rl_U, Rl_x = _residual_station_njit(
        param_tuple, x_l_arr, U_l_arr, Aux, False, False, False
    )
    if forced:
        # Forced trip decouples row 2 from e^N = ncrit; turbulent lag Rt[2] governs transition Ctau
        Rl[2] = 0.0
        Rl_U[2, :] = 0.0
        Rl_x[2, :] = 0.0

    Rl_U1 = np.ascontiguousarray(Rl_U[:, :4])
    Rl_Utl = np.ascontiguousarray(Rl_U[:, 4:])

    U_r_arr = np.zeros((4, 2))
    U_r_arr[:, 0] = Utt
    U_r_arr[:, 1] = U2
    x_r_arr = np.array([xt, x2])
    Rt, Rt_U, Rt_x = _residual_station_njit(
        param_tuple, x_r_arr, U_r_arr, Aux, True, False, False
    )

    Rt_Utt = np.ascontiguousarray(Rt_U[:, :4])
    Rt_U2 = np.ascontiguousarray(Rt_U[:, 4:])

    R = Rl + Rt
    R_U1 = (
        Rl_U1
        + np.dot(Rl_Utl, np.ascontiguousarray(Utl_U1))
        + np.outer(Rl_x[:, 1], xt_U1)
        + np.dot(Rt_Utt, np.ascontiguousarray(Utt_U1))
        + np.outer(Rt_x[:, 0], xt_U1)
    )
    R_U2 = (
        np.dot(Rl_Utl, np.ascontiguousarray(Utl_U2))
        + np.outer(Rl_x[:, 1], xt_U2)
        + np.dot(Rt_Utt, np.ascontiguousarray(Utt_U2))
        + Rt_U2
        + np.outer(Rt_x[:, 0], xt_U2)
    )

    R_U = np.zeros((3, 8))
    R_U[:, :4] = R_U1
    R_U[:, 4:] = R_U2

    R_x = np.zeros((3, 2))
    R_x[:, 0] = (
        Rl_x[:, 0]
        + Rl_x[:, 1] * xt_x1
        + Rt_x[:, 0] * xt_x1
        + np.dot(Rl_Utl, np.ascontiguousarray(Utl_x1))
        + np.dot(Rt_Utt, np.ascontiguousarray(Utt_x1))
    )
    R_x[:, 1] = (
        Rt_x[:, 1]
        + Rl_x[:, 1] * xt_x2
        + Rt_x[:, 0] * xt_x2
        + np.dot(Rl_Utl, np.ascontiguousarray(Utl_x2))
        + np.dot(Rt_Utt, np.ascontiguousarray(Utt_x2))
    )

    return R, R_U, R_x, xt

# @njit(cache=True)
# def _residual_transition_njit(
    # param_tuple: Tuple[
        # float,
        # float,
        # float,
        # float,
        # float,
        # float,
        # float,
        # float,
        # float,
        # float,
        # float,
        # float,
        # float,
        # float,
        # float,
        # float,
        # float,
    # ],
    # x: np.ndarray,
    # U: np.ndarray,
    # Aux: np.ndarray,
    # wake: bool,
# ):
    # (
        # Minf,
        # KTl,
        # Vinf,
        # H0,
        # gam,
        # rho0,
        # mu0,
        # Tsrat,
        # GB,
        # GA,
        # GC,
        # CtauC,
        # CtauE,
        # ncrit,
        # Cuq,
        # Dlr,
        # SlagK,
    # ) = param_tuple

    # U1 = U[:, 0]
    # U2 = U[:, 1]
    # sa = U[2, :]

    # Z = np.zeros(4)

    # x1 = x[0]
    # x2 = x[1]
    # dx = x2 - x1

    # xt = x1 + 0.5 * dx
    # nNewton = 30
    # for iNewton in range(nNewton):
        # w2 = (xt - x1) / dx
        # w1 = 1.0 - w2
        # Ut = w1 * U1 + w2 * U2
        # Ut_xt = (U2 - U1) / dx
        # Ut[2] = ncrit
        # Ut_xt[2] = 0.0

        # damp1, damp1_U1 = _get_damp_njit(
            # U1, Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat, ncrit
        # )
        # dampt, dampt_Ut = _get_damp_njit(
            # Ut, Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat, ncrit
        # )
        # dampt_Ut[2] = 0.0

        # Rxt = ncrit - sa[0] - 0.5 * (xt - x1) * (damp1 + dampt)
        # Rxt_xt = -0.5 * (damp1 + dampt) - 0.5 * (xt - x1) * np.dot(dampt_Ut, Ut_xt)
        # denom_xt = Rxt_xt if abs(Rxt_xt) > 1e-10 else (-1e-10 if Rxt_xt <= 0 else 1e-10)
        # dxt = -Rxt / denom_xt

        # dmax = 0.2 * dx * (1.1 - iNewton / nNewton)
        # if abs(dxt) > dmax:
            # dxt = dxt * dmax / abs(dxt)
        # if abs(Rxt) < 1e-10:
            # break
        # xt = min(max(xt + dxt, x1 + 1e-6 * dx), x2 - 1e-6 * dx)

    # Rxt_U_temp = (
        # -0.5 * (xt - x1) * np.concatenate((damp1_U1 + dampt_Ut * w1, dampt_Ut * w2))
    # )
    # Rxt_U = np.zeros(8)
    # for i in range(8):
        # Rxt_U[i] = Rxt_U_temp[i]
    # Rxt_U[2] -= 1.0

    # Ut_x1 = (U2 - U1) * (w2 - 1.0) / dx
    # Ut_x2 = (U2 - U1) * (-w2) / dx
    # Ut_x1[2] = 0.0
    # Ut_x2[2] = 0.0

    # Rxt_x1 = 0.5 * (damp1 + dampt) - 0.5 * (xt - x1) * np.dot(dampt_Ut, Ut_x1)
    # Rxt_x2 = -0.5 * (xt - x1) * np.dot(dampt_Ut, Ut_x2)

    # denom_xt = Rxt_xt if abs(Rxt_xt) > 1e-10 else (-1e-10 if Rxt_xt <= 0 else 1e-10)
    # xt_U = -Rxt_U / denom_xt
    # xt_U1, xt_U2 = xt_U[:4], xt_U[4:]
    # xt_x1, xt_x2 = -Rxt_x1 / denom_xt, -Rxt_x2 / denom_xt

    # w2 = (xt - x1) / dx
    # w1 = 1.0 - w2
    # Ut_x1 = (U2 - U1) * (w2 - 1.0) / dx
    # Ut_x2 = (U2 - U1) * (-w2) / dx
    # Ut_x1[2], Ut_x2[2] = 0.0, 0.0
    # Ut_x1 += Ut_xt * xt_x1
    # Ut_x2 += Ut_xt * xt_x2

    # Ut_U1 = np.zeros((4, 4))
    # for i in range(4):
        # Ut_U1[i, i] = w1
    # Ut_U1 += np.outer((U2 - U1), xt_U1) / dx

    # Ut_U2 = np.zeros((4, 4))
    # for i in range(4):
        # Ut_U2[i, i] = w2
    # Ut_U2 += np.outer((U2 - U1), xt_U2) / dx

    # Utl = Ut.copy()
    # Utl_U1 = Ut_U1.copy()
    # Utl_U2 = Ut_U2.copy()
    # Utl_x1 = Ut_x1.copy()
    # Utl_x2 = Ut_x2.copy()

    # Utl[2] = ncrit
    # Utl_U1[2, :] = Z
    # Utl_U2[2, :] = Z
    # Utl_x1[2], Utl_x2[2] = 0.0, 0.0

    # Utt = Ut.copy()
    # Utt_U1 = Ut_U1.copy()
    # Utt_U2 = Ut_U2.copy()
    # Utt_x1 = Ut_x1.copy()
    # Utt_x2 = Ut_x2.copy()

    # cttr, cttr_Ut = _get_cttr_njit(
        # Ut, Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat, GA, GB, GC, CtauC, CtauE
    # )
    # Utt[2] = cttr
    # Utt_U1[2, :] = np.dot(cttr_Ut, Ut_U1)
    # Utt_U2[2, :] = np.dot(cttr_Ut, Ut_U2)
    # Utt_x1[2] = np.dot(cttr_Ut, Ut_x1)
    # Utt_x2[2] = np.dot(cttr_Ut, Ut_x2)

    # U_l_arr = np.zeros((4, 2))
    # U_l_arr[:, 0] = U1
    # U_l_arr[:, 1] = Utl
    # x_l_arr = np.array([x1, xt])
    # Rl, Rl_U, Rl_x = _residual_station_njit(
        # param_tuple, x_l_arr, U_l_arr, Aux, False, False, False
    # )

    # Rl_U1 = np.ascontiguousarray(Rl_U[:, :4])
    # Rl_Utl = np.ascontiguousarray(Rl_U[:, 4:])

    # U_r_arr = np.zeros((4, 2))
    # U_r_arr[:, 0] = Utt
    # U_r_arr[:, 1] = U2
    # x_r_arr = np.array([xt, x2])
    # Rt, Rt_U, Rt_x = _residual_station_njit(
        # param_tuple, x_r_arr, U_r_arr, Aux, True, False, False
    # )

    # Rt_Utt = np.ascontiguousarray(Rt_U[:, :4])
    # Rt_U2 = np.ascontiguousarray(Rt_U[:, 4:])

    # R = Rl + Rt
    # R_U1 = (
        # Rl_U1
        # + np.dot(Rl_Utl, np.ascontiguousarray(Utl_U1))
        # + np.outer(Rl_x[:, 1], xt_U1)
        # + np.dot(Rt_Utt, np.ascontiguousarray(Utt_U1))
        # + np.outer(Rt_x[:, 0], xt_U1)
    # )
    # R_U2 = (
        # np.dot(Rl_Utl, np.ascontiguousarray(Utl_U2))
        # + np.outer(Rl_x[:, 1], xt_U2)
        # + np.dot(Rt_Utt, np.ascontiguousarray(Utt_U2))
        # + Rt_U2
        # + np.outer(Rt_x[:, 0], xt_U2)
    # )

    # R_U = np.zeros((3, 8))
    # R_U[:, :4] = R_U1
    # R_U[:, 4:] = R_U2

    # R_x = np.zeros((3, 2))
    # R_x[:, 0] = (
        # Rl_x[:, 0]
        # + Rl_x[:, 1] * xt_x1
        # + Rt_x[:, 0] * xt_x1
        # + np.dot(Rl_Utl, np.ascontiguousarray(Utl_x1))
        # + np.dot(Rt_Utt, np.ascontiguousarray(Utt_x1))
    # )
    # R_x[:, 1] = (
        # Rt_x[:, 1]
        # + Rl_x[:, 1] * xt_x2
        # + Rt_x[:, 0] * xt_x2
        # + np.dot(Rl_Utl, np.ascontiguousarray(Utl_x2))
        # + np.dot(Rt_Utt, np.ascontiguousarray(Utt_x2))
    # )

    # return R, R_U, R_x, xt


def residual_transition(
    M, param, x: np.ndarray, U: np.ndarray, Aux: np.ndarray, wake: bool, xi_trip: float = np.inf
):
    param_tuple = (
        param.Minf,
        param.KTl,
        param.Vinf,
        param.H0,
        param.gam,
        param.rho0,
        param.mu0,
        param.Tsrat,
        param.GB,
        param.GA,
        param.GC,
        param.CtauC,
        param.CtauE,
        param.ncrit,
        param.Cuq,
        param.Dlr,
        param.SlagK,
    )
    R, R_U, R_x, xt = _residual_transition_njit(param_tuple, x, U, Aux, wake, xi_trip)
    M.vsol.xt = xt
    return R, R_U, R_x


def wake_sys(M: SwiftFoil, param) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    il = M.vsol.Is[0][-1]
    Ul = M.glob.U[:, il]
    iu = M.vsol.Is[1][-1]
    Uu = M.glob.U[:, iu]
    iw = M.vsol.Is[2][0]
    Uw = M.glob.U[:, iw]

    from .geometry import TE_info

    _, hTE, _, _, _ = TE_info(M.foil.x)

    turb = True
    if M.vsol.turb[il]:
        ctl = Ul[2]
        ctl_Ul = np.array([0.0, 0.0, 1.0, 0.0])
    else:
        ctl, ctl_Ul = get_cttr(Ul, param, turb)

    if M.vsol.turb[iu]:
        ctu = Uu[2]
        ctu_Uu = np.array([0.0, 0.0, 1.0, 0.0])
    else:
        ctu, ctu_Uu = get_cttr(Uu, param, turb)

    thsum = Ul[0] + Uu[0]
    ctw = (ctl * Ul[0] + ctu * Uu[0]) / thsum
    ctw_Ul = (ctl_Ul * Ul[0] + (ctl - ctw) * np.array([1.0, 0.0, 0.0, 0.0])) / thsum
    ctw_Uu = (ctu_Uu * Uu[0] + (ctu - ctw) * np.array([1.0, 0.0, 0.0, 0.0])) / thsum

    R = np.array([Uw[0] - (Ul[0] + Uu[0]), Uw[1] - (Ul[1] + Uu[1] + hTE), Uw[2] - ctw])
    J = [il, iu, iw]

    R_Ul = np.vstack((-np.eye(2, 4), -ctw_Ul))
    R_Uu = np.vstack((-np.eye(2, 4), -ctw_Uu))
    R_Uw = np.eye(3, 4)
    R_U = np.hstack((R_Ul, R_Uu, R_Uw))

    return R, R_U, J


def wake_init(M: SwiftFoil, ue: float) -> np.ndarray:
    iw = M.vsol.Is[2][0]
    Uw = M.glob.U[:, iw].copy()
    R, _, _ = wake_sys(M, M.param)
    Uw[0:3] -= R
    Uw[3] = ue
    return Uw


def _param_to_tuple(param):
    """Pack Param object fields into the 17-element tuple expected by Numba kernels."""
    return (
        param.Minf,
        param.KTl,
        param.Vinf,
        param.H0,
        param.gam,
        param.rho0,
        param.mu0,
        param.Tsrat,
        param.GB,
        param.GA,
        param.GC,
        param.CtauC,
        param.CtauE,
        param.ncrit,
        param.Cuq,
        param.Dlr,
        param.SlagK,
    )


@njit(cache=True)
def _solve_small_njit(A: np.ndarray, b: np.ndarray, n: int) -> Tuple[bool, np.ndarray]:
    """In-place partial-pivoting Gaussian elimination for 3x3 / 4x4 BL systems."""
    M = np.empty((4, 5), dtype=np.float64)
    for r in range(n):
        for c in range(n):
            M[r, c] = A[r, c]
        M[r, 4] = b[r]

    for col in range(n):
        piv = col
        max_v = abs(M[col, col])
        for r in range(col + 1, n):
            v = abs(M[r, col])
            if v > max_v:
                max_v = v
                piv = r
        if max_v < 1e-14 or np.isnan(max_v):
            return False, np.zeros(4, dtype=np.float64)
        if piv != col:
            for c in range(col, n):
                tmp = M[col, c]
                M[col, c] = M[piv, c]
                M[piv, c] = tmp
            tmp = M[col, 4]
            M[col, 4] = M[piv, 4]
            M[piv, 4] = tmp

        inv_diag = 1.0 / M[col, col]
        for r in range(col + 1, n):
            fac = M[r, col] * inv_diag
            for c in range(col + 1, n):
                M[r, c] -= fac * M[col, c]
            M[r, 4] -= fac * M[col, 4]

    x = np.zeros(4, dtype=np.float64)
    for r in range(n - 1, -1, -1):
        s = M[r, 4]
        for c in range(r + 1, n):
            s -= M[r, c] * x[c]
        x[r] = s / M[r, r]
    return True, x


@njit(cache=True)
def _stagnation_newton_njit(param_tuple, K: float, xst: float, th: float, ds: float) -> np.ndarray:
    """Solve 20-iter stagnation similarity Newton system inside Numba."""
    Ust = np.array([th, ds, 0.0, K * xst], dtype=np.float64)
    x_arr = np.array([xst, xst], dtype=np.float64)
    U_pair = np.empty((4, 2), dtype=np.float64)
    Aux_arr = np.zeros(2, dtype=np.float64)
    A = np.empty((3, 3), dtype=np.float64)
    rhs = np.empty(3, dtype=np.float64)

    for _ in range(20):
        for r in range(4):
            U_pair[r, 0] = Ust[r]
            U_pair[r, 1] = Ust[r]
        R, R_U, _ = _residual_station_njit(param_tuple, x_arr, U_pair, Aux_arr, False, False, True)
        rnorm = np.sqrt(R[0] * R[0] + R[1] * R[1] + R[2] * R[2])
        if rnorm < 1e-10:
            break
        for r in range(3):
            rhs[r] = -R[r]
            for c in range(3):
                A[r, c] = R_U[r, 4 + c] + R_U[r, c]
        ok, dU = _solve_small_njit(A, rhs, 3)
        if not ok:
            break
        d0 = abs(dU[0] / max(abs(Ust[0]), 1e-12))
        d1 = abs(dU[1] / max(abs(Ust[1]), 1e-12))
        dm = d0 if d0 > d1 else d1
        omega = 1.0 if dm < 0.2 else 0.2 / dm
        for k in range(3):
            Ust[k] += dU[k] * omega
    return Ust


@njit(cache=True)
def _dslim_njit(Ui: np.ndarray, Minf: float, KTl: float, Vinf: float, H0: float, gam: float, hklim: float):
    """Enforce XFOIL kinematic shape-parameter floor (DSLIM) to prevent Hk=1.0 wake collapse."""
    M2, _ = _get_Mach2_njit(Ui, Minf, KTl, Vinf, H0, gam)
    Hk, _ = _get_Hk_njit(Ui, Minf, KTl, Vinf, H0, gam)
    if Hk < hklim:
        ds_floor = max(Ui[0], 1e-12) * (hklim * (1.0 + 0.113 * M2) + 0.29 * M2)
        if Ui[1] < ds_floor:
            Ui[1] = ds_floor


@njit(cache=True)
def _march_bl_side_njit(
    param_tuple,
    xi: np.ndarray,
    U: np.ndarray,
    Aux: np.ndarray,
    ue: np.ndarray,
    turb_out: np.ndarray,
    wake_flag: bool,
    is_airfoil: bool,
    i0: int,
    turb_init: bool,
    ncrit: float,
    use_nn_recovery: bool,
    thi: np.ndarray,
    Hi: np.ndarray,
    xi_trip: float = np.inf,
) -> Tuple[int, float]:
    """JIT-compiled single-surface BL marching loop replacing Python per-station Newton."""
    Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat, GB, GA, GC, CtauC, CtauE, _, _, _, _ = param_tuple
    N = len(xi)
    Hmaxl = 3.8
    Hmaxt = 2.5
    hklim = 1.00005 if wake_flag else 1.02

    turb_flag = turb_init
    tran = False
    tran_idx = -1
    tran_xt = 0.0
    Hktgt = 1.0
    ct = 0.0

    xi_Ip = np.empty(2, dtype=np.float64)
    U_Ip = np.empty((4, 2), dtype=np.float64)
    Aux_Ip = np.empty(2, dtype=np.float64)
    A4 = np.empty((4, 4), dtype=np.float64)
    b4 = np.empty(4, dtype=np.float64)
    Ui = np.empty(4, dtype=np.float64)
    R = np.zeros(3, dtype=np.float64)
    R_U = np.zeros((3, 8), dtype=np.float64)

    i = i0 + 1
    while i < N:
        for k in range(4):
            U[k, i] = U[k, i - 1]
        U[3, i] = ue[i]

        if tran:
            ct, _ = _get_cttr_njit(
                U[:, i], Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat, GA, GB, GC, CtauC, CtauE
            )
            U[2, i] = ct

        is_turb_step = tran or turb_flag
        turb_out[i] = is_turb_step
        direct = True
        nNewton = 30
        iNswitch = 15
        conv_st = False
        xt_val = 0.5 * (xi[i - 1] + xi[i])

        xi_Ip[0] = xi[i - 1]
        xi_Ip[1] = xi[i]
        Aux_Ip[0] = Aux[i - 1]
        Aux_Ip[1] = Aux[i]
        for r in range(4):
            U_Ip[r, 0] = U[r, i - 1]

        for iNewton in range(nNewton):
            for r in range(4):
                U_Ip[r, 1] = U[r, i]

            if tran:
                if abs(xi[i] - xi[i - 1]) < 1e-14:
                    M_fail = True
                else:
                    R, R_U, _, xt_val = _residual_transition_njit(
                        param_tuple, xi_Ip, U_Ip, Aux_Ip, wake_flag, xi_trip
                    )
                    M_fail = np.isnan(xt_val) or np.isnan(R[0]) or np.isnan(R[1]) or np.isnan(R[2])
                if M_fail:
                    xt_val = 0.5 * (xi[i - 1] + xi[i])
                    for k in range(4):
                        U[k, i] = U[k, i - 1]
                    U[3, i] = ue[i]
                    U[2, i] = ct
                    if use_nn_recovery:
                        conv_st = False
                        break
                    R[0] = 0.0
                    R[1] = 0.0
                    R[2] = 0.0
            else:
                R, R_U, _ = _residual_station_njit(
                    param_tuple, xi_Ip, U_Ip, Aux_Ip, turb_flag, wake_flag, False
                )

            rnorm = np.sqrt(R[0] * R[0] + R[1] * R[1] + R[2] * R[2])
            if np.isnan(rnorm) or np.isinf(rnorm):
                conv_st = False
                break
            if rnorm < 1e-10:
                conv_st = True
                break

            if direct:
                for r in range(3):
                    b4[r] = -R[r]
                    for c in range(3):
                        A4[r, c] = R_U[r, 4 + c]
                ok, dU = _solve_small_njit(A4, b4, 3)
                dU[3] = 0.0
            else:
                Hk, Hk_U = _get_Hk_njit(U[:, i], Minf, KTl, Vinf, H0, gam)
                for r in range(3):
                    b4[r] = -R[r]
                    for c in range(4):
                        A4[r, c] = R_U[r, 4 + c]
                b4[3] = Hktgt - Hk
                for c in range(4):
                    A4[3, c] = Hk_U[c]
                ok, dU = _solve_small_njit(A4, b4, 4)

            if not ok:
                conv_st = False
                break

            # Normalize updates by current station magnitudes (XFOIL MRCHUE parity)
            # so multiplicative growth across high-Re transition settles rapidly.
            dm = max(
                abs(dU[0] / max(abs(U[0, i]), 1e-12)),
                abs(dU[1] / max(abs(U[1, i]), 1e-12)),
            )
            if not direct:
                dm = max(dm, abs(dU[3] / max(abs(U[3, i]), 1e-12)))
            if is_turb_step:
                dm = max(dm, abs(dU[2] / max(abs(U[2, i]), 1e-12)))

            omega = 0.3 / dm if dm > 0.3 else 1.0
            for k in range(4):
                if k == 2 and (not is_turb_step) and direct:
                    # Pure laminar n does not couple back into th/ds; let it settle independently
                    dn_step = dU[2]
                    if dn_step > 50.0:
                        dn_step = 50.0
                    elif dn_step < -50.0:
                        dn_step = -50.0
                    Ui[2] = U[2, i] + dn_step
                else:
                    Ui[k] = U[k, i] + dU[k] * omega

            Ui[0] = max(Ui[0], 1e-10)
            Ui[1] = max(Ui[1], 1e-10)
            _dslim_njit(Ui, Minf, KTl, Vinf, H0, gam, hklim)

            if is_turb_step:
                if Ui[2] > 0.3:
                    Ui[2] = 0.3
                elif Ui[2] < 1e-7:
                    Ui[2] = 1e-7

            Hmax = Hmaxt if is_turb_step else Hmaxl
            Hk_ui, _ = _get_Hk_njit(Ui, Minf, KTl, Vinf, H0, gam)
            if direct and (Hk_ui > Hmax or iNewton > iNswitch):
                direct = False
                Hk_prev, _ = _get_Hk_njit(U[:, i - 1], Minf, KTl, Vinf, H0, gam)
                Hkr = (xi[i] - xi[i - 1]) / max(U[0, i - 1], 1e-12)
                if wake_flag:
                    H2 = Hk_prev
                    for _ in range(6):
                        H2 -= (H2 + 0.03 * Hkr * (H2 - 1.0) ** 3 - Hk_prev) / (
                            1.0 + 0.09 * Hkr * (H2 - 1.0) ** 2
                        )
                    Hktgt = max(H2, 1.01)
                elif tran:
                    dx_tr = max(xi[i] - xi[i - 1], 1e-14)
                    wf = max(0.0, min(1.0, (xi[i] - xt_val) / dx_tr))
                    Hk_t = Hk_prev - 0.15 * Hkr * wf
                    Hk_l = Hk_prev + 0.03 * Hkr * (1.0 - wf)
                    Hktgt = wf * Hk_t + (1.0 - wf) * Hk_l
                elif turb_flag:
                    Hktgt = Hk_prev - 0.15 * Hkr
                else:
                    Hktgt = Hk_prev + 0.03 * Hkr

                if not wake_flag:
                    Hktgt = max(Hktgt, Hmax)

                if iNewton > iNswitch:
                    for k in range(4):
                        U[k, i] = U[k, i - 1]
                    U[3, i] = ue[i]
                    if tran:
                        U[2, i] = ct
                else:
                    for k in range(4):
                        U[k, i] = Ui[k]
            else:
                for k in range(4):
                    U[k, i] = Ui[k]

        if not conv_st:
            if use_nn_recovery and is_airfoil and (tran or turb_flag) and len(thi) == N:
                if tran and U[2, i - 1] >= ncrit:
                    U[2, i - 1] = ncrit - 0.05
                U[0, i] = thi[i]
                U[1, i] = thi[i] * Hi[i]
                U[3, i] = ue[i]
                ct_nn, _ = _get_cteq_njit(
                    U[:, i], Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat, True, False, GA, GB, GC
                )
                if ct_nn > 0.3:
                    ct_nn = 0.3
                elif ct_nn < 1e-4:
                    ct_nn = 1e-4
                U[2, i] = ct_nn
            else:
                for k in range(4):
                    U[k, i] = U[k, i - 1]
                U[3, i] = ue[i]
                if is_airfoil:
                    xi_ratio = xi[i] / max(xi[i - 1], 1e-14)
                    ratio = xi_ratio ** 0.45
                    H_prev = U[1, i - 1] / max(U[0, i - 1], 1e-14)
                    U[0, i] = max(U[0, i - 1] * ratio, 1e-10)
                    U[1, i] = max(U[0, i] * H_prev, 1e-10)
                else:
                    rlen = (xi[i] - xi[i - 1]) / max(10.0 * U[1, i - 1], 1e-12)
                    U[1, i] = max((U[1, i - 1] + U[0, i - 1] * rlen) / (1.0 + rlen), 1e-10)
                for k in range(4):
                    Ui[k] = U[k, i]
                _dslim_njit(Ui, Minf, KTl, Vinf, H0, gam, hklim)
                U[1, i] = Ui[1]
                if tran:
                    ct_fb, _ = _get_cttr_njit(
                        U[:, i], Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat, GA, GB, GC, CtauC, CtauE
                    )
                    U[2, i] = max(1e-7, min(0.3, ct_fb))

        if not turb_flag and not tran:
            if U[2, i] > ncrit or (xi_trip < 1e29 and xi[i] >= xi_trip):
                tran = True
                continue
        if tran:
            tran_idx = i
            tran_xt = xt_val
            turb_flag = True
            tran = False

        i += 1

    return tran_idx, tran_xt


def _run_thwaites_init(M: SwiftFoil) -> bool:
    """Run compiled Thwaites/Falkner-Skan BL initialization across all 3 sides."""
    ueinv = get_ueinv(M)
    param_tuple = _param_to_tuple(M.param)
    nu = M.param.mu0 / M.param.rho0
    empty_nn = np.empty(0, dtype=np.float64)

    try:
        for side in range(3):
            Is = M.vsol.Is[side]
            xi = np.asarray(M.isol.xi[Is], dtype=np.float64)
            ue = np.asarray(ueinv[Is], dtype=np.float64)
            N = len(Is)
            U = np.zeros((4, N), dtype=np.float64)
            Aux = np.zeros(N, dtype=np.float64)
            turb_local = np.zeros(N, dtype=bool)

            uemax = np.max(np.abs(ue))
            ue = np.maximum(ue, 1e-8 * uemax)

            wake_flag = side == 2
            turb_flag = wake_flag
            if wake_flag:
                Aux[:] = M.vsol.wgap

            i0 = 0
            if side < 2:
                if xi[0] < 1e-8 * xi[-1]:
                    K, hitstag = ue[1] / xi[1], True
                    i0 = 1
                else:
                    K, hitstag = ue[0] / xi[0], False

                th, ds = thwaites_init(K, nu)
                xst = max(float(xi[i0]), 1e-6)
                Ust = _stagnation_newton_njit(param_tuple, K, xst, th, ds)

                if hitstag:
                    U[:, 0] = Ust
                    U[3, 0] = ue[0]
                U[:, i0] = Ust
                U[3, i0] = ue[i0]
            else:
                U[:, 0] = wake_init(M, ue[0])
                turb_local[0] = True

            xi_trip = _surface_trip_xi(M, side, xi)
            tran_idx, tran_xt = _march_bl_side_njit(
                param_tuple, xi, U, Aux, ue, turb_local, wake_flag, side < 2,
                i0, turb_flag, M.param.ncrit, False, empty_nn, empty_nn, xi_trip,
            )
            M.vsol.turb[Is] = turb_local
            M.glob.U[:, Is] = U
            if tran_idx >= 0:
                M.vsol.xt = tran_xt
                store_transition(M, side, tran_idx)

        return True
    except Exception:
        return False


def init_boundary_layer(M: SwiftFoil):
    ueinv = get_ueinv(M)

    M.glob.Nsys = M.foil.N + M.wake.N

    if not M.oper.initbl and M.glob.U.shape[1] == M.glob.Nsys:
        if hasattr(M.vsol, 'ueinv_prev') and len(M.vsol.ueinv_prev) == M.glob.Nsys:
            M.glob.U[3, :] += (ueinv - M.vsol.ueinv_prev)
        else:
            M.glob.U[3, :] = ueinv
        if M.param.Minf > 0.0:
            max_ue = _kt_max_ue(M.param, 0.90)
            M.glob.U[3, :] = np.clip(M.glob.U[3, :], -max_ue, max_ue)
        M.vsol.ueinv_prev = ueinv.copy()
        return

    M.vsol.ueinv_prev = ueinv.copy()
    M._nn_init_applied = False

    M.glob.U = np.zeros((4, M.glob.Nsys))
    M.vsol.turb = np.zeros(M.glob.Nsys, dtype=bool)
    M.vsol.Xt[0, 1] = M.param.xtr_lower
    M.vsol.Xt[1, 1] = M.param.xtr_upper

    if getattr(M.oper, "use_neural", False) and getattr(M.oper, "allow_amn", True):
        try:
            from .neural_init import apply_neural_overlay
            if apply_neural_overlay(M, thwaites_success=True):
                return
        except Exception:
            pass

    thwaites_success = _run_thwaites_init(M)

    # ====================================================================
    # 2. NEURAL SURROGATE FALLBACK (if Thwaites initialization failed)
    # ====================================================================
    if not thwaites_success and getattr(M.oper, "allow_amn", True):
        try:
            from .neural_init import apply_neural_overlay

            success = apply_neural_overlay(M, thwaites_success)

            if (
                not success
                and M.glob.U.ndim == 2
                and M.glob.U.shape == (4, M.glob.Nsys)
                and len(M.vsol.Is) > 2
                and len(M.vsol.Is[0]) > 0
                and len(M.vsol.Is[1]) > 0
                and len(M.vsol.Is[2]) > 0
            ):
                iw_start = M.vsol.Is[2][0]
                il = M.vsol.Is[0][-1]
                iu = M.vsol.Is[1][-1]
                if (
                    np.all(np.isfinite(M.glob.U[:, [il, iu]]))
                    and M.glob.U[0, il] > 1e-12
                    and M.glob.U[0, iu] > 1e-12
                ):
                    ue_te = 0.5 * (M.glob.U[3, il] + M.glob.U[3, iu])
                    M.glob.U[:, iw_start] = wake_init(M, max(ue_te, 1e-3))
                    M.vsol.turb[iw_start] = True

                    alpha_rad = np.radians(M.oper.alpha)
                    u_inf_x = M.param.Vinf * np.cos(alpha_rad)

                    for i in range(iw_start + 1, M.glob.Nsys):
                        M.glob.U[:, i] = M.glob.U[:, i - 1]
                        M.glob.U[3, i] = M.glob.U[3, i - 1] * 0.8 + u_inf_x * 0.2
                        M.vsol.turb[i] = True

        except Exception as e:
            pass


def _compute_trip_xi(
    foil_x0: np.ndarray,
    Is,
    xi_surf: np.ndarray,
    xtr: float,
) -> float:
    """Map forced transition x/c location on surface ``Is`` to arc-length ``xi``."""
    if xtr >= 1.0 or len(Is) < 2:
        return np.inf
    xs = foil_x0[Is]
    i_min = int(np.argmin(xs))
    x_le = float(xs[i_min])
    # Match XFOIL XIFSET: if stagnation sits downstream of xtr on this side, forced trip does not apply
    if xtr < x_le - 1e-3:
        return np.inf
    if xtr <= x_le:
        if i_min + 1 < len(xi_surf):
            return float(xi_surf[i_min] + 1e-4 * (xi_surf[i_min + 1] - xi_surf[i_min]))
        return float(xi_surf[i_min])
    for k in range(i_min + 1, len(xs)):
        if xs[k] >= xtr:
            dx_geom = xs[k] - xs[k - 1]
            frac = (xtr - xs[k - 1]) / dx_geom if dx_geom > 1e-12 else 0.0
            frac = max(0.0, min(1.0, frac))
            return float(xi_surf[k - 1] + frac * (xi_surf[k] - xi_surf[k - 1]))
    return np.inf


def _surface_trip_xi(M: SwiftFoil, si: int, xi_surf: np.ndarray) -> float:
    """Return surface-specific forced-trip arc-length ``xi`` for surface ``si`` (wake -> inf)."""
    if si == 2:
        return np.inf
    xtr = M.param.xtr_lower if si == 0 else M.param.xtr_upper
    return _compute_trip_xi(M.foil.x[0, :], M.vsol.Is[si], xi_surf, xtr)


def store_transition(M: SwiftFoil, si: int, i: int):
    xt = M.vsol.xt
    i0, i1 = M.vsol.Is[si][i - 1], M.vsol.Is[si][i]
    xi0, xi1 = M.isol.xi[i0], M.isol.xi[i1]

    assert i0 < M.foil.N and i1 < M.foil.N, "Can only store transition on airfoil"

    x0, x1 = M.foil.x[0, i0], M.foil.x[0, i1]
    
    # Calculate geometric transition point
    x_trans = x0 + (xt - xi0) / (xi1 - xi0) * (x1 - x0)
    
    # Clamp strictly to [0.0, 1.0] to prevent unphysical 1.017 readouts
    x_trans = max(0.0, min(1.0, x_trans))

    M.vsol.Xt[si, 0] = xt
    M.vsol.Xt[si, 1] = x_trans

def update_transition(M: SwiftFoil):
    locked = getattr(M, "_tran_locked", [False, False])
    reversals = getattr(M, "_tran_reversals", [0, 0])
    last_dir = getattr(M, "_tran_last_dir", [0, 0])

    for si in range(2):
        if locked[si]:
            continue
        Is = M.vsol.Is[si]
        N = len(Is)

        turb_indices = np.where(M.vsol.turb[Is])[0]
        ilam0 = turb_indices[0] - 1 if len(turb_indices) > 0 else N - 1

        sa = M.glob.U[2, Is].copy()
        xi = M.isol.xi[Is]
        xi_trip = _surface_trip_xi(M, si, xi)
        ilam = march_amplification(M, si)
        ilam = max(0, min(N - 1, ilam))

        # When march_amplification freezes on an unsolvable transition interval whose
        # actual coupled (U1, U2) amplification cannot reach ncrit at x2, advance by 1 station.
        if (
            ilam == ilam0
            and 0 <= ilam0 < N - 2
            and (xi_trip >= 1e29 or xi[ilam0 + 1] < xi_trip)
            and M.glob.U[2, Is[ilam0]] < M.param.ncrit - 0.5
            and (M.param.Minf >= 0.4 or M.glob.U[2, Is[ilam0 + 1]] >= 0.30)
        ):
            g1, g2 = Is[ilam0], Is[ilam0 + 1]
            dx_tr = float(xi[ilam0 + 1] - xi[ilam0])
            if dx_tr > 1e-12:
                p = M.param
                d1, _ = _get_damp_njit(
                    M.glob.U[:, g1], p.Minf, p.KTl, p.Vinf, p.H0, p.gam, p.rho0, p.mu0, p.Tsrat, p.ncrit
                )
                Ut_chk = M.glob.U[:, g2].copy()
                Ut_chk[2] = p.ncrit
                d2, _ = _get_damp_njit(
                    Ut_chk, p.Minf, p.KTl, p.Vinf, p.H0, p.gam, p.rho0, p.mu0, p.Tsrat, p.ncrit
                )
                n_end = float(M.glob.U[2, g1]) + 0.5 * dx_tr * (d1 + d2)
                if n_end < p.ncrit - 0.05:
                    ilam = ilam0 + 1
                    sa[ilam] = min(max(n_end, float(M.glob.U[2, g1])), p.ncrit - 0.1)

        if ilam < ilam0:
            # Forced trip shifted upstream due to stagnation movement must always update
            forced_upstream = (xi_trip < 1e29) and (xi[ilam0] >= xi_trip)
            n_at_old_front = sa[ilam0] if (0 <= ilam0 < N) else 0.0
            if (not forced_upstream) and n_at_old_front < M.param.ncrit + 0.05 and ilam0 - ilam <= 1:
                M.glob.U[2, Is] = sa[:]
                continue

            if last_dir[si] == 1 and ilam0 - ilam <= 2:
                reversals[si] += 1
                if reversals[si] >= 2:
                    # Lock on the upstream transition side (never freeze on a stalled downstream step)
                    locked[si] = True
            last_dir[si] = -1

            sa0, _ = get_cttr(M.glob.U[:, Is[ilam + 1]], M.param, turb=True)
            sa1 = M.glob.U[2, Is[ilam0 + 1]] if (0 <= ilam0 < N - 1) else sa0
            dx = xi[min(max(0, ilam0 + 1), N - 1)] - xi[ilam + 1]

            for i in range(ilam + 1, max(ilam + 1, ilam0 + 1)):
                f = 0.0 if dx == 0.0 or i == ilam + 1 else (xi[i] - xi[ilam + 1]) / dx
                if (ilam + 1) == ilam0:
                    f = 1.0
                val = sa0 + f * (sa1 - sa0)
                M.glob.U[2, Is[i]] = val if val > 1e-12 else 1e-12

            # Strictly enforce continuous turbulent downstream boundary layer
            M.vsol.turb[Is[ilam + 1:]] = True
            M.vsol.turb[Is[:ilam + 1]] = False

        elif ilam > ilam0:
            # Transition moved downstream
            n_at_turb_front = M.glob.U[2, Is[ilam0]] if (0 <= ilam0 < N) else 0.0
            if n_at_turb_front > M.param.ncrit - 0.3 and ilam - ilam0 <= 1:
                M.glob.U[2, Is] = sa[:]
                continue

            if last_dir[si] == -1 and ilam - ilam0 <= 2:
                reversals[si] += 1
                if reversals[si] >= 2:
                    locked[si] = True
                    M.glob.U[2, Is] = sa[:]
                    continue
            last_dir[si] = 1

            # Prevent catastrophic downstream jump across already-turbulent low-H stations
            if ilam - ilam0 > 3 and ilam0 < N - 1:
                ilam = min(N - 1, ilam0 + 2)
                for i in range(ilam0 + 1, ilam + 1):
                    M.glob.U[2, Is[i]] = min(M.param.ncrit - 0.1, M.glob.U[2, Is[i]])

            # Restore sqrt(Ctau) on stations that remain turbulent; never leave laminar n there
            if ilam + 1 < N:
                M.glob.U[2, Is[ilam + 1:]] = sa[ilam + 1:]
                M.vsol.turb[Is[ilam + 1:]] = True
            M.vsol.turb[Is[:ilam + 1]] = False
            if ilam == ilam0 + 1 and sa[ilam] > M.glob.U[2, Is[ilam]]:
                M.glob.U[2, Is[ilam]] = sa[ilam]




from .boundary_layer import _get_damp_njit

@njit(cache=True)
def _march_amplification_njit(
    U: np.ndarray,    # shape (4, N) — writable copy
    xi: np.ndarray,   # arc-length coordinates for these stations
    turb: np.ndarray, # bool flags
    Minf: float, KTl: float, Vinf: float, H0: float, gam: float,
    rho0: float, mu0: float, Tsrat: float, ncrit: float,
    i0: int = 0,
    xi_trip: float = np.inf,
) -> int:
    """Issue 9 fix: Fully JIT-compiled amplification march.
    Old version dispatched get_damp+upwind from Python per station (~1.6ms/call).
    This version runs entirely inside Numba — zero Python overhead."""
    N = U.shape[1]
    U[2, 0] = 0.0
    i = 1

    while i < N:
        U1 = U[:, i - 1]
        U2 = U[:, i].copy()
        dx = xi[i] - xi[i - 1]

        if turb[i] and dx > 1e-14:
            # Estimate hypothetical laminar state preserving upstream shape factor H1
            # so already-turbulent low-H stations do not quench TS growth calculation.
            xi_ratio = xi[i] / max(xi[i - 1], 1e-12)
            scale = xi_ratio ** 0.45
            U2[0] = max(U1[0] * scale, 1e-12)
            U2[1] = max(U1[1] * scale, 1e-12)
            U[0, i] = U2[0]
            U[1, i] = U2[1]
            damp1_init, _ = _get_damp_njit(U1, Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat, ncrit)
            U2[2] = U1[2] + damp1_init * dx
        elif turb[i]:
            U2[2] = U1[2] * 1.01

        nNewton = 30
        for iNewton in range(nNewton):
            damp1, damp1_U1 = _get_damp_njit(U1, Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat, ncrit)
            damp2, damp2_U2 = _get_damp_njit(U2, Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat, ncrit)
            # Simple midpoint upwind average (weight = 0.5)
            damp = 0.5 * damp1 + 0.5 * damp2
            damp_U6 = 0.5 * damp2_U2[2]   # only the U2[2] component needed

            Ramp = U2[2] - U1[2] - damp * dx
            if abs(Ramp) < 1e-11:
                break

            Ramp_dU2 = 1.0 - damp_U6 * dx
            if abs(Ramp_dU2) < 1e-15:
                break
            dU = -Ramp / Ramp_dU2
            dmax = 25.0 * (1.01 - iNewton / nNewton)
            if abs(dU) > dmax:
                dU = dU * dmax / abs(dU)
            U2[2] += dU

        if U2[2] > ncrit or (i > i0 and xi_trip < 1e29 and xi[i] >= xi_trip):
            break
        else:
            U[2, i] = U2[2]

        i += 1

    return i - 1


def march_amplification(M: SwiftFoil, si: int) -> int:
    """Orchestrates the JIT-compiled amplification march for surface si."""
    Is = M.vsol.Is[si]
    U_local = M.glob.U[:, Is].copy()   # writable local copy
    turb = np.asarray(M.vsol.turb[Is], dtype=np.bool_)
    xi = np.asarray(M.isol.xi[Is], dtype=np.float64)
    i0 = 1 if si < 2 and len(xi) > 1 and xi[0] < 1e-8 * xi[-1] else 0
    xi_trip = _surface_trip_xi(M, si, xi)

    p = M.param
    ilam = _march_amplification_njit(
        U_local, xi, turb,
        p.Minf, p.KTl, p.Vinf, p.H0, p.gam,
        p.rho0, p.mu0, p.Tsrat, p.ncrit,
        i0, xi_trip,
    )

    # Write marched amplification factors only up to ilam (never clobber turbulent Ctau)
    end_lam = min(max(0, ilam) + 1, len(Is))
    M.glob.U[2, Is[:end_lam]] = U_local[2, :end_lam]
    return ilam
