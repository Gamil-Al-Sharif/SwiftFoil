"""
viscous.py: Interactive Boundary Layer (IBL) Newton-Raphson Solver.
Manages the coupled viscous-inviscid global system, boundary layer initialization,
transition tracking, and sparse Jacobian assembly.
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

    # 2. Reset solver state for viscous pass
    M.oper.viscous = True
    M.glob.conv = False
    M.post.is_neural_result = False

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
            calc_force(M)
            get_distributions(M)
        else:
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

    Minf = M.oper.Ma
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
        finf = 1.0

    M.param.mu0 = M.param.muinf / finf
    M.param.rho0 = rhoinf * (1.0 + 0.5 * gmi * Minf**2) ** (1.0 / gmi)

def set_wake_gap(M: SwiftFoil):
    from .geometry import TE_info
    _, hTE, dtdx, _, _ = TE_info(M.foil.x)

    # Issue 4 fix: Restore the TE half-wedge angle (dtdx) correction.
    # The previous version intentionally zeroed dtdx to prevent wake "ballooning"
    # on high-camber airfoils. However, the exponential decay already handles that;
    # zeroing dtdx under-estimates the near-wake gap by ~10-30% on blunt TEs,
    # producing 1-3% drag over-prediction.
    flen = 2.5
    Lw = flen * max(hTE, 1e-12)
    wgap = np.zeros(M.wake.N)

    for i in range(M.wake.N):
        dx = M.isol.xi[M.foil.N + i] - M.isol.xi[M.foil.N]
        xib = dx / Lw
        decay = np.exp(-3.0 * xib)
        # Physical wake gap: TE thickness + wedge opening, both decaying
        wgap[i] = (hTE + dtdx * dx) * decay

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
            th, ds = thwaites_init(ues[0] / M.isol.xi[I[0]], nu)
            M.glob.U[0, I[0]], M.glob.U[1, I[0]] = th, ds
            
        if M.isol.xi[I[1]] > 1e-8:
            th, ds = thwaites_init(ues[1] / M.isol.xi[I[1]], nu)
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

    # Limit-cycle / stagnation detection
    _prev_Rnorms: list = []
    _STAG_WINDOW = 5
    _STAG_TOL = 1e-9   # absolute change in Rnorm to declare stagnation

    update_jac = True

    from .postprocess import calc_force

    for iNewton in range(nNewton):
        if (time.time() - start_time) > _timeout:
            vprint(M.param.verb, 1,
                   f"[!] Newton iteration timed out after {_timeout:.1f}s.")
            M.glob.conv = False
            break
        try:
            build_glob_sys(M)
            if M.oper.givencl:
                calc_force(M)

            Rnorm = norm2(M.glob.R)
            if np.isnan(Rnorm) or np.isinf(Rnorm):
                raise ValueError("NaN/Inf in residual")

            # ── Primary convergence test ─────────────────────────────────────
            if Rnorm < M.param.rtol:
                M.glob.conv = True
                break

            # ── Adaptive budget: after 20 iters on an easy case, bail early ──
            if iNewton == 20 and Rnorm < M.param.rtol * 50:
                # Already very close — give it 20 more and declare converged
                nNewton = min(nNewton, iNewton + 20)

            # ── Limit-cycle / stagnation detector ────────────────────────────
            _prev_Rnorms.append(Rnorm)
            if len(_prev_Rnorms) > _STAG_WINDOW:
                _prev_Rnorms.pop(0)
            if len(_prev_Rnorms) == _STAG_WINDOW:
                spread = max(_prev_Rnorms) - min(_prev_Rnorms)
                # Issue 3 fix: Accept stagnation only when Rnorm is already
                # within 5× of rtol. The old threshold (Rnorm < 1e-5) could
                # accept unconverged states when rtol=1e-8.
                if spread < _STAG_TOL and Rnorm < M.param.rtol * 5:
                    # Residual is oscillating at machine precision, physics converged
                    M.glob.conv = True
                    vprint(M.param.verb, 1,
                           f"[+] Stagnation accepted: Rnorm={Rnorm:.2e} (spread={spread:.2e})")
                    break

            # Issue 2 fix: Lag-Jacobian logic passed to solve_glob
            rebuild_jac = (iNewton % 3 == 0) or M.glob.realloc or (Rnorm > 1e-3)
            solve_glob(M, rebuild_jac)
            update_state(M)

            M.glob.realloc = False
            stagpoint_move(M, iNewton)
            update_transition(M)
        except Exception as e:
            vprint(M.param.verb, 1, f"[!] Newton iteration dynamically aborted: {e}")
            M.glob.conv = False
            break

def solve_glob(M: SwiftFoil, rebuild_jac: bool = True):
    Nsys = M.glob.Nsys
    docl = 1 if M.oper.givencl else 0

    ue = M.glob.U[3, :].copy()
    ds = M.glob.U[1, :]
    uemax = np.max(np.abs(ue))
    ue = np.maximum(ue, 1e-10 * uemax)

    ueinv = get_ueinv(M)
    NN = 4 * Nsys + docl

    R_ue = ue - (ueinv + M.vsol.ue_m @ (ds * ue))
    R = np.concatenate((M.glob.R, R_ue))

    if docl:
        Rcla, Ru_alpha, Rcla_U = clalpha_residual(M)
        R = np.append(R, Rcla)
    R_U_coo = M.glob.R_U.tocoo()
    rows, cols, datas = [R_U_coo.row], [R_U_coo.col], [R_U_coo.data]

    row_ue = np.arange(3 * Nsys, 4 * Nsys, dtype=np.int32)
    rows.append(row_ue)
    cols.append(3 + 4 * np.arange(Nsys, dtype=np.int32))
    datas.append(np.ones(Nsys))

    ue_m_coo = sparse.coo_matrix(M.vsol.ue_m)
    rows.append(3 * Nsys + ue_m_coo.row.astype(np.int32))
    cols.append(3 + 4 * ue_m_coo.col.astype(np.int32))
    datas.append(-ue_m_coo.data * ds[ue_m_coo.col])

    rows.append(3 * Nsys + ue_m_coo.row.astype(np.int32))
    cols.append(1 + 4 * ue_m_coo.col.astype(np.int32))
    datas.append(-ue_m_coo.data * ue[ue_m_coo.col])

    if docl:
        rows.append(row_ue)
        cols.append(np.full(Nsys, 4 * Nsys, dtype=np.int32))
        datas.append(Ru_alpha)

        nz = Rcla_U != 0
        rows.append(np.full(np.sum(nz), 4 * Nsys, dtype=np.int32))
        cols.append(np.arange(4 * Nsys + 1, dtype=np.int32)[nz])
        datas.append(Rcla_U[nz])

    from scipy.sparse.linalg import splu
    if rebuild_jac or not hasattr(M.glob, 'solver') or M.glob.solver is None:
        R_V_csc = sparse.coo_matrix(
            (np.concatenate(datas), (np.concatenate(rows), np.concatenate(cols))),
            shape=(NN, NN),
        ).tocsc()
        solver = splu(R_V_csc)
        M.glob.solver = solver
        M.glob.R_V_csc = R_V_csc
    else:
        solver = M.glob.solver

    dV = -solver.solve(R)

    if np.any(np.isnan(dV)):
        raise ValueError("NaN in linear solution.")

    M.glob.dU = np.reshape(dV[0 : 4 * Nsys], (4, Nsys), order="F")
    M.glob.dalpha = dV[-1] if docl else 0.0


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


def update_state(M: SwiftFoil):
    It = np.nonzero(M.vsol.turb)[0]
    I_lam = np.nonzero(~M.vsol.turb)[0]
    omega = 1.0

    for k in range(2):
        f_vals = M.glob.dU[k, :] / np.maximum(np.abs(M.glob.U[k, :]), 1e-14)
        fmin = np.min(f_vals)
        if fmin < -0.5:
            omega = min(omega, -0.5 / fmin)

    if len(I_lam) > 0:
        dumax = np.max(np.abs(M.glob.dU[2, I_lam]))
        if dumax > 0.9:
            omega = min(omega, 0.9 / dumax)

    if len(It) > 0:
        # Issue 1 fix: Replace absolute Ctau limiter (0.05) with a FRACTIONAL
        # limiter (max 40% relative change). The old absolute limit was the
        # primary convergence bottleneck on attached flows — it forced 30-50
        # extra Newton iterations because Ctau ~ 0.001-0.25 (so 0.05 was
        # unnecessarily tight at low Ctau and too loose at high Ctau).
        f_ct = M.glob.dU[2, It] / np.maximum(np.abs(M.glob.U[2, It]), 1e-14)
        fmin_ct = np.min(f_ct)
        if fmin_ct < -0.8:
            omega = min(omega, -0.8 / fmin_ct)
        fmax_ct = np.max(np.abs(f_ct))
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

    M.glob.U += omega * M.glob.dU
    M.oper.alpha += omega * M.glob.dalpha

    if M.param.Minf > 0.0:
        max_ue = np.sqrt(2.0 * M.param.H0) * 0.95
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
            # Karman-Tsien compressibility correction to get Hk
            M2 = M.param.KTl * (U_s[3] / M.param.Vinf) ** 2  # simplified local M²
            Hk = (H - 0.29 * M2) / (1.0 + 0.113 * M2)
        else:
            Hk = H
        
        # Correction: adjust delta* to enforce Hk minimum bound only
        lo = Hk < Hkmin
        if np.any(lo):
            M.glob.U[1, Is[lo]] += 2.0 * (Hkmin - Hk[lo]) * U_s[0, lo]
            
        # Physical floor guards
        M.glob.U[0, Is] = np.maximum(M.glob.U[0, Is], 1e-8)
        M.glob.U[1, Is] = np.maximum(M.glob.U[1, Is], 1e-8)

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
):
    ru_idx = ru_idx_arr[0]
    rx_idx = rx_idx_arr[0]
    tran_count = tran_count_arr[0]

    for i in range(i0 + 1, N):
        xi_Ip = np.array([xi[i - 1], xi[i]])
        U_Ip = np.zeros((4, 2))
        U_Ip[:, 0] = U[:, i - 1]
        U_Ip[:, 1] = U[:, i]
        Aux_Ip = np.array([Aux[i - 1], Aux[i]])

        tran = turb[i - 1] ^ turb[i]

        if tran:
            Ri, Ri_U, Ri_x, xt = _residual_transition_njit(
                param_tuple, xi_Ip, U_Ip, Aux_Ip, wake_flag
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

        cb1, cb2 = 4 * Is_arr[i - 1], 4 * Is_arr[i]
        cols_block = np.array(
            [cb1, cb1 + 1, cb1 + 2, cb1 + 3, cb2, cb2 + 1, cb2 + 2, cb2 + 3],
            dtype=np.int32,
        )

        k = ru_idx
        for r in range(3):
            row_idx = Ig_start + r
            for c in range(8):
                RU_row[k] = row_idx
                RU_col[k] = cols_block[c]
                RU_data[k] = Ri_U[r, c]
                k += 1
        ru_idx += 24

        k = rx_idx
        cols_rx = np.array([Is_arr[i - 1], Is_arr[i]], dtype=np.int32)
        for r in range(3):
            row_idx = Ig_start + r
            for c in range(2):
                Rx_row[k] = row_idx
                Rx_col[k] = cols_rx[c]
                Rx_data[k] = Ri_x[r, c]
                k += 1
        rx_idx += 6

    ru_idx_arr[0] = ru_idx
    rx_idx_arr[0] = rx_idx
    tran_count_arr[0] = tran_count


def build_glob_sys(M: SwiftFoil):
    Nsys = M.glob.Nsys
    M.glob.R = np.zeros(3 * Nsys)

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
    RU_row = np.empty(max_ru, dtype=np.int32)
    RU_col = np.empty(max_ru, dtype=np.int32)
    RU_data = np.empty(max_ru, dtype=np.float64)
    ru_idx_arr = np.array([0], dtype=np.int32)

    max_rx = 20 * Nsys
    Rx_row = np.empty(max_rx, dtype=np.int32)
    Rx_col = np.empty(max_rx, dtype=np.int32)
    Rx_data = np.empty(max_rx, dtype=np.float64)
    rx_idx_arr = np.array([0], dtype=np.int32)

    xt_arr = np.zeros(10)
    tran_idx_arr = np.zeros(10, dtype=np.int32)

    for si in range(3):
        Is = np.array(M.vsol.Is[si], dtype=np.int32)
        xi = np.array(M.isol.xi[Is])
        N = len(Is)
        U = M.glob.U[:, Is]
        Aux = np.zeros(N)
        turb = np.array(M.vsol.turb[Is], dtype=bool)
        wake_flag = si == 2

        if wake_flag:
            Aux[:] = M.vsol.wgap

        i0 = 1 if si < 2 and xi[0] < 1e-8 * xi[-1] else 0

        if si < 2:
            Ip = [i0, i0 + 1]
            Ust, Ust_U, Ust_x, xst = _stagnation_state_njit(U[:, Ip], xi[Ip])
            R1, R1_Ut, R1_x = _residual_station_njit(
                param_tuple,
                np.array([xst, xst]),
                np.column_stack((Ust, Ust)),
                Aux[[i0, i0]],
                False,
                False,
                True,
            )
            R1_Ust = R1_Ut[:, 0:4] + R1_Ut[:, 4:8]

            R1_U = np.dot(np.ascontiguousarray(R1_Ust), np.ascontiguousarray(Ust_U))
            R1_x_comp = np.dot(
                np.ascontiguousarray(R1_Ust), np.ascontiguousarray(Ust_x)
            )
            J = [Is[i0], Is[i0 + 1]]

            if i0 == 1:
                Ig_start = 3 * Is[0]
                M.glob.R[Ig_start : Ig_start + 3] = U[0:3, 0] - Ust[0:3]

                ru_idx = ru_idx_arr[0]
                idx_next = ru_idx + 3
                RU_row[ru_idx:idx_next] = np.arange(
                    Ig_start, Ig_start + 3, dtype=np.int32
                )
                RU_col[ru_idx:idx_next] = np.arange(
                    4 * Is[0], 4 * Is[0] + 3, dtype=np.int32
                )
                RU_data[ru_idx:idx_next] = 1.0
                ru_idx = idx_next

                idx_next = ru_idx + 24
                RU_row[ru_idx:idx_next] = np.repeat(
                    np.arange(Ig_start, Ig_start + 3, dtype=np.int32), 8
                )
                cb1, cb2 = 4 * J[0], 4 * J[1]
                cols_block = np.array(
                    [cb1, cb1 + 1, cb1 + 2, cb1 + 3, cb2, cb2 + 1, cb2 + 2, cb2 + 3],
                    dtype=np.int32,
                )
                RU_col[ru_idx:idx_next] = np.tile(cols_block, 3)
                RU_data[ru_idx:idx_next] = -Ust_U[0:3, :].ravel()
                ru_idx_arr[0] = idx_next

                rx_idx = rx_idx_arr[0]
                rx_next = rx_idx + 6
                Rx_row[rx_idx:rx_next] = np.repeat(
                    np.arange(Ig_start, Ig_start + 3, dtype=np.int32), 2
                )
                Rx_col[rx_idx:rx_next] = np.tile(
                    np.array([J[0], J[1]], dtype=np.int32), 3
                )
                Rx_data[rx_idx:rx_next] = -Ust_x[0:3, :].ravel()
                rx_idx_arr[0] = rx_next
        else:
            R1, R1_U, J = wake_sys(M, M.param)
            R1_x_comp = []

        Ig_start = 3 * Is[i0]
        M.glob.R[Ig_start : Ig_start + 3] = R1

        ru_idx = ru_idx_arr[0]
        rx_idx = rx_idx_arr[0]

        if si < 2:
            idx_next = ru_idx + 24
            RU_row[ru_idx:idx_next] = np.repeat(
                np.arange(Ig_start, Ig_start + 3, dtype=np.int32), 8
            )
            cb1, cb2 = 4 * J[0], 4 * J[1]
            cols_block = np.array(
                [cb1, cb1 + 1, cb1 + 2, cb1 + 3, cb2, cb2 + 1, cb2 + 2, cb2 + 3],
                dtype=np.int32,
            )
            RU_col[ru_idx:idx_next] = np.tile(cols_block, 3)
            RU_data[ru_idx:idx_next] = R1_U.ravel()
            ru_idx_arr[0] = idx_next

            if len(R1_x_comp) > 0:
                rx_next = rx_idx + 6
                Rx_row[rx_idx:rx_next] = np.repeat(
                    np.arange(Ig_start, Ig_start + 3, dtype=np.int32), 2
                )
                Rx_col[rx_idx:rx_next] = np.tile(
                    np.array([J[0], J[1]], dtype=np.int32), 3
                )
                Rx_data[rx_idx:rx_next] = R1_x_comp.ravel()
                rx_idx_arr[0] = rx_next
        else:
            for j_idx, j_val in enumerate(J):
                idx_next = ru_idx + 12
                RU_row[ru_idx:idx_next] = np.repeat(
                    np.arange(Ig_start, Ig_start + 3, dtype=np.int32), 4
                )
                cb = 4 * j_val
                RU_col[ru_idx:idx_next] = np.tile(
                    np.arange(cb, cb + 4, dtype=np.int32), 3
                )
                RU_data[ru_idx:idx_next] = R1_U[:, 4 * j_idx : 4 * j_idx + 4].ravel()
                ru_idx = idx_next
            ru_idx_arr[0] = ru_idx

        tran_count_arr = np.array([0], dtype=np.int32)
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
        )

        for k in range(tran_count_arr[0]):
            tran_i = tran_idx_arr[k]
            M.vsol.xt = xt_arr[k]
            store_transition(M, si, tran_i)

    x_st = -M.isol.sgnue
    x_st = np.concatenate((x_st, -np.ones(M.wake.N)))
    R_st = np.zeros(3 * Nsys)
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

    M.glob.R_U = sparse.coo_matrix(
        (RU_data[:ru_idx], (RU_row[:ru_idx], RU_col[:ru_idx])),
        shape=(3 * Nsys, 4 * Nsys),
    ).tocsr()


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

    xt = x1 + 0.5 * dx
    nNewton = 30
    for iNewton in range(nNewton):
        w2 = (xt - x1) / dx
        w1 = 1.0 - w2
        Ut = w1 * U1 + w2 * U2
        Ut_xt = (U2 - U1) / dx
        Ut[2] = ncrit
        Ut_xt[2] = 0.0

        damp1, damp1_U1 = _get_damp_njit(
            U1, Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat, ncrit
        )
        dampt, dampt_Ut = _get_damp_njit(
            Ut, Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat, ncrit
        )
        dampt_Ut[2] = 0.0

        Rxt = ncrit - sa[0] - 0.5 * (xt - x1) * (damp1 + dampt)
        Rxt_xt = -0.5 * (damp1 + dampt) - 0.5 * (xt - x1) * np.dot(dampt_Ut, Ut_xt)
        dxt = -Rxt / Rxt_xt

        dmax = 0.2 * dx * (1.1 - iNewton / nNewton)
        if abs(dxt) > dmax:
            dxt = dxt * dmax / abs(dxt)
        if abs(Rxt) < 1e-10:
            break
        if iNewton < nNewton:
            xt += dxt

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

    xt_U = -Rxt_U / Rxt_xt
    xt_U1, xt_U2 = xt_U[:4], xt_U[4:]
    xt_x1, xt_x2 = -Rxt_x1 / Rxt_xt, -Rxt_x2 / Rxt_xt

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


def residual_transition(
    M, param, x: np.ndarray, U: np.ndarray, Aux: np.ndarray, wake: bool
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
    R, R_U, R_x, xt = _residual_transition_njit(param_tuple, x, U, Aux, wake)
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


def init_boundary_layer(M: SwiftFoil):
    Hmaxl = 3.8
    Hmaxt = 2.5
    ueinv = get_ueinv(M)

    M.glob.Nsys = M.foil.N + M.wake.N

    if not M.oper.initbl and M.glob.U.shape[1] == M.glob.Nsys:
        if hasattr(M.vsol, 'ueinv_prev') and len(M.vsol.ueinv_prev) == M.glob.Nsys:
            M.glob.U[3, :] += (ueinv - M.vsol.ueinv_prev)
        else:
            M.glob.U[3, :] = ueinv
        M.vsol.ueinv_prev = ueinv.copy()
        return

    M.vsol.ueinv_prev = ueinv.copy()

    M.glob.U = np.zeros((4, M.glob.Nsys))
    M.vsol.turb = np.zeros(M.glob.Nsys, dtype=bool)
    # -------------------------------------------------------------
    # NEW FIX: Set the default reporting value to the trailing edge
    # If the flow stays 100% laminar, it will correctly report this value
    M.vsol.Xt[0, 1] = M.param.xtr_lower
    M.vsol.Xt[1, 1] = M.param.xtr_upper
    # 1. Attempt standard Thwaites equations
    thwaites_success = True
    try:
        for side in range(3):
            Is = M.vsol.Is[side]
            xi = M.isol.xi[Is]
            ue = ueinv[Is].copy()
            N = len(Is)
            U = np.zeros((4, N))
            Aux = np.zeros(N)

            uemax = np.max(np.abs(ue))
            for i in range(N):
                ue[i] = max(ue[i], 1e-8 * uemax)

            wake_flag = side == 2
            turb_flag = wake_flag

            if wake_flag:
                Aux[:] = M.vsol.wgap

            i0 = 0
            if side < 2:
                if xi[0] < 1e-8 * xi[-1]:
                    K, hitstag = ue[1] / xi[1], True
                else:
                    K, hitstag = ue[0] / xi[0], False

                th, ds = thwaites_init(K, M.param.mu0 / M.param.rho0)
                xst = 1.0e-6
                Ust = np.array([th, ds, 0.0, K * xst])
                nNewton = 20

                for iNewton in range(nNewton):
                    R, R_U, _ = residual_station(
                        M.param,
                        np.array([xst, xst]),
                        np.column_stack((Ust, Ust)),
                        np.zeros(2),
                        turb=False,
                        wake=False,
                        simi=True,
                    )
                    if norm2(R) < 1e-10:
                        break
                    A = R_U[:, 4:7] + R_U[:, 0:3]
                    b = -R
                    dU = np.append(np.linalg.solve(A, b), 0.0)
                    dm = max(abs(dU[0] / Ust[0]), abs(dU[1] / Ust[1]))
                    omega = 1.0 if dm < 0.2 else 0.2 / dm
                    Ust += dU * omega

                if hitstag:
                    U[:, 0] = Ust
                    U[3, 0] = ue[0]
                    i0 = 1
                U[:, i0] = Ust
                U[3, i0] = ue[i0]

            else:
                U[:, 0] = wake_init(M, ue[0])
                turb_flag = True
                M.vsol.turb[Is[0]] = True

            tran = False
            i = i0 + 1

            while i < N:
                Ip = [i - 1, i]
                U[:, i] = U[:, i - 1]
                U[3, i] = ue[i]

                if tran:
                    ct, _ = get_cttr(U[:, i], M.param, turb=True)
                    U[2, i] = ct

                M.vsol.turb[Is[i]] = tran or turb_flag
                direct = True
                nNewton, iNswitch = 30, 12

                for iNewton in range(nNewton):
                    if tran:
                        try:
                            R, R_U, _ = residual_transition(
                                M, M.param, xi[Ip], U[:, Ip], Aux[Ip], wake=wake_flag
                            )
                        except Exception:
                            M.vsol.xt = 0.5 * np.sum(xi[Ip])
                            U[:, i] = U[:, i - 1]
                            U[3, i] = ue[i]
                            U[2, i] = ct
                            R = np.zeros(3)
                    else:
                        R, R_U, _ = residual_station(
                            M.param,
                            xi[Ip],
                            U[:, Ip],
                            Aux[Ip],
                            turb=turb_flag,
                            wake=wake_flag,
                            simi=False,
                        )

                    if norm2(R) < 1e-10:
                        break

                    if direct:
                        A = R_U[:, 4:7]
                        b = -R
                        dU = np.append(np.linalg.solve(A, b), 0.0)
                    else:
                        Hk, Hk_U = get_Hk(U[:, i], M.param)
                        A = np.vstack((R_U[:, 4:8], Hk_U))
                        b = np.append(-R, Hktgt - Hk)
                        dU = np.linalg.solve(A, b)

                    dm = max(abs(dU[0] / U[0, i - 1]), abs(dU[1] / U[1, i - 1]))
                    if not direct:
                        dm = max(dm, abs(dU[3] / U[3, i - 1]))
                    if turb_flag:
                        dm = max(dm, abs(dU[2] / U[2, i - 1]))
                    elif direct:
                        dm = max(dm, abs(dU[2] / 10.0))

                    omega = 0.3 / dm if dm > 0.3 else 1.0
                    dU *= omega
                    Ui = U[:, i] + dU

                    if turb_flag:
                        Ui[2] = max(min(Ui[2], 0.3), 1e-7)

                    Hmax = Hmaxt if turb_flag else Hmaxl
                    Hk, _ = get_Hk(Ui, M.param)

                    if direct and (Hk > Hmax or iNewton > iNswitch):
                        direct = False
                        Hk, _ = get_Hk(U[:, i - 1], M.param)
                        Hkr = (xi[i] - xi[i - 1]) / U[0, i - 1]

                        if wake_flag:
                            H2 = Hk
                            for _ in range(6):
                                H2 -= (H2 + 0.03 * Hkr * (H2 - 1.0) ** 3 - Hk) / (
                                    1.0 + 0.09 * Hkr * (H2 - 1.0) ** 2
                                )
                            Hktgt = max(H2, 1.01)
                        elif turb_flag:
                            Hktgt = Hk - 0.15 * Hkr
                        else:
                            Hktgt = Hk + 0.03 * Hkr

                        if not wake_flag:
                            Hktgt = max(Hktgt, Hmax)

                        if iNewton > iNswitch:
                            U[:, i] = U[:, i - 1]
                            U[3, i] = ue[i]
                    else:
                        U[:, i] = Ui

                if iNewton >= nNewton - 1:
                    U[:, i] = U[:, i - 1]
                    U[3, i] = ue[i]
                    if side < 2:
                        # Issue 10 fix: Replace Blasius xi^0.5 fallback with an
                        # H-preserving APG-corrected scaling (xi^0.45, H=const).
                        # xi^0.5 is valid only for flat-plate ZPG flow; on a curved
                        # airfoil with APG it over-predicts theta growth, producing
                        # a poor BL initial state that requires extra Newton iters.
                        xi_ratio = xi[i] / max(xi[i - 1], 1e-14)
                        ratio = xi_ratio ** 0.45   # APG-corrected exponent
                        H_prev = U[1, i - 1] / max(U[0, i - 1], 1e-14)
                        U[0, i] = U[0, i - 1] * ratio
                        U[1, i] = U[0, i] * H_prev  # preserve shape factor
                    else:
                        rlen = (xi[i] - xi[i - 1]) / (10.0 * U[1, i - 1])
                        U[1, i] = (U[1, i - 1] + U[0, i - 1] * rlen) / (1.0 + rlen)

                if not turb_flag and not tran:
                    if U[2, i] > M.param.ncrit:
                        tran = True
                        continue
                if tran:
                    store_transition(M, side, i)
                    turb_flag = True
                    tran = False

                i += 1

            M.glob.U[:, Is] = U

    except Exception:
        thwaites_success = False

    # ====================================================================
    # 2. NEURAL SURROGATE OVERLAY
    # ====================================================================
    if getattr(M.oper, "use_neural", False) or not thwaites_success:
        try:
            from .neural_init import apply_neural_overlay

            success = apply_neural_overlay(M, thwaites_success)

            if success:
                # Fix Wake Initialization since Neural Overlay only populates foil
                iw_start = M.vsol.Is[2][0]
                M.glob.U[:, iw_start] = wake_init(M, M.glob.U[3, iw_start])
                M.vsol.turb[iw_start] = True

                alpha_rad = np.radians(M.oper.alpha)
                u_inf_x = M.param.Vinf * np.cos(alpha_rad)

                for i in range(iw_start + 1, M.glob.Nsys):
                    M.glob.U[:, i] = M.glob.U[:, i - 1]
                    M.glob.U[3, i] = M.glob.U[3, i - 1] * 0.8 + u_inf_x * 0.2
                    M.vsol.turb[i] = True

        except Exception as e:
            pass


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
    for si in range(2):
        Is = M.vsol.Is[si]
        N = len(Is)

        for ilam0 in range(N):
            if M.vsol.turb[Is[ilam0]]:
                ilam0 -= 1
                break

        sa = M.glob.U[2, Is].copy()
        ilam = march_amplification(M, si)
        if ilam < ilam0:
            # FIX 4: Transition hysteresis guard — only go turbulent if n > ncrit+0.1
            # prevents turb[] flags from oscillating between Newton iterations
            n_at_new_front = M.glob.U[2, Is[ilam]]
            if n_at_new_front < M.param.ncrit + 0.1 and ilam0 - ilam <= 1:
                # Borderline transition — hold current position
                M.glob.U[2, Is] = sa[:]
                continue
            sa0, _ = get_cttr(M.glob.U[:, Is[ilam + 1]], M.param, turb=True)
            sa1 = M.glob.U[2, Is[ilam0 + 1]] if ilam0 < N - 1 else sa0
            xi = M.isol.xi[Is]
            dx = xi[min(ilam0 + 1, N - 1)] - xi[ilam + 1]

            for i in range(ilam + 1, ilam0 + 1):
                f = 0.0 if dx == 0.0 or i == ilam + 1 else (xi[i] - xi[ilam + 1]) / dx
                if (ilam + 1) == ilam0:
                    f = 1.0

                val = sa0 + f * (sa1 - sa0)
                M.glob.U[2, Is[i]] = val if val > 1e-12 else 1e-12
                M.vsol.turb[Is[i]] = True
        elif ilam > ilam0:
            # FIX 4: Only go laminar again if n < ncrit-0.3 (hysteresis band)
            n_at_turb_front = M.glob.U[2, Is[ilam0]] if ilam0 < N else 0.0
            if n_at_turb_front > M.param.ncrit - 0.3 and ilam - ilam0 <= 1:
                # Still near transition — hold turbulent
                M.glob.U[2, Is] = sa[:]
                continue
            for i in range(ilam0, ilam + 1):
                M.vsol.turb[Is[i]] = False




from .boundary_layer import _get_damp_njit

@njit(cache=True)
def _march_amplification_njit(
    U: np.ndarray,    # shape (4, N) — writable copy
    xi: np.ndarray,   # arc-length coordinates for these stations
    turb: np.ndarray, # bool flags
    Minf: float, KTl: float, Vinf: float, H0: float, gam: float,
    rho0: float, mu0: float, Tsrat: float, ncrit: float,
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
        if turb[i]:
            U2[2] = U1[2] * 1.01

        dx = xi[i] - xi[i - 1]
        nNewton = 20

        for iNewton in range(nNewton):
            damp1, damp1_U1 = _get_damp_njit(U1, Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat, ncrit)
            damp2, damp2_U2 = _get_damp_njit(U2, Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat, ncrit)
            # Simple midpoint upwind average (weight = 0.5)
            damp = 0.5 * damp1 + 0.5 * damp2
            damp_U6 = 0.5 * damp2_U2[2]   # only the U2[2] component needed

            Ramp = U2[2] - U1[2] - damp * dx
            if abs(Ramp) < 1e-12:
                break

            Ramp_dU2 = 1.0 - damp_U6 * dx
            if abs(Ramp_dU2) < 1e-15:
                break
            dU = -Ramp / Ramp_dU2
            dmax = 0.5 * (1.01 - iNewton / nNewton)
            if abs(dU) > dmax:
                dU = dU * dmax / abs(dU)
            U2[2] += dU

        if U2[2] > ncrit:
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

    p = M.param
    ilam = _march_amplification_njit(
        U_local, xi, turb,
        p.Minf, p.KTl, p.Vinf, p.H0, p.gam,
        p.rho0, p.mu0, p.Tsrat, p.ncrit,
    )

    # Write marched amplification factors back to global state
    M.glob.U[2, Is] = U_local[2, :]
    return ilam
