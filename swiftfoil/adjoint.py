"""
==============================================================================
FILE: adjoint.py
PROJECT: SwiftFoil — High-Performance Coupled Aerodynamic Solver
DEVELOPER: Gamil Abdullah Al-Sharif & Yahya Abdullah Al-Wazer
DEPARTMENT: Mechanical Engineering, Sana'a, Yemen
CONTACT: mely104haja@gmail.com
==============================================================================
MIT License
Copyright (c) 2022-2026 Gamil Abdullah Al-Sharif & Yahya Abdullah Al-Wazir
==============================================================================
DESCRIPTION:
    Discrete Coupled Aero-Viscous Adjoint Sensitivity Engine.

    Computes exact coupled derivatives of aerodynamic functionals (Cl, Cd, Cm, L/D)
    with respect to angle of attack (alpha), Reynolds number (Re), Mach number (Ma),
    CST(4,4) shape weights, and surface normal coordinates by solving the exact
    Schur-complement transpose linear system of SwiftFoil's coupled IBL solver.
==============================================================================
"""
from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any, Dict, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

if TYPE_CHECKING:
    from .core import SwiftFoil


def _surface_unit_normals(x: np.ndarray) -> np.ndarray:
    """Compute outward-pointing unit normals at all N airfoil nodes (CCW contour)."""
    N = x.shape[1]
    n_hat = np.zeros((2, N), dtype=np.float64)
    for i in range(N):
        ip = (i - 1) % N
        inext = (i + 1) % N
        dx = x[0, inext] - x[0, ip]
        dz = x[1, inext] - x[1, ip]
        # Foil contour runs CCW (upper TE -> LE -> lower TE): outward normal is (dz, -dx)
        nx, nz = dz, -dx
        mag = float(np.hypot(nx, nz))
        if mag > 1e-14:
            n_hat[0, i] = nx / mag
            n_hat[1, i] = nz / mag
    return n_hat


def _coupled_partials_wrt_U(
    M: SwiftFoil,
) -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]:
    """Return exact (dCl/dU, dCd/dU, dCm/dU) split into (BL 3*Nsys, ue Nsys) vectors."""
    from . import postprocess

    Nsys = M.glob.Nsys
    N = M.foil.N
    param = M.param
    alpha = M.oper.alpha
    Vinf = param.Vinf
    chord = M.geom.chord
    xref = M.geom.xref
    xzh = M.geom.xzhinge if M.geom.xzhinge is not None else np.array([-999.0, 0.0])

    ue = M.glob.U[3, :]
    cp, cp_ue = postprocess._get_cp_njit(ue, param.Minf, param.KTl, param.KTb, Vinf)
    _, cl_ue_foil, _, _, _, _ = postprocess._calc_panel_forces_njit(
        N, M.foil.x, xref, xzh, alpha, cp, cp_ue
    )

    cm_cp = np.zeros(N, dtype=np.float64)
    X = M.foil.x
    for i0 in range(1, N + 1):
        i = 0 if i0 == N else i0
        ip = (N - 1) if i0 == N else (i0 - 1)
        dxv = X[:, i] - X[:, ip]
        dx1 = X[:, ip] - xref
        dx2 = X[:, i] - xref
        dx1nds = dxv[0] * dx1[0] + dxv[1] * dx1[1]
        dx2nds = dxv[0] * dx2[0] + dxv[1] * dx2[1]
        cm_cp[ip] += dx1nds / 3.0 + dx2nds / 6.0
        cm_cp[i] += dx1nds / 6.0 + dx2nds / 3.0
    cm_ue_foil = cm_cp * cp_ue[:N]

    g_cl_012 = np.zeros(3 * Nsys, dtype=np.float64)
    g_cl_ue = np.zeros(Nsys, dtype=np.float64)
    g_cl_ue[:N] = cl_ue_foil / chord

    g_cm_012 = np.zeros(3 * Nsys, dtype=np.float64)
    g_cm_ue = np.zeros(Nsys, dtype=np.float64)
    g_cm_ue[:N] = cm_ue_foil / (chord ** 2)

    postprocess.calc_force(M)
    iw = M.vsol.Is[2][-1]
    cd_U4 = np.asarray(M.post.cd_U, dtype=np.float64)
    g_cd_012 = np.zeros(3 * Nsys, dtype=np.float64)
    g_cd_ue = np.zeros(Nsys, dtype=np.float64)
    g_cd_012[3 * iw : 3 * iw + 3] = cd_U4[:3]
    g_cd_ue[iw] = cd_U4[3]

    return (g_cl_012, g_cl_ue), (g_cd_012, g_cd_ue), (g_cm_012, g_cm_ue)


def solve_coupled_adjoint(M: SwiftFoil) -> Tuple[np.ndarray, np.ndarray]:
    """Solve the coupled discrete transpose system K^T lambda = -dJ/dU for (Cl, Cd, Cm).

    Returns (lam1, lam2) with shapes (3*Nsys, 3) and (Nsys, 3), where columns
    correspond to [Cl, Cd, Cm]. Does not alter the converged BL state M.glob.U.
    """
    from . import viscous

    if not getattr(M.glob, "conv", False) or len(getattr(M.isol, "gam", [])) == 0:
        raise RuntimeError("Cannot solve adjoint: SwiftFoil has no converged solution.")
    if getattr(M.post, "is_neural_result", False):
        raise RuntimeError("Coupled IBL adjoint is unavailable for pure AeroMoE surrogate results.")
    if not M.oper.viscous:
        raise RuntimeError("solve_coupled_adjoint requires a converged viscous solution.")

    Nsys = M.glob.Nsys
    n_bl = 3 * Nsys

    viscous.build_glob_sys(M)
    if hasattr(M.glob, "R_U_coo") and M.glob.R_U_coo is not None:
        ru_row, ru_col, ru_data = M.glob.R_U_coo
    else:
        R_U_coo = M.glob.R_U.tocoo()
        ru_row, ru_col, ru_data = R_U_coo.row, R_U_coo.col, R_U_coo.data

    viscous._ensure_schur_buffers(M, Nsys, len(ru_row))
    A_row = M.glob._schur_A_row
    A_col = M.glob._schur_A_col
    A_data = M.glob._schur_A_data
    B = M.glob._schur_B

    kA = viscous._partition_ru_njit(ru_row, ru_col, ru_data, A_row, A_col, A_data, B)
    A_csc = sparse.coo_matrix((A_data[:kA], (A_row[:kA], A_col[:kA])), shape=(n_bl, n_bl)).tocsc()

    ue = M.glob.U[3, :].copy()
    ds = M.glob.U[1, :]
    uemax = np.max(np.abs(ue))
    ue = np.maximum(ue, 1e-10 * uemax)

    AT_csc = A_csc.T.tocsc()
    try:
        lu_AT = splu(AT_csc, diag_pivot_thresh=0.05)
    except Exception:
        lu_AT = splu(AT_csc + 1e-8 * sparse.eye(n_bl, format="csc"), diag_pivot_thresh=0.05)

    C_ds = -M.vsol.ue_m * ue[None, :]
    CT = np.zeros((n_bl, Nsys), dtype=np.float64)
    CT[1::3, :] = C_ds.T
    AT_inv_CT = lu_AT.solve(CT)

    D_T = (-M.vsol.ue_m * ds[None, :]).T
    D_T.flat[:: Nsys + 1] += 1.0
    S_T = D_T - B.T @ AT_inv_CT

    (g_cl_1, g_cl_2), (g_cd_1, g_cd_2), (g_cm_1, g_cm_2) = _coupled_partials_wrt_U(M)
    G1 = np.column_stack([g_cl_1, g_cd_1, g_cm_1])
    G2 = np.column_stack([g_cl_2, g_cd_2, g_cm_2])

    AT_inv_G1 = lu_AT.solve(G1)
    rhs2 = B.T @ AT_inv_G1 - G2
    try:
        lam2 = np.linalg.solve(S_T, rhs2)
    except np.linalg.LinAlgError:
        S_reg = S_T.copy()
        S_reg.flat[:: Nsys + 1] += 1e-8
        lam2 = np.linalg.solve(S_reg, rhs2)
    lam1 = -(AT_inv_G1 + AT_inv_CT @ lam2)
    return lam1, lam2


def _eval_fixed_state_residuals_geom(
    M_base: SwiftFoil, M_pert: SwiftFoil
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate (R_BL, R_ue, [Cl, Cd, Cm]) on perturbed geometry M_pert at M_base's converged U."""
    from . import inviscid, postprocess, viscous

    M_pert.setoper(alpha=M_base.oper.alpha, Re=M_base.oper.Re, Ma=M_base.oper.Ma, visc=True)
    M_pert.param.ncrit = M_base.param.ncrit
    M_pert.param.Tu = M_base.param.Tu
    M_pert.param.ks = M_base.param.ks
    M_pert.param.xtr_upper = M_base.param.xtr_upper
    M_pert.param.xtr_lower = M_base.param.xtr_lower
    M_pert.param.verb = 0
    M_pert.param.doplot = False

    viscous.init_thermo(M_pert)
    inviscid.solve_inviscid(M_pert)
    M_pert.oper.viscous = True
    inviscid.build_wake(M_pert)
    M_pert.isol.Istag = list(M_base.isol.Istag)
    M_pert.isol.sgnue = M_base.isol.sgnue.copy()
    M_pert.vsol.Is = [list(s) for s in M_base.vsol.Is]
    M_pert.vsol.turb = M_base.vsol.turb.copy()
    M_pert.glob.U = M_base.glob.U.copy()
    M_pert.glob.Nsys = M_base.glob.Nsys

    ue = M_pert.glob.U[3, :]
    I = M_pert.isol.Istag
    ues = np.maximum(ue[I], 1e-12)
    S = M_pert.foil.s[I]
    den = ues[0] + ues[1] + 1e-12
    w1, w2 = ues[1] / den, ues[0] / den
    M_pert.isol.sstag = w1 * S[0] + w2 * S[1]
    M_pert.isol.xstag = M_pert.foil.x[:, I[0]] * w1 + M_pert.foil.x[:, I[1]] * w2
    M_pert.isol.sstag_ue = np.array([ues[1], -ues[0]]) * (S[1] - S[0]) / (den ** 2)
    M_pert.isol.xi = np.concatenate(
        (np.abs(M_pert.foil.s - M_pert.isol.sstag), M_pert.wake.s - M_pert.isol.sstag)
    )

    viscous.set_wake_gap(M_pert)
    inviscid.calc_ue_m(M_pert)
    viscous.build_glob_sys(M_pert)

    ue_v = np.maximum(M_pert.glob.U[3, :], 1e-10 * np.max(np.abs(M_pert.glob.U[3, :])))
    ds_v = M_pert.glob.U[1, :]
    R_ue = ue_v - (inviscid.get_ueinv(M_pert) + M_pert.vsol.ue_m @ (ds_v * ue_v))
    postprocess.calc_force(M_pert)
    J = np.array([float(M_pert.post.cl), float(M_pert.post.cd), float(M_pert.post.cm)], dtype=np.float64)
    return M_pert.glob.R.copy(), R_ue, J


def _eval_fixed_state_residuals_flow(
    M_base: SwiftFoil, Re: float, Ma: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate (R_BL, R_ue, [Cl, Cd, Cm]) for perturbed (Re, Ma) at fixed converged geometry and U."""
    from . import inviscid, postprocess, viscous

    M_pert = copy.copy(M_base)
    M_pert.oper = copy.copy(M_base.oper)
    M_pert.param = copy.copy(M_base.param)
    M_pert.glob = copy.copy(M_base.glob)
    M_pert.post = copy.copy(M_base.post)
    M_pert.vsol = copy.copy(M_base.vsol)
    M_pert.glob.R = M_base.glob.R.copy()
    M_pert.glob._buf_Nsys = -1  # allocate fresh buffers on shallow clone
    M_pert.oper.Re = float(Re)
    M_pert.oper.Ma = float(Ma)
    M_pert.param.verb = 0

    viscous.init_thermo(M_pert)
    viscous.build_glob_sys(M_pert)

    ue_v = np.maximum(M_pert.glob.U[3, :], 1e-10 * np.max(np.abs(M_pert.glob.U[3, :])))
    ds_v = M_pert.glob.U[1, :]
    R_ue = ue_v - (inviscid.get_ueinv(M_pert) + M_pert.vsol.ue_m @ (ds_v * ue_v))
    postprocess.calc_force(M_pert)
    J = np.array([float(M_pert.post.cl), float(M_pert.post.cd), float(M_pert.post.cm)], dtype=np.float64)
    return M_pert.glob.R.copy(), R_ue, J


def _pack_grad_dict(grad: np.ndarray, cl0: float, cd0: float) -> Dict[str, float]:
    out = {
        "cl": float(grad[0]),
        "cd": float(grad[1]),
        "cm": float(grad[2]),
    }
    if abs(cd0) > 1e-12:
        out["l_d"] = float((grad[0] * cd0 - cl0 * grad[1]) / (cd0 * cd0))
    return out


def compute_sensitivities(
    M: SwiftFoil,
    *,
    include_flow: bool = True,
    include_cst: Optional[bool] = None,
    include_normal: bool = False,
    cst_u: Optional[Sequence[float]] = None,
    cst_l: Optional[Sequence[float]] = None,
    cst_eps: float = 1e-5,
    normal_eps: float = 1e-6,
) -> Dict[str, Any]:
    """Compute coupled adjoint aerodynamic sensitivities on a converged SwiftFoil state.

    Parameters
    ----------
    M : SwiftFoil
        Converged SwiftFoil instance (viscous IBL/IBL+NN or inviscid).
    include_flow : bool
        Compute dJ/dRe and dJ/dMach sensitivities when viscous.
    include_cst : bool, optional
        Compute dJ/dcst_u and dJ/dcst_l. Defaults to True when CST weights exist on M.
    include_normal : bool
        Compute outward surface-normal sensitivity distributions dJ/dn_i across all foil nodes.
    cst_u, cst_l : sequence of float, optional
        Override CST weights if M was not directly tagged with them.
    cst_eps : float
        Central finite-difference step for fixed-state CST partial residuals.
    normal_eps : float
        Central finite-difference step for fixed-state surface normal partial residuals.

    Returns
    -------
    dict with keys: 'cl', 'cd', 'cm', 'alpha', and optionally 're', 'mach', 'cst_u', 'cst_l', 'normal'.
    """
    from . import inviscid, postprocess
    from .core import SwiftFoil as _SwiftFoilCls

    if not getattr(M.glob, "conv", False) or len(getattr(M.isol, "gam", [])) == 0:
        raise RuntimeError("Cannot compute sensitivities: SwiftFoil has no converged solution.")
    if getattr(M.post, "is_neural_result", False):
        raise RuntimeError("Adjoint sensitivities require a physics solution (unavailable for pure AeroMoE).")

    cl0 = float(M.post.cl)
    cd0 = float(M.post.cd if M.oper.viscous else M.post.cdpi)
    cm0 = float(M.post.cm)

    wu_use = list(cst_u) if cst_u is not None else getattr(M, "_cst_u", None)
    wl_use = list(cst_l) if cst_l is not None else getattr(M, "_cst_l", None)
    if include_cst is None:
        include_cst = (wu_use is not None) and (wl_use is not None)

    result: Dict[str, Any] = {
        "viscous": bool(M.oper.viscous),
        "cl": cl0,
        "cd": cd0,
        "cm": cm0,
    }

    if not M.oper.viscous:
        # Inviscid sensitivities via direct evaluation around fixed airfoil
        eps_a = 1e-4
        ja = []
        for sgn in (+1.0, -1.0):
            Mp = copy.copy(M)
            Mp.oper = copy.copy(M.oper)
            Mp.post = copy.copy(M.post)
            Mp.isol = copy.copy(M.isol)
            Mp.oper.alpha = M.oper.alpha + sgn * eps_a
            inviscid.rebuild_isol(Mp)
            postprocess.calc_force(Mp)
            ja.append(np.array([Mp.post.cl, Mp.post.cdpi, Mp.post.cm], dtype=np.float64))
        result["alpha"] = _pack_grad_dict((ja[0] - ja[1]) / (2.0 * eps_a), cl0, cd0)
        M.post.sensitivities = result
        return result

    lam1, lam2 = solve_coupled_adjoint(M)

    # 1. Exact analytical alpha sensitivity (at fixed wake topology)
    cs_d = np.array([-np.sin(np.deg2rad(M.oper.alpha)), np.cos(np.deg2rad(M.oper.alpha))]) * (np.pi / 180.0)
    dRue_da = -(inviscid.get_ueinvref(M) @ cs_d)
    grad_a = np.array([float(M.post.cl_alpha), 0.0, 0.0], dtype=np.float64) + lam2.T @ dRue_da
    result["alpha"] = _pack_grad_dict(grad_a, cl0, cd0)

    # 2. Flow parameter sensitivities (Re and Mach)
    if include_flow:
        re0 = float(M.oper.Re)
        dre = max(1e-4 * re0, 1.0)
        r_p = _eval_fixed_state_residuals_flow(M, re0 + dre, M.oper.Ma)
        r_m = _eval_fixed_state_residuals_flow(M, max(re0 - dre, 1.0), M.oper.Ma)
        denom_re = (re0 + dre) - max(re0 - dre, 1.0)
        dR1_re = (r_p[0] - r_m[0]) / denom_re
        dR2_re = (r_p[1] - r_m[1]) / denom_re
        dJ_re = (r_p[2] - r_m[2]) / denom_re
        result["re"] = _pack_grad_dict(dJ_re + lam1.T @ dR1_re + lam2.T @ dR2_re, cl0, cd0)

        ma0 = float(M.oper.Ma)
        dma = 1e-4
        ma_hi = min(0.99, ma0 + dma)
        ma_lo = max(0.0, ma0 - dma)
        r_mp = _eval_fixed_state_residuals_flow(M, re0, ma_hi)
        r_mm = _eval_fixed_state_residuals_flow(M, re0, ma_lo)
        denom_ma = ma_hi - ma_lo
        dR1_ma = (r_mp[0] - r_mm[0]) / denom_ma
        dR2_ma = (r_mp[1] - r_mm[1]) / denom_ma
        dJ_ma = (r_mp[2] - r_mm[2]) / denom_ma
        result["mach"] = _pack_grad_dict(dJ_ma + lam1.T @ dR1_ma + lam2.T @ dR2_ma, cl0, cd0)

    # 3. CST(4,4) shape parameter sensitivities
    if include_cst and wu_use is not None and wl_use is not None:
        npanel_use = int(getattr(M, "_npanel_init", max(M.foil.N - 1, 4)))
        flap_spec = getattr(M, "_flap_spec", None)

        def _eval_cst_grad(base_wu, base_wl, is_upper: bool, k: int) -> np.ndarray:
            r_pair = []
            for sgn in (+1.0, -1.0):
                wup, wlp = list(base_wu), list(base_wl)
                if is_upper:
                    wup[k] += sgn * cst_eps
                else:
                    wlp[k] += sgn * cst_eps
                Mp = _SwiftFoilCls(cst_u=wup, cst_l=wlp, npanel=npanel_use)
                if flap_spec is not None:
                    Mp.geom_flap(np.array(flap_spec[0], dtype=np.float64), float(flap_spec[1]))
                r_pair.append(_eval_fixed_state_residuals_geom(M, Mp))
            dR1 = (r_pair[0][0] - r_pair[1][0]) / (2.0 * cst_eps)
            dR2 = (r_pair[0][1] - r_pair[1][1]) / (2.0 * cst_eps)
            dJ = (r_pair[0][2] - r_pair[1][2]) / (2.0 * cst_eps)
            return dJ + lam1.T @ dR1 + lam2.T @ dR2

        for key, is_up, arr in (("cst_u", True, wu_use), ("cst_l", False, wl_use)):
            g_arr = np.column_stack([_eval_cst_grad(wu_use, wl_use, is_up, k) for k in range(len(arr))])
            out_block = {
                "cl": g_arr[0].tolist(),
                "cd": g_arr[1].tolist(),
                "cm": g_arr[2].tolist(),
            }
            if abs(cd0) > 1e-12:
                out_block["l_d"] = ((g_arr[0] * cd0 - cl0 * g_arr[1]) / (cd0 * cd0)).tolist()
            result[key] = out_block

    # 4. Optional nodewise outward-normal shape sensitivity field (tdCl_dn, tdCd_dn, tdCm_dn)
    if include_normal:
        N = M.foil.N
        n_hat = _surface_unit_normals(M.foil.x)
        g_norm = np.zeros((3, N), dtype=np.float64)
        for i in range(N):
            r_pair = []
            for sgn in (+1.0, -1.0):
                Mp = copy.copy(M)
                Mp.foil = copy.copy(M.foil)
                Mp.geom = copy.copy(M.geom)
                Mp.wake = copy.copy(M.wake)
                Mp.oper = copy.copy(M.oper)
                Mp.isol = copy.copy(M.isol)
                Mp.vsol = copy.copy(M.vsol)
                Mp.glob = copy.copy(M.glob)
                Mp.post = copy.copy(M.post)
                Mp.param = copy.copy(M.param)
                Mp.glob._buf_Nsys = -1
                Mp.isol.AIC_lu = None
                Mp.isol.gamref = np.array([])

                X_p = M.foil.x.copy()
                X_p[:, i] += sgn * normal_eps * n_hat[:, i]
                Mp.foil.x = X_p
                ds_seg = np.sqrt(np.sum(np.diff(X_p, axis=1) ** 2, axis=0))
                Mp.foil.s = np.concatenate(([0.0], np.cumsum(ds_seg)))
                r_pair.append(_eval_fixed_state_residuals_geom(M, Mp))
            dR1 = (r_pair[0][0] - r_pair[1][0]) / (2.0 * normal_eps)
            dR2 = (r_pair[0][1] - r_pair[1][1]) / (2.0 * normal_eps)
            dJ = (r_pair[0][2] - r_pair[1][2]) / (2.0 * normal_eps)
            g_norm[:, i] = dJ + lam1.T @ dR1 + lam2.T @ dR2
        result["normal"] = {
            "x": M.foil.x[0, :].tolist(),
            "z": M.foil.x[1, :].tolist(),
            "cl": g_norm[0].tolist(),
            "cd": g_norm[1].tolist(),
            "cm": g_norm[2].tolist(),
        }

    M.post.sensitivities = result
    return result
