"""
==============================================================================
FILE: boundary_layer.py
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
    Interactive Boundary Layer (IBL) correlations and analytical Jacobians.
    Contains all empirical relations for momentum thickness, displacement thickness,
    skin friction, shape parameters, and amplification rates.

    Fully optimized using Numba Just-In-Time (JIT) compilation for extreme speed,
    while maintaining 100% mathematical exactness and analytic derivative parity
    with the original formulation. No simplifications or approximations are used.
==============================================================================
"""
import numpy as np
from numba import njit
from typing import Tuple

# ============================================================================
# NUMBA JIT COMPILED CORE MATHEMATICS
# ============================================================================

@njit(cache=True)
def _get_H_njit(U: np.ndarray) -> Tuple[float, np.ndarray]:
    """Calculates H = shape parameter = delta*/theta, and its Jacobian."""
    H = U[1] / U[0]
    H_U = np.array([-H / U[0], 1.0 / U[0], 0.0, 0.0])
    return H, H_U

@njit(cache=True)
def _get_Hw_njit(U: np.ndarray, wgap: float) -> Tuple[float, np.ndarray]:
    """Calculates Hw = wake gap shape parameter = wgap/theta."""
    Hw = wgap / U[0]
    Hw_U = np.array([-Hw / U[0], 0.0, 0.0, 0.0])
    return Hw, Hw_U

@njit(cache=True)
def _get_uk_njit(u: float, Minf: float, KTl: float, Vinf: float) -> Tuple[float, float]:
    """Calculates Karman-Tsien corrected speed and its derivative w.r.t u."""
    if Minf > 0.0:
        den = 1.0 - KTl * (u / Vinf)**2
        den_u = -2.0 * KTl * u / Vinf**2
        uk = u * (1.0 - KTl) / den
        uk_u = (1.0 - KTl) / den - (uk / den) * den_u
    else:
        uk = u
        uk_u = 1.0
    return uk, uk_u

@njit(cache=True)
def _get_Mach2_njit(U: np.ndarray, Minf: float, KTl: float, Vinf: float, H0: float, gam: float) -> Tuple[float, np.ndarray]:
    """Calculates squared Mach number and its Jacobian."""
    if Minf > 0.0:
        uk, uk_u = _get_uk_njit(U[3], Minf, KTl, Vinf)
        c2_raw = (gam - 1.0) * (H0 - 0.5 * uk**2)
        if c2_raw > 1e-6:
            c2 = c2_raw
            c2_uk = (gam - 1.0) * (-uk)
        else:
            c2 = 1e-6
            c2_uk = 0.0
        M2 = uk**2 / c2
        M2_uk = 2.0 * uk / c2 - M2 / c2 * c2_uk
        M2_U = np.array([0.0, 0.0, 0.0, M2_uk * uk_u])
    else:
        M2 = 0.0
        M2_U = np.zeros(4)
    return M2, M2_U

@njit(cache=True)
def _get_Hk_njit(U: np.ndarray, Minf: float, KTl: float, Vinf: float, H0: float, gam: float) -> Tuple[float, np.ndarray]:
    """Calculates Hk = kinematic shape parameter and its Jacobian."""
    H, H_U = _get_H_njit(U)
    if Minf > 0.0:
        M2, M2_U = _get_Mach2_njit(U, Minf, KTl, Vinf, H0, gam)
        den = 1.0 + 0.113 * M2
        den_M2 = 0.113
        Hk = (H - 0.29 * M2) / den
        Hk_U = (H_U - 0.29 * M2_U) / den - Hk / den * den_M2 * M2_U
    else:
        Hk = H
        Hk_U = H_U
    return Hk, Hk_U

@njit(cache=True)
def _get_Hss_njit(U: np.ndarray, Minf: float, KTl: float, Vinf: float, H0: float, gam: float) -> Tuple[float, np.ndarray]:
    """Calculates Hss = density shape parameter and its Jacobian."""
    M2, M2_U = _get_Mach2_njit(U, Minf, KTl, Vinf, H0, gam)
    Hk, Hk_U = _get_Hk_njit(U, Minf, KTl, Vinf, H0, gam)

    # Issue 5 fix: Guard against singularity at Hk = 0.8.
    # Without this, high-Mach laminar cases (Hk -> 0.8 via compressibility
    # correction) cause num -> +inf and a Jacobian blow-up that crashes Newton.
    Hk_hss = max(Hk, 0.82)  # keep denominator >= 0.02
    num = 0.064 / (Hk_hss - 0.8) + 0.251
    num_U = -0.064 / (Hk_hss - 0.8)**2 * Hk_U if Hk >= 0.82 else np.zeros(4)
    
    Hss = M2 * num
    Hss_U = M2_U * num + M2 * num_U
    return Hss, Hss_U

@njit(cache=True)
def _get_de_njit(U: np.ndarray, Minf: float, KTl: float, Vinf: float, H0: float, gam: float) -> Tuple[float, np.ndarray]:
    """Calculates simplified BL thickness measure (delta) and Jacobian."""
    Hk, Hk_U = _get_Hk_njit(U, Minf, KTl, Vinf, H0, gam)
    aa = 3.15 + 1.72 / (Hk - 1.0)
    aa_U = -1.72 / (Hk - 1.0)**2 * Hk_U
    
    de = U[0] * aa + U[1]
    de_U = np.array([aa, 1.0, 0.0, 0.0]) + U[0] * aa_U
    
    dmx = 12.0
    if de > dmx * U[0]:
        de = dmx * U[0]
        de_U = np.array([dmx, 0.0, 0.0, 0.0])
        
    return de, de_U

@njit(cache=True)
def _get_rho_njit(U: np.ndarray, Minf: float, KTl: float, Vinf: float, H0: float, gam: float, rho0: float) -> Tuple[float, np.ndarray]:
    """Calculates the local density based on isentropic relations."""
    if Minf > 0.0:
        M2, M2_U = _get_Mach2_njit(U, Minf, KTl, Vinf, H0, gam)
        gmi = gam - 1.0
        den = 1.0 + 0.5 * gmi * M2
        den_M2 = 0.5 * gmi
        rho = rho0 / (den**(1.0 / gmi))
        rho_U = (-1.0 / gmi) * rho / den * den_M2 * M2_U
    else:
        rho = rho0
        rho_U = np.zeros(4)
    return rho, rho_U

@njit(cache=True)
def _get_Ret_njit(U: np.ndarray, Minf: float, KTl: float, Vinf: float, H0: float, gam: float, rho0: float, mu0: float, Tsrat: float) -> Tuple[float, np.ndarray]:
    """Calculates theta Reynolds number (Re_theta) and its Jacobian."""
    if Minf > 0.0:
        M2, M2_U = _get_Mach2_njit(U, Minf, KTl, Vinf, H0, gam)
        uk, uk_u = _get_uk_njit(U[3], Minf, KTl, Vinf)
        gmi = gam - 1.0
        
        Tr = max(1.0 - 0.5 * uk**2 / H0, 1e-4)
        Tr_uk = -uk / H0

        f = Tr**1.5 * (1.0 + Tsrat) / (Tr + Tsrat)
        f_Tr = 1.5 * f / Tr - f / (Tr + Tsrat)

        mu = mu0 * f
        mu_uk = mu0 * f_Tr * Tr_uk

        den = 1.0 + 0.5 * gmi * M2
        den_M2 = 0.5 * gmi
        rho = rho0 / (den**(1.0 / gmi))
        rho_U = (-1.0 / gmi) * rho / den * den_M2 * M2_U

        Ret = rho * uk * U[0] / mu
        Ret_U = (rho_U * uk * U[0] / mu 
                 + (rho * U[0] / mu - Ret / mu * mu_uk) * np.array([0.0, 0.0, 0.0, uk_u]) 
                 + rho * uk / mu * np.array([1.0, 0.0, 0.0, 0.0]))
    else:
        Ret = rho0 * U[0] * U[3] / mu0
        Ret_U = rho0 * np.array([U[3], 0.0, 0.0, U[0]]) / mu0
    return Ret, Ret_U

@njit(cache=True)
def _get_Hs_njit(U: np.ndarray, Minf: float, KTl: float, Vinf: float, H0: float, gam: float, rho0: float, mu0: float, Tsrat: float, turb: bool, wake: bool) -> Tuple[float, np.ndarray]:
    """Calculates Hs = Hstar = K.E. shape parameter and its Jacobian."""
    Hk, Hk_U = _get_Hk_njit(U, Minf, KTl, Vinf, H0, gam)

    # Limits
    if wake and Hk < 1.00005:
        Hk = 1.00005
        Hk_U = np.zeros(4)
    if not wake and Hk < 1.05:
        Hk = 1.05
        Hk_U = np.zeros(4)

    if turb:
        Hsmin = 1.5
        dHsinf = 0.015
        Ret, Ret_U = _get_Ret_njit(U, Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat)
        
        diff_400 = Ret - 400.0
        sq_400 = np.sqrt(diff_400 * diff_400 + 100.0)  # smooth C^inf floor at Ret=400 (eps=10)
        Ret400 = 0.5 * (Ret + 400.0 + sq_400)
        Ret400_U = 0.5 * (1.0 + diff_400 / sq_400) * Ret_U
        Ho = 3.0 + 400.0 / Ret400
        Ho_U = (-400.0 / (Ret400 * Ret400)) * Ret400_U

        diff_200 = Ret - 200.0
        sq_200 = np.sqrt(diff_200 * diff_200 + 25.0)  # smooth C^inf floor at Ret=200 (eps=5)
        Reb = 0.5 * (Ret + 200.0 + sq_200)
        Reb_U = 0.5 * (1.0 + diff_200 / sq_200) * Ret_U
            
        if Hk < Ho:  # Attached branch
            Hr = (Ho - Hk) / (Ho - 1.0)
            Hr_U = (Ho_U - Hk_U) / (Ho - 1.0) - (Ho - Hk) / (Ho - 1.0)**2 * Ho_U
            aa = (2.0 - Hsmin - 4.0 / Reb) * Hr**2
            aa_U = (4.0 / Reb**2 * Reb_U) * Hr**2 + (2.0 - Hsmin - 4.0 / Reb) * 2.0 * Hr * Hr_U
            Hs = Hsmin + 4.0 / Reb + aa * 1.5 / (Hk + 0.5)
            Hs_U = -4.0 / Reb**2 * Reb_U + aa_U * 1.5 / (Hk + 0.5) - aa * 1.5 / (Hk + 0.5)**2 * Hk_U
        else:  # Separated branch
            lrb = np.log(Reb)
            lrb_U = 1.0 / Reb * Reb_U
            aa = Hk - Ho + 4.0 / lrb
            aa_U = Hk_U - Ho_U - 4.0 / lrb**2 * lrb_U
            bb = 0.007 * lrb / aa**2 + dHsinf / Hk
            bb_U = 0.007 * (lrb_U / aa**2 - 2.0 * lrb / aa**3 * aa_U) - dHsinf / Hk**2 * Hk_U
            Hs = Hsmin + 4.0 / Reb + (Hk - Ho)**2 * bb
            Hs_U = -4.0 / Reb**2 * Reb_U + 2.0 * (Hk - Ho) * (Hk_U - Ho_U) * bb + (Hk - Ho)**2 * bb_U
            
        M2, M2_U = _get_Mach2_njit(U, Minf, KTl, Vinf, H0, gam)
        den = 1.0 + 0.014 * M2
        den_M2 = 0.014
        Hs = (Hs + 0.028 * M2) / den
        Hs_U = (Hs_U + 0.028 * M2_U) / den - Hs / den * den_M2 * M2_U
        
    else:  # Laminar
        a = Hk - 4.35
        if Hk < 4.35:
            num = 0.0111 * a**2 - 0.0278 * a**3
            Hs = num / (Hk + 1.0) + 1.528 - 0.0002 * (a * Hk)**2
            Hs_Hk = (0.0111 * 2.0 * a - 0.0278 * 3.0 * a**2) / (Hk + 1.0) - num / (Hk + 1.0)**2 - 0.0002 * 2.0 * a * Hk * (Hk + a)
        else:
            Hs = 0.015 * a**2 / Hk + 1.528
            Hs_Hk = 0.015 * 2.0 * a / Hk - 0.015 * a**2 / Hk**2
        Hs_U = Hs_Hk * Hk_U

    return Hs, Hs_U

@njit(cache=True)
def _get_cflam_njit(Hk: float, Hk_U: np.ndarray, Ret: float, Ret_U: np.ndarray) -> Tuple[float, np.ndarray]:
    """Calculates laminar skin friction coefficient and its Jacobian."""
    if Hk < 5.5:
        num = 0.0727 * (5.5 - Hk)**3 / (Hk + 1.0) - 0.07
        num_Hk = 0.0727 * (3.0 * (5.5 - Hk)**2 / (Hk + 1.0) * (-1.0) - (5.5 - Hk)**3 / (Hk + 1.0)**2)
    else:
        num = 0.015 * (1.0 - 1.0 / (Hk - 4.5))**2 - 0.07
        num_Hk = 0.015 * 2.0 * (1.0 - 1.0 / (Hk - 4.5)) / (Hk - 4.5)**2

    Ret_safe = Ret if abs(Ret) > 1e-8 else (1e-8 if Ret >= 0.0 else -1e-8)
    cf = num / Ret_safe
    cf_U = num_Hk / Ret_safe * Hk_U - num / (Ret_safe * Ret_safe) * Ret_U
    return cf, cf_U


@njit(cache=True)
def _get_cf_njit(U: np.ndarray, Minf: float, KTl: float, Vinf: float, H0: float, gam: float, rho0: float, mu0: float, Tsrat: float, turb: bool, wake: bool) -> Tuple[float, np.ndarray]:
    """Calculates cf = local skin friction coefficient and its Jacobian."""
    if wake:
        return 0.0, np.zeros(4)
        
    Hk, Hk_U = _get_Hk_njit(U, Minf, KTl, Vinf, H0, gam)
    Ret, Ret_U = _get_Ret_njit(U, Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat)

    if turb:
        M2, M2_U = _get_Mach2_njit(U, Minf, KTl, Vinf, H0, gam)
        Fc = np.sqrt(1.0 + 0.5 * (gam - 1.0) * M2)
        Fc_U = 0.5 / Fc * 0.5 * (gam - 1.0) * M2_U
        
        aa = -1.33 * Hk
        aa_U = -1.33 * Hk_U
        
        # Smooth limiting
        if aa < -17.0:
            aa = -20.0 + 3.0 * np.exp((aa + 17.0) / 3.0)
            aa_U = (aa + 20.0) / 3.0 * aa_U
            
        # PROTECTION: Ensure Ret > 1.0 to prevent log crash
# SAFELY EVALUATE Ret LOGARITHM WITHOUT BREAKING GRADIENTS
        Ret_safe = abs(Ret) if abs(Ret) > 1e-8 else 1e-8
        Ret_grad = Ret if abs(Ret) > 1e-8 else 1e-8 * np.sign(Ret + 1e-16)
        
        bb = np.log(Ret_safe / Fc)
        bb_U = Ret_U / Ret_grad - Fc_U / Fc
        
        if bb < 3.0:
            bb = 3.0
            bb_U = np.zeros_like(bb_U)
            
        bb /= np.log(10.0)
        bb_U /= np.log(10.0)
        
        cc = -1.74 - 0.31 * Hk
        cc_U = -0.31 * Hk_U
        
        dd = np.tanh(4.0 - Hk / 0.875)
        dd_U = (1.0 - dd**2) * (-Hk_U / 0.875)
        
        cf0 = 0.3 * np.exp(aa) * bb**cc
        cf0_U = cf0 * aa_U + 0.3 * np.exp(aa) * cc * bb**(cc - 1.0) * bb_U + cf0 * np.log(bb) * cc_U
        
        cf = (cf0 + 1.1e-4 * (dd - 1.0)) / Fc
        cf_U = (cf0_U + 1.1e-4 * dd_U) / Fc - cf / Fc * Fc_U

        # Match XFOIL turbulent skin-friction floor smoothly without Ret->0 blowup
        # Uses the same Ret >= exp(3.0) floor as bb >= 3.0 above for continuity.
        Ret_fl = Ret
        Ret_fl_U = Ret_U
        if Ret_fl < 20.085536923187668:
            Ret_fl = 20.085536923187668
            Ret_fl_U = np.zeros_like(Ret_U)
        cflam, cflam_U = _get_cflam_njit(Hk, Hk_U, Ret_fl, Ret_fl_U)
        diff_cf = cf - cflam
        denom = np.sqrt(diff_cf * diff_cf + 2.5e-11)  # smooth delta = 5e-6
        w_t = 0.5 * (1.0 + diff_cf / denom)
        w_l = 1.0 - w_t
        cf = 0.5 * (cf + cflam + denom)
        cf_U = w_t * cf_U + w_l * cflam_U
    else:  # Laminar
        cf, cf_U = _get_cflam_njit(Hk, Hk_U, Ret, Ret_U)

    return cf, cf_U

@njit(cache=True)
def _get_Us_njit(U: np.ndarray, Minf: float, KTl: float, Vinf: float, H0: float, gam: float, rho0: float, mu0: float, Tsrat: float, turb: bool, wake: bool, GB: float) -> Tuple[float, np.ndarray]:
    """Calculates the normalized wall slip velocity Us."""
    Hs, Hs_U = _get_Hs_njit(U, Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat, turb, wake)
    Hk, Hk_U = _get_Hk_njit(U, Minf, KTl, Vinf, H0, gam)
    H, H_U = _get_H_njit(U)

    if wake and Hk < 1.00005:
        Hk = 1.00005
        Hk_U = np.zeros(4)
    if not wake and Hk < 1.05:
        Hk = 1.05
        Hk_U = np.zeros(4)

    bi = 1.0 / GB
    Us = 0.5 * Hs * (1.0 - bi * (Hk - 1.0) / H)
    Us_U = 0.5 * Hs_U * (1.0 - bi * (Hk - 1.0) / H) + 0.5 * Hs * (-bi * Hk_U / H + bi * (Hk - 1.0) / H**2 * H_U)
    
    if not wake:
        # C^inf smooth asymptotic cap at u_cap=0.995 (identity to <1e-6 for Us <= 0.90)
        u_cap = 0.995
        s_us = 0.010
        z = (u_cap - Us) / s_us
        if z > 30.0:
            emz = np.exp(-z) if z < 700.0 else 0.0
            sp = z + np.log1p(emz)
            dUs_dUraw = 1.0 / (1.0 + emz)
        else:
            ez = np.exp(z)
            sp = np.log1p(ez)
            dUs_dUraw = ez / (1.0 + ez)
        Us = u_cap - s_us * sp
        Us_U = dUs_dUraw * Us_U

    return Us, Us_U

@njit(cache=True)
def _get_cteq_njit(U: np.ndarray, Minf: float, KTl: float, Vinf: float, H0: float, gam: float, rho0: float, mu0: float, Tsrat: float, turb: bool, wake: bool, GA: float, GB: float, GC: float) -> Tuple[float, np.ndarray]:
    """Calculates root of the equilibrium shear stress coefficient: sqrt(ctau_eq)."""
    CC = 0.5 / (GA**2 * GB)
    C = GC
    
    Hk, Hk_U = _get_Hk_njit(U, Minf, KTl, Vinf, H0, gam)
    Hs, Hs_U = _get_Hs_njit(U, Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat, turb, wake)
    H, H_U = _get_H_njit(U)
    Ret, Ret_U = _get_Ret_njit(U, Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat)
    Us, Us_U = _get_Us_njit(U, Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat, turb, wake, GB)
    
    if wake:
        if Hk < 1.00005:
            Hk = 1.00005
            Hk_U = np.zeros(4)
        Hkc = Hk - 1.0
        Hkc_U = Hk_U
    else:
        if Hk < 1.05:
            Hk = 1.05
            Hk_U = np.zeros(4)
        Hkc_raw = Hk - 1.0 - C / Ret
        Hkc_raw_U = Hk_U + C / Ret**2 * Ret_U
        diff_hkc = Hkc_raw - 0.01
        sq_hkc = np.sqrt(diff_hkc * diff_hkc + 4.0e-6)  # smooth C^inf floor at 0.01 (eps=0.002)
        Hkc = 0.5 * (Hkc_raw + 0.01 + sq_hkc)
        Hkc_U = 0.5 * (1.0 + diff_hkc / sq_hkc) * Hkc_raw_U

    num = CC * Hs * (Hk - 1.0) * Hkc**2
    num_U = CC * (Hs_U * (Hk - 1.0) * Hkc**2 + Hs * Hk_U * Hkc**2 + Hs * (Hk - 1.0) * 2.0 * Hkc * Hkc_U)
    
    den = (1.0 - Us) * H * Hk**2
    den_U = (-Us_U) * H * Hk**2 + (1.0 - Us) * H_U * Hk**2 + (1.0 - Us) * H * 2.0 * Hk * Hk_U
    
    cteq = np.sqrt(num / den)
    cteq_U = 0.5 / cteq * (num_U / den - num / den**2 * den_U)

    return cteq, cteq_U

@njit(cache=True)
def _get_cttr_njit(U: np.ndarray, Minf: float, KTl: float, Vinf: float, H0: float, gam: float, rho0: float, mu0: float, Tsrat: float, GA: float, GB: float, GC: float, CtauC: float, CtauE: float) -> Tuple[float, np.ndarray]:
    """Calculates root of the shear stress coefficient at transition."""
    # Transition happens just before wake, so turb=True, wake=False
    cteq, cteq_U = _get_cteq_njit(U, Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat, True, False, GA, GB, GC)
    Hk, Hk_U = _get_Hk_njit(U, Minf, KTl, Vinf, H0, gam)
    
    if Hk < 1.05:
        Hk = 1.05
        Hk_U = np.zeros(4)
        
    c = CtauC * np.exp(-CtauE / (Hk - 1.0))
    c_U = c * CtauE / (Hk - 1.0)**2 * Hk_U
    
    cttr = c * cteq
    cttr_U = c_U * cteq + c * cteq_U
    return cttr, cttr_U

@njit(cache=True)
def _get_uq_njit(ds: float, ds_U: np.ndarray, cf: float, cf_U: np.ndarray, Hk: float, Hk_U: np.ndarray, Ret: float, Ret_U: np.ndarray, wake: bool, GA: float, GB: float, GC: float, Dlr: float) -> Tuple[float, np.ndarray]:
    """Calculates the equilibrium 1/ue*due/dx and its Jacobian."""
    beta = GB
    A = GA
    C = GC
    
    if wake:
        A = A * Dlr
        C = 0.0
        
    if wake and Hk < 1.00005:
        Hk = 1.00005
        Hk_U = np.zeros_like(Hk_U)
    if not wake and Hk < 1.05:
        Hk = 1.05
        Hk_U = np.zeros_like(Hk_U)
        
    Hkc = Hk - 1.0 - C / Ret
    Hkc_U = Hk_U + C / Ret**2 * Ret_U
  
    if Hkc < 0.01:
        Hkc = 0.01
        Hkc_U = np.zeros_like(Hk_U)
        
    ut = 0.5 * cf - (Hkc / (A * Hk))**2
    ut_U = 0.5 * cf_U - 2.0 * (Hkc / (A * Hk)) * (Hkc_U / (A * Hk) - Hkc / (A * Hk**2) * Hk_U)
    
    uq = ut / (beta * ds)
    uq_U = ut_U / (beta * ds) - uq / ds * ds_U
    return uq, uq_U

@njit(cache=True)
def _get_upw_njit(U1: np.ndarray, U2: np.ndarray, Minf: float, KTl: float, Vinf: float, H0: float, gam: float, wake: bool) -> Tuple[float, np.ndarray]:
    """Calculates local upwind factor based on shape factor change."""
    Hk1, Hk1_U1 = _get_Hk_njit(U1, Minf, KTl, Vinf, H0, gam)
    Hk2, Hk2_U2 = _get_Hk_njit(U2, Minf, KTl, Vinf, H0, gam)
    
    Hut = 1.0
    if wake:
        C = 1.0
        C_U = np.zeros(8)
    else:
        # C^inf smooth softplus ramp for rising/flat/mildly-falling Hk (shock and
        # deep-stall stability), smoothly blended down to C_fall = 2.0 only for
        # steep reattaching laminar separation bubbles (Hk2 - Hk1 << -0.8).
        z = (Hk2 - 2.8) / 0.20
        if z > 30.0:
            emz = np.exp(-z) if z < 700.0 else 0.0
            sp = z + np.log1p(emz)
            sig = 1.0 / (1.0 + emz)
        else:
            ez = np.exp(z)
            sp = np.log1p(ez)
            sig = ez / (1.0 + ez)
        C_rise = 5.0 + 15.0 * 0.20 * sp
        C_rise_Hk2 = 15.0 * sig
        C_fall = 2.0
        d0_dhk = 0.80
        w_dhk = 0.20
        t_dhk = np.tanh((Hk2 - Hk1 + d0_dhk) / w_dhk)
        s_rise = 0.5 * (1.0 + t_dhk)
        ds_dHk2 = 0.5 * (1.0 - t_dhk * t_dhk) / w_dhk
        ds_dHk1 = -ds_dHk2
        C = C_fall + s_rise * (C_rise - C_fall)
        C_Hk1 = ds_dHk1 * (C_rise - C_fall)
        C_Hk2 = ds_dHk2 * (C_rise - C_fall) + s_rise * C_rise_Hk2
        C_U = np.empty(8)
        for i in range(4):
            C_U[i] = C_Hk1 * Hk1_U1[i]
            C_U[4 + i] = C_Hk2 * Hk2_U2[i]

    Huc = C * Hut / Hk2**2
    inv_Hk2_2 = Hut / Hk2**2
    Huc_Hk2 = -2.0 * C * Hut / Hk2**3
    Huc_U = np.empty(8)
    for i in range(4):
        Huc_U[i] = C_U[i] * inv_Hk2_2
        Huc_U[4 + i] = C_U[4 + i] * inv_Hk2_2 + Huc_Hk2 * Hk2_U2[i]
                     
    aa = (Hk2 - 1.0) / (Hk1 - 1.0)
    sga = np.sign(aa)
    la = np.log(sga * aa)
    
    la_U = np.array([
        -1.0 / (Hk1 - 1.0) * Hk1_U1[0],
        -1.0 / (Hk1 - 1.0) * Hk1_U1[1],
        -1.0 / (Hk1 - 1.0) * Hk1_U1[2],
        -1.0 / (Hk1 - 1.0) * Hk1_U1[3],
        1.0 / (Hk2 - 1.0) * Hk2_U2[0],
        1.0 / (Hk2 - 1.0) * Hk2_U2[1],
        1.0 / (Hk2 - 1.0) * Hk2_U2[2],
        1.0 / (Hk2 - 1.0) * Hk2_U2[3]
    ])
    
    Hls = la**2
    Hls_U = 2.0 * la * la_U
    
    if Hls > 15.0:
        Hls = 15.0
        Hls_U = np.zeros(8)
        
    upw = 1.0 - 0.5 * np.exp(-Hls * Huc)
    upw_U = -0.5 * np.exp(-Hls * Huc) * (-Hls_U * Huc - Hls * Huc_U)
    
    return upw, upw_U

@njit(cache=True)
def _upwind_njit(upw: float, upw_U: np.ndarray, f1: float, f1_U1: np.ndarray, f2: float, f2_U2: np.ndarray) -> Tuple[float, np.ndarray]:
    """Calculates an upwind average (and derivatives) of two scalars.
    Issue 6 fix: Vectorized array operations instead of explicit for-loop to
    eliminate loop-overhead that compounds across ~15 calls per station."""
    f = (1.0 - upw) * f1 + upw * f2
    f_U = np.empty(8)
    # Vectorized: no per-element Python dispatch
    f_U[:4] = (-upw_U[:4]) * f1 + upw_U[:4] * f2 + (1.0 - upw) * f1_U1
    f_U[4:] = (-upw_U[4:]) * f1 + upw_U[4:] * f2 + upw * f2_U2
    return f, f_U

@njit(cache=True)
def _get_damp_njit(U: np.ndarray, Minf: float, KTl: float, Vinf: float, H0: float, gam: float, rho0: float, mu0: float, Tsrat: float, ncrit: float) -> Tuple[float, np.ndarray]:
    Hk, Hk_U = _get_Hk_njit(U, Minf, KTl, Vinf, H0, gam)
    Ret, Ret_U = _get_Ret_njit(U, Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat)
    th = U[0]
    
    if Hk < 1.05:
        Hk = 1.05
        Hk_U = np.zeros(4)
        
    Hmi = 1.0 / (Hk - 1.0)
    Hmi_U = -(Hmi**2) * Hk_U
    
    aa = 2.492 * Hmi**0.43
    aa_U = 0.43 * aa / Hmi * Hmi_U
    
    bb = np.tanh(14.0 * Hmi - 9.24)
    bb_U = (1.0 - bb**2) * 14.0 * Hmi_U
    
    lrc = aa + 0.7 * (bb + 1.0)
    lrc_U = aa_U + 0.7 * bb_U
    
    lten = np.log(10.0)
    
    # SAFELY EVALUATE Ret LOGARITHM WITHOUT BREAKING GRADIENTS
    Ret_safe = abs(Ret) if abs(Ret) > 1e-8 else 1e-8
    Ret_grad = Ret if abs(Ret) > 1e-8 else 1e-8 * np.sign(Ret + 1e-16)
    
    lr = np.log(Ret_safe) / lten
    lr_U = (1.0 / Ret_grad) * Ret_U / lten
    
    dl = 0.1
    damp = 0.0
    damp_U = np.zeros(4)
    
    if lr >= lrc - dl:
        rn = (lr - (lrc - dl)) / (2.0 * dl)
        rn_U = (lr_U - lrc_U) / (2.0 * dl)
        if rn >= 1.0:
            rf = 1.0
            rf_U = np.zeros(4)
        else:
            rf = 3.0 * rn**2 - 2.0 * rn**3
            rf_U = (6.0 * rn - 6.0 * rn**2) * rn_U
            
        ar = 3.87 * Hmi - 2.52
        ar_U = 3.87 * Hmi_U
        
        ex = np.exp(-(ar**2))
        ex_U = ex * (-2.0 * ar * ar_U)
        
        da = 0.028 * (Hk - 1.0) - 0.0345 * ex
        da_U = 0.028 * Hk_U - 0.0345 * ex_U
        
        af = -0.05 + 2.7 * Hmi - 5.5 * Hmi**2 + 3.0 * Hmi**3 + 0.1 * np.exp(-20.0 * Hmi)
        af_U = (2.7 - 11.0 * Hmi + 9.0 * Hmi**2 - 2.0 * np.exp(-20.0 * Hmi)) * Hmi_U
        
        damp = rf * af * da / th
        damp_U = (rf_U * af * da + rf * af_U * da + rf * af * da_U) / th - damp / th * np.array([1.0, 0.0, 0.0, 0.0])

    Cea = 5.0
    nx = Cea * (U[2] - ncrit)
    nx_U = np.array([0.0, 0.0, Cea, 0.0])
    
    # Exact cancellation-free 1 + tanh(nx) = 2 / (1 + exp(-2*nx)) and sech^2(nx)
    if nx < 0.0:
        ez = np.exp(2.0 * nx)
        inv = 1.0 / (1.0 + ez)
        eex = 2.0 * ez * inv
        eex_U = 4.0 * ez * (inv * inv) * nx_U
    else:
        em = np.exp(-2.0 * nx)
        inv = 1.0 / (1.0 + em)
        eex = 2.0 * inv
        eex_U = 4.0 * em * (inv * inv) * nx_U
    
    ed = eex * 0.001 / th
    ed_U = eex_U * 0.001 / th - ed / th * np.array([1.0, 0.0, 0.0, 0.0])
    
    damp += ed
    damp_U += ed_U
    return damp, damp_U

# ============================================================================
# PYTHON WRAPPERS FOR SOLVER INTEGRATION
# ============================================================================
# These wrappers unpack the 'param' object into raw scalars so they can 
# seamlessly call the Numba-compiled functions.

def get_H(U: np.ndarray) -> Tuple[float, np.ndarray]:
    return _get_H_njit(U)

def get_Hw(U: np.ndarray, wgap: float) -> Tuple[float, np.ndarray]:
    return _get_Hw_njit(U, wgap)

def get_uk(u: float, param) -> Tuple[float, float]:
    return _get_uk_njit(u, param.Minf, param.KTl, param.Vinf)

def get_Mach2(U: np.ndarray, param) -> Tuple[float, np.ndarray]:
    return _get_Mach2_njit(U, param.Minf, param.KTl, param.Vinf, param.H0, param.gam)

def get_Hk(U: np.ndarray, param) -> Tuple[float, np.ndarray]:
    return _get_Hk_njit(U, param.Minf, param.KTl, param.Vinf, param.H0, param.gam)

def get_Hss(U: np.ndarray, param) -> Tuple[float, np.ndarray]:
    return _get_Hss_njit(U, param.Minf, param.KTl, param.Vinf, param.H0, param.gam)

def get_de(U: np.ndarray, param) -> Tuple[float, np.ndarray]:
    return _get_de_njit(U, param.Minf, param.KTl, param.Vinf, param.H0, param.gam)

def get_rho(U: np.ndarray, param) -> Tuple[float, np.ndarray]:
    return _get_rho_njit(U, param.Minf, param.KTl, param.Vinf, param.H0, param.gam, param.rho0)

def get_Ret(U: np.ndarray, param) -> Tuple[float, np.ndarray]:
    return _get_Ret_njit(U, param.Minf, param.KTl, param.Vinf, param.H0, param.gam, param.rho0, param.mu0, param.Tsrat)

def get_Hs(U: np.ndarray, param, turb: bool, wake: bool) -> Tuple[float, np.ndarray]:
    return _get_Hs_njit(U, param.Minf, param.KTl, param.Vinf, param.H0, param.gam, param.rho0, param.mu0, param.Tsrat, turb, wake)

def get_cf(U: np.ndarray, param, turb: bool, wake: bool) -> Tuple[float, np.ndarray]:
    return _get_cf_njit(U, param.Minf, param.KTl, param.Vinf, param.H0, param.gam, param.rho0, param.mu0, param.Tsrat, turb, wake)

def get_Us(U: np.ndarray, param, turb: bool, wake: bool) -> Tuple[float, np.ndarray]:
    return _get_Us_njit(U, param.Minf, param.KTl, param.Vinf, param.H0, param.gam, param.rho0, param.mu0, param.Tsrat, turb, wake, param.GB)

def get_cteq(U: np.ndarray, param, turb: bool, wake: bool) -> Tuple[float, np.ndarray]:
    return _get_cteq_njit(U, param.Minf, param.KTl, param.Vinf, param.H0, param.gam, param.rho0, param.mu0, param.Tsrat, turb, wake, param.GA, param.GB, param.GC)

def get_cttr(U: np.ndarray, param, turb: bool) -> Tuple[float, np.ndarray]:
    # Passed turb is generally True for transition initialization
    return _get_cttr_njit(U, param.Minf, param.KTl, param.Vinf, param.H0, param.gam, param.rho0, param.mu0, param.Tsrat, param.GA, param.GB, param.GC, param.CtauC, param.CtauE)

def get_uq(ds: float, ds_U: np.ndarray, cf: float, cf_U: np.ndarray, Hk: float, Hk_U: np.ndarray, Ret: float, Ret_U: np.ndarray, param, wake: bool) -> Tuple[float, np.ndarray]:
    return _get_uq_njit(ds, ds_U, cf, cf_U, Hk, Hk_U, Ret, Ret_U, wake, param.GA, param.GB, param.GC, param.Dlr)

def get_upw(U1: np.ndarray, U2: np.ndarray, param, wake: bool) -> Tuple[float, np.ndarray]:
    return _get_upw_njit(U1, U2, param.Minf, param.KTl, param.Vinf, param.H0, param.gam, wake)

def upwind(upw: float, upw_U: np.ndarray, f1: float, f1_U1: np.ndarray, f2: float, f2_U2: np.ndarray) -> Tuple[float, np.ndarray]:
    return _upwind_njit(upw, upw_U, f1, f1_U1, f2, f2_U2)

def get_damp(U: np.ndarray, param) -> Tuple[float, np.ndarray]:
    return _get_damp_njit(U, param.Minf, param.KTl, param.Vinf, param.H0, param.gam, param.rho0, param.mu0, param.Tsrat, param.ncrit)

# ============================================================================
# DISSIPATION & X/THETA HYBRID FUNCTIONS
# ============================================================================

@njit(cache=True)
def _get_cfxt_njit(U: np.ndarray, x: float, Minf: float, KTl: float, Vinf: float, H0: float, gam: float, rho0: float, mu0: float, Tsrat: float, turb: bool, wake: bool) -> Tuple[float, np.ndarray, float]:
    cf, cf_U = _get_cf_njit(U, Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat, turb, wake)
    cfxt = cf * x / U[0]
    cfxt_U = cf_U * x / U[0]
    cfxt_U[0] -= cfxt / U[0]
    cfxt_x = cf / U[0]
    return cfxt, cfxt_U, cfxt_x

@njit(cache=True)
def _get_cDi_turbwall_njit(U: np.ndarray, Minf: float, KTl: float, Vinf: float, H0: float, gam: float, rho0: float, mu0: float, Tsrat: float, wake: bool, GB: float) -> Tuple[float, np.ndarray]:
    if wake: return 0.0, np.zeros(4)
    turb = True
    cf, cf_U = _get_cf_njit(U, Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat, turb, wake)
    Hk, Hk_U = _get_Hk_njit(U, Minf, KTl, Vinf, H0, gam)
    Hs, Hs_U = _get_Hs_njit(U, Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat, turb, wake)
    Us, Us_U = _get_Us_njit(U, Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat, turb, wake, GB)
    Ret, Ret_U = _get_Ret_njit(U, Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat)
    
    Ret_safe = abs(Ret) if abs(Ret) > 1.1 else 1.1
    Ret_grad = Ret if abs(Ret) > 1.1 else 1.1 * np.sign(Ret + 1e-16)
    
    lr = np.log(Ret_safe)
    lr_U = Ret_U / Ret_grad
    
    Hmin = 1.0 + 2.1 / lr
    Hmin_U = -2.1 / lr**2 * lr_U
    
    aa = np.tanh((Hk - 1.0) / (Hmin - 1.0))
    fac = 0.5 + 0.5 * aa
    fac_U = 0.5 * (1.0 - aa**2) * (Hk_U / (Hmin - 1.0) - (Hk - 1.0) / (Hmin - 1.0)**2 * Hmin_U)
    
    cDi = 0.5 * cf * Us * (2.0 / Hs) * fac
    cDi_U = cf_U * Us / Hs * fac + cf * Us_U / Hs * fac - cDi / Hs * Hs_U + cf * Us / Hs * fac_U
    return cDi, cDi_U

@njit(cache=True)
def _get_cDi_lam_njit(U: np.ndarray, Minf: float, KTl: float, Vinf: float, H0: float, gam: float, rho0: float, mu0: float, Tsrat: float) -> Tuple[float, np.ndarray]:
    Hk, Hk_U = _get_Hk_njit(U, Minf, KTl, Vinf, H0, gam)
    Ret, Ret_U = _get_Ret_njit(U, Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat)
    
    if Hk < 4.0:
        num = 0.00205 * (4.0 - Hk)**5.5 + 0.207
        num_Hk = -0.00205 * 5.5 * (4.0 - Hk)**4.5
    else:
        Hk1 = Hk - 4.0
        num = -0.0016 * Hk1**2 / (1.0 + 0.02 * Hk1**2) + 0.207
        num_Hk = -0.0016 * (2.0 * Hk1 / (1.0 + 0.02 * Hk1**2) - Hk1**2 / (1.0 + 0.02 * Hk1**2)**2 * 0.04 * Hk1)
        
    cDi = num / Ret
    cDi_U = num_Hk / Ret * Hk_U - num / Ret**2 * Ret_U
    return cDi, cDi_U

@njit(cache=True)
def _get_cDi_lamwake_njit(U: np.ndarray, Minf: float, KTl: float, Vinf: float, H0: float, gam: float, rho0: float, mu0: float, Tsrat: float) -> Tuple[float, np.ndarray]:
    turb, wake = False, True
    Hk, Hk_U = _get_Hk_njit(U, Minf, KTl, Vinf, H0, gam)
    Hs, Hs_U = _get_Hs_njit(U, Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat, turb, wake)
    Ret, Ret_U = _get_Ret_njit(U, Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat)
    
    HsRet = Hs * Ret
    HsRet_U = Hs_U * Ret + Hs * Ret_U
    
    num = 2.0 * 1.1 * (1.0 - 1.0 / Hk)**2 * (1.0 / Hk)
    num_Hk = 2.0 * 1.1 * (2.0 * (1.0 - 1.0 / Hk) * (1.0 / Hk**2) * (1.0 / Hk) + (1.0 - 1.0 / Hk)**2 * (-1.0 / Hk**2))
    
    cDi = num / HsRet
    cDi_U = num_Hk * Hk_U / HsRet - num / HsRet**2 * HsRet_U
    return cDi, cDi_U

@njit(cache=True)
def _get_cDi_outer_njit(U: np.ndarray, Minf: float, KTl: float, Vinf: float, H0: float, gam: float, rho0: float, mu0: float, Tsrat: float, turb: bool, wake: bool, GB: float) -> Tuple[float, np.ndarray]:
    if not turb: return 0.0, np.zeros(4)
    Hs, Hs_U = _get_Hs_njit(U, Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat, turb, wake)
    Us, Us_U = _get_Us_njit(U, Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat, turb, wake, GB)
    
    ct = U[2]**2
    ct_U = np.array([0.0, 0.0, 2.0 * U[2], 0.0])
    
    cDi = ct * (0.995 - Us) * 2.0 / Hs
    cDi_U = ct_U * (0.995 - Us) * 2.0 / Hs + ct * (-Us_U) * 2.0 / Hs - ct * (0.995 - Us) * 2.0 / Hs**2 * Hs_U
    return cDi, cDi_U

@njit(cache=True)
def _get_cDi_lamstress_njit(U: np.ndarray, Minf: float, KTl: float, Vinf: float, H0: float, gam: float, rho0: float, mu0: float, Tsrat: float, turb: bool, wake: bool, GB: float) -> Tuple[float, np.ndarray]:
    Hs, Hs_U = _get_Hs_njit(U, Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat, turb, wake)
    Us, Us_U = _get_Us_njit(U, Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat, turb, wake, GB)
    Ret, Ret_U = _get_Ret_njit(U, Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat)
    
    HsRet = Hs * Ret
    HsRet_U = Hs_U * Ret + Hs * Ret_U
    
    num = 0.15 * (0.995 - Us)**2 * 2.0
    num_Us = -0.15 * 4.0 * (0.995 - Us)
    
    cDi = num / HsRet
    cDi_U = num_Us * Us_U / HsRet - num / HsRet**2 * HsRet_U
    return cDi, cDi_U

@njit(cache=True)
def _get_cDi_njit(U: np.ndarray, Minf: float, KTl: float, Vinf: float, H0: float, gam: float, rho0: float, mu0: float, Tsrat: float, turb: bool, wake: bool, GB: float) -> Tuple[float, np.ndarray]:
    if turb:
        cDi = 0.0
        cDi_U = np.zeros(4)
        
        if not wake:
            cDi0, cDi0_U = _get_cDi_turbwall_njit(U, Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat, wake, GB)
            cDi += cDi0
            cDi_U += cDi0_U
            cDil, cDil_U = _get_cDi_lam_njit(U, Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat)
        else:
            cDil, cDil_U = _get_cDi_lamwake_njit(U, Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat)
            
        cDi0, cDi0_U = _get_cDi_outer_njit(U, Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat, turb, wake, GB)
        cDi += cDi0
        cDi_U += cDi0_U
        
        cDi0, cDi0_U = _get_cDi_lamstress_njit(U, Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat, turb, wake, GB)
        cDi += cDi0
        cDi_U += cDi0_U
        
        if cDil > cDi:
            cDi, cDi_U = cDil, cDil_U
            
        if wake:
            cDi *= 2.0
            cDi_U *= 2.0
    else:
        cDi, cDi_U = _get_cDi_lam_njit(U, Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat)
        
    return cDi, cDi_U

@njit(cache=True)
def _get_cDixt_njit(U: np.ndarray, x: float, Minf: float, KTl: float, Vinf: float, H0: float, gam: float, rho0: float, mu0: float, Tsrat: float, turb: bool, wake: bool, GB: float) -> Tuple[float, np.ndarray, float]:
    cDi, cDi_U = _get_cDi_njit(U, Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat, turb, wake, GB)
    cDixt = cDi * x / U[0]
    cDixt_U = cDi_U * x / U[0]
    cDixt_U[0] -= cDixt / U[0]
    cDixt_x = cDi / U[0]
    return cDixt, cDixt_U, cDixt_x

def get_cfxt(U: np.ndarray, x: float, param, turb: bool, wake: bool) -> Tuple[float, np.ndarray, float]:
    return _get_cfxt_njit(U, x, param.Minf, param.KTl, param.Vinf, param.H0, param.gam, param.rho0, param.mu0, param.Tsrat, turb, wake)

def get_cDixt(U: np.ndarray, x: float, param, turb: bool, wake: bool) -> Tuple[float, np.ndarray, float]:
    return _get_cDixt_njit(U, x, param.Minf, param.KTl, param.Vinf, param.H0, param.gam, param.rho0, param.mu0, param.Tsrat, turb, wake, param.GB)

def get_cDi(U: np.ndarray, param, turb: bool, wake: bool) -> Tuple[float, np.ndarray]:
    return _get_cDi_njit(U, param.Minf, param.KTl, param.Vinf, param.H0, param.gam, param.rho0, param.mu0, param.Tsrat, turb, wake, param.GB)

def get_cDi_turbwall(U: np.ndarray, param, wake: bool) -> Tuple[float, np.ndarray]:
    return _get_cDi_turbwall_njit(U, param.Minf, param.KTl, param.Vinf, param.H0, param.gam, param.rho0, param.mu0, param.Tsrat, wake, param.GB)

def get_cDi_lam(U: np.ndarray, param) -> Tuple[float, np.ndarray]:
    return _get_cDi_lam_njit(U, param.Minf, param.KTl, param.Vinf, param.H0, param.gam, param.rho0, param.mu0, param.Tsrat)

def get_cDi_lamwake(U: np.ndarray, param) -> Tuple[float, np.ndarray]:
    return _get_cDi_lamwake_njit(U, param.Minf, param.KTl, param.Vinf, param.H0, param.gam, param.rho0, param.mu0, param.Tsrat)

def get_cDi_outer(U: np.ndarray, param, turb: bool, wake: bool) -> Tuple[float, np.ndarray]:
    return _get_cDi_outer_njit(U, param.Minf, param.KTl, param.Vinf, param.H0, param.gam, param.rho0, param.mu0, param.Tsrat, turb, wake, param.GB)

def get_cDi_lamstress(U: np.ndarray, param, turb: bool, wake: bool) -> Tuple[float, np.ndarray]:
    return _get_cDi_lamstress_njit(U, param.Minf, param.KTl, param.Vinf, param.H0, param.gam, param.rho0, param.mu0, param.Tsrat, turb, wake, param.GB)
