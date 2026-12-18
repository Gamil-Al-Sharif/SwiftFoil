"""
==============================================================================
FILE: inviscid.py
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
    High-performance core for aerodynamic panel methods.
    Contains Numba-optimized functions for evaluating linear/constant vortex
    and source panels. Calculates the Aerodynamic Influence Coefficient (AIC)
    matrix, solves for vorticity distribution, builds the predictor-corrector wake,
    and establishes the mass-transpiration boundary matrices.
==============================================================================
"""
from __future__ import annotations
import numpy as np
from scipy import sparse
from scipy.linalg import lu_factor, lu_solve
from numba import njit, prange
from typing import Tuple, TYPE_CHECKING
from .geometry import TE_info, space_geom
from .utils import norm2, cosd, sind, vprint

if TYPE_CHECKING:
    from .core import SwiftFoil

# ============================================================================
# NUMBA JIT COMPILED PANEL MATHEMATICS (C-SPEED EXECUTION)
# ============================================================================

@njit(cache=True)
def _panel_info_njit(Xj: np.ndarray, xi: np.ndarray) -> Tuple[float, float, float, float, float, float, float, float, float, float, float]:
    xj1, zj1 = Xj[0, 0], Xj[1, 0]
    xj2, zj2 = Xj[0, 1], Xj[1, 1]

    t0 = xj2 - xj1
    t1 = zj2 - zj1
    norm_t = np.sqrt(t0**2 + t1**2)
    t0 /= norm_t
    t1 /= norm_t

    n0 = -t1
    n1 = t0

    xz0 = xi[0] - xj1
    xz1 = xi[1] - zj1

    x = xz0 * t0 + xz1 * t1
    z = xz0 * n0 + xz1 * n1

    d = norm_t
    r1 = np.sqrt(x**2 + z**2)
    r2 = np.sqrt((x - d)**2 + z**2)
    theta1 = np.arctan2(z, x)
    theta2 = np.arctan2(z, x - d)

    return t0, t1, n0, n1, x, z, d, r1, r2, theta1, theta2

@njit(cache=True)
def _panel_linvortex_stream_njit(Xj: np.ndarray, xi: np.ndarray) -> Tuple[float, float]:
    t0, t1, n0, n1, x, z, d, r1, r2, theta1, theta2 = _panel_info_njit(Xj, xi)
    
    ep = 1e-9
    logr1 = 0.0 if r1 < ep else np.log(r1)
    logr2 = 0.0 if r2 < ep else np.log(r2)

    P1 = (0.5 / np.pi) * (z * (theta2 - theta1) - d + x * logr1 - (x - d) * logr2)
    P2 = x * P1 + (0.5 / np.pi) * (0.5 * r2**2 * logr2 - 0.5 * r1**2 * logr1 - r2**2 / 4.0 + r1**2 / 4.0)

    a = P1 - P2 / d
    b = P2 / d
    return a, b

@njit(cache=True)
def _panel_constsource_stream_njit(Xj: np.ndarray, xi: np.ndarray) -> float:
    t0, t1, n0, n1, x, z, d, r1, r2, theta1, theta2 = _panel_info_njit(Xj, xi)
    
    ep = 1e-9
    if r1 < ep:
        logr1, theta1, theta2 = 0.0, np.pi, np.pi
    else:
        logr1 = np.log(r1)
        
    if r2 < ep:
        logr2, theta1, theta2 = 0.0, 0.0, 0.0
    else:
        logr2 = np.log(r2)

    P = (x * (theta1 - theta2) + d * theta2 + z * logr1 - z * logr2) / (2.0 * np.pi)
    dP = d
    P = (P - 0.25 * dP) if ((theta1 + theta2) > np.pi) else (P + 0.75 * dP)
    return P

@njit(cache=True)
def _panel_linvortex_velocity_njit(Xj: np.ndarray, xi: np.ndarray, onmid: bool) -> Tuple[np.ndarray, np.ndarray]:
    t0, t1, n0, n1, x, z, d, r1, r2, theta1, theta2 = _panel_info_njit(Xj, xi)

    if onmid:
        ug1, ug2 = 0.25, 0.25
        wg1, wg2 = -1.0 / (2.0 * np.pi), 1.0 / (2.0 * np.pi)
    else:
        ep = 1e-9
        r1_s = max(r1, ep)
        r2_s = max(r2, ep)
        temp1 = (theta2 - theta1) / (2.0 * np.pi)
        temp2 = (2.0 * z * np.log(r1_s / r2_s) - 2.0 * x * (theta2 - theta1)) / (4.0 * np.pi * d)
        ug1 = temp1 + temp2
        ug2 = -temp2

        temp1 = np.log(r2_s / r1_s) / (2.0 * np.pi)
        temp2 = (x * np.log(r1_s / r2_s) - d + z * (theta2 - theta1)) / (2.0 * np.pi * d)
        wg1 = temp1 + temp2
        wg2 = -temp2

    a = np.array([ug1 * t0 + wg1 * n0, ug1 * t1 + wg1 * n1])
    b = np.array([ug2 * t0 + wg2 * n0, ug2 * t1 + wg2 * n1])
    return a, b

@njit(cache=True)
def _panel_constsource_velocity_njit(Xj: np.ndarray, xi: np.ndarray) -> np.ndarray:
    t0, t1, n0, n1, x, z, d, r1, r2, theta1, theta2 = _panel_info_njit(Xj, xi)
    
    ep = 1e-9
    if r1 < ep:
        logr1, theta1, theta2 = 0.0, np.pi, np.pi
    else:
        logr1 = np.log(r1)
        
    if r2 < ep:
        logr2, theta1, theta2 = 0.0, 0.0, 0.0
    else:
        logr2 = np.log(r2)

    u = (0.5 / np.pi) * (logr1 - logr2)
    w = (0.5 / np.pi) * (theta2 - theta1)

    a = np.array([u * t0 + w * n0, u * t1 + w * n1])
    return a

@njit(cache=True)
def _panel_linsource_stream_njit(Xj: np.ndarray, xi: np.ndarray) -> Tuple[float, float]:
    t0, t1, n0, n1, x, z, d, r1, r2, theta1, theta2 = _panel_info_njit(Xj, xi)

    if theta1 < 0.0: theta1 += 2.0 * np.pi
    if theta2 < 0.0: theta2 += 2.0 * np.pi

    ep = 1e-9
    if r1 < ep:
        logr1, theta1, theta2 = 0.0, np.pi, np.pi
    else:
        logr1 = np.log(r1)
        
    if r2 < ep:
        logr2, theta1, theta2 = 0.0, 0.0, 0.0
    else:
        logr2 = np.log(r2)

    P1 = (0.5 / np.pi) * (x * (theta1 - theta2) + theta2 * d + z * logr1 - z * logr2)
    P2 = x * P1 + (0.5 / np.pi) * (0.5 * r2**2 * theta2 - 0.5 * r1**2 * theta1 - 0.5 * z * d)

    a = P1 - P2 / d
    b = P2 / d
    return a, b

@njit(cache=True)
def _panel_linsource_velocity_njit(Xj: np.ndarray, xi: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    t0, t1, n0, n1, x, z, d, r1, r2, theta1, theta2 = _panel_info_njit(Xj, xi)

    ep = 1e-9
    r1_s = max(r1, ep)
    r2_s = max(r2, ep)
    temp1 = np.log(r1_s / r2_s) / (2.0 * np.pi)
    temp2 = (x * np.log(r1_s / r2_s) - d + z * (theta2 - theta1)) / (2.0 * np.pi * d)
    ug1 = temp1 - temp2
    ug2 = temp2

    temp1 = (theta2 - theta1) / (2.0 * np.pi)
    temp2 = (-z * np.log(r1_s / r2_s) + x * (theta2 - theta1)) / (2.0 * np.pi * d)
    wg1 = temp1 - temp2
    wg2 = temp2

    a = np.array([ug1 * t0 + wg1 * n0, ug1 * t1 + wg1 * n1])
    b = np.array([ug2 * t0 + wg2 * n0, ug2 * t1 + wg2 * n1])
    return a, b

@njit(cache=True, parallel=True)
def _build_aic_matrix_njit(X: np.ndarray, N: int, tcp: float, tdp: float) -> Tuple[np.ndarray, np.ndarray]:
    A = np.zeros((N + 1, N + 1))
    rhs = np.zeros((N + 1, 2))
    
    Xj_TE = np.empty((2, 2))
    Xj_TE[:, 0] = X[:, N-1]
    Xj_TE[:, 1] = X[:, 0]
    
    for i in prange(N):
        xi = X[:, i]
        for j in range(N - 1):
            Xj = X[:, j:j+2]
            aij, bij = _panel_linvortex_stream_njit(Xj, xi)
            A[i, j] += aij
            A[i, j+1] += bij
            
        A[i, N] = -1.0
        rhs[i, 0] = -xi[1]
        rhs[i, 1] = xi[0]
        
        a_cs = _panel_constsource_stream_njit(Xj_TE, xi)
        A[i, 0] += -a_cs * (0.5 * tcp)
        A[i, N-1] += a_cs * (0.5 * tcp)
        
        a_lv, b_lv = _panel_linvortex_stream_njit(Xj_TE, xi)
        A[i, 0] += -(a_lv + b_lv) * (-0.5 * tdp)
        A[i, N-1] += (a_lv + b_lv) * (-0.5 * tdp)
        
    return A, rhs

@njit(cache=True)
def _inviscid_velocity_njit(X: np.ndarray, G: np.ndarray, Vinf: float, alpha: float, x: np.ndarray, dolin: bool, tcp: float, tdp: float) -> Tuple[np.ndarray, np.ndarray]:
    N = X.shape[1]
    V = np.zeros(2)
    V_G = np.zeros((2, N)) if dolin else np.zeros((1, 1))

    for j in range(N - 1):
        Xj = X[:, j:j+2]
        a, b = _panel_linvortex_velocity_njit(Xj, x, False)
        V[0] += a[0] * G[j] + b[0] * G[j+1]
        V[1] += a[1] * G[j] + b[1] * G[j+1]
        if dolin:
            V_G[:, j] += a
            V_G[:, j+1] += b

    Xj_TE = np.empty((2, 2))
    Xj_TE[:, 0] = X[:, N-1]
    Xj_TE[:, 1] = X[:, 0]
    
    a_cs = _panel_constsource_velocity_njit(Xj_TE, x)
    f1_cs = a_cs * (-0.5 * tcp)
    f2_cs = a_cs * (0.5 * tcp)
    V[0] += f1_cs[0] * G[0] + f2_cs[0] * G[N-1]
    V[1] += f1_cs[1] * G[0] + f2_cs[1] * G[N-1]
    if dolin:
        V_G[:, 0] += f1_cs
        V_G[:, N-1] += f2_cs
        
    a_lv, b_lv = _panel_linvortex_velocity_njit(Xj_TE, x, False)
    f1_lv = (a_lv + b_lv) * (0.5 * tdp)
    f2_lv = (a_lv + b_lv) * (-0.5 * tdp)
    V[0] += f1_lv[0] * G[0] + f2_lv[0] * G[N-1]
    V[1] += f1_lv[1] * G[0] + f2_lv[1] * G[N-1]
    if dolin:
        V_G[:, 0] += f1_lv
        V_G[:, N-1] += f2_lv

    alpha_rad = alpha * np.pi / 180.0
    V[0] += Vinf * np.cos(alpha_rad)
    V[1] += Vinf * np.sin(alpha_rad)

    return V, V_G

@njit(cache=True, parallel=True)
def _build_ue_m_matrices_njit(foil_x: np.ndarray, wake_x: np.ndarray, wake_t: np.ndarray, N: int, Nw: int) -> Tuple[np.ndarray, np.ndarray]:
    B = np.zeros((N + 1, N + Nw - 2))
    Csig = np.zeros((Nw, N + Nw - 2))
    
    for i in prange(N):
        xi = foil_x[:, i]
        for j in range(N - 1):
            B[i, j] = _panel_constsource_stream_njit(foil_x[:, j:j+2], xi)
            
        for j in range(Nw - 1):
            Xj = wake_x[:, j:j+2]
            Xm0 = 0.5 * (Xj[0, 0] + Xj[0, 1])
            Xm1 = 0.5 * (Xj[1, 0] + Xj[1, 1])
            
            Xj_full = np.empty((2, 3))
            Xj_full[0, 0] = Xj[0, 0]
            Xj_full[1, 0] = Xj[1, 0]
            Xj_full[0, 1] = Xm0
            Xj_full[1, 1] = Xm1
            
            if j == Nw - 2:
                Xj_full[0, 2] = 2.0 * Xj_full[0, 1] - Xj_full[0, 0]
                Xj_full[1, 2] = 2.0 * Xj_full[1, 1] - Xj_full[1, 0]
            else:
                Xj_full[0, 2] = Xj[0, 1]
                Xj_full[1, 2] = Xj[1, 1]
                
            a, b = _panel_linsource_stream_njit(Xj_full[:, 0:2], xi)
            if j > 0:
                B[i, N - 1 + j] += 0.5 * a + b
                B[i, N - 1 + j - 1] += 0.5 * a
            else:
                B[i, N - 1 + j] += b
                
            a, b = _panel_linsource_stream_njit(Xj_full[:, 1:3], xi)
            B[i, N - 1 + j] += a + 0.5 * b
            if j < Nw - 2:
                B[i, N - 1 + j + 1] += 0.5 * b
            else:
                B[i, N - 1 + j] += 0.5 * b

    for i in prange(Nw):
        xi = wake_x[:, i]
        ti = wake_t[:, i]
        
        jstart = 1 if i == 0 else 0
        jend = N - 2 if i == 0 else N - 1
        
        for j in range(jstart, jend):
            vel = _panel_constsource_velocity_njit(foil_x[:, j:j+2], xi)
            Csig[i, j] = vel[0]*ti[0] + vel[1]*ti[1]
            
        for j in range(Nw):
            idx_left = max(j - 1, 0)
            idx_right = min(j + 1, Nw - 1)
            
            Xj = np.empty((2, 3))
            Xj[0, 0] = 0.5 * (wake_x[0, idx_left] + wake_x[0, j])
            Xj[1, 0] = 0.5 * (wake_x[1, idx_left] + wake_x[1, j])
            Xj[0, 1] = wake_x[0, j]
            Xj[1, 1] = wake_x[1, j]
            Xj[0, 2] = 0.5 * (wake_x[0, j] + wake_x[0, idx_right])
            Xj[1, 2] = 0.5 * (wake_x[1, j] + wake_x[1, idx_right])
            
            if j == Nw - 1:
                Xj[0, 2] = 2.0 * Xj[0, 1] - Xj[0, 0]
                Xj[1, 2] = 2.0 * Xj[1, 1] - Xj[1, 0]
                
            d1 = np.sqrt((Xj[0, 1] - Xj[0, 0])**2 + (Xj[1, 1] - Xj[1, 0])**2)
            d2 = np.sqrt((Xj[0, 2] - Xj[0, 1])**2 + (Xj[1, 2] - Xj[1, 1])**2)
            
            if i == j:
                if j == 0:
                    dl = np.sqrt((foil_x[0, 1] - foil_x[0, 0])**2 + (foil_x[1, 1] - foil_x[1, 0])**2)
                    du = np.sqrt((foil_x[0, N - 1] - foil_x[0, N - 2])**2 + (foil_x[1, N - 1] - foil_x[1, N - 2])**2)
                    Csig[i, 0] += (0.5 / np.pi) * (np.log(dl / d2) + 1.0)
                    Csig[i, N - 2] += (0.5 / np.pi) * (np.log(du / d2) + 1.0)
                    Csig[i, N - 1] += -0.5 / np.pi
                elif j == Nw - 1:
                    pass
                else:
                    aa = (0.25 / np.pi) * np.log(d1 / d2)
                    Csig[i, N - 1 + j - 1] += aa + 0.5 / np.pi
                    Csig[i, N - 1 + j] += aa - 0.5 / np.pi
            else:
                if j == 0:
                    a, b = _panel_linsource_velocity_njit(Xj[:, 1:3], xi)
                    Csig[i, N - 1] += b[0]*ti[0] + b[1]*ti[1]
                    Csig[i, 0] += a[0]*ti[0] + a[1]*ti[1]
                    Csig[i, N - 2] += a[0]*ti[0] + a[1]*ti[1]
                elif j == Nw - 1:
                    Xj_ghost = np.empty((2, 2))
                    Xj_ghost[:, 0] = Xj[:, 0]
                    Xj_ghost[:, 1] = Xj[:, 2]
                    a = _panel_constsource_velocity_njit(Xj_ghost, xi)
                    Csig[i, N + Nw - 3] += a[0]*ti[0] + a[1]*ti[1]
                else:
                    a1, b1 = _panel_linsource_velocity_njit(Xj[:, 0:2], xi)
                    a2, b2 = _panel_linsource_velocity_njit(Xj[:, 1:3], xi)
                    Csig[i, N - 1 + j - 1] += (a1[0]*ti[0] + a1[1]*ti[1]) + 0.5 * (b1[0]*ti[0] + b1[1]*ti[1])
                    Csig[i, N - 1 + j] += 0.5 * (a2[0]*ti[0] + a2[1]*ti[1]) + (b2[0]*ti[0] + b2[1]*ti[1])
                    
    return B, Csig

# @njit(cache=True)
# def _build_wake_march_njit(foil_x: np.ndarray, gam: np.ndarray, Vinf: float, alpha: float, tcp: float, tdp: float, sv: np.ndarray, xyte: np.ndarray, t_vec: np.ndarray, chord: float, Nw: int) -> Tuple[np.ndarray, np.ndarray]:
    # xyw = np.zeros((2, Nw))
    # tw = np.zeros((2, Nw))
    # xyw[:, 0] = xyte + 1e-5 * t_vec * chord
    # for i in range(Nw - 1):
        # v1, _ = _inviscid_velocity_njit(foil_x, gam, Vinf, alpha, xyw[:, i], False, tcp, tdp)
        # norm_v1 = np.sqrt(v1[0]**2 + v1[1]**2)
        # v1 = v1 / norm_v1
        # tw[:, i] = v1
        
        # xyw[:, i+1] = xyw[:, i] + (sv[i+1] - sv[i]) * v1
        
        # v2, _ = _inviscid_velocity_njit(foil_x, gam, Vinf, alpha, xyw[:, i+1], False, tcp, tdp)
        # norm_v2 = np.sqrt(v2[0]**2 + v2[1]**2)
        # v2 = v2 / norm_v2
        # tw[:, i+1] = v2
        
        # xyw[:, i+1] = xyw[:, i] + (sv[i+1] - sv[i]) * 0.5 * (v1 + v2)
    # return xyw, tw





@njit(cache=True)
def _build_wake_march_njit(foil_x: np.ndarray, gam: np.ndarray, Vinf: float, alpha: float, tcp: float, tdp: float, sv: np.ndarray, xyte: np.ndarray, t_vec: np.ndarray, chord: float, Nw: int) -> Tuple[np.ndarray, np.ndarray]:
    xyw = np.zeros((2, Nw))
    tw = np.zeros((2, Nw))
    xyw[:, 0] = xyte + 1e-5 * t_vec * chord
    
    alpha_rad = alpha * np.pi / 180.0
    fs_vec = np.array([np.cos(alpha_rad), np.sin(alpha_rad)])

    for i in range(Nw - 1):
        v1, _ = _inviscid_velocity_njit(foil_x, gam, Vinf, alpha, xyw[:, i], False, tcp, tdp)
        norm_v1 = np.sqrt(v1[0]**2 + v1[1]**2)
        v1 = v1 / norm_v1
        
        # --- RFOIL WAKE STABILIZATION ---
        blend = (i / Nw)**4
        v1[0] = (1.0 - blend) * v1[0] + blend * fs_vec[0]
        v1[1] = (1.0 - blend) * v1[1] + blend * fs_vec[1]
        n_v1 = np.sqrt(v1[0]**2 + v1[1]**2)
        v1[0] /= n_v1
        v1[1] /= n_v1
        
        tw[:, i] = v1
        xyw[:, i+1] = xyw[:, i] + (sv[i+1] - sv[i]) * v1
        
        v2, _ = _inviscid_velocity_njit(foil_x, gam, Vinf, alpha, xyw[:, i+1], False, tcp, tdp)
        norm_v2 = np.sqrt(v2[0]**2 + v2[1]**2)
        v2 = v2 / norm_v2
        
        blend2 = ((i+1) / Nw)**4
        v2[0] = (1.0 - blend2) * v2[0] + blend2 * fs_vec[0]
        v2[1] = (1.0 - blend2) * v2[1] + blend2 * fs_vec[1]
        n_v2 = np.sqrt(v2[0]**2 + v2[1]**2)
        v2[0] /= n_v2
        v2[1] /= n_v2
        
        tw[:, i+1] = v2
        xyw[:, i+1] = xyw[:, i] + (sv[i+1] - sv[i]) * 0.5 * (v1 + v2)
        
    return xyw, tw

# @njit(cache=True)
# def _build_wake_march_njit(foil_x: np.ndarray, gam: np.ndarray, Vinf: float, alpha: float, tcp: float, tdp: float, sv: np.ndarray, xyte: np.ndarray, t_vec: np.ndarray, chord: float, Nw: int) -> Tuple[np.ndarray, np.ndarray]:
    # xyw = np.zeros((2, Nw))
    # tw = np.zeros((2, Nw))
    # xyw[:, 0] = xyte + 1e-5 * t_vec * chord
    
    # alpha_rad = alpha * np.pi / 180.0
    # fs_vec = np.array([np.cos(alpha_rad), np.sin(alpha_rad)])

    # # Precompute maximum wake length to normalize the physical blending
    # sv_max = sv[Nw - 1]
    # if sv_max < 1e-8:
        # sv_max = 1.0

    # for i in range(Nw - 1):
        # v1, _ = _inviscid_velocity_njit(foil_x, gam, Vinf, alpha, xyw[:, i], False, tcp, tdp)
        
        # # Normalize BEFORE blending to prevent magnitude distortion
        # n_v1_orig = np.sqrt(v1[0]**2 + v1[1]**2) + 1e-14
        # v1[0] /= n_v1_orig
        # v1[1] /= n_v1_orig
        
        # # --- RFOIL WAKE STABILIZATION (Physical Distance Blending) ---
        # blend1 = (sv[i] / sv_max)**2
        # v1[0] = (1.0 - blend1) * v1[0] + blend1 * fs_vec[0]
        # v1[1] = (1.0 - blend1) * v1[1] + blend1 * fs_vec[1]
        
        # n_v1 = np.sqrt(v1[0]**2 + v1[1]**2) + 1e-14
        # v1[0] /= n_v1
        # v1[1] /= n_v1
        
        # tw[:, i] = v1
        # xyw[:, i+1] = xyw[:, i] + (sv[i+1] - sv[i]) * v1
        
        # v2, _ = _inviscid_velocity_njit(foil_x, gam, Vinf, alpha, xyw[:, i+1], False, tcp, tdp)
        
        # n_v2_orig = np.sqrt(v2[0]**2 + v2[1]**2) + 1e-14
        # v2[0] /= n_v2_orig
        # v2[1] /= n_v2_orig
        
        # blend2 = (sv[i+1] / sv_max)**2
        # v2[0] = (1.0 - blend2) * v2[0] + blend2 * fs_vec[0]
        # v2[1] = (1.0 - blend2) * v2[1] + blend2 * fs_vec[1]
        
        # n_v2 = np.sqrt(v2[0]**2 + v2[1]**2) + 1e-14
        # v2[0] /= n_v2
        # v2[1] /= n_v2
        
        # tw[:, i+1] = v2
        # xyw[:, i+1] = xyw[:, i] + (sv[i+1] - sv[i]) * 0.5 * (v1 + v2)
        
    # return xyw, tw


@njit(cache=True, parallel=True)
def _build_wake_vels_njit(foil_x: np.ndarray, gam: np.ndarray, gamref_0: np.ndarray, gamref_90: np.ndarray, Vinf: float, alpha: float, tcp: float, tdp: float, xyw: np.ndarray, tw: np.ndarray, Nw: int) -> Tuple[np.ndarray, np.ndarray]:
    uewi = np.zeros(Nw)
    uewiref = np.zeros((Nw, 2))
    for i in prange(Nw):
        v, _ = _inviscid_velocity_njit(foil_x, gam, Vinf, alpha, xyw[:, i], False, tcp, tdp)
        uewi[i] = v[0]*tw[0, i] + v[1]*tw[1, i]
        
        v_ref0, _ = _inviscid_velocity_njit(foil_x, gamref_0, Vinf, 0.0, xyw[:, i], False, tcp, tdp)
        uewiref[i, 0] = v_ref0[0]*tw[0, i] + v_ref0[1]*tw[1, i]
        
        v_ref90, _ = _inviscid_velocity_njit(foil_x, gamref_90, Vinf, 90.0, xyw[:, i], False, tcp, tdp)
        uewiref[i, 1] = v_ref90[0]*tw[0, i] + v_ref90[1]*tw[1, i]
    return uewi, uewiref

@njit(cache=True, parallel=True)
def _build_cgam_njit(foil_x: np.ndarray, gam: np.ndarray, wake_x: np.ndarray, wake_t: np.ndarray,
                     N: int, Nw: int, tcp: float, tdp: float) -> np.ndarray:
    """Parallel computation of the Cgam wake-influence matrix.

    Each row i corresponds to one wake station and is fully independent,
    making this trivially parallelisable with Numba prange.
    """
    Cgam = np.zeros((Nw, N))
    for i in prange(Nw):
        xi = wake_x[:, i]
        ti = wake_t[:, i]
        # Compute panel tangential velocity sensitivity at wake point i
        V_G = np.zeros((2, N))
        for j in range(N - 1):
            Xj = foil_x[:, j:j + 2]
            a, b = _panel_linvortex_velocity_njit(Xj, xi, False)
            V_G[0, j]     += a[0]
            V_G[1, j]     += a[1]
            V_G[0, j + 1] += b[0]
            V_G[1, j + 1] += b[1]
        # TE panels (constant source + linear vortex)
        Xj_TE = np.empty((2, 2))
        Xj_TE[:, 0] = foil_x[:, N - 1]
        Xj_TE[:, 1] = foil_x[:, 0]
        a_cs = _panel_constsource_velocity_njit(Xj_TE, xi)
        f1_cs = a_cs * (-0.5 * tcp)
        f2_cs = a_cs * (0.5 * tcp)
        V_G[0, 0]     += f1_cs[0];  V_G[1, 0]     += f1_cs[1]
        V_G[0, N - 1] += f2_cs[0];  V_G[1, N - 1] += f2_cs[1]
        a_lv, b_lv = _panel_linvortex_velocity_njit(Xj_TE, xi, False)
        f1_lv = (a_lv + b_lv) * (0.5 * tdp)
        f2_lv = (a_lv + b_lv) * (-0.5 * tdp)
        V_G[0, 0]     += f1_lv[0];  V_G[1, 0]     += f1_lv[1]
        V_G[0, N - 1] += f2_lv[0];  V_G[1, N - 1] += f2_lv[1]
        # Project onto wake tangent
        for k in range(N):
            Cgam[i, k] = V_G[0, k] * ti[0] + V_G[1, k] * ti[1]
    return Cgam


# ============================================================================
# MAIN MODULE FUNCTIONS
# ============================================================================

def build_gamma(M: SwiftFoil, alpha: float):
    N = M.foil.N
    _, hTE, _, tcp, tdp = TE_info(M.foil.x)
    nogap = abs(hTE) < 1e-10 * M.geom.chord

    vprint(M.param.verb, 1, '\n <<< Solving the inviscid problem >>> \n')

    if M.isol.AIC_lu is None or len(M.isol.gamref) == 0:
        A, rhs = _build_aic_matrix_njit(M.foil.x, N, tcp, tdp)
      
        if nogap:
            A[N-1, :] = 0.0
            A[N-1, [0, 1, 2, N-3, N-2, N-1]] = [1, -2, 1, -1, 2, -1]

        A[N, 0] = 1.0
        A[N, N-1] = 1.0

        M.isol.AIC = A
        M.isol.AIC_lu = lu_factor(A)
        g = lu_solve(M.isol.AIC_lu, rhs)

        M.isol.gamref = g[0:N, :] 

    M.isol.gam = M.isol.gamref[:, 0] * cosd(alpha) + M.isol.gamref[:, 1] * sind(alpha)

def inviscid_velocity(X: np.ndarray, G: np.ndarray, Vinf: float, alpha: float, x: np.ndarray, dolin: bool) -> Tuple[np.ndarray, np.ndarray]:
    _, _, _, tcp, tdp = TE_info(X)
    return _inviscid_velocity_njit(X, G, Vinf, alpha, x, dolin, tcp, tdp)

def build_wake(M: SwiftFoil):
    assert len(M.isol.gam) > 0, 'No inviscid solution found prior to building wake.'
    N = M.foil.N
    Vinf = M.oper.Vinf
    Nw = int(np.ceil(N / 10 + 10 * M.geom.wakelen))
    S = M.foil.s
    
    ds1 = 0.5 * (S[1] - S[0] + S[N-1] - S[N-2])
    sv = space_geom(ds1, M.geom.wakelen * M.geom.chord, Nw)
    
    xy1, xyN = M.foil.x[:, 0], M.foil.x[:, N-1]
    xyte = 0.5 * (xy1 + xyN)
    
    n_vec = xyN - xy1
    t_vec = np.array([n_vec[1], -n_vec[0]])
    assert t_vec[0] > 0, 'Wrong wake direction; ensure airfoil points are strictly CCW.'
    
    sw = S[N-1] + sv
    _, _, _, tcp, tdp = TE_info(M.foil.x)

    xyw, tw = _build_wake_march_njit(
        M.foil.x, M.isol.gam, Vinf, M.oper.alpha, tcp, tdp, 
        sv, xyte, t_vec, M.geom.chord, Nw
    )
        
    uewi, uewiref = _build_wake_vels_njit(
        M.foil.x, M.isol.gam, M.isol.gamref[:, 0], M.isol.gamref[:, 1], 
        Vinf, M.oper.alpha, tcp, tdp, xyw, tw, Nw
    )
  
    M.wake.N = Nw
    M.wake.x = xyw
    M.wake.s = sw
    M.wake.t = tw
    M.isol.uewi = uewi
    M.isol.uewiref = uewiref

def stagpoint_find(M: SwiftFoil):
    assert len(M.isol.gam) > 0, 'No inviscid solution found to locate stagnation.'
    N = M.foil.N
    
    j = 0
    for j in range(N):
        if M.isol.gam[j] > 0: break
            
    assert j < N - 1, 'Failed to locate stagnation point (No Gamma zero-crossing).'
    
    I_idx = [j - 1, j]
    G = M.isol.gam[I_idx]
    S = M.foil.s[I_idx]
    M.isol.Istag = I_idx
    
    den = G[1] - G[0]
    w1 = G[1] / den
    w2 = -G[0] / den
    
    M.isol.sstag = w1 * S[0] + w2 * S[1]
    M.isol.xstag = M.foil.x[:, j-1] * w1 + M.foil.x[:, j] * w2
    
    st_g1 = G[1] * (S[0] - S[1]) / (den**2)
    M.isol.sstag_g = np.array([st_g1, -st_g1])
    
    sgnue = -np.ones(N)
    sgnue[j:] = 1.0
    M.isol.sgnue = sgnue
    M.isol.xi = np.concatenate((np.abs(M.foil.s - M.isol.sstag), M.wake.s - M.isol.sstag))

def identify_surfaces(M: SwiftFoil):
    I = M.isol.Istag
    M.vsol.Is = [
        list(range(I[0], -1, -1)),
        list(range(I[1], M.foil.N)),
        list(range(M.foil.N, M.foil.N + M.wake.N))
    ]

def calc_ue_m(M: SwiftFoil):
    assert len(M.isol.gam) > 0, 'No inviscid solution'
    N, Nw = M.foil.N, M.wake.N
    assert Nw > 0, 'No wake exists to calculate ue_m'

    _, _, _, tcp, tdp = TE_info(M.foil.x)
    Cgam = _build_cgam_njit(M.foil.x, M.isol.gam, M.wake.x, M.wake.t, N, Nw, tcp, tdp)

    B, Csig = _build_ue_m_matrices_njit(M.foil.x, M.wake.x, M.wake.t, N, Nw)
    
    if M.isol.AIC_lu is None:
        M.isol.AIC_lu = lu_factor(M.isol.AIC)
    Bp = -lu_solve(M.isol.AIC_lu, B)
    Bp = Bp[:-1, :] 
    
    Dw = Cgam @ Bp + Csig
    Dw[0, :] = Bp[-1, :] 
    
    M.vsol.ue_sigma = np.vstack((Bp, Dw))
    rebuild_ue_m(M)


def rebuild_ue_m(M: SwiftFoil):
    N = M.foil.N
    Nw = M.wake.N

    ds_f = M.foil.s[1:N] - M.foil.s[:N - 1]
    r_f = np.repeat(np.arange(N - 1, dtype=np.int32), 2)
    c_f = np.empty(2 * (N - 1), dtype=np.int32)
    idx_f = np.arange(N - 1, dtype=np.int32)
    c_f[0::2] = idx_f
    c_f[1::2] = idx_f + 1
    d_f = np.empty(2 * (N - 1), dtype=np.float64)
    d_f[0::2] = -M.isol.sgnue[:N - 1] / ds_f
    d_f[1::2] = M.isol.sgnue[1:N] / ds_f

    if Nw > 1:
        ds_w = M.wake.s[1:Nw] - M.wake.s[:Nw - 1]
        r_w = np.repeat(np.arange(N - 1, N - 1 + Nw - 1, dtype=np.int32), 2)
        c_w = np.empty(2 * (Nw - 1), dtype=np.int32)
        idx_w = np.arange(N, N + Nw - 1, dtype=np.int32)
        c_w[0::2] = idx_w
        c_w[1::2] = idx_w + 1
        d_w = np.empty(2 * (Nw - 1), dtype=np.float64)
        d_w[0::2] = -1.0 / ds_w
        d_w[1::2] = 1.0 / ds_w
        rows_sm = np.concatenate((r_f, r_w))
        cols_sm = np.concatenate((c_f, c_w))
        data_sm = np.concatenate((d_f, d_w))
    else:
        rows_sm, cols_sm, data_sm = r_f, c_f, d_f

    M.vsol.sigma_m = sparse.csr_matrix((data_sm, (rows_sm, cols_sm)), shape=(N + Nw - 2, N + Nw))

    sgue = np.concatenate((M.isol.sgnue, np.ones(Nw)))
    diag_sgue = sparse.diags(sgue, format='csr')

    M.vsol.ue_m = diag_sgue @ M.vsol.ue_sigma @ M.vsol.sigma_m
    M.vsol.ue_m_coo = sparse.coo_matrix(M.vsol.ue_m)

def rebuild_isol(M: SwiftFoil):
    assert len(M.isol.gam) > 0, 'No inviscid reference solution exists to rebuild.'
    vprint(M.param.verb, 2, '\n  Rebuilding the inviscid solution.')
    
    alpha = M.oper.alpha
    M.isol.gam = M.isol.gamref[:, 0] * cosd(alpha) + M.isol.gamref[:, 1] * sind(alpha)
    
    if not M.oper.viscous:
        stagpoint_find(M)

def get_ueinv(M: SwiftFoil) -> np.ndarray:
    assert len(M.isol.gam) > 0, 'No inviscid solution found.'
    alpha = M.oper.alpha
    cs = np.array([cosd(alpha), sind(alpha)])
    
    uea = M.isol.sgnue * np.dot(M.isol.gamref, cs)
    
    if M.oper.viscous and M.wake.N > 0:
        uew = np.dot(M.isol.uewiref, cs)
        uew[0] = uea[-1]  
    else:
        uew = np.array([])
        
    return np.concatenate((uea, uew))

def get_ueinvref(M: SwiftFoil) -> np.ndarray:
    assert len(M.isol.gam) > 0, 'No inviscid solution found.'
    
    uearef = M.isol.gamref * M.isol.sgnue[:, np.newaxis]
    
    if M.oper.viscous and M.wake.N > 0:
        uewref = M.isol.uewiref.copy()
        uewref[0, :] = uearef[-1, :]
    else:
        uewref = np.empty((0, 2))
        
    return np.vstack((uearef, uewref))

def solve_inviscid(M: SwiftFoil):
    assert M.foil.N > 0, 'Airfoil geometry must be paneled before solving.'
    M.oper.viscous = False
    
    from .viscous import init_thermo
    from .postprocess import calc_force
    
    init_thermo(M)
    
    if len(M.isol.sgnue) != M.foil.N:
        M.isol.sgnue = np.ones(M.foil.N)
    
    build_gamma(M, M.oper.alpha)
    
    calc_force(M)
    M.glob.conv = True

def compute_cp_gradient(M: SwiftFoil) -> np.ndarray:
    """
    Compute the absolute gradient of pressure coefficient along the surface.
    Returns an array of size M.foil.N.
    """
    from .postprocess import _get_cp_njit
    
    # Safely obtain edge velocity
    if M.oper.viscous and M.glob.U.ndim == 2 and M.glob.U.shape[0] == 4:
        ue = M.glob.U[3, :M.foil.N]
    else:
        ue = get_ueinv(M)[:M.foil.N]
    
    cp, cp_ue = _get_cp_njit(ue, M.param.Minf, M.param.KTl, M.param.KTb, M.param.Vinf)
    
    # Use finite differences on the panel endpoints
    s = M.foil.s
    dcp_ds = np.zeros_like(cp)
    dcp_ds[1:-1] = np.abs(cp[2:] - cp[:-2]) / (s[2:] - s[:-2])
    dcp_ds[0] = dcp_ds[1]
    dcp_ds[-1] = dcp_ds[-2]
    return dcp_ds