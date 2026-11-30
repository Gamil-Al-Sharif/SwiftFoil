"""
postprocess.py: High-performance aerodynamic force integration and visualization.
Calculates exact lift, moment, pressure drag, and skin friction coefficients.
Features Numba JIT-compiled panel integration loops for maximum performance 
without any mathematical simplifications.

Also contains the Matplotlib routines for plotting Cp curves, Airfoil geometry,
Interactive Boundary Layer displacement thickness, and Multi-Format Data Export.
"""

from __future__ import annotations
import os
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from numba import njit
from typing import TYPE_CHECKING, Tuple

from .utils import cosd, sind, norm2, vprint
from .inviscid import get_ueinv
from .boundary_layer import (
    _get_H_njit,
    _get_Hk_njit,
    _get_Ret_njit,
    _get_cf_njit,
    _get_rho_njit,
    _get_uk_njit,
)

if TYPE_CHECKING:
    from .core import SwiftFoil

# ============================================================================
# NUMBA JIT COMPILED POST-PROCESSING MATH
# ============================================================================

@njit(cache=True)
def _get_cp_njit(u: np.ndarray, Minf: float, KTl: float, KTb: float, Vinf: float) -> Tuple[np.ndarray, np.ndarray]:
    cp = 1.0 - (u / Vinf)**2
    cp_u = -2.0 * u / Vinf**2
    
    if Minf > 0.0:
        den = KTb + 0.5 * KTl * (1.0 + KTb) * cp
        den_cp = 0.5 * KTl * (1.0 + KTb)
        cp = cp / den
        cp_u = cp_u * (1.0 - cp * den_cp) / den

    return cp, cp_u

@njit(cache=True)
def _calc_panel_forces_njit(N: int, X: np.ndarray, xref: np.ndarray, xzh: np.ndarray, alpha: float, cp: np.ndarray, cp_ue: np.ndarray) -> Tuple[float, np.ndarray, float, float, float, float]:
    cl = 0.0
    cm = 0.0
    ch = 0.0 # Flap Hinge Moment
    cdpi = 0.0
    cl_alpha = 0.0
    cl_ue = np.zeros(N)
    
    cos_a = cosd(alpha)
    sin_a = sind(alpha)
    pi_180 = np.pi / 180.0
    calc_hinge = xzh[0] > -900.0 # Flag check

    for i0 in range(1, N + 1):
        i = 0 if i0 == N else i0
        ip = (N - 1) if i0 == N else (i0 - 1)
        
        x1 = X[:, ip]
        x2 = X[:, i]
        
        dxv = x2 - x1
        dx1 = x1 - xref
        dx2 = x2 - xref
        
        dx1nds = dxv[0] * dx1[0] + dxv[1] * dx1[1]
        dx2nds = dxv[0] * dx2[0] + dxv[1] * dx2[1]
        
        dx = -dxv[0] * cos_a - dxv[1] * sin_a
        dz = dxv[1] * cos_a - dxv[0] * sin_a
        
        cp1, cp2 = cp[ip], cp[i]
        cpbar = 0.5 * (cp1 + cp2)
        
        cl += dx * cpbar
        cl_ue[ip] += dx * 0.5 * cp_ue[ip]
        cl_ue[i] += dx * 0.5 * cp_ue[i]
        
        cl_alpha += cpbar * (sin_a * dxv[0] - cos_a * dxv[1]) * pi_180
        
        cm += cp1 * dx1nds / 3.0 + cp1 * dx2nds / 6.0 + cp2 * dx1nds / 6.0 + cp2 * dx2nds / 3.0
        cdpi += dz * cpbar
        
        # Exact panel integration for Flap Hinge Moment
        if calc_hinge:
            x_mid = 0.5 * (x1[0] + x2[0])
            if x_mid > xzh[0]: # If panel is strictly on the flap
                dh1 = x1 - xzh
                dh2 = x2 - xzh
                dh1nds = dxv[0] * dh1[0] + dxv[1] * dh1[1]
                dh2nds = dxv[0] * dh2[0] + dxv[1] * dh2[1]
                ch += cp1 * dh1nds / 3.0 + cp1 * dh2nds / 6.0 + cp2 * dh1nds / 6.0 + cp2 * dh2nds / 3.0

    return cl, cl_ue, cl_alpha, cm, cdpi, ch


@njit(cache=True)
def _calc_skin_friction_njit(
    U: np.ndarray,
    foil_x: np.ndarray,
    Is_arr: np.ndarray,
    turb_arr: np.ndarray,
    xstag: np.ndarray,
    alpha: float,
    rho: float,
    Minf: float,
    KTl: float,
    Vinf: float,
    H0: float,
    gam: float,
    rho0: float,
    mu0: float,
    Tsrat: float,
) -> float:
    """JIT-compiled skin-friction drag integration for one airfoil surface."""
    cos_a = cosd(alpha)
    sin_a = sind(alpha)
    cf1 = 0.0
    ue1 = 0.0
    rho1 = rho
    x1_0 = xstag[0]
    x1_1 = xstag[1]
    Df = 0.0
    for i in range(len(Is_arr)):
        idx = Is_arr[i]
        U_node = U[:, idx]
        cf2, _ = _get_cf_njit(U_node, Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat, turb_arr[idx], False)
        ue2, _ = _get_uk_njit(U_node[3], Minf, KTl, Vinf)
        rho2, _ = _get_rho_njit(U_node, Minf, KTl, Vinf, H0, gam, rho0)
        x2_0 = foil_x[0, idx]
        x2_1 = foil_x[1, idx]
        dx = (x2_0 - x1_0) * cos_a + (x2_1 - x1_1) * sin_a
        Df += 0.25 * (rho1 * cf1 * ue1 * ue1 + rho2 * cf2 * ue2 * ue2) * dx
        cf1, ue1, x1_0, x1_1, rho1 = cf2, ue2, x2_0, x2_1, rho2
    return Df


@njit(cache=True)
def _get_distributions_njit(
    U: np.ndarray,
    Is_arr: np.ndarray,
    wake_flag: bool,
    turb_arr: np.ndarray,
    Minf: float,
    KTl: float,
    Vinf: float,
    H0: float,
    gam: float,
    rho0: float,
    mu0: float,
    Tsrat: float,
    ue_comp: np.ndarray,
    cf: np.ndarray,
    Ret: np.ndarray,
    Hk: np.ndarray,
):
    """JIT-compiled per-station boundary layer distribution extractor."""
    inv_vinf2 = 1.0 / (Vinf * Vinf)
    for i in range(len(Is_arr)):
        j = Is_arr[i]
        Uj = U[:, j]
        uk_val, _ = _get_uk_njit(Uj[3], Minf, KTl, Vinf)
        cfloc, _ = _get_cf_njit(Uj, Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat, turb_arr[j], wake_flag)
        ue_comp[j] = uk_val
        cf[j] = cfloc * (uk_val * uk_val) * inv_vinf2
        Ret[j], _ = _get_Ret_njit(Uj, Minf, KTl, Vinf, H0, gam, rho0, mu0, Tsrat)
        Hk[j], _ = _get_Hk_njit(Uj, Minf, KTl, Vinf, H0, gam)

# ============================================================================
# FORCE & DISTRIBUTION CALCULATIONS
# ============================================================================

def calc_force(M: SwiftFoil, cl_only: bool = False):
    chord = M.geom.chord
    xref = M.geom.xref
    Vinf = M.param.Vinf
    rho = M.oper.rho
    alpha = M.oper.alpha
    qinf = 0.5 * rho * Vinf**2
    N = M.foil.N
    param = M.param

    ue = M.glob.U[3, :] if M.oper.viscous else get_ueinv(M)
    cp, cp_ue = _get_cp_njit(ue, param.Minf, param.KTl, param.KTb, param.Vinf)
    M.post.cp = cp

    if not cl_only:
        uei = get_ueinv(M)
        cpi, _ = _get_cp_njit(uei, param.Minf, param.KTl, param.KTb, param.Vinf)
        M.post.cpi = cpi

    xzh = M.geom.xzhinge if M.geom.xzhinge is not None else np.array([-999.0, 0.0])

    cl, cl_ue, cl_alpha, cm, cdpi, ch = _calc_panel_forces_njit(N, M.foil.x, xref, xzh, alpha, cp, cp_ue)

    cl /= chord
    cm /= chord**2
    ch /= chord**2
    cdpi /= chord

    M.post.cl = cl
    M.post.cl_ue = cl_ue / chord
    M.post.cl_alpha = cl_alpha / chord
    M.post.cm = cm
    M.post.ch = ch # Store hinge moment
    M.post.cdpi = cdpi

    if cl_only:
        return

    cd = 0.0
    cdf = 0.0

    if M.oper.viscous:
        iw = M.vsol.Is[2][-1]
        U_wake_end = M.glob.U[:, iw]

        H, H_U = _get_H_njit(U_wake_end)
        uk, uk_ue = _get_uk_njit(U_wake_end[3], param.Minf, param.KTl, param.Vinf)

        uk_rat = uk / Vinf if uk / Vinf > 1e-8 else 1e-8
        cd = 2.0 * U_wake_end[0] * uk_rat**((5.0 + H) / 2.0)

        cd_U = 2.0 * U_wake_end[0] * uk_rat**((5.0 + H) / 2.0) * np.log(uk_rat) * 0.5 * H_U
        cd_U[0] += 2.0 * uk_rat**((5.0 + H) / 2.0)
        cd_U[3] += 2.0 * U_wake_end[0] * ((5.0 + H) / 2.0) * uk_rat**((3.0 + H) / 2.0) * (1.0 / Vinf) * uk_ue
        M.post.cd_U = cd_U

        Df = 0.0
        for si in range(2):
            Is_arr = np.asarray(M.vsol.Is[si], dtype=np.int32)
            Df += _calc_skin_friction_njit(
                M.glob.U, M.foil.x, Is_arr, M.vsol.turb, M.isol.xstag, alpha, rho,
                param.Minf, param.KTl, param.Vinf, param.H0, param.gam, param.rho0, param.mu0, param.Tsrat,
            )

        cdf = Df / (qinf * chord)

    M.post.cd = cd
    M.post.cdf = cdf
    M.post.cdp = cd - cdf

    s = f'  alpha={M.oper.alpha:.2f}deg, cl={M.post.cl:.6f}, cm={M.post.cm:.6f}, cdpi={M.post.cdpi:.6f}, cd={M.post.cd:.6f}, cdf={M.post.cdf:.6f}, cdp={M.post.cdp:.6f}'
    vprint(M.param.verb, 1, s)

def get_distributions(M: SwiftFoil):
    assert M.glob.U is not None, 'No global solution array exists to extract distributions.'

    M.post.th = M.glob.U[0, :].copy()
    M.post.ds = M.glob.U[1, :].copy()
    M.post.sa = M.glob.U[2, :].copy()

    N = M.glob.Nsys
    ue_comp = np.empty(N, dtype=np.float64)
    cf = np.empty(N, dtype=np.float64)
    Ret = np.empty(N, dtype=np.float64)
    Hk = np.empty(N, dtype=np.float64)
    param = M.param

    for si in range(3):
        Is_arr = np.asarray(M.vsol.Is[si], dtype=np.int32)
        _get_distributions_njit(
            M.glob.U, Is_arr, si == 2, M.vsol.turb,
            param.Minf, param.KTl, param.Vinf, param.H0, param.gam, param.rho0, param.mu0, param.Tsrat,
            ue_comp, cf, Ret, Hk,
        )

    M.post.ue = ue_comp
    M.post.uei = get_ueinv(M)
    M.post.cf = cf
    M.post.Ret = Ret
    M.post.Hk = Hk

# ============================================================================
# MATPLOTLIB VISUALIZATION ROUTINES
# ============================================================================

# ============================================================================
# MATPLOTLIB VISUALIZATION ROUTINES
# ============================================================================

# def plot_cpplus(ax: plt.Axes, M: SwiftFoil):
    # chord = M.geom.chord
    # x = M.foil.x[0, :].copy()
    # xrng = np.array([-0.1, 1.4]) * chord
    
    # # SAFETY FIX: Check if wake was successfully generated
    # if M.oper.viscous and M.wake.N > 0 and len(M.post.cp) == M.glob.Nsys:
        # x = np.concatenate((x, M.wake.x[0, :]))
        # colors = ['red', 'blue', 'black']
        # for si in range(3):
            # if si < len(M.vsol.Is) and len(M.vsol.Is[si]) > 0:
                # Is = M.vsol.Is[si]
                # ax.plot(x[Is], M.post.cp[Is], '-', color=colors[si], linewidth=2)
                # ax.plot(x[Is], M.post.cpi[Is], '--', color=colors[si], linewidth=2)
    # else:
        # colors = ['red', 'blue']
        # if len(M.vsol.Is) >= 2:
            # for si in range(2):
                # Is = [i for i in M.vsol.Is[si] if i < len(M.post.cp)]
                # if len(Is) > 0: ax.plot(x[Is], M.post.cp[Is], '-', color=colors[si], linewidth=2)
        # else: ax.plot(x, M.post.cp, '-', color='blue', linewidth=2)

    # if M.oper.Ma > 0.0 and M.param.cps > (np.min(M.post.cp) - 0.2):
        # ax.plot([xrng[1], chord], [M.param.cps, M.param.cps], '--', color='black', linewidth=2)
        # ax.text(0.8 * chord, M.param.cps - 0.1, r'sonic $C_p$', fontsize=18)

    # ax.set_xlim(xrng)
    # ax.invert_yaxis()
    # ax.set_ylabel(r'$C_p$', fontsize=18)
    # ax.tick_params(labelsize=14)
    # ax.spines['bottom'].set_position('zero')
    # ax.spines['top'].set_visible(False)
    # ax.spines['right'].set_visible(False)

    # textstr = '\n'.join((
        # f'{M.geom.name}',
        # f'$Ma = {M.oper.Ma:.4f}$',
        # f'$\\alpha = {M.oper.alpha:.2f}^\\circ$',
        # f'$C_l = {M.post.cl:.4f}$',
        # f'$C_m = {M.post.cm:.4f}$',
        # f'$C_d = {M.post.cd:.6f}$'
    # ))
    # ax.text(0.74, 0.97, textstr, transform=ax.transAxes, fontsize=16, verticalalignment='top')

    # if M.oper.viscous:
        # textstr_visc = '\n'.join((
            # f'$Re = {M.oper.Re:.1e}$',
            # f'$C_{{df}} = {M.post.cdf:.5f}$',
            # f'$C_{{dp}} = {M.post.cdp:.5f}$'
        # ))
        # ax.text(0.74, 0.05, textstr_visc, transform=ax.transAxes, fontsize=16, verticalalignment='top')

def plot_airfoil(ax: plt.Axes, M: SwiftFoil):
    chord = M.geom.chord
    xz = M.foil.x.copy()
    
    # SAFETY FIX: Check if wake exists
    if M.oper.viscous and M.wake.N > 0:
        xz = np.hstack((xz, M.wake.x))
        
    xrng = np.array([-0.1, 1.4]) * chord
    ax.plot(xz[0, :], xz[1, :], '-', color='black', linewidth=1)
    
    # MATPLOTLIB WARNING FIX: Use set_aspect instead of axis('equal')
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlim(xrng)
    ax.axis('off')

def plot_cpplus(ax: plt.Axes, M: SwiftFoil):
    chord = M.geom.chord
    x = M.foil.x[0, :].copy()
    xrng = np.array([-0.1, 1.4]) * chord
    
    # SAFELY CHECK ARRAY LENGTHS TO PREVENT INDEX ERROR
    is_safe = (M.oper.viscous and M.wake.N > 0 and len(M.post.cp) == (M.foil.N + M.wake.N))
    
    if is_safe:
        x_all = np.concatenate((x, M.wake.x[0, :]))
        colors = ['red', 'blue', 'black']
        for si in range(3):
            if si < len(M.vsol.Is) and len(M.vsol.Is[si]) > 0:
                Is = M.vsol.Is[si]
                ax.plot(x_all[Is], M.post.cp[Is], '-', color=colors[si], linewidth=2)
                ax.plot(x_all[Is], M.post.cpi[Is], '--', color=colors[si], linewidth=2)
    else:
        # Fallback Plotter (Handles crashed Viscous runs gracefully)
        colors = ['red', 'blue']
        if len(M.vsol.Is) >= 2 and len(M.post.cp) >= M.foil.N:
            for si in range(2):
                # Ensure we only plot indices that actually exist in the Cp array
                Is = [i for i in M.vsol.Is[si] if i < len(M.post.cp)]
                if len(Is) > 0:
                    ax.plot(x[Is], M.post.cp[Is], '-', color=colors[si], linewidth=2)
        else:
            cp_len = min(len(x), len(M.post.cp))
            ax.plot(x[:cp_len], M.post.cp[:cp_len], '-', color='blue', linewidth=2)

    if M.oper.Ma > 0.0 and M.param.cps > (np.min(M.post.cp) - 0.2):
        ax.plot([xrng[1], chord], [M.param.cps, M.param.cps], '--', color='black', linewidth=2)
        ax.text(0.8 * chord, M.param.cps - 0.1, r'sonic $C_p$', fontsize=18)

    ax.set_xlim(xrng)
    ax.invert_yaxis()
    ax.set_ylabel(r'$C_p$', fontsize=18)
    ax.tick_params(labelsize=14)
    ax.spines['bottom'].set_position('zero')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    textstr = '\n'.join((
        f'{M.geom.name}',
        f'$Ma = {M.oper.Ma:.4f}$',
        f'$\\alpha = {M.oper.alpha:.2f}^\\circ$',
        f'$C_l = {M.post.cl:.4f}$',
        f'$C_m = {M.post.cm:.4f}$',
        f'$C_d = {M.post.cd:.6f}$'
    ))
    ax.text(0.74, 0.97, textstr, transform=ax.transAxes, fontsize=16, verticalalignment='top')

    if M.oper.viscous:
        textstr_visc = '\n'.join((
            f'$Re = {M.oper.Re:.1e}$',
            f'$C_{{df}} = {M.post.cdf:.5f}$',
            f'$C_{{dp}} = {M.post.cdp:.5f}$'
        ))
        ax.text(0.74, 0.05, textstr_visc, transform=ax.transAxes, fontsize=16, verticalalignment='top')

def mplot_boundary_layer(ax: plt.Axes, M: SwiftFoil):
    # SAFELY CHECK ARRAY LENGTHS
    if not M.oper.viscous or M.wake.N == 0 or len(M.post.ds) != (M.foil.N + M.wake.N):
        return
        
    xz = np.hstack((M.foil.x, M.wake.x))
    N = M.foil.N
    ds = M.post.ds
    
    rl = 0.5 * (1.0 + (ds[0] - ds[N - 1]) / ds[N])
    ru = 1.0 - rl
    
    t = np.hstack((M.foil.t, M.wake.t))
    n = np.vstack((-t[1, :], t[0, :]))
    
    for i in range(n.shape[1]):
        n[:, i] /= norm2(n[:, i])
        
    ctype = ['red', 'blue', 'black']
    
    for i in range(4):
        si = i
        xzd = xz + n * ds
        if si == 2:
            xzd = xz + n * ds * ru
        if si == 3:
            xzd = xz - n * ds * rl
            si = 2
            
        Is = M.vsol.Is[si]
        ax.plot(xzd[0, Is], xzd[1, Is], '-', color=ctype[si], linewidth=2)

def plot_results(M: SwiftFoil):
    assert len(M.post.cp) > 0, 'No pressure coefficient (Cp) data found for plotting.'

    plt.rcParams['figure.figsize'] = [8, 7]
    plt.rcParams['figure.autolayout'] = True
    plt.rcParams['text.usetex'] = False

    fig = plt.figure()
    ax1 = fig.add_subplot(111)
    gs = gridspec.GridSpec(4, 1)
    
    ax1.set_position(gs[0:3].get_position(fig))
    ax1.set_subplotspec(gs[0:3])
    ax2 = fig.add_subplot(gs[3])
    
    fig.tight_layout()
    
    plot_cpplus(ax1, M)
    plot_airfoil(ax2, M)
    mplot_boundary_layer(ax2, M)

    if M.post.rfile is not None:
        parent = os.path.dirname(os.path.abspath(M.post.rfile))
        if parent:
            os.makedirs(parent, exist_ok=True)
        plt.savefig(M.post.rfile)
    else:
        plt.show()
    plt.close(fig)

def plot_polar(results: List[dict], foil_name: str = "Airfoil", rfile: Optional[str] = None):
    """Visualizes the results of a parametric sweep (Lift, Drag, and Moment Polars)."""
    if not results:
        return

    alphas = [r["alpha"] for r in results]
    cls = [r["cl"] for r in results]
    cds = [r["cd"] for r in results]
    cms = [r["cm"] for r in results]

    plt.rcParams['figure.figsize'] = [12, 5]
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3)
    fig.suptitle(f"Aerodynamic Polars: {foil_name}", fontsize=16)

    # 1. Lift Curve
    ax1.plot(alphas, cls, 'o-', color='blue', linewidth=2)
    ax1.set_xlabel(r"$\alpha$ (deg)", fontsize=14)
    ax1.set_ylabel(r"$C_l$", fontsize=14)
    ax1.grid(True, alpha=0.3)
    ax1.axhline(0, color='black', lw=1, alpha=0.5)
    ax1.axvline(0, color='black', lw=1, alpha=0.5)

    # 2. Drag Polar
    ax2.plot(cds, cls, 'o-', color='red', linewidth=2)
    ax2.set_xlabel(r"$C_d$", fontsize=14)
    ax2.set_ylabel(r"$C_l$", fontsize=14)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(left=0)

    # 3. Moment Polar
    ax3.plot(alphas, cms, 'o-', color='green', linewidth=2)
    ax3.set_xlabel(r"$\alpha$ (deg)", fontsize=14)
    ax3.set_ylabel(r"$C_m$", fontsize=14)
    ax3.grid(True, alpha=0.3)
    ax3.axhline(0, color='black', lw=1, alpha=0.5)

    plt.tight_layout()
    if rfile is not None:
        parent = os.path.dirname(os.path.abspath(rfile))
        if parent:
            os.makedirs(parent, exist_ok=True)
        plt.savefig(rfile)
    else:
        plt.show()
    plt.close(fig)

def get_offbody_velocity(M: SwiftFoil, target_x: float, target_z: float) -> Tuple[float, float]:
    """
    Calculates off-body velocity [Vx, Vz] at a specific (x,z) coordinate.
    Evaluates the exact analytical Biot-Savart effect of the airfoil panels.
    """
    from .inviscid import inviscid_velocity
    assert len(M.isol.gam) > 0, "Must solve inviscid flow first to extract off-body velocity."
    X_tgt = np.array([target_x, target_z])
    V, _ = inviscid_velocity(M.foil.x, M.isol.gam, M.param.Vinf, M.oper.alpha, X_tgt, False)
    return V[0], V[1]
# ============================================================================
# DATA EXPORT ENGINE (CSV / JSON)
# ============================================================================

def export_results(M: SwiftFoil, filepath: str):
    """
    Exports the exact global coefficients and nodal distributions to a file.
    Automatically detects format based on extension (.csv or .json).
    """
    ext = os.path.splitext(filepath)[1].lower().lstrip('.')
    if ext not in ['csv', 'json']:
        ext_disp = f"'.{ext}'" if ext else "empty extension"
        print(f"[!] Warning: Unsupported export extension {ext_disp}. Defaulting to CSV.")
        ext = 'csv'

    parent = os.path.dirname(os.path.abspath(filepath))
    if parent:
        os.makedirs(parent, exist_ok=True)

    # 1. Structure the Global Scalars
    globals_data = {
        "Airfoil": M.geom.name,
        "Solver": getattr(M.post, "solver_source", "IBL" if M.oper.viscous else "Inviscid"),
        "Nodes_Airfoil": M.foil.N,
        "Nodes_Wake": M.wake.N if M.oper.viscous else 0,
        "Alpha_deg": round(M.oper.alpha, 6),
        "Mach": M.oper.Ma,
        "Viscous": M.oper.viscous,
        "Re": M.oper.Re if M.oper.viscous else 0.0,
        "Cl": round(M.post.cl, 6),
        "Cd": round(M.post.cd, 6),
        "Cm": round(M.post.cm, 6),
        "Cdp": round(M.post.cdp, 6) if M.oper.viscous else round(M.post.cdpi, 6),
        "Cdf": round(M.post.cdf, 6) if M.oper.viscous else 0.0,
        "Xt_upper": round(M.vsol.Xt[1, 1], 5) if M.oper.viscous else 0.0,
        "Xt_lower": round(M.vsol.Xt[0, 1], 5) if M.oper.viscous else 0.0,
        "Converged": M.glob.conv
    }

    # 2. Extract and Align Nodal Distributions
    if M.oper.viscous:
        x_dist = np.concatenate((M.foil.x[0, :], M.wake.x[0, :]))
        z_dist = np.concatenate((M.foil.x[1, :], M.wake.x[1, :]))
    else:
        x_dist = M.foil.x[0, :]
        z_dist = M.foil.x[1, :]

    def safe_get(arr, default_val=0.0):
        if arr is None or len(arr) == 0:
            return np.full(len(x_dist), default_val).tolist()
        if len(arr) == len(x_dist):
            return arr.tolist()
        if len(arr) == M.foil.N:
            return np.concatenate((arr, np.full(len(x_dist) - M.foil.N, default_val))).tolist()
        return np.full(len(x_dist), default_val).tolist()

    cp_dist = safe_get(M.post.cp)
    cpi_dist = safe_get(M.post.cpi)
    cf_dist = safe_get(M.post.cf)
    th_dist = safe_get(M.post.th)
    ds_dist = safe_get(M.post.ds)
    ue_dist = safe_get(M.post.ue)
    hk_dist = safe_get(M.post.Hk)

    dist_data = {
        "x": x_dist.tolist(),
        "z": z_dist.tolist(),
        "Cp": cp_dist,
        "Cpi": cpi_dist,
        "Cf": cf_dist,
        "Theta": th_dist,
        "DeltaStar": ds_dist,
        "Ue": ue_dist,
        "Hk": hk_dist
    }

    # 3. Write to Disk
    if ext == 'json':
        with open(filepath, 'w') as f:
            json.dump({
                "globals": globals_data,
                "distributions": dist_data
            }, f, indent=4)
            
    elif ext == 'csv':
        with open(filepath, 'w', newline='') as f:
            writer = csv.writer(f)
            
            # Write Globals Header
            writer.writerow(["# SWIFTFOIL RESULTS EXPORT"])
            for key, val in globals_data.items():
                writer.writerow([f"# {key}:", val])
            
            writer.writerow([]) # Spacer
            
            # Write Distributions
            headers = list(dist_data.keys())
            writer.writerow(headers)
            
            # Transpose lists into rows
            rows = zip(*[dist_data[h] for h in headers])
            for row in rows:
                writer.writerow(row)
                
    if M.param.verb > 0:
        print(f"\n[*] Exact results successfully exported to {filepath}")