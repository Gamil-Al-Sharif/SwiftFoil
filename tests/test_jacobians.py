"""
==============================================================================
FILE: test_jacobians.py
PROJECT: SwiftFoil — High-Performance Coupled Aerodynamic Solver
DEVELOPER: Gamil Abdullah Al-Sharif & Yahya Abdullah Al-Wazer
DEPARTMENT: Mechanical Engineering, Sana'a, Yemen
CONTACT: mely104haja@gmail.com
==============================================================================
MIT License
Copyright (c) 2022-2026 Gamil Abdullah Al-Sharif & Yahya Abdullah Al-Wazir
==============================================================================
DESCRIPTION:
    Analytical vs. central finite-difference Jacobian verification for boundary_layer.py.
==============================================================================
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Tuple

import numpy as np
import pytest

from swiftfoil import boundary_layer as bl


@dataclass(frozen=True)
class ThermoState:
    Minf: float
    KTl: float
    Vinf: float
    H0: float
    gam: float
    rho0: float
    mu0: float
    Tsrat: float
    GA: float
    GB: float
    GC: float
    CtauC: float
    CtauE: float
    Dlr: float
    ncrit: float


@dataclass(frozen=True)
class SampleState:
    regime: str  # "laminar", "turbulent", "wake"
    turb: bool
    wake: bool
    U: np.ndarray
    U2: np.ndarray
    x: float
    p: ThermoState


def _make_thermo(Minf: float, Re: float, ncrit: float = 9.0) -> ThermoState:
    gam = 1.4
    gmi = gam - 1.0
    Vinf = 1.0
    rhoinf = 1.0
    Tsrat = 0.35
    muinf = rhoinf * Vinf / Re

    if Minf > 0.0:
        KTb = float(np.sqrt(1.0 - Minf * Minf))
        KTl = float(Minf * Minf / (1.0 + KTb) ** 2)
        H0 = float((1.0 + 0.5 * gmi * Minf * Minf) * Vinf * Vinf / (gmi * Minf * Minf))
        Tr = 1.0 - 0.5 * Vinf * Vinf / H0
        finf = float(Tr ** 1.5 * (1.0 + Tsrat) / (Tr + Tsrat))
    else:
        KTl = 0.0
        H0 = 0.0
        finf = 1.0

    mu0 = muinf / finf
    rho0 = rhoinf * (1.0 + 0.5 * gmi * Minf * Minf) ** (1.0 / gmi)

    return ThermoState(
        Minf=float(Minf),
        KTl=KTl,
        Vinf=Vinf,
        H0=H0,
        gam=gam,
        rho0=float(rho0),
        mu0=float(mu0),
        Tsrat=Tsrat,
        GA=6.7,
        GB=0.75,
        GC=18.0,
        CtauC=1.8,
        CtauE=3.3,
        Dlr=0.9,
        ncrit=float(ncrit),
    )


def _is_away_from_kinks(U: np.ndarray, p: ThermoState, turb: bool, wake: bool) -> bool:
    """Reject states sitting right on piecewise C^0 branch kinks so central FD is well-defined."""
    th, ds, _, ue = U
    if th <= 1e-9 or ds <= th * 1.01 or ue <= 1e-4:
        return False
    if p.Minf > 0.0:
        uk, _ = bl._get_uk_njit(ue, p.Minf, p.KTl, p.Vinf)
        if 1.0 - 0.5 * uk * uk / p.H0 < 0.05:
            return False

    Hk, _ = bl._get_Hk_njit(U, p.Minf, p.KTl, p.Vinf, p.H0, p.gam)
    if Hk < 1.055:
        return False

    # Common Hk branch thresholds
    for knot in (1.05, 2.8, 4.0, 4.35, 5.5):
        if abs(Hk - knot) < 2e-3:
            return False

    de, _ = bl._get_de_njit(U, p.Minf, p.KTl, p.Vinf, p.H0, p.gam)
    if abs(de / th - 12.0) < 1e-2:
        return False

    Ret, _ = bl._get_Ret_njit(U, p.Minf, p.KTl, p.Vinf, p.H0, p.gam, p.rho0, p.mu0, p.Tsrat)
    if Ret < 25.0:
        return False
    if abs(Ret - 200.0) < 1.0 or abs(Ret - 400.0) < 1.0 or abs(Ret - 20.085536923187668) < 0.2:
        return False

    M2, _ = bl._get_Mach2_njit(U, p.Minf, p.KTl, p.Vinf, p.H0, p.gam)
    Fc = float(np.sqrt(1.0 + 0.5 * (p.gam - 1.0) * M2))
    bb = float(np.log(max(Ret / Fc, 1e-8)))
    if abs(bb - 3.0) < 2e-2:
        return False

    if turb:
        Ho = 4.0 if Ret <= 400.0 else 3.0 + 400.0 / Ret
        if abs(Hk - Ho) < 1e-2:
            return False
        Hkc = (Hk - 1.0) if wake else (Hk - 1.0 - p.GC / Ret)
        if abs(Hkc - 0.01) < 3e-3:
            return False

    Us, _ = bl._get_Us_njit(U, p.Minf, p.KTl, p.Vinf, p.H0, p.gam, p.rho0, p.mu0, p.Tsrat, turb, wake, p.GB)
    if not wake:
        if abs(Us - 0.95) < 3e-3 or abs(Us - 0.99995) < 5e-4:
            return False

    # _get_cDi_njit max(cDil, cDi_turb) kink
    if turb:
        if wake:
            cDil, _ = bl._get_cDi_lamwake_njit(U, p.Minf, p.KTl, p.Vinf, p.H0, p.gam, p.rho0, p.mu0, p.Tsrat)
            cDi_t = 0.0
        else:
            cDil, _ = bl._get_cDi_lam_njit(U, p.Minf, p.KTl, p.Vinf, p.H0, p.gam, p.rho0, p.mu0, p.Tsrat)
            cDi_t, _ = bl._get_cDi_turbwall_njit(U, p.Minf, p.KTl, p.Vinf, p.H0, p.gam, p.rho0, p.mu0, p.Tsrat, wake, p.GB)
        cDi_o, _ = bl._get_cDi_outer_njit(U, p.Minf, p.KTl, p.Vinf, p.H0, p.gam, p.rho0, p.mu0, p.Tsrat, turb, wake, p.GB)
        cDi_ls, _ = bl._get_cDi_lamstress_njit(U, p.Minf, p.KTl, p.Vinf, p.H0, p.gam, p.rho0, p.mu0, p.Tsrat, turb, wake, p.GB)
        cDi_t += cDi_o + cDi_ls
        if abs(cDil - cDi_t) < 1e-2 * max(abs(cDil), abs(cDi_t), 1e-12):
            return False

    # _get_damp_njit amplification switch
    if not turb and not wake:
        Hmi = 1.0 / (Hk - 1.0)
        lrc = 2.492 * Hmi ** 0.43 + 0.7 * (np.tanh(14.0 * Hmi - 9.24) + 1.0)
        lr = np.log10(Ret)
        dl = 0.1
        rn = (lr - (lrc - dl)) / (2.0 * dl)
        if abs(lr - (lrc - dl)) < 5e-3 or abs(rn - 1.0) < 5e-3:
            return False

    return True


def _generate_stratified_states(n_total: int = 500, seed: int = 42) -> List[SampleState]:
    """Generate 500 stratified random physical states across laminar, turbulent, and wake regimes."""
    rng = np.random.default_rng(seed)
    regimes = [("laminar", False, False), ("turbulent", True, False), ("wake", True, True)]
    hk_bands = [(1.06, 2.2), (2.2, 4.0), (4.0, 9.0)]
    counts = [n_total // 3 + (1 if i < n_total % 3 else 0) for i in range(3)]

    states: List[SampleState] = []
    for (reg_name, turb, wake), target_n in zip(regimes, counts):
        collected = 0
        attempts = 0
        while collected < target_n:
            attempts += 1
            if attempts > target_n * 80:
                raise RuntimeError(f"Failed to sample {target_n} valid states for {reg_name}")

            band = hk_bands[collected % len(hk_bands)]
            hk_tgt = float(rng.uniform(*band))
            minf = 0.0 if (collected % 5 == 0) else float(rng.uniform(0.03, 0.65))
            ret_tgt = float(np.exp(rng.uniform(np.log(30.0), np.log(2e5))))
            ue = float(rng.uniform(0.55, 1.30))
            ctau = float(np.exp(rng.uniform(np.log(1e-4), np.log(0.25))))
            u2_val = float(rng.uniform(0.0, 12.0)) if (not turb and not wake) else float(np.sqrt(ctau))
            th = float(np.exp(rng.uniform(np.log(5e-5), np.log(1e-2))))
            x_val = float(rng.uniform(0.02, 1.8))

            # Pick Re so actual _get_Ret_njit(U) lands right near ret_tgt
            Re_guess = max(5e3, ret_tgt / max(th * ue, 1e-8))
            p = _make_thermo(minf, Re_guess, ncrit=9.0)

            # Compute H consistent with target Hk at local M2
            if minf > 0.0:
                uk, _ = bl._get_uk_njit(ue, p.Minf, p.KTl, p.Vinf)
                if 1.0 - 0.5 * uk * uk / p.H0 < 0.08:
                    continue
                m2, _ = bl._get_Mach2_njit(np.array([th, th * hk_tgt, u2_val, ue]), p.Minf, p.KTl, p.Vinf, p.H0, p.gam)
                H_val = hk_tgt * (1.0 + 0.113 * m2) + 0.29 * m2
            else:
                H_val = hk_tgt

            U = np.array([th, H_val * th, u2_val, ue], dtype=np.float64)
            # Fine-tune Re once for exact Ret match inside [30, 2e5]
            ret_cur, _ = bl._get_Ret_njit(U, p.Minf, p.KTl, p.Vinf, p.H0, p.gam, p.rho0, p.mu0, p.Tsrat)
            if ret_cur <= 0.0:
                continue
            p = _make_thermo(minf, Re_guess * (ret_tgt / ret_cur), ncrit=9.0)

            if not _is_away_from_kinks(U, p, turb, wake):
                continue

            # Paired upstream state U2 for _get_upw_njit
            hk2_tgt = float(np.clip(hk_tgt * rng.uniform(0.7, 1.4), 1.06, 8.9))
            if abs(hk2_tgt - 2.8) < 5e-3 or abs(hk2_tgt - hk_tgt) < 1e-2:
                hk2_tgt = hk_tgt + (0.25 if hk_tgt < 8.5 else -0.25)
            H2_val = hk2_tgt * (1.0 + 0.113 * (m2 if minf > 0.0 else 0.0)) + 0.29 * (m2 if minf > 0.0 else 0.0)
            U2 = np.array([th * rng.uniform(0.8, 1.3), H2_val * th * rng.uniform(0.8, 1.3), u2_val, ue * rng.uniform(0.95, 1.05)], dtype=np.float64)

            hk1_v, _ = bl._get_Hk_njit(U, p.Minf, p.KTl, p.Vinf, p.H0, p.gam)
            hk2_v, _ = bl._get_Hk_njit(U2, p.Minf, p.KTl, p.Vinf, p.H0, p.gam)
            if abs(hk2_v - 2.8) < 2e-3 or hk2_v < 1.055:
                continue
            la = np.log(abs((hk2_v - 1.0) / (hk1_v - 1.0)))
            if la * la > 14.5:
                continue

            states.append(SampleState(reg_name, turb, wake, U, U2, x_val, p))
            collected += 1

    assert len(states) == n_total
    return states


STRATIFIED_STATES = _generate_stratified_states(500, seed=42)


def _central_fd_error(
    fn: Callable[[np.ndarray], float],
    x: np.ndarray,
    ana: np.ndarray,
    eps: float = 1e-7,
) -> Tuple[float, int]:
    """Return (max_rel_err, worst_idx) comparing analytical Jacobian against central FD.

    Uses state-scaled sensitivities g_k = (df/dx_k) * x_k and guards tiny partials
    below the float64 central-FD cancellation floor (~eps_mach * |f| / eps).
    """
    fd = np.empty_like(ana, dtype=np.float64)
    for k in range(len(x)):
        h = eps * max(abs(x[k]), 1e-12)
        xp = x.copy()
        xm = x.copy()
        xp[k] += h
        xm[k] -= h
        fd[k] = (fn(xp) - fn(xm)) / (2.0 * h)

    val = float(fn(x))
    sa = ana * x
    sf = fd * x
    scale_floor = 0.03 * max(abs(val), float(np.max(np.abs(sa))), 1e-12)

    vec_denom = max(float(np.linalg.norm(sa)), float(np.linalg.norm(sf)), scale_floor)
    vec_err = float(np.linalg.norm(sa - sf)) / vec_denom

    comp_denoms = np.maximum(np.maximum(np.abs(sa), np.abs(sf)), scale_floor)
    comp_errs = np.abs(sa - sf) / comp_denoms
    worst_idx = int(np.argmax(comp_errs))
    return max(vec_err, float(comp_errs[worst_idx])), worst_idx


def _eval_uq_from_U(U: np.ndarray, p: ThermoState, turb: bool, wake: bool) -> Tuple[float, np.ndarray]:
    ds = float(U[1])
    ds_U = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
    cf, cf_U = bl._get_cf_njit(U, p.Minf, p.KTl, p.Vinf, p.H0, p.gam, p.rho0, p.mu0, p.Tsrat, turb, wake)
    Hk, Hk_U = bl._get_Hk_njit(U, p.Minf, p.KTl, p.Vinf, p.H0, p.gam)
    Ret, Ret_U = bl._get_Ret_njit(U, p.Minf, p.KTl, p.Vinf, p.H0, p.gam, p.rho0, p.mu0, p.Tsrat)
    return bl._get_uq_njit(ds, ds_U, cf, cf_U, Hk, Hk_U, Ret, Ret_U, wake, p.GA, p.GB, p.GC, p.Dlr)


def _run_jacobian_audit(name: str, eval_pair: Callable[[SampleState], Tuple[np.ndarray, Callable[[np.ndarray], float], np.ndarray]]):
    max_err = 0.0
    n_fail = 0
    worst_detail = ""
    for i, s in enumerate(STRATIFIED_STATES):
        vec, scalar_fn, ana = eval_pair(s)
        err, idx = _central_fd_error(scalar_fn, vec, ana, eps=1e-7)
        if err > max_err:
            max_err = err
            worst_detail = (
                f"state#{i} ({s.regime}, Minf={s.p.Minf:.3f}, U={np.array2string(s.U, precision=4)}) "
                f"comp={idx} max_rel_err={err:.3e}"
            )
        if err >= 1e-6:
            n_fail += 1
    assert n_fail == 0, f"{name}: {n_fail}/500 states exceeded rel_err >= 1e-6; worst: {worst_detail}"
    assert max_err < 1e-6


@pytest.mark.parametrize(
    "kernel_name",
    [
        "_get_H_njit",
        "_get_Hk_njit",
        "_get_Hss_njit",
        "_get_de_njit",
        "_get_rho_njit",
        "_get_Ret_njit",
        "_get_Hs_njit",
        "_get_cf_njit",
        "_get_Us_njit",
        "_get_cteq_njit",
        "_get_cttr_njit",
        "_get_uq_njit",
        "_get_upw_njit",
        "_get_damp_njit",
        "_get_cDi_njit",
        "_get_cfxt_njit",
        "_get_cDixt_njit",
    ],
)
def test_boundary_layer_analytical_jacobians(kernel_name: str):
    """Verify every @njit physics Jacobian in boundary_layer.py across 500 stratified states (rel_err < 1e-6)."""

    def _eval(s: SampleState):
        p = s.p
        if kernel_name == "_get_H_njit":
            _, ana = bl._get_H_njit(s.U)
            return s.U, lambda u: bl._get_H_njit(u)[0], ana
        if kernel_name == "_get_Hk_njit":
            _, ana = bl._get_Hk_njit(s.U, p.Minf, p.KTl, p.Vinf, p.H0, p.gam)
            return s.U, lambda u: bl._get_Hk_njit(u, p.Minf, p.KTl, p.Vinf, p.H0, p.gam)[0], ana
        if kernel_name == "_get_Hss_njit":
            _, ana = bl._get_Hss_njit(s.U, p.Minf, p.KTl, p.Vinf, p.H0, p.gam)
            return s.U, lambda u: bl._get_Hss_njit(u, p.Minf, p.KTl, p.Vinf, p.H0, p.gam)[0], ana
        if kernel_name == "_get_de_njit":
            _, ana = bl._get_de_njit(s.U, p.Minf, p.KTl, p.Vinf, p.H0, p.gam)
            return s.U, lambda u: bl._get_de_njit(u, p.Minf, p.KTl, p.Vinf, p.H0, p.gam)[0], ana
        if kernel_name == "_get_rho_njit":
            _, ana = bl._get_rho_njit(s.U, p.Minf, p.KTl, p.Vinf, p.H0, p.gam, p.rho0)
            return s.U, lambda u: bl._get_rho_njit(u, p.Minf, p.KTl, p.Vinf, p.H0, p.gam, p.rho0)[0], ana
        if kernel_name == "_get_Ret_njit":
            _, ana = bl._get_Ret_njit(s.U, p.Minf, p.KTl, p.Vinf, p.H0, p.gam, p.rho0, p.mu0, p.Tsrat)
            return s.U, lambda u: bl._get_Ret_njit(u, p.Minf, p.KTl, p.Vinf, p.H0, p.gam, p.rho0, p.mu0, p.Tsrat)[0], ana
        if kernel_name == "_get_Hs_njit":
            _, ana = bl._get_Hs_njit(s.U, p.Minf, p.KTl, p.Vinf, p.H0, p.gam, p.rho0, p.mu0, p.Tsrat, s.turb, s.wake)
            return s.U, lambda u: bl._get_Hs_njit(u, p.Minf, p.KTl, p.Vinf, p.H0, p.gam, p.rho0, p.mu0, p.Tsrat, s.turb, s.wake)[0], ana
        if kernel_name == "_get_cf_njit":
            _, ana = bl._get_cf_njit(s.U, p.Minf, p.KTl, p.Vinf, p.H0, p.gam, p.rho0, p.mu0, p.Tsrat, s.turb, s.wake)
            return s.U, lambda u: bl._get_cf_njit(u, p.Minf, p.KTl, p.Vinf, p.H0, p.gam, p.rho0, p.mu0, p.Tsrat, s.turb, s.wake)[0], ana
        if kernel_name == "_get_Us_njit":
            _, ana = bl._get_Us_njit(s.U, p.Minf, p.KTl, p.Vinf, p.H0, p.gam, p.rho0, p.mu0, p.Tsrat, s.turb, s.wake, p.GB)
            return s.U, lambda u: bl._get_Us_njit(u, p.Minf, p.KTl, p.Vinf, p.H0, p.gam, p.rho0, p.mu0, p.Tsrat, s.turb, s.wake, p.GB)[0], ana
        if kernel_name == "_get_cteq_njit":
            _, ana = bl._get_cteq_njit(s.U, p.Minf, p.KTl, p.Vinf, p.H0, p.gam, p.rho0, p.mu0, p.Tsrat, s.turb, s.wake, p.GA, p.GB, p.GC)
            return s.U, lambda u: bl._get_cteq_njit(u, p.Minf, p.KTl, p.Vinf, p.H0, p.gam, p.rho0, p.mu0, p.Tsrat, s.turb, s.wake, p.GA, p.GB, p.GC)[0], ana
        if kernel_name == "_get_cttr_njit":
            _, ana = bl._get_cttr_njit(s.U, p.Minf, p.KTl, p.Vinf, p.H0, p.gam, p.rho0, p.mu0, p.Tsrat, p.GA, p.GB, p.GC, p.CtauC, p.CtauE)
            return s.U, lambda u: bl._get_cttr_njit(u, p.Minf, p.KTl, p.Vinf, p.H0, p.gam, p.rho0, p.mu0, p.Tsrat, p.GA, p.GB, p.GC, p.CtauC, p.CtauE)[0], ana
        if kernel_name == "_get_uq_njit":
            _, ana = _eval_uq_from_U(s.U, p, s.turb, s.wake)
            return s.U, lambda u: _eval_uq_from_U(u, p, s.turb, s.wake)[0], ana
        if kernel_name == "_get_upw_njit":
            _, ana = bl._get_upw_njit(s.U, s.U2, p.Minf, p.KTl, p.Vinf, p.H0, p.gam, s.wake)
            u_cat = np.concatenate([s.U, s.U2])
            return u_cat, lambda uv: bl._get_upw_njit(uv[:4], uv[4:], p.Minf, p.KTl, p.Vinf, p.H0, p.gam, s.wake)[0], ana
        if kernel_name == "_get_damp_njit":
            _, ana = bl._get_damp_njit(s.U, p.Minf, p.KTl, p.Vinf, p.H0, p.gam, p.rho0, p.mu0, p.Tsrat, p.ncrit)
            return s.U, lambda u: bl._get_damp_njit(u, p.Minf, p.KTl, p.Vinf, p.H0, p.gam, p.rho0, p.mu0, p.Tsrat, p.ncrit)[0], ana
        if kernel_name == "_get_cDi_njit":
            _, ana = bl._get_cDi_njit(s.U, p.Minf, p.KTl, p.Vinf, p.H0, p.gam, p.rho0, p.mu0, p.Tsrat, s.turb, s.wake, p.GB)
            return s.U, lambda u: bl._get_cDi_njit(u, p.Minf, p.KTl, p.Vinf, p.H0, p.gam, p.rho0, p.mu0, p.Tsrat, s.turb, s.wake, p.GB)[0], ana
        if kernel_name == "_get_cfxt_njit":
            _, ana_u, ana_x = bl._get_cfxt_njit(s.U, s.x, p.Minf, p.KTl, p.Vinf, p.H0, p.gam, p.rho0, p.mu0, p.Tsrat, s.turb, s.wake)
            ux = np.append(s.U, s.x)
            ana = np.append(ana_u, ana_x)
            return ux, lambda v: bl._get_cfxt_njit(v[:4], float(v[4]), p.Minf, p.KTl, p.Vinf, p.H0, p.gam, p.rho0, p.mu0, p.Tsrat, s.turb, s.wake)[0], ana
        if kernel_name == "_get_cDixt_njit":
            _, ana_u, ana_x = bl._get_cDixt_njit(s.U, s.x, p.Minf, p.KTl, p.Vinf, p.H0, p.gam, p.rho0, p.mu0, p.Tsrat, s.turb, s.wake, p.GB)
            ux = np.append(s.U, s.x)
            ana = np.append(ana_u, ana_x)
            return ux, lambda v: bl._get_cDixt_njit(v[:4], float(v[4]), p.Minf, p.KTl, p.Vinf, p.H0, p.gam, p.rho0, p.mu0, p.Tsrat, s.turb, s.wake, p.GB)[0], ana
        raise KeyError(kernel_name)

    _run_jacobian_audit(kernel_name, _eval)
