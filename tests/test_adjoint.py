"""
==============================================================================
FILE: test_adjoint.py
PROJECT: SwiftFoil — High-Performance Coupled Aerodynamic Solver
DEVELOPER: Gamil Abdullah Al-Sharif & Yahya Abdullah Al-Wazer
DEPARTMENT: Mechanical Engineering, Sana'a, Yemen
CONTACT: mely104haja@gmail.com
==============================================================================
MIT License
Copyright (c) 2022-2026 Gamil Abdullah Al-Sharif & Yahya Abdullah Al-Wazir
==============================================================================
DESCRIPTION:
    Tests for discrete coupled aero-viscous adjoint sensitivities (swiftfoil/adjoint.py).
==============================================================================
"""
from __future__ import annotations

import copy
import numpy as np
import pytest

from swiftfoil import SwiftFoil, compute_sensitivities, inviscid, postprocess, viscous


def _polish_to_machine_res(M: SwiftFoil, n_iters: int = 16) -> None:
    """Tighten coupled (R_bl, R_ue) residual below rtol so FD checks measure physics, not stopping noise."""
    ueinv = inviscid.get_ueinv(M)
    for k in range(n_iters):
        viscous.build_glob_sys(M)
        r_bl = float(np.linalg.norm(M.glob.R))
        r_ue = float(np.linalg.norm(M.glob.U[3, :] - (ueinv + M.vsol.ue_m @ (M.glob.U[1, :] * M.glob.U[3, :]))))
        if k >= 1 and max(r_bl, r_ue) < 1e-11:
            break
        viscous.solve_glob(M, True)
        viscous.update_state(M)
        viscous.stagpoint_move(M, k)
        viscous.update_transition(M)
    postprocess.calc_force(M)


def test_coupled_adjoint_alpha_flow_and_cst_sensitivities():
    """Verify coupled adjoint d(Cl, Cd, Cm)/d(alpha, Re, Mach, CST) against tight-polished FD."""
    wu = [0.18, 0.22, 0.18, 0.12]
    wl = [-0.18, -0.22, -0.18, -0.12]
    alpha0, Re0, Ma0 = 4.0, 1.0e6, 0.20

    M = SwiftFoil(cst_u=wu, cst_l=wl, npanel=120)
    M.setoper(alpha=alpha0, Re=Re0, Ma=Ma0, visc=True)
    M.param.verb = 0
    M.solve(smart_step=True)
    assert M.glob.conv and not M.post.is_neural_result
    _polish_to_machine_res(M)

    U_before = M.glob.U.copy()
    cl_before, cd_before, cm_before = float(M.post.cl), float(M.post.cd), float(M.post.cm)

    sens = M.compute_sensitivities(include_flow=True)
    assert M.post.sensitivities is sens
    assert np.allclose(M.glob.U, U_before, atol=0.0, rtol=0.0)
    assert M.post.cl == pytest.approx(cl_before, abs=1e-12)
    assert M.post.cd == pytest.approx(cd_before, abs=1e-12)
    assert M.post.cm == pytest.approx(cm_before, abs=1e-12)

    # 1. Alpha sensitivity against fixed-wake tight-polished FD
    eps_a = 1e-4
    ja = []
    for sgn in (+1.0, -1.0):
        Mp = copy.deepcopy(M)
        Mp.oper.alpha = alpha0 + sgn * eps_a
        Mp.oper.initbl = False
        viscous.init_thermo(Mp)
        inviscid.rebuild_isol(Mp)
        _polish_to_machine_res(Mp)
        ja.append(np.array([Mp.post.cl, Mp.post.cd, Mp.post.cm]))
    fd_a = (ja[0] - ja[1]) / (2.0 * eps_a)
    adj_a = np.array([sens["alpha"]["cl"], sens["alpha"]["cd"], sens["alpha"]["cm"]])
    np.testing.assert_allclose(adj_a, fd_a, rtol=1e-3, atol=1e-6)

    # Verify L/D chain rule consistency
    expected_ld_a = (adj_a[0] * cd_before - cl_before * adj_a[1]) / (cd_before ** 2)
    assert sens["alpha"]["l_d"] == pytest.approx(expected_ld_a, rel=1e-10)

    # 2. Flow parameter (Re, Mach) sensitivities against warm-started FD
    dre = 1e-3 * Re0
    jr = []
    for sgn in (+1.0, -1.0):
        Mp = copy.deepcopy(M)
        Mp.oper.Re = Re0 + sgn * dre
        Mp.oper.initbl = False
        viscous.init_thermo(Mp)
        _polish_to_machine_res(Mp)
        jr.append(np.array([Mp.post.cl, Mp.post.cd, Mp.post.cm]))
    fd_re = (jr[0] - jr[1]) / (2.0 * dre)
    adj_re = np.array([sens["re"]["cl"], sens["re"]["cd"], sens["re"]["cm"]])
    np.testing.assert_allclose(adj_re, fd_re, rtol=5e-3, atol=1e-11)

    dma = 1e-3
    jm = []
    for sgn in (+1.0, -1.0):
        Mp = copy.deepcopy(M)
        Mp.oper.Ma = Ma0 + sgn * dma
        Mp.oper.initbl = False
        viscous.init_thermo(Mp)
        _polish_to_machine_res(Mp)
        jm.append(np.array([Mp.post.cl, Mp.post.cd, Mp.post.cm]))
    fd_ma = (jm[0] - jm[1]) / (2.0 * dma)
    adj_ma = np.array([sens["mach"]["cl"], sens["mach"]["cd"], sens["mach"]["cm"]])
    np.testing.assert_allclose(adj_ma, fd_ma, rtol=5e-3, atol=1e-5)

    # 3. CST(4,4) shape weight sensitivities against full fresh solves
    eps_w = 1e-5
    for k in (0, 1, 3):
        for key, is_up in (("cst_u", True), ("cst_l", False)):
            jc = []
            for sgn in (+1.0, -1.0):
                wup, wlp = list(wu), list(wl)
                if is_up:
                    wup[k] += sgn * eps_w
                else:
                    wlp[k] += sgn * eps_w
                Mf = SwiftFoil(cst_u=wup, cst_l=wlp, npanel=120)
                Mf.setoper(alpha=alpha0, Re=Re0, Ma=Ma0, visc=True)
                Mf.param.verb = 0
                Mf.solve(smart_step=True)
                assert Mf.glob.conv and not Mf.post.is_neural_result
                _polish_to_machine_res(Mf)
                jc.append(np.array([Mf.post.cl, Mf.post.cd, Mf.post.cm]))
            fd_c = (jc[0] - jc[1]) / (2.0 * eps_w)
            adj_c = np.array([sens[key]["cl"][k], sens[key]["cd"][k], sens[key]["cm"][k]])
            np.testing.assert_allclose(adj_c, fd_c, rtol=2e-3, atol=1e-5)


def test_coupled_adjoint_surface_normals_inviscid_and_guards():
    """Verify nodewise surface normal sensitivities, inviscid mode, and AeroMoE/unconverged guards."""
    M = SwiftFoil(naca="2412", npanel=80)
    M.setoper(alpha=3.0, Re=1.0e6, Ma=0.0, visc=True)
    M.param.verb = 0
    M.solve(smart_step=True)
    assert M.glob.conv and not M.post.is_neural_result
    _polish_to_machine_res(M)

    sens = compute_sensitivities(M, include_flow=False, include_normal=True)
    assert "normal" in sens
    assert len(sens["normal"]["cl"]) == M.foil.N
    assert np.all(np.isfinite(sens["normal"]["cl"]))
    assert np.all(np.isfinite(sens["normal"]["cd"]))
    assert np.all(np.isfinite(sens["normal"]["cm"]))
    assert np.max(np.abs(sens["normal"]["cl"])) > 0.1

    # Verify outward-normal node sensitivity against full warm-started node perturbation FD
    from swiftfoil.adjoint import _surface_unit_normals

    k_node = M.foil.N // 4
    n_hat = _surface_unit_normals(M.foil.x)
    eps_n = 1e-6
    jn = []
    for sgn in (+1.0, -1.0):
        Mn = copy.deepcopy(M)
        Mn.isol.AIC_lu = None
        Mn.isol.gamref = np.array([])
        X_p = M.foil.x.copy()
        X_p[:, k_node] += sgn * eps_n * n_hat[:, k_node]
        Mn.foil.x = X_p
        ds_seg = np.sqrt(np.sum(np.diff(X_p, axis=1) ** 2, axis=0))
        Mn.foil.s = np.concatenate(([0.0], np.cumsum(ds_seg)))
        Mn.oper.initbl = False
        viscous.init_thermo(Mn)
        inviscid.solve_inviscid(Mn)
        Mn.oper.viscous = True
        inviscid.build_wake(Mn)
        inviscid.calc_ue_m(Mn)
        viscous.set_wake_gap(Mn)
        _polish_to_machine_res(Mn)
        jn.append(np.array([Mn.post.cl, Mn.post.cd, Mn.post.cm]))
    fd_n = (jn[0] - jn[1]) / (2.0 * eps_n)
    adj_n = np.array([sens["normal"]["cl"][k_node], sens["normal"]["cd"][k_node], sens["normal"]["cm"][k_node]])
    np.testing.assert_allclose(adj_n, fd_n, rtol=5e-3, atol=1e-4)

    # Inviscid mode sensitivity
    M_inv = SwiftFoil(naca="0012", npanel=80)
    M_inv.setoper(alpha=4.0, Ma=0.2, visc=False)
    M_inv.solve()
    s_inv = M_inv.compute_sensitivities()
    assert s_inv["viscous"] is False
    assert 0.10 < s_inv["alpha"]["cl"] < 0.13

    # Guards: unconverged & pure AeroMoE surrogate raise RuntimeError
    M_bad = SwiftFoil(naca="0012", npanel=60)
    with pytest.raises(RuntimeError):
        M_bad.compute_sensitivities()

    M_amn = SwiftFoil(naca="8412", npanel=120)
    M_amn.setoper(alpha=5.0, Re=3e6, Ma=0.0, visc=True)
    M_amn.oper.full_amn = True
    M_amn.solve()
    assert M_amn.glob.conv and M_amn.post.is_neural_result
    with pytest.raises(RuntimeError):
        M_amn.compute_sensitivities()
