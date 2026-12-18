"""
==============================================================================
FILE: test_numerics_and_ncrit.py
PROJECT: SwiftFoil — High-Performance Coupled Aerodynamic Solver
DEVELOPER: Gamil Abdullah Al-Sharif & Yahya Abdullah Al-Wazer
DEPARTMENT: Mechanical Engineering, Sana'a, Yemen
CONTACT: mely104haja@gmail.com
==============================================================================
MIT License
Copyright (c) 2022-2026 Gamil Abdullah Al-Sharif & Yahya Abdullah Al-Wazir
==============================================================================
DESCRIPTION:
    Unit and numerical parity tests for Ncrit, transpiration, geometry cache, and Schur solve.
==============================================================================
"""
import numpy as np
import pytest
from scipy import sparse
from scipy.sparse.linalg import splu

from swiftfoil import boundary_layer as bl, inviscid, neural_init, viscous
from swiftfoil.core import SwiftFoil, compute_effective_ncrit


def test_empirical_engine_removed():
    """Dead empirical_engine property must not exist on SwiftFoil."""
    foil = SwiftFoil(naca="0012", npanel=120)
    assert not hasattr(foil, "engine")


@pytest.mark.parametrize(
    ("base", "tu", "ks", "expected"),
    [
        (9.0, 0.0, 0.0, 9.0),
        (9.0, 0.002, 0.0, max(1.0, -8.43 - 2.4 * float(np.log(0.002)))),
        (9.0, 0.0, 0.0005, 7.5),
        (9.0, 0.002, 0.0005, max(1.0, -8.43 - 2.4 * float(np.log(0.002))) - 1.5),
        (9.0, 0.10, 0.01, 1.0),
    ],
)
def test_compute_effective_ncrit(base: float, tu: float, ks: float, expected: float):
    assert compute_effective_ncrit(base, tu, ks) == pytest.approx(expected, rel=1e-9, abs=1e-9)


def test_ncrit_idempotent_across_multiple_solves(make_foil):
    """Repeated solve() calls with -ks must not repeatedly subtract roughness from Ncrit."""
    foil = make_foil("8412", Re=3e6, Ma=0.0, alpha=1.0)
    foil.param.ks = 0.0005
    foil.param.Tu = 0.0

    for a in (1.0, 2.0, 3.0):
        foil.oper.alpha = a
        foil.solve()
        assert foil.glob.conv
        assert foil.param.ncrit == pytest.approx(7.5, abs=1e-12)

    foil.param.ncrit = 6.0
    foil.oper.alpha = 4.0
    foil.solve()
    assert foil.glob.conv
    assert foil.param.ncrit == pytest.approx(4.5, abs=1e-12)

    foil.param.Tu = 0.002
    foil.oper.alpha = 5.0
    foil.solve()
    assert foil.glob.conv
    expected = compute_effective_ncrit(6.0, 0.002, 0.0005)
    assert foil.param.ncrit == pytest.approx(expected, abs=1e-12)


def test_rebuild_ue_m_matches_reference_difference_matrix(make_foil):
    """Vectorized rebuild_ue_m must match the explicit finite-difference reference."""
    foil = make_foil("8412", Re=3e6, Ma=0.0, alpha=10.0)
    inviscid.solve_inviscid(foil)
    foil.oper.viscous = True
    inviscid.build_wake(foil)
    inviscid.stagpoint_find(foil)
    inviscid.identify_surfaces(foil)
    viscous.set_wake_gap(foil)
    inviscid.calc_ue_m(foil)

    N, Nw = foil.foil.N, foil.wake.N
    sigma_m_ref = np.zeros((N + Nw - 2, N + Nw), dtype=np.float64)
    for i in range(N - 1):
        ds = foil.foil.s[i + 1] - foil.foil.s[i]
        sigma_m_ref[i, i] = -foil.isol.sgnue[i] / ds
        sigma_m_ref[i, i + 1] = foil.isol.sgnue[i + 1] / ds
    for i in range(Nw - 1):
        ds = foil.wake.s[i + 1] - foil.wake.s[i]
        sigma_m_ref[N - 1 + i, N + i] = -1.0 / ds
        sigma_m_ref[N - 1 + i, N + i + 1] = 1.0 / ds

    sgue = np.concatenate((foil.isol.sgnue, np.ones(Nw)))
    ue_m_ref = np.diag(sgue) @ foil.vsol.ue_sigma @ sigma_m_ref
    assert np.max(np.abs(foil.vsol.ue_m - ue_m_ref)) < 1e-12


def _full_reference_solve_glob(M: SwiftFoil) -> tuple[np.ndarray, float]:
    """Assemble and solve the unreduced (4*Nsys + docl) global Newton system for parity testing."""
    Nsys = M.glob.Nsys
    docl = 1 if M.oper.givencl else 0
    NN = 4 * Nsys + docl
    ue = np.maximum(M.glob.U[3, :].copy(), 1e-10 * np.max(np.abs(M.glob.U[3, :])))
    ds = M.glob.U[1, :]
    ueinv = viscous.get_ueinv(M)

    R = np.empty(NN, dtype=np.float64)
    R[: 3 * Nsys] = M.glob.R
    R[3 * Nsys : 4 * Nsys] = ue - (ueinv + M.vsol.ue_m @ (ds * ue))
    if docl:
        R[4 * Nsys] = M.post.cl - M.oper.cltgt

    ru_r, ru_c, ru_d = M.glob.R_U_coo
    rows, cols, datas = [ru_r], [ru_c], [ru_d]
    row_ue = np.arange(3 * Nsys, 4 * Nsys, dtype=np.int32)
    rows.append(row_ue)
    cols.append(3 + 4 * np.arange(Nsys, dtype=np.int32))
    datas.append(np.ones(Nsys))

    ue_m_coo = sparse.coo_matrix(M.vsol.ue_m)
    ur, uc = ue_m_coo.row.astype(np.int32), ue_m_coo.col.astype(np.int32)
    rows.extend([3 * Nsys + ur, 3 * Nsys + ur])
    cols.extend([3 + 4 * uc, 1 + 4 * uc])
    datas.extend([-ue_m_coo.data * ds[uc], -ue_m_coo.data * ue[uc]])

    if docl:
        _, Ru_alpha, Rcla_U = viscous.clalpha_residual(M)
        rows.append(row_ue)
        cols.append(np.full(Nsys, 4 * Nsys, dtype=np.int32))
        datas.append(Ru_alpha)
        nz = Rcla_U != 0
        rows.append(np.full(int(np.sum(nz)), 4 * Nsys, dtype=np.int32))
        cols.append(np.arange(4 * Nsys + 1, dtype=np.int32)[nz])
        datas.append(Rcla_U[nz])

    mat = sparse.coo_matrix(
        (np.concatenate(datas), (np.concatenate(rows), np.concatenate(cols))),
        shape=(NN, NN),
    ).tocsc()
    dV = -splu(mat, diag_pivot_thresh=0.05).solve(R)
    return np.reshape(dV[: 4 * Nsys], (4, Nsys), order="F"), (float(dV[-1]) if docl else 0.0)


@pytest.mark.parametrize("givencl", [False, True])
def test_schur_solve_glob_parity(make_foil, givencl: bool):
    """Block-Schur solve_glob must match the full sparse splu solution on both rebuild and reuse steps."""
    foil = make_foil("8412", Re=3e6, Ma=0.0, alpha=-3.8, cl=(0.5 if givencl else None))
    foil.solve()
    assert foil.glob.conv
    viscous.build_glob_sys(foil)

    ref_dU, ref_da = _full_reference_solve_glob(foil)
    viscous.solve_glob(foil, rebuild_jac=True)
    assert np.max(np.abs(foil.glob.dU - ref_dU)) < 1e-11
    assert abs(foil.glob.dalpha - ref_da) < 1e-11

    # Lagged reuse call on identical state should produce the exact same step
    viscous.solve_glob(foil, rebuild_jac=False)
    assert np.max(np.abs(foil.glob.dU - ref_dU)) < 1e-11
    assert abs(foil.glob.dalpha - ref_da) < 1e-11


def test_neural_dna_cache_and_transpiration_guard(make_foil):
    """Geometry DNA cache must be bit-accurate and sawtooth transpiration must fall back safely."""
    foil = make_foil("8412", Re=3e6, Ma=0.0, alpha=10.0)
    fresh = neural_init.run_neural_inference(
        10.0, 3e6, 0.0, 9.0, 1.0, 1.0, foil.foil.x[0, :], foil.foil.x[1, :], force_fallback=True, _geo_cache=None
    )
    cache = {}
    first = neural_init.run_neural_inference(
        10.0, 3e6, 0.0, 9.0, 1.0, 1.0, foil.foil.x[0, :], foil.foil.x[1, :], force_fallback=True, _geo_cache=cache
    )
    second = neural_init.run_neural_inference(
        10.0, 3e6, 0.0, 9.0, 1.0, 1.0, foil.foil.x[0, :], foil.foil.x[1, :], force_fallback=True, _geo_cache=cache
    )
    for key in ("CL", "CD", "th_up", "ue_up"):
        assert np.allclose(first[key], fresh[key], atol=1e-12, rtol=0.0)
        assert np.allclose(second[key], fresh[key], atol=1e-12, rtol=0.0)

    # Verify Ma=0.2 negative angle and alpha=10.0 trigger safe transpiration without checkerboard spikes
    for alpha_t, ma_t in [(10.0, 0.0), (-8.2, 0.2)]:
        f = make_foil("8412", Re=3e6, Ma=ma_t, alpha=alpha_t)
        inviscid.solve_inviscid(f)
        f.oper.viscous = True
        viscous.init_thermo(f)
        inviscid.build_wake(f)
        inviscid.stagpoint_find(f)
        inviscid.identify_surfaces(f)
        viscous.set_wake_gap(f)
        inviscid.calc_ue_m(f)
        Nsys = f.foil.N + f.wake.N
        res = neural_init.run_neural_inference(
            alpha_t, 3e6, ma_t, 9.0, 1.0, 1.0, f.foil.x[0, :], f.foil.x[1, :], force_fallback=True, _geo_cache=cache
        )
        interp = neural_init._build_surface_interpolators(res["xn"], res, 0)
        ueinv = inviscid.get_ueinv(f)
        ue_bal, _ = neural_init._solve_safe_transpiration_ue(f, interp, Nsys, 1.0)
        assert np.all(np.isfinite(ue_bal))
        assert np.max(np.abs(np.diff(ue_bal[: f.foil.N]) - np.diff(ueinv[: f.foil.N]))) <= 1.0 + 1e-6


def test_forced_transition_xtr_trips_and_natural_override(make_foil):
    """Forced transition trips (--xtr) must pin transition unless free e^N triggers upstream."""
    # Baseline free transition at alpha=0 on NACA 2412 (Re=1e6) occurs near x/c ~ 0.65
    free = make_foil("2412", Re=1e6, Ma=0.0, alpha=0.0)
    free.solve()
    assert free.glob.conv
    assert free.vsol.Xt[1, 1] > 0.55
    assert free.vsol.Xt[0, 1] > 0.55

    # Symmetric forced trip at x/c = (0.30, 0.30) must move transition to 0.30 and increase Cd
    trip30 = make_foil("2412", Re=1e6, Ma=0.0, alpha=0.0)
    trip30.param.xtr_upper, trip30.param.xtr_lower = 0.30, 0.30
    trip30.solve()
    assert trip30.glob.conv
    assert trip30.vsol.Xt[1, 1] == pytest.approx(0.30, abs=1e-3)
    assert trip30.vsol.Xt[0, 1] == pytest.approx(0.30, abs=1e-3)
    assert trip30.post.cd > free.post.cd + 0.0020

    # Asymmetric forced trip (0.05, 0.50) at alpha=4 must pin upper at 0.05 and lower at 0.50
    asym = make_foil("2412", Re=1e6, Ma=0.0, alpha=4.0)
    asym.param.xtr_upper, asym.param.xtr_lower = 0.05, 0.50
    asym.solve()
    assert asym.glob.conv
    assert asym.vsol.Xt[1, 1] == pytest.approx(0.05, abs=1e-3)
    assert asym.vsol.Xt[0, 1] == pytest.approx(0.50, abs=1e-3)

    # At alpha=10 with xtr_upper=0.30, natural e^N transition triggers well upstream (< 0.10)
    hi = make_foil("2412", Re=1e6, Ma=0.0, alpha=10.0)
    hi.param.xtr_upper, hi.param.xtr_lower = 0.30, 0.30
    hi.solve()
    assert hi.glob.conv
    assert hi.vsol.Xt[1, 1] < 0.10
    assert hi.vsol.Xt[0, 1] == pytest.approx(0.30, abs=1e-3)

    # Matching XFOIL XIFSET: if stagnation moves past xtr on lower side (xtr=0.02 at alpha=12),
    # _compute_trip_xi returns inf for lower side while upper surface still finds x/c=0.02.
    xi_lo = viscous._surface_trip_xi(hi, 0, hi.isol.xi[hi.vsol.Is[0]])
    xi_hi_lo = viscous._compute_trip_xi(hi.foil.x[0, :], hi.vsol.Is[0], hi.isol.xi[hi.vsol.Is[0]], 0.005)
    assert np.isfinite(xi_lo)
    assert np.isinf(xi_hi_lo)


def test_forced_transition_residual_jacobian_finite_diff(make_foil):
    """Analytic forced-trip transition Jacobians (R_U, R_x) must match central finite differences."""
    foil = make_foil("2412", Re=1e6, Ma=0.0, alpha=0.0)
    foil.param.xtr_upper, foil.param.xtr_lower = 0.30, 0.30
    foil.solve()
    assert foil.glob.conv

    Is = np.asarray(foil.vsol.Is[1], dtype=np.int32)
    xi_surf = foil.isol.xi[Is]
    turb = foil.vsol.turb[Is]
    tran_i = int(np.where(turb[:-1] ^ turb[1:])[0][0]) + 1
    x_ip = np.array([xi_surf[tran_i - 1], xi_surf[tran_i]], dtype=np.float64)
    U_ip = foil.glob.U[:, [Is[tran_i - 1], Is[tran_i]]].copy()
    Aux_ip = np.zeros(2, dtype=np.float64)
    pt = viscous._param_to_tuple(foil.param)
    xi_trip = viscous._surface_trip_xi(foil, 1, xi_surf)

    R0, R_U, R_x, xt = viscous._residual_transition_njit(pt, x_ip, U_ip, Aux_ip, False, xi_trip)
    assert abs(xt - xi_trip) < 1e-5
    assert R_U[2, 2] == pytest.approx(0.0, abs=1e-12)
    # solve_coupled converges to global rms_res < 1.8e-4, leaving O(1e-6..1e-5) station residual
    assert np.linalg.norm(R0) < 1e-4

    eps_u = 1e-7
    for col in range(8):
        si_idx, r_idx = col // 4, col % 4
        du = max(abs(U_ip[r_idx, si_idx]), 1e-3) * eps_u
        Up = U_ip.copy()
        Um = U_ip.copy()
        Up[r_idx, si_idx] += du
        Um[r_idx, si_idx] -= du
        Rp, _, _, _ = viscous._residual_transition_njit(pt, x_ip, Up, Aux_ip, False, xi_trip)
        Rm, _, _, _ = viscous._residual_transition_njit(pt, x_ip, Um, Aux_ip, False, xi_trip)
        fd_col = (Rp - Rm) / (2.0 * du)
        assert np.allclose(R_U[:, col], fd_col, rtol=1e-5, atol=1e-5)

    # Stagnation-coordinate shift: x1, x2, and xi_trip shift equally
    eps_x = 1e-7
    Rp_x, _, _, _ = viscous._residual_transition_njit(pt, x_ip + eps_x, U_ip, Aux_ip, False, xi_trip + eps_x)
    Rm_x, _, _, _ = viscous._residual_transition_njit(pt, x_ip - eps_x, U_ip, Aux_ip, False, xi_trip - eps_x)
    fd_xsum = (Rp_x - Rm_x) / (2.0 * eps_x)
    assert np.allclose(R_x[:, 0] + R_x[:, 1], fd_xsum, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("mach", [0.0, 0.3])
def test_turbulent_cf_laminar_floor_and_jacobians(make_foil, mach: float):
    """Turbulent Cf must never drop below laminar Cf and must keep exact FD Jacobians."""
    foil = make_foil("0012", Re=1e6, Ma=mach, alpha=0.0)
    foil.solve(smart_step=False)
    p = foil.param

    for Hk_tgt in (1.5, 3.0, 3.35, 3.82, 5.9, 9.5):
        for th in (5e-5, 5e-3):
            U = np.array([th, Hk_tgt * th, 0.10, 1.1], dtype=np.float64)
            cf_turb, cf_U = bl._get_cf_njit(
                U, p.Minf, p.KTl, p.Vinf, p.H0, p.gam, p.rho0, p.mu0, p.Tsrat, True, False
            )
            cf_lam, _ = bl._get_cf_njit(
                U, p.Minf, p.KTl, p.Vinf, p.H0, p.gam, p.rho0, p.mu0, p.Tsrat, False, False
            )
            cdi, cdi_U = bl._get_cDi_njit(
                U, p.Minf, p.KTl, p.Vinf, p.H0, p.gam, p.rho0, p.mu0, p.Tsrat, True, False, p.GB
            )

            assert cf_turb >= cf_lam - 1e-15
            if Hk_tgt >= 3.82 and th == 5e-3:
                assert cf_turb > -2.5e-5  # guarded against old -2.2e-4 unfloored undershoot

            fd_cf = np.zeros(4)
            fd_cdi = np.zeros(4)
            for j in range(4):
                eps = 1e-8 * th if j < 2 else 1e-7 * max(1.0, abs(U[j]))
                Up = U.copy()
                Um = U.copy()
                Up[j] += eps
                Um[j] -= eps
                cfp, _ = bl._get_cf_njit(
                    Up, p.Minf, p.KTl, p.Vinf, p.H0, p.gam, p.rho0, p.mu0, p.Tsrat, True, False
                )
                cfm, _ = bl._get_cf_njit(
                    Um, p.Minf, p.KTl, p.Vinf, p.H0, p.gam, p.rho0, p.mu0, p.Tsrat, True, False
                )
                cdp, _ = bl._get_cDi_njit(
                    Up, p.Minf, p.KTl, p.Vinf, p.H0, p.gam, p.rho0, p.mu0, p.Tsrat, True, False, p.GB
                )
                cdm, _ = bl._get_cDi_njit(
                    Um, p.Minf, p.KTl, p.Vinf, p.H0, p.gam, p.rho0, p.mu0, p.Tsrat, True, False, p.GB
                )
                fd_cf[j] = (cfp - cfm) / (2.0 * eps)
                fd_cdi[j] = (cdp - cdm) / (2.0 * eps)

            assert np.allclose(cf_U, fd_cf, rtol=1e-5, atol=1e-5)
            assert np.allclose(cdi_U, fd_cdi, rtol=1e-5, atol=1e-5)


def test_separated_post_cf_floor_on_coupled_stall(make_foil):
    """Coupled post-stall NACA 0012 must keep floored post.cf at separated upper TE."""
    foil = make_foil("0012", Re=1e6, Ma=0.0, alpha=10.0)
    res = foil.run_alpha_sweep([10.0, 14.0, 16.0, 17.0, 18.0], verbose=False)
    assert res[-1]["conv"] is True
    assert res[-1]["source"] == "physics"

    i0, i1 = foil.vsol.Is[0], foil.vsol.Is[1]
    te_up = i1[-1] if np.mean(foil.foil.x[1, i1]) > np.mean(foil.foil.x[1, i0]) else i0[-1]
    assert foil.post.Hk[te_up] > 8.0
    assert -5e-5 < foil.post.cf[te_up] <= 0.0

