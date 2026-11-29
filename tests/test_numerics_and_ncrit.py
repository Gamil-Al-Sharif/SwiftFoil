"""Unit and numerical parity tests for Ncrit, transpiration, geometry cache, and Schur solve."""

import numpy as np
import pytest
from scipy import sparse
from scipy.sparse.linalg import splu

from swiftfoil import inviscid, neural_init, viscous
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
