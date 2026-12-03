"""Physics and convergence regression tests across airfoils, high AoA, and Cl=0.0."""

import numpy as np
import pytest


@pytest.mark.parametrize(
    ("naca", "alpha"),
    [
        ("0012", 0.001),
        ("0012", 10.0),
        ("0012", 14.0),
        ("0012", -10.0),
        ("2412", 0.001),
        ("2412", 10.0),
        ("2412", 14.0),
        ("2412", -10.0),
        ("4412", 5.0),
        ("4412", 12.0),
        ("4412", -8.0),
        ("8412", 0.001),
        ("8412", 5.0),
        ("8412", 10.0),
        ("8412", 11.47),
        ("8412", 12.5),
        ("8412", 15.0),
        ("8412", -6.0),
        ("8412", -10.0),
    ],
)
def test_multi_airfoil_alpha_physics_convergence(make_foil, naca: str, alpha: float):
    """Coupled solver (IBL or IBL+NN) must converge directly at target alpha across stall/negative AoA."""
    foil = make_foil(naca, Re=3e6, Ma=0.0, alpha=alpha)
    foil.solve()
    assert foil.glob.conv
    assert not foil.post.is_neural_result
    assert foil.post.solver_source in ("IBL", "IBL+NN")
    assert abs(foil.oper.alpha - alpha) < 0.05
    assert np.isfinite(foil.post.cl)
    assert 0.003 < foil.post.cd < 0.15


def test_deep_negative_stall_neural_fallback(make_foil):
    """Beyond the negative IBL cliff (-15 deg on NACA 8412), AeroMoE fallback supplies clean physics."""
    foil = make_foil("8412", Re=3e6, Ma=0.0, alpha=-15.0)
    foil.solve()
    assert foil.glob.conv
    assert foil.post.solver_source == "AeroMoE"
    assert foil.post.cl < 0.0
    assert 0.05 < foil.post.cd < 0.30
    assert 0.0 <= foil.vsol.Xt[1, 1] <= 1.0
    assert 0.0 <= foil.vsol.Xt[0, 1] <= 1.0


@pytest.mark.parametrize("Re", [2e5, 5e5, 1e6, 3e6])
@pytest.mark.parametrize("Ma", [0.0, 0.2, 0.4])
def test_naca8412_cl_zero_across_re_and_mach(make_foil, Re: float, Ma: float):
    """Cl=0.0 on high-camber NACA 8412 must converge cleanly in physics IBL/IBL+NN without fallback."""
    foil = make_foil("8412", Re=Re, Ma=Ma, alpha=0.0, cl=0.0001)
    foil.solve()
    assert foil.glob.conv
    assert not foil.post.is_neural_result
    assert foil.post.solver_source in ("IBL", "IBL+NN")
    assert abs(foil.post.cl - 0.0001) < 1e-3
    if Re == 3e6 and Ma in (0.0, 0.2):
        assert foil.post.cd < 0.015


@pytest.mark.parametrize("naca", ["0012", "2412", "4412"])
@pytest.mark.parametrize(("Re", "Ma"), [(2e5, 0.3), (1e6, 0.2)])
def test_other_airfoils_cl_zero_low_re_moderate_mach(make_foil, naca: str, Re: float, Ma: float):
    """Symmetric and moderately cambered airfoils must converge in IBL at Cl=0.0 under low Re/Mach."""
    foil = make_foil(naca, Re=Re, Ma=Ma, alpha=0.0, cl=0.0001)
    foil.solve()
    assert foil.glob.conv
    assert not foil.post.is_neural_result
    assert abs(foil.post.cl - 0.0001) < 1e-3


def test_cl_zero_does_not_leak_stale_re_mach_state(make_foil):
    """Switching (Re, Ma) between sequential solves must not reuse stale BL state."""
    foil = make_foil("8412", Re=3e6, Ma=0.0, alpha=0.0, cl=1.0)
    foil.solve()
    assert foil.glob.conv

    foil.setoper(alpha=0.0, cl=0.0001, Re=1e6, Ma=0.2, visc=True)
    foil.oper.initbl = True
    foil.solve()
    assert foil.glob.conv
    assert not foil.post.is_neural_result
    assert abs(foil.post.cl - 0.0001) < 1e-3


def test_neural_fallback_clears_warm_start_alpha(make_foil):
    """Deploying AeroMoE fallback must clear _last_conv_alpha so subsequent solves cannot warm-start from stale U."""
    foil = make_foil("9412", Re=1e6, Ma=0.0, alpha=-6.0)
    foil.solve()
    assert foil.glob.conv and foil._last_conv_alpha == pytest.approx(-6.0)

    assert foil._apply_pure_neural_fallback(-7.0)
    assert foil.post.is_neural_result
    assert foil.post.solver_source == "AeroMoE"
    assert foil._last_conv_alpha is None


def test_naca9412_post_cliff_recovery_and_hysteresis(make_foil):
    """Coarse cliff jumps recover the separated IBL branch while upward continuation preserves hysteresis."""
    from swiftfoil.cli import _resolve_sweep_targets, _solve_sweep_point

    foil = make_foil("9412", Re=1e6, Ma=0.0, alpha=0.001)
    foil.param.verb = 0
    foil.param.niglob = 150

    def _run_seq(alphas):
        rows = []
        prev_phys = False
        for i, a in enumerate(alphas):
            ra, rc, rr, rm = _resolve_sweep_targets(float(a), "alpha", 0.0, None, 1e6, 0.0)
            res, prev_phys = _solve_sweep_point(
                foil,
                val=float(a),
                sweep_mode="alpha",
                run_a=ra,
                run_c=rc,
                run_r=rr,
                run_m=rm,
                visc_flag=True,
                nres=None,
                idx=i,
                prev_physics=prev_phys,
                no_smart=False,
            )
            rows.append(res)
        return {round(r["alpha"], 2): r for r in rows}

    # Downward coarse jump across negative stall recovers IBL at -8 and -10 while keeping -6 attached
    dn = _run_seq([-5.0, -6.0, -7.0, -8.0, -9.0, -10.0])
    assert dn[-6.0]["solver"] == "IBL" and dn[-6.0]["cd"] < 0.016
    assert dn[-8.0]["solver"] == "IBL" and abs(dn[-8.0]["cl"] - 0.2055) < 0.005
    assert dn[-10.0]["solver"] == "IBL" and abs(dn[-10.0]["cl"] - 0.1406) < 0.005

    # Fresh upward sweep from -10 preserves the high-drag separated branch at -6.0 (hysteresis)
    foil = make_foil("9412", Re=1e6, Ma=0.0, alpha=-10.0)
    foil.param.verb = 0
    foil.param.niglob = 150
    up = _run_seq([-10.0, -9.0, -8.0, -7.0, -6.0, -5.0])
    assert up[-10.0]["solver"] == "IBL"
    assert up[-6.0]["solver"] == "IBL"
    assert up[-6.0]["cd"] > 0.045
    assert up[-6.0]["cl"] < dn[-6.0]["cl"] - 0.04
    assert up[-5.0]["solver"] in ("IBL", "IBL+NN") and up[-5.0]["cd"] < 0.015


def test_extreme_low_re_ibl_without_aeromoe(make_foil):
    """Extreme low-Re flows (Re=30, Re=300) must solve in IBL with non-negative wake gaps."""
    for alpha, cl_ref in ((0.001, 0.0227), (-2.0, -0.0791), (-10.0, -0.4266)):
        foil = make_foil("8412", Re=30.0, Ma=0.0, alpha=alpha)
        foil.solve()
        assert foil.glob.conv
        assert not foil.post.is_neural_result
        assert foil.post.solver_source == "IBL"
        assert np.all(foil.vsol.wgap >= 0.0)
        assert 0.75 < foil.post.cd < 0.95
        assert abs(foil.post.cl - cl_ref) < 0.04

    foil_camber = make_foil("9532", Re=300.0, Ma=0.0, alpha=-2.0)
    foil_camber.solve()
    assert foil_camber.glob.conv
    assert not foil_camber.post.is_neural_result
    assert foil_camber.post.solver_source == "IBL"
    assert np.all(foil_camber.vsol.wgap >= 0.0)
    assert foil_camber.post.cd > 0.20


def test_extreme_high_re_ibl_without_aeromoe(make_foil):
    """Extreme high-Re flows (Re=3e10) must transition near LE and converge in pure IBL."""
    for alpha, cl_ref in ((0.001, 1.1001), (-2.0, 0.8648), (-10.0, -0.0915)):
        foil = make_foil("9412", Re=3e10, Ma=0.0, alpha=alpha)
        foil.solve()
        assert foil.glob.conv
        assert not foil.post.is_neural_result
        assert foil.post.solver_source == "IBL"
        assert foil.vsol.Xt[1, 1] < 0.06
        assert abs(foil.post.cl - cl_ref) < 0.01
        assert 0.0030 < foil.post.cd < 0.0046


def test_aeromoe_out_of_domain_gate(make_foil):
    """AeroMoE must return None / False outside [8e3, 3.5e7] x [0, 0.80] even with force_fallback=True."""
    from swiftfoil.neural_init import is_neural_domain, run_neural_inference

    foil = make_foil("8412", Re=30.0, Ma=0.0, alpha=-15.0)
    for bad_re, bad_ma in ((30.0, 0.0), (300.0, 0.0), (3e10, 0.0), (1e6, 0.85)):
        assert not is_neural_domain(bad_re, bad_ma)
        res = run_neural_inference(
            -5.0, bad_re, bad_ma, 9.0, 1.0, 1.0, foil.foil.x[0, :], foil.foil.x[1, :], force_fallback=True
        )
        assert res is None

    foil.setoper(alpha=-15.0, Re=30.0, Ma=0.0, visc=True)
    assert foil._apply_pure_neural_fallback(-15.0) is False
    assert is_neural_domain(3e6, 0.0)

