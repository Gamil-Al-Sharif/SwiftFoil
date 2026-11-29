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
