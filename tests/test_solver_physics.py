"""
==============================================================================
FILE: test_solver_physics.py
PROJECT: SwiftFoil — High-Performance Coupled Aerodynamic Solver
DEVELOPER: Gamil Abdullah Al-Sharif & Yahya Abdullah Al-Wazer
DEPARTMENT: Mechanical Engineering, Sana'a, Yemen
CONTACT: mely104haja@gmail.com
==============================================================================
MIT License
Copyright (c) 2022-2026 Gamil Abdullah Al-Sharif & Yahya Abdullah Al-Wazir
==============================================================================
DESCRIPTION:
    Physics and convergence regression tests across airfoils, high AoA, and Cl=0.0.
==============================================================================
"""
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


def test_run_alpha_sweep_no_stale_neural_xtr_leak(make_foil):
    """Physics points following a neural fallback in run_alpha_sweep must use vsol.Xt, not stale post.xtr_*."""
    foil = make_foil("8412", Re=3e6, Ma=0.0, alpha=-15.0)
    results = foil.run_alpha_sweep([-15.0, 0.001], verify=False, verbose=False)

    assert len(results) == 2
    assert results[0]["source"] == "neural"
    assert results[1]["source"] == "physics"
    # Verify physics point did not inherit neural transition (which sits near 0.98/0.02 at -15 deg)
    assert results[1]["xtr_upper"] == pytest.approx(float(foil.vsol.Xt[1, 1]), abs=1e-12)
    assert results[1]["xtr_lower"] == pytest.approx(float(foil.vsol.Xt[0, 1]), abs=1e-12)
    assert abs(results[1]["xtr_upper"] - results[0]["xtr_upper"]) > 0.1


def test_pure_neural_fallback_populates_nodal_distributions_ch_plot_export(make_foil, tmp_path):
    """Pure neural fallback must populate finite nodal distributions, hinge moment Ch, plot_results, and export."""
    import json
    import matplotlib
    matplotlib.use("Agg")
    from swiftfoil.neural_init import run_neural_inference
    from swiftfoil.postprocess import plot_results

    foil = make_foil("0012", Re=1e6, Ma=0.0, alpha=-15.0)
    foil.geom_flap(np.array([0.75, 0.0]), 5.0)

    nres = run_neural_inference(
        -15.0, 1e6, 0.0, 9.0, 1.0, 1.0, foil.foil.x[0, :], foil.foil.x[1, :], force_fallback=True
    )
    assert nres is not None
    for key in ("cp_up", "cp_lo", "cf_up", "cf_lo", "Ch"):
        assert key in nres

    assert foil._apply_pure_neural_fallback(-15.0)
    assert foil.post.is_neural_result
    N = foil.foil.N
    for attr in ("cp", "cpi", "cf", "th", "ds", "ue", "uei", "Hk", "Ret", "sa"):
        arr = getattr(foil.post, attr)
        assert len(arr) == N
        assert np.all(np.isfinite(arr))
    assert np.all(foil.post.th > 0.0)
    assert np.all(foil.post.ds >= foil.post.th)
    assert np.all(foil.post.Hk >= 1.02 - 1e-12)
    assert abs(foil.post.ch) > 1e-4

    plot_path = tmp_path / "neural_fallback.png"
    foil.post.rfile = str(plot_path)
    plot_results(foil)
    assert plot_path.exists()

    json_path = tmp_path / "neural_fallback.json"
    foil.export_results(str(json_path))
    exported = json.loads(json_path.read_text())
    assert exported["globals"]["Cd"] > 0.0
    assert len(exported["distributions"]["Cp"]) >= N


def test_update_state_compressible_mach2_parity(make_foil):
    """update_state compressible Hk clamp must use exact Karman-Tsien Mach^2 rather than KTl*(u/Vinf)^2."""
    from swiftfoil.boundary_layer import _get_Hk_njit
    from swiftfoil.viscous import update_state

    foil = make_foil("0012", Re=1e6, Ma=0.60, alpha=0.001)
    foil.solve()
    assert foil.glob.conv

    j = foil.vsol.Is[1][len(foil.vsol.Is[1]) // 2]
    foil.glob.dU = np.zeros_like(foil.glob.U)
    foil.glob.dalpha = 0.0
    foil.glob.U[3, j] = 1.4 * foil.param.Vinf
    # At Ma=0.60, u/Vinf=1.4 -> exact M2~1.024 -> Hk~0.99 (<1.02), whereas buggy M2=0.218 -> Hk~1.30
    foil.glob.U[1, j] = 1.40 * foil.glob.U[0, j]
    orig_ds = float(foil.glob.U[1, j])

    update_state(foil)
    hk_after, _ = _get_Hk_njit(
        foil.glob.U[:, j], foil.param.Minf, foil.param.KTl, foil.param.Vinf, foil.param.H0, foil.param.gam
    )
    assert foil.glob.U[1, j] > orig_ds
    assert hk_after >= 1.02 - 1e-6


def test_neural_init_missing_engine_graceful_ibl_fallback(make_foil, monkeypatch, tmp_path):
    """Missing AeroMoE_Net engine must leave is_neural_domain=False without crashing pure IBL solves."""
    from swiftfoil import neural_init

    assert "is_neural_domain" in neural_init.__all__
    _, _, avail, _, _, _ = neural_init._load_aeromoe_engine([tmp_path])
    assert avail is False

    foil = make_foil("0012", Re=1e6, Ma=0.0, alpha=2.0)
    monkeypatch.setattr(neural_init, "_AEROMOE_AVAILABLE", False)
    assert neural_init.is_neural_domain(1e6, 0.0) is False
    assert (
        neural_init.run_neural_inference(
            2.0, 1e6, 0.0, 9.0, 1.0, 1.0, foil.foil.x[0, :], foil.foil.x[1, :], force_fallback=True
        )
        is None
    )
    foil.solve()
    assert foil.glob.conv and not foil.post.is_neural_result
    assert foil.post.solver_source == "IBL"


def test_build_neural_ue_vector_masks_pre_le_wraparound(make_foil):
    """_build_neural_ue_vector must preserve inviscid ue on pre-LE wraparound stations."""
    from swiftfoil.inviscid import build_wake, get_ueinv, identify_surfaces, solve_inviscid, stagpoint_find
    from swiftfoil.neural_init import _build_neural_ue_vector

    foil = make_foil("0012", Re=1e6, Ma=0.0, alpha=10.0)
    solve_inviscid(foil)
    foil.oper.viscous = True
    build_wake(foil)
    stagpoint_find(foil)
    identify_surfaces(foil)
    ueinv = get_ueinv(foil)

    Is_up = foil.vsol.Is[1]
    le_idx = int(np.argmin(foil.foil.x[0, Is_up]))
    assert le_idx > 0  # Stagnation sits on lower surface so Is[1] wraps past LE

    const_interp = [(lambda xs: np.full_like(xs, 3.0),) * 3, (lambda xs: np.full_like(xs, 3.0),) * 3]
    ue_nn = _build_neural_ue_vector(foil, const_interp, foil.foil.N + foil.wake.N, ueinv, 1.0)
    pre_le = Is_up[:le_idx]
    post_le = Is_up[le_idx:]
    assert np.allclose(ue_nn[pre_le], np.maximum(np.abs(ueinv[pre_le]), 1e-3))
    assert np.allclose(ue_nn[post_le], 3.0)


def test_aeromoe_discovery_import_path_file_and_missing_message(monkeypatch, tmp_path):
    """Discovery must support installed package import, AeroMoE_Net_path.txt, and clear --no-amn errors."""
    import sys
    import types
    from pathlib import Path
    from swiftfoil import cli, neural_init

    assert "is_aeromoe_available" in neural_init.__all__
    msg = neural_init.get_aeromoe_unavailable_message()
    assert "AeroMoE_Net" in msg and "AeroMoE_Net_path.txt" in msg and "--no-amn" in msg

    # 1. path_file pointing to real external AeroMoE_Net directory resolves cleanly
    path_cfg = tmp_path / "AeroMoE_Net_path.txt"
    if neural_init.is_aeromoe_available():
        path_cfg.write_text(f"# external checkout\n{neural_init.Neural_DIR}\n", encoding="utf-8")
        ndir, mdir, avail, mod, cst, pred = neural_init._load_aeromoe_engine(
            candidate_dirs=[], path_file=path_cfg, try_import=False
        )
        assert avail is True
        assert ndir.resolve() == neural_init.Neural_DIR.resolve()
        assert Path(mod.DEFAULT_MODELS_DIR).resolve() == mdir.resolve()
        assert cst is not None and pred is not None

    # 2. Mocked pip-installed package import takes priority when try_import=True
    fake_pkg = types.ModuleType("aeromoe_net")
    fake_super = types.ModuleType("AeroMoE_Net_super_engine_np")
    fake_models = tmp_path / "pkg_models"
    fake_models.mkdir()
    fake_super.__file__ = str(tmp_path / "AeroMoE_Net_super_engine_np.py")
    fake_super.DEFAULT_MODELS_DIR = str(fake_models)
    fake_super.CST_Engine = object
    fake_super.AeroMoE_NetSuperPredictorNP = object
    monkeypatch.setenv("AEROMOE_NET_DIR", "")
    monkeypatch.setattr(neural_init, "_ENV_NEURAL_DIR", "")
    monkeypatch.setitem(sys.modules, "aeromoe_net", fake_pkg)
    monkeypatch.setitem(sys.modules, "AeroMoE_Net_super_engine_np", fake_super)

    ndir_i, mdir_i, avail_i, _, _, _ = neural_init._load_aeromoe_engine(candidate_dirs=[], try_import=True)
    assert avail_i is True
    assert ndir_i.resolve() == tmp_path.resolve()
    assert mdir_i.resolve() == fake_models.resolve()

    # 3. CLI --full-amn reports missing AeroMoE_Net with --no-amn guidance
    monkeypatch.setattr(neural_init, "_AEROMOE_AVAILABLE", False)
    monkeypatch.setattr(neural_init, "AeroMoE_NetSuperPredictorNP", None)
    monkeypatch.setattr(sys, "argv", ["swiftfoil", "-n", "0012", "-a", "2.0", "-r", "1e6", "--full-amn"])
    with pytest.raises(SystemExit) as exc_info:
        cli.main()
    assert exc_info.value.code != 0


def test_aeromoe_models_dir_precedence_and_predictor_solve():
    """Engine must align MODELS_DIR with DEFAULT_MODELS_DIR and produce finite predictions."""
    from pathlib import Path
    from swiftfoil import neural_init

    if not neural_init.is_aeromoe_available():
        pytest.skip("AeroMoE_Net not available in environment")

    eng = neural_init._aeromoe_mod
    assert Path(eng.DEFAULT_MODELS_DIR).resolve() == neural_init.MODELS_DIR.resolve()

    predictor = neural_init._get_predictor()
    dna0 = eng.extract_airfoil_dna(naca="2412")
    r0 = predictor.solve(alpha=4.0, Re=1e6, Mach=0.0, dna=dna0)
    assert np.isfinite(float(r0["Cl"][0])) and np.isfinite(float(r0["Cd"][0]))
    assert float(r0["Cl"][0]) > 0.4 and float(r0["Cd"][0]) > 0.0

