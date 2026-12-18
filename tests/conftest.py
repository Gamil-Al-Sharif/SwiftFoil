"""
==============================================================================
FILE: conftest.py
PROJECT: SwiftFoil — High-Performance Coupled Aerodynamic Solver
DEVELOPER: Gamil Abdullah Al-Sharif & Yahya Abdullah Al-Wazer
DEPARTMENT: Mechanical Engineering, Sana'a, Yemen
CONTACT: mely104haja@gmail.com
==============================================================================
MIT License
Copyright (c) 2022-2026 Gamil Abdullah Al-Sharif & Yahya Abdullah Al-Wazir
==============================================================================
DESCRIPTION:
    Shared pytest fixtures for the SwiftFoil regression test suite.
==============================================================================
"""
from pathlib import Path
import pytest
from swiftfoil.core import SwiftFoil


REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session", autouse=True)
def warmup_numba_kernels():
    """Compile Numba kernels once per test session to keep individual tests fast."""
    foil = SwiftFoil(naca="8412", npanel=160)
    foil.setoper(alpha=0.001, Re=3e6, Ma=0.0, visc=True)
    foil.solve()
    assert foil.glob.conv


@pytest.fixture
def make_foil():
    """Return a clean SwiftFoil factory configured for viscous or inviscid testing."""

    def _make(
        naca: str = "8412",
        *,
        npanel: int = 160,
        Re: float = 3e6,
        Ma: float = 0.0,
        visc: bool = True,
        alpha: float = 0.001,
        cl: float | None = None,
    ) -> SwiftFoil:
        foil = SwiftFoil(naca=naca, npanel=npanel)
        if cl is not None:
            foil.setoper(alpha=alpha, cl=cl, Re=Re, Ma=Ma, visc=visc)
        else:
            foil.setoper(alpha=alpha, Re=Re, Ma=Ma, visc=visc)
        return foil

    return _make
