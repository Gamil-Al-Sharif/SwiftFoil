"""
==============================================================================
FILE: __init__.py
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
    SwiftFoil: High-Performance Subsonic Airfoil Analysis
    Based on the mfoil tool by Krzysztof J. Fidkowski.
    Refactored for speed and modularity.
==============================================================================
"""
from .core import SwiftFoil
from .adjoint import compute_sensitivities

__version__ = "1.0.0"
__all__ = ["SwiftFoil", "compute_sensitivities"]