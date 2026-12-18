"""
SwiftFoil: High-Performance Subsonic Airfoil Analysis
Based on the mfoil tool by Krzysztof J. Fidkowski.
Refactored for speed and modularity.
"""

from .core import SwiftFoil
from .adjoint import compute_sensitivities

__version__ = "1.0.0"
__all__ = ["SwiftFoil", "compute_sensitivities"]