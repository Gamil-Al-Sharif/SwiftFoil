"""
utils.py: Helper mathematical functions and utilities for SwiftFoil.
Features Numba Just-In-Time (JIT) compilation for extreme performance
on frequently called mathematical operations.
"""

import numpy as np
from numba import njit

def vprint(verb_setting: int, verb: int, *args):
    """
    Prints messages based on the requested verbosity level.
    
    Parameters
    ----------
    verb_setting : int
        The global verbosity level set by the user.
    verb : int
        The verbosity level required to trigger this specific print.
    *args : tuple
        Arguments to pass to the built-in print function.
    """
    if verb <= verb_setting:
        print(*args)

@njit(cache=True)
def sind(alpha: float) -> float:
    """Returns the sine of an angle given in degrees."""
    return np.sin(alpha * np.pi / 180.0)

@njit(cache=True)
def cosd(alpha: float) -> float:
    """Returns the cosine of an angle given in degrees."""
    return np.cos(alpha * np.pi / 180.0)

@njit(cache=True)
def norm2(x: np.ndarray) -> float:
    """Returns the L2 (Euclidean) norm of a vector."""
    return np.linalg.norm(x)

@njit(cache=True)
def atan2(y: float, x: float) -> float:
    """Returns the arc tangent of y/x (in radians), using the signs of the two to determine the quadrant."""
    return np.arctan2(y, x)