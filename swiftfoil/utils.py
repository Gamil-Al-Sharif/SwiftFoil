"""
==============================================================================
FILE: utils.py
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
    Helper mathematical functions and utilities for SwiftFoil.
    Features Numba Just-In-Time (JIT) compilation for extreme performance
    on frequently called mathematical operations.
==============================================================================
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


def generate_sweep_values(start: float, end: float, step: float, max_points: int = 2000) -> np.ndarray:
    """Generate a numerically stable inclusive sweep sequence shared by CLI and Web UI."""
    s_val, e_val, d_val = float(start), float(end), float(step)
    if not (np.isfinite(s_val) and np.isfinite(e_val) and np.isfinite(d_val)):
        raise ValueError("Sweep start, end, and step must be finite numbers.")
    if d_val == 0.0 or abs(e_val - s_val) < 1e-9:
        return np.array([round(s_val, 6)], dtype=np.float64)

    # Align step sign with travel direction to avoid empty or wrong-way sequences
    if (e_val - s_val) * d_val < 0.0:
        d_val = -d_val

    est_points = int(abs(e_val - s_val) / abs(d_val)) + 1
    if est_points > max_points:
        raise ValueError(f"Sweep produces {est_points} points (limit is {max_points}). Increase step size.")

    vals = np.arange(s_val, e_val + d_val * 0.0001, d_val, dtype=np.float64).tolist()
    if vals:
        if (d_val > 0.0 and vals[-1] < e_val - 1e-7) or (d_val < 0.0 and vals[-1] > e_val + 1e-7):
            vals.append(e_val)
    else:
        vals = [s_val]
    return np.round(vals, decimals=6)
