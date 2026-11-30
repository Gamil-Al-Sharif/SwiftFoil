"""
==============================================================================
FILE: geometry.py
PROJECT: SwiftFoil / AeroForgeX
==============================================================================

Contains exact mathematical routines for geometry manipulation,
NACA profile generation, CST (Class Shape Transformation) parameterization,
Coordinate Auto-Healing, and Curvature-based Paneling (splines).
"""

import numpy as np
from scipy.interpolate import CubicSpline, interp1d,PchipInterpolator
from numba import njit
from .utils import cosd, sind, norm2, atan2
from typing import Tuple, List, Any,Dict

# =======================================,,Dict=====================================
# 1. CST (CLASS SHAPE TRANSFORMATION) MATH ENGINE 
# ============================================================================

@njit(cache=True, fastmath=True)
def _nCr(n: int, k: int) -> int:
    if k < 0 or k > n: return 0
    if k == 0 or k == n: return 1
    k, c = min(k, n - k), 1
    for i in range(k): c = c * (n - i) // (i + 1)
    return c

@njit(cache=True, fastmath=True)
def _cst_eval(w: np.ndarray, x: np.ndarray, n1: float, n2: float, dz: float) -> np.ndarray:
    c = (x**n1) * ((1.0 - x)**n2)
    n = len(w) - 1
    s = np.zeros_like(x)
    for i in range(len(w)):
        s += _nCr(n, i) * (x**i) * ((1.0 - x)**(n - i)) * w[i]
    return c * s + x * dz

def cst_points(M, wu: list, wl: list, dz_te: float = 0.0):
    M.geom.name = 'CST Airfoil'
    # Generate on a hyper-fine grid to capture exact geometry
    beta = np.linspace(0, np.pi, 500)
    x = 0.5 * (1.0 - np.cos(beta))
    yu = _cst_eval(np.array(wu, dtype=np.float64), x, 0.5, 1.0, dz_te/2.0)
    yl = _cst_eval(np.array(wl, dtype=np.float64), x, 0.5, 1.0, -dz_te/2.0)
    
    xs = np.concatenate((x[::-1], x[1:]))
    zs = np.concatenate((yl[::-1], yu[1:]))
    
    # Pass through the Universal Sanitizer to perfectly round the LE and blunt the TE
    X_raw = np.vstack((xs, zs))
    set_coords(M, X_raw)
    M.geom.name = 'CST Airfoil'


# ============================================================================
# 2. COORDINATE AUTO-HEALER & SINGULARITY BLUNTER
# ============================================================================

def validate_naca_code(naca_code: str) -> str:
    """Validate and normalize a NACA 4-digit or 5-digit designation string."""
    cleaned = str(naca_code or "").strip().upper()
    if cleaned.startswith("NACA"):
        cleaned = cleaned[4:].strip()
    if not cleaned.isdigit() or len(cleaned) not in (4, 5):
        raise ValueError("NACA code must be a 4- or 5-digit designation (e.g., 2412 or 23012).")
    if int(cleaned[-2:]) <= 0:
        raise ValueError("NACA thickness digits (last two digits) must be greater than 00.")
    if len(cleaned) == 4 and int(cleaned[0]) > 0 and int(cleaned[1]) == 0:
        raise ValueError("For cambered 4-digit NACA airfoils, the camber position digit must be 1-9.")
    if len(cleaned) == 5 and not (1 <= int(cleaned[1]) <= 5):
        raise ValueError("For 5-digit NACA airfoils, the second digit must be between 1 and 5.")
    return cleaned


def parse_coordinate_text(text: str):
    """Parse Selig, Lednicer, or MSES coordinate text into a (2, N) float array."""
    coords = []
    for line in str(text).splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split()
        # Accept strict 2-column (x, z) rows or pure 3-column (x, y, z) points;
        # ignore 4-float MSES domain box headers and text/arrow annotation lines.
        if len(parts) == 2 or len(parts) == 3:
            try:
                vals = [float(p) for p in parts]
            except ValueError:
                continue
            if all(np.isfinite(vals)):
                coords.append([vals[0], vals[1]])

    if len(coords) >= 5:
        n_up, n_lo = coords[0]
        if (
            n_up >= 5.0
            and n_lo >= 5.0
            and float(int(n_up)) == n_up
            and float(int(n_lo)) == n_lo
            and abs(len(coords) - 1 - (int(n_up) + int(n_lo))) <= 1
        ):
            coords = coords[1:]

    return np.array(coords, dtype=np.float64).T if len(coords) >= 3 else None


def set_coords(M, X: np.ndarray):
    """
    Preserves raw data to prevent Curvature Ringing (jagged Cp curves).
    Safely restructures formats, removes overlapping points, slices off fish-hooks,
    and applies a C1-continuous Smoothstep Trailing Edge Blunter to prevent Math crashes.
    """
    X = np.asarray(X, dtype=np.float64).copy()
    if X.ndim != 2 or min(X.shape) < 2 or max(X.shape) < 4:
        raise ValueError("Coordinate array must contain at least 4 valid (x, z) points.")
    if X.shape[0] > X.shape[1]:
        X = X.transpose()
    if X.shape[0] != 2:
        X = X[:2, :]
    if not np.all(np.isfinite(X)):
        raise ValueError("Coordinate array contains NaN or Inf values.")

    # 1. Normalize chord strictly to [0.0, 1.0]
    x_min, x_max = float(np.min(X[0, :])), float(np.max(X[0, :]))
    if x_max - x_min <= 1e-9:
        raise ValueError("Airfoil coordinates have zero chord length (x_max == x_min).")
    X[0, :] = (X[0, :] - x_min) / (x_max - x_min)
    X[1, :] = X[1, :] / (x_max - x_min)

    # 2. Split at LE (Handles genuine Lednicer jump vs Selig wraps cleanly)
    dx = np.diff(X[0, :])
    jumps = np.where(dx < -0.4)[0]

    use_jump_split = False
    if len(jumps) == 1:
        split = int(jumps[0]) + 1
        if split >= 4 and (X.shape[1] - split) >= 4:
            p1, p2 = X[:, :split], X[:, split:]
            if abs(p1[0, -1] - p1[0, 0]) > 0.3 and abs(p2[0, -1] - p2[0, 0]) > 0.3:
                use_jump_split = True
                part1, part2 = p1, p2

    if not use_jump_split:
        le_idx = int(np.argmin(X[0, :]))
        part1 = X[:, :le_idx + 1]
        part2 = X[:, le_idx:]

    # Force LE -> TE direction
    if part1[0, 0] > part1[0, -1]:
        part1 = np.fliplr(part1)
    if part2[0, 0] > part2[0, -1]:
        part2 = np.fliplr(part2)

    # 3. Clean and De-Hook Raw Data
    def clean_surface(p):
        x, y = p[0, :], p[1, :]
        xc, yc = [x[0]], [y[0]]
        max_x = x[0]
        for i in range(1, len(x)):
            dist = np.sqrt((x[i] - xc[-1])**2 + (y[i] - yc[-1])**2)
            if dist > 1e-5 and x[i] >= max_x - 1e-4:
                xc.append(x[i])
                yc.append(y[i])
                max_x = max(max_x, x[i])
        return np.array(xc), np.array(yc)

    x1, y1 = clean_surface(part1)
    x2, y2 = clean_surface(part2)
    if len(x1) < 2 or len(x2) < 2:
        raise ValueError("Degenerate airfoil geometry: each surface requires at least 2 distinct points.")

    # 4. Identify Top and Bottom mathematically
    if np.mean(y1) > np.mean(y2):
        xu, yu, xl, yl = x1, y1, x2, y2
    else:
        xu, yu, xl, yl = x2, y2, x1, y1

    # 5. Stagnation Singularity Blunter (Applied directly to RAW points)
    gap = yu[-1] - yl[-1]
    min_gap = 0.002

    if gap < min_gap:
        diff = (min_gap - gap) / 2.0
        for i in range(len(xu)):
            if xu[i] > 0.7:
                blend = (xu[i] - 0.7) / 0.3
                yu[i] += diff * (3.0 * blend**2 - 2.0 * blend**3)
        for i in range(len(xl)):
            if xl[i] > 0.7:
                blend = (xl[i] - 0.7) / 0.3
                yl[i] -= diff * (3.0 * blend**2 - 2.0 * blend**3)

    # 6. Assemble strictly Clockwise: TE_lower -> LE -> TE_upper
    x_final = np.concatenate((xl[::-1], xu[1:]))
    y_final = np.concatenate((yl[::-1], yu[1:]))

    # 7. Align Trailing Edge vertically (Satisfies strict Kutta Condition)
    te_x = max(x_final[0], x_final[-1])
    x_final[0] = te_x
    x_final[-1] = te_x

    M.geom.npoint = len(x_final)
    M.geom.xpoint = np.vstack((x_final, y_final))
    M.geom.chord = 1.0

# def set_coords(M, X: np.ndarray):
    # if X.shape[0] > X.shape[1]: X = X.transpose()
    # x_min, x_max = np.min(X[0, :]), np.max(X[0, :])
    # X[0, :] = (X[0, :] - x_min) / (x_max - x_min)
    # X[1, :] = X[1, :] / (x_max - x_min)

    # dx = np.diff(X[0, :])
    # jumps = np.where(dx < -0.4)[0]
    # if len(jumps) == 1:
        # split = jumps[0] + 1
        # part1, part2 = X[:, :split], X[:, split:]
    # else:
        # le_idx = np.argmin(X[0, :])
        # part1, part2 = X[:, :le_idx+1], X[:, le_idx:]

    # if part1[0, 0] > part1[0, -1]: part1 = np.fliplr(part1)
    # if part2[0, 0] > part2[0, -1]: part2 = np.fliplr(part2)

    # def clean_surface(p):
        # x, y = p[0, :], p[1, :]
        # xc, yc = [x[0]], [y[0]]
        # max_x = x[0]
        # for i in range(1, len(x)):
            # dist = np.sqrt((x[i] - xc[-1])**2 + (y[i] - yc[-1])**2)
            # if dist > 1e-5 and x[i] >= max_x - 1e-4:
                # xc.append(x[i]); yc.append(y[i]); max_x = max(max_x, x[i])
        # return np.array(xc), np.array(yc)

    # x1, y1 = clean_surface(part1)
    # x2, y2 = clean_surface(part2)
    # if np.mean(y1) > np.mean(y2): xu, yu, xl, yl = x1, y1, x2, y2
    # else: xu, yu, xl, yl = x2, y2, x1, y1

    # gap = yu[-1] - yl[-1]
    # min_gap = 0.002
    # if gap < min_gap:
        # diff = (min_gap - gap) / 2.0
        # for i in range(len(xu)):
            # if xu[i] > 0.7:
                # blend = (xu[i] - 0.7) / 0.3
                # yu[i] += diff * (3.0 * blend**2 - 2.0 * blend**3)
        # for i in range(len(xl)):
            # if xl[i] > 0.7:
                # blend = (xl[i] - 0.7) / 0.3
                # yl[i] -= diff * (3.0 * blend**2 - 2.0 * blend**3)

    # # Re-interpolate onto perfect cosine grid to destroy all jagged edges
    # beta = np.linspace(0, np.pi, 200)
    # x_clean = 0.5 * (1.0 - np.cos(beta))
    # yu_clean = PchipInterpolator(xu, yu, extrapolate=False)(x_clean)
    # yl_clean = PchipInterpolator(xl, yl, extrapolate=False)(x_clean)
    # yu_clean[np.isnan(yu_clean)] = 0.0
    # yl_clean[np.isnan(yl_clean)] = 0.0

    # x_final = np.concatenate((x_clean[::-1], x_clean[1:]))
    # y_final = np.concatenate((yl_clean[::-1], yu_clean[1:]))
    # te_x = max(x_final[0], x_final[-1])
    # x_final[0] = x_final[-1] = te_x
    # M.geom.npoint = len(x_final)
    # M.geom.xpoint = np.vstack((x_final, y_final))
    # M.geom.chord = 1.0


def naca_points(M, digits: str):
    digits = validate_naca_code(digits)
    M.geom.name = 'NACA ' + digits
    te = 1.5
    f = np.linspace(0, 1, 101)
    x = 1 - (te + 1) * f * (1 - f)**te - (1 - f)**(te + 1)
    t = 0.2969 * np.sqrt(x) - 0.126 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1015 * x**4
    t = t * (float(digits[-2:]) * 0.01) / 0.2
    c = np.zeros_like(x)
    
    if len(digits) == 4:
        m, p = float(digits[0]) * 0.01, float(digits[1]) * 0.1
        if m > 0:
            mask1 = x >= p
            c[mask1] = (m / (1 - p)**2) * ((1 - 2.0 * p) + 2.0 * p * x[mask1] - x[mask1]**2)
            mask2 = x < p
            if p > 0: c[mask2] = (m / p**2) * (2 * p * x[mask2] - x[mask2]**2)        
    elif len(digits) == 5:
        n = float(digits[1])
        mv = [0.058, 0.126, 0.2025, 0.29, 0.391]
        cv = [361.4, 51.64, 15.957, 6.643, 3.23]
        m, cc = mv[int(n)-1], cv[int(n)-1]
        mask1 = x <= m
        c[mask1] = (cc / 6.0) * (x[mask1]**3 - 3 * m * x[mask1]**2 + m**2 * (3 - m) * x[mask1])
        mask2 = x > m
        c[mask2] = (cc / 6.0) * m**3 * (1 - x[mask2])
        
    zu, zl = c + t, c - t 
    xs = np.concatenate((np.flip(x), x[1:]))
    zs = np.concatenate((np.flip(zl), zu[1:]))
    # Pass through Universal Sanitizer
    X_raw = np.vstack((xs, zs))
    set_coords(M, X_raw)
    M.geom.name = 'NACA ' + digits


# ============================================================================
# 3. SPLINES & CURVATURE-BASED PANELING
# ============================================================================

def mgeom_flap(M, xzhinge: np.ndarray, eta: float, blend_zone: float = 0.02):
    """
    Deploys a trailing edge flap at the specified hinge location.
    
    Aero-Smoothing Upgrade (C2-Continuous Quintic Smoothstep):
    Instead of a rigid mathematical slice (which causes singular velocity gradients,
    pressure spikes, and IBL Newton-Solver crashes), this uses a smooth blending 
    function over a defined hinge zone (+/- 2% chord by default).
    
    This preserves Cubic Spline continuity perfectly, allowing the adaptive mesher
    to cluster panels smoothly through the hinge without ringing.
    
    Args:
        M: SwiftFoil model instance.
        xzhinge: [x, z] coordinates of the flap hinge.
        eta: Deflection angle in degrees (positive = trailing edge down).
        blend_zone: +/- chord fraction to apply the smoothstep skin blending.
    """
    X = M.geom.xpoint.copy()
    N = X.shape[1]
    xh = xzhinge[0]
    
    # Rigid rotation matrix (positive eta = TE down)
    R = np.array([[cosd(eta), sind(eta)], 
                  [-sind(eta), cosd(eta)]])
                  
    if blend_zone <= 1e-5:
        # Legacy Rigid Flap (Fallback for sharp kinks if requested)
        If = np.nonzero(X[0, :] > xh)[0]
        for i in range(len(If)): 
            X[:, If[i]] = xzhinge + R @ (X[:, If[i]] - xzhinge)
        I_remove = If[X[0, If] < xh]
        I_keep = np.setdiff1d(np.arange(N), I_remove)
        X = X[:, I_keep]
    else:
        # High-Smoothness Aerodynamic Flap (C2 Quintic Blend)
        for i in range(N):
            x = X[0, i]
            
            p_orig = X[:, i]
            p_rot = xzhinge + R @ (p_orig - xzhinge)
            
            # 1. Ahead of the hinge zone: Unchanged
            if x <= xh - blend_zone:
                weight = 0.0
                
            # 2. Behind the hinge zone: Fully rotated
            elif x >= xh + blend_zone:
                weight = 1.0
                
            # 3. Inside the hinge blending zone: C2 Continuous Transition
            else:
                # Normalized local coordinate t in [0, 1] across the hinge zone
                t = (x - (xh - blend_zone)) / (2.0 * blend_zone)
                
                # Quintic Polynomial: 6t^5 - 15t^4 + 10t^3 
                # (Ensures 1st and 2nd derivatives mathematically equal 0 at boundaries)
                weight = t**3 * (t * (t * 6.0 - 15.0) + 10.0)
            
            # Linearly interpolate between the original and rotated coordinates
            # using the nonlinear smoothstep weight
            X[:, i] = (1.0 - weight) * p_orig + weight * p_rot

    # Commit smoothed geometry back to the engine
    M.geom.xpoint = X
    M.geom.npoint = M.geom.xpoint.shape[1] 
    
    # Trigger the Adaptive Mesher
    # Because our blend guarantees a continuous 2nd derivative (curvature kappa),
    # the existing `compute_curvature_weight` will automatically detect the flap 
    # and cluster dense panels exactly inside the blend zone!
    if M.foil.N > 0: 
        make_panels(M, M.foil.N - 1, None)
        
    M._clear_solution()

def mgeom_addcamber(M, xzcamb: np.ndarray):
    if xzcamb.shape[0] > xzcamb.shape[1]: xzcamb = np.transpose(xzcamb)  
    X = M.geom.xpoint
    dz = interp1d(xzcamb[0, :], xzcamb[1, :], kind='cubic')(X[0, :])
    X[1, :] += dz
    M.geom.xpoint = X
    M.geom.npoint = M.geom.xpoint.shape[1] 
    if M.foil.N > 0: make_panels(M, M.foil.N - 1, None)
    M._clear_solution()

def mgeom_derotate(M):
    X = M.geom.xpoint
    N = X.shape[1]
    xLE = X[:, np.argmin(X[0, :])]
    xTE = 0.5 * (X[:, 0] + X[:, N - 1])
    theta = atan2(xTE[1] - xLE[1], xTE[0] - xLE[0])
    R = np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]])
    for i in range(N): X[:, i] = xLE + R @ (X[:, i] - xLE)
    M.geom.xpoint = X
    M.geom.npoint = M.geom.xpoint.shape[1] 
    if M.foil.N > 0: make_panels(M, M.foil.N - 1, None)
    M._clear_solution()

def space_geom(dx0: float, L: float, Np: int) -> np.ndarray:
    assert Np > 1, 'Need at least two points for geometric spacing.'
    if Np == 2:
        return np.array([0.0, float(L)], dtype=np.float64)
    N = Np - 1
    d = L / max(dx0, 1e-12)
    a = N * (N - 1.0) * (N - 2.0) / 6.0
    b = N * (N - 1.0) / 2.0
    c = N - d
    if abs(a) < 1e-12:
        r = max(d - 1.0, 1e-6)
    else:
        disc = max(b * b - 4.0 * a * c, 0.0)
        r = 1 + (-b + np.sqrt(disc)) / (2 * a)
    for k in range(10):
        R_val = r**N - 1 - d * (r - 1)
        R_r = N * r**(N - 1) - d
        if abs(R_r) < 1e-15:
            break
        dr = -R_val / R_r
        if abs(dr) < 1e-6:
            break
        r += dr
    intervals = dx0 * r**(np.arange(N))
    return np.concatenate(([0.0], np.cumsum(intervals)))


def make_panels(M, npanel: int, stgt: np.ndarray = None):
    npanel = int(npanel)
    if npanel < 4:
        raise ValueError(f"Panel count must be at least 4 (got {npanel}).")
    M._clear_solution()
    M.foil.x, M.foil.s, M.foil.t = spline_curvature(M.geom.xpoint, npanel + 1, 2.0, 0.1, stgt)
    M.foil.N = M.foil.x.shape[1]


def TE_info(X: np.ndarray) -> Tuple[np.ndarray, float, float, float, float]:
    n1 = max(float(norm2(X[:, 0] - X[:, 1])), 1e-12)
    n2 = max(float(norm2(X[:, -1] - X[:, -2])), 1e-12)
    t1 = (X[:, 0] - X[:, 1]) / n1
    t2 = (X[:, -1] - X[:, -2]) / n2
    t = (t1 + t2) * 0.5
    nt = max(float(norm2(t)), 1e-12)
    t /= nt 
    
    s = X[:, -1] - X[:, 0] 
    n_s = norm2(s)
    
    if n_s < 1e-10:
        hTE, tcp, tdp = 0.0, 0.0, 0.0
    else:
        hTE = -s[0] * t[1] + s[1] * t[0]
        p = s / n_s
        tcp = abs(t[0] * p[1] - t[1] * p[0])
        tdp = np.dot(t, p)
        
    dtdx = t1[0] * t2[1] - t2[0] * t1[1] 
    return t, hTE, dtdx, tcp, tdp

def quadseg() -> Tuple[np.ndarray, np.ndarray]:
    x = np.array([0.046910077, 0.230765345, 0.5, 0.769234655, 0.953089923])
    w = np.array([0.118463443, 0.239314335, 0.284444444, 0.239314335, 0.118463443])
    return x, w

@njit(cache=True)
def _integrate_arc_length(S: np.ndarray, PPX_c: np.ndarray, PPY_c: np.ndarray, xq: np.ndarray, wq: np.ndarray) -> np.ndarray:
    N = len(S)
    Snew = np.zeros(N)
    Snew[0] = S[0]
    for i in range(N - 1):
        ds = S[i+1] - S[i]
        st = xq * ds
        px = PPX_c[:, i]
        py = PPY_c[:, i]
        xs = 3.0 * px[0] * st**2 + 2.0 * px[1] * st + px[2]
        ys = 3.0 * py[0] * st**2 + 2.0 * py[1] * st + py[2]
        Snew[i+1] = Snew[i] + np.sum(wq * np.sqrt(xs**2 + ys**2)) * ds
    return Snew

def spline2d(X: np.ndarray) -> dict:
    N = X.shape[1]; S = np.zeros(N)
    for i in range(1, N): S[i] = S[i-1] + norm2(X[:, i] - X[:, i-1])
    PPX, PPY = CubicSpline(S, X[0, :]), CubicSpline(S, X[1, :])
    xq, wq = quadseg()
    for _ in range(3):
        S = _integrate_arc_length(S, PPX.c, PPY.c, xq, wq)
        PPX, PPY = CubicSpline(S, X[0, :]), CubicSpline(S, X[1, :])
    return {'X': PPX, 'Y': PPY}

def splineval(PP: dict, S: np.ndarray) -> np.ndarray:
    return np.vstack((PP['X'](S), PP['Y'](S)))

def splinetan(PP: dict, S: np.ndarray) -> np.ndarray:
    DPX, DPY = PP['X'].derivative(), PP['Y'].derivative()
    return np.vstack((DPX(S), DPY(S)))

@njit(cache=True)
def _integrate_curvature(s: np.ndarray, PPX_c: np.ndarray, PPY_c: np.ndarray, xq: np.ndarray, wq: np.ndarray, xyfine: np.ndarray, xmin: float, xmax: float, Ufac: float, TEfac: float) -> np.ndarray:
    nfine = len(s)
    sk = np.zeros(nfine)
    for i in range(nfine - 1):
        ds = s[i+1] - s[i]
        st = xq * ds
        px = PPX_c[:, i]
        py = PPY_c[:, i]
        xss = 6.0 * px[0] * st + 2.0 * px[1]
        yss = 6.0 * py[0] * st + 2.0 * py[1]
        skint = 0.01 * Ufac + 0.5 * np.sum(wq * np.sqrt(xss**2 + yss**2)) * ds
        xx = (0.5 * (xyfine[0, i] + xyfine[0, i+1]) - xmin) / (xmax - xmin)
        sk[i+1] = sk[i] + skint + TEfac * 0.5 * np.exp(-100 * (1.0 - xx))
    return sk

def spline_curvature(Xin: np.ndarray, N: int, Ufac: float, TEfac: float, stgt: np.ndarray):
    xmin, xmax = np.min(Xin[0, :]), np.max(Xin[0, :])
    PP = spline2d(Xin)
    nfine = 501
    s = np.linspace(0, PP['X'].x[-1], nfine)
    xyfine = np.vstack((PP['X'](s), PP['Y'](s)))
    PPfine = spline2d(xyfine)
  
    if stgt is None:
        s = PPfine['X'].x  # <--- RESTORE THIS LINE
        xq, wq = quadseg()
        sk = _integrate_curvature(s, PPfine['X'].c, PPfine['Y'].c, xq, wq, xyfine, xmin, xmax, Ufac, TEfac)
        sk += 2.0 * np.sum(sk) / nfine
        s = interp1d(sk, s, kind='cubic')(np.linspace(np.min(sk), np.max(sk), N))
    else:
        s = stgt
        
    X = np.vstack((PPfine['X'](s), PPfine['Y'](s)))
    XS = np.vstack((PPfine['X'].derivative()(s), PPfine['Y'].derivative()(s)))
    return X, s, XS
    
def compute_curvature_weight(s: np.ndarray, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """
    Compute a refinement weight based on local curvature.
    Uses the cubic spline representation to evaluate curvature κ = |x'y'' - y'x''| / (x'^2 + y'^2)^(3/2).
    """
    PP = spline2d(np.vstack((X, Y)))
    xs = PP['X'].derivative()(s)
    ys = PP['Y'].derivative()(s)
    xss = PP['X'].derivative(2)(s)
    yss = PP['Y'].derivative(2)(s)
    
    num = np.abs(xs * yss - ys * xss)
    den = (xs**2 + ys**2)**1.5
    den[den < 1e-12] = 1e-12
    kappa = num / den
    
    w = kappa / (np.max(kappa) + 1e-12)
    w = 0.1 + 0.9 * w
    return w

def make_panels_adaptive(M, npanel: int, weights: np.ndarray = None):
    """
    Generates panels with density proportional to the weight function.
    Properly clusters points at the Leading Edge.
    """
    from scipy.interpolate import interp1d

    PP_orig = spline2d(M.geom.xpoint)
    s_fine = np.linspace(0, PP_orig['X'].x[-1], 1001)

    if weights is None:
        weights = compute_curvature_weight(s_fine, PP_orig['X'](s_fine), PP_orig['Y'](s_fine))
    else:
        s_current = M.foil.s if M.foil.N > 0 else np.linspace(0, PP_orig['X'].x[-1], len(weights))
        interp_w = interp1d(s_current, weights, kind='linear', fill_value='extrapolate')
        weights = interp_w(s_fine)

    weights = np.maximum(weights, 1e-6)

    # CRITICAL MATH FIX: Integrate weights directly to cluster nodes at high curvature
    cdf = np.cumsum(weights)
    cdf = (cdf - cdf[0]) / (cdf[-1] - cdf[0])  # normalized to [0,1]

    s_new = np.linspace(0, 1, npanel + 1)
    s_target = np.interp(s_new, cdf, s_fine)

    X_new = np.vstack((PP_orig['X'](s_target), PP_orig['Y'](s_target)))

    M._clear_solution()
    M.foil.x = X_new
    M.foil.s = s_target
    M.foil.t = np.vstack((PP_orig['X'].derivative()(s_target), PP_orig['Y'].derivative()(s_target)))
    M.foil.N = M.foil.x.shape[1]   
    
def analyze_geometry(M) -> Dict[str, float]:
    """
    Calculates exact sub-panel Maximum Thickness, Maximum Camber, and LE Radius.
    Fixed orientation logic guarantees correct positive thickness outputs.
    """
    X = M.geom.xpoint
    le_idx = np.argmin(X[0, :])
    
    path1_x, path1_y = X[0, :le_idx+1][::-1], X[1, :le_idx+1][::-1]
    path2_x, path2_y = X[0, le_idx:], X[1, le_idx:]
    
    # Orient surfaces strictly via Y-mean
    if np.mean(path1_y) > np.mean(path2_y):
        upper_x, upper_y = path1_x, path1_y
        lower_x, lower_y = path2_x, path2_y
    else:
        upper_x, upper_y = path2_x, path2_y
        lower_x, lower_y = path1_x, path1_y

    def _dedup_strict_x(xs_in: np.ndarray, ys_in: np.ndarray, pick_max: bool) -> Tuple[np.ndarray, np.ndarray]:
        out_x, out_y = [], []
        for xv, yv in zip(xs_in, ys_in):
            if not out_x or xv > out_x[-1] + 1e-12:
                out_x.append(float(xv))
                out_y.append(float(yv))
            elif (yv > out_y[-1]) if pick_max else (yv < out_y[-1]):
                out_y[-1] = float(yv)
        return np.array(out_x), np.array(out_y)

    upper_x, upper_y = _dedup_strict_x(upper_x, upper_y, pick_max=True)
    lower_x, lower_y = _dedup_strict_x(lower_x, lower_y, pick_max=False)

    # Linear interpolation prevents spline-induced thickness overshoots
    s_fine = np.linspace(0, 1, 5000)
    u_interp = interp1d(upper_x, upper_y, kind='linear', fill_value="extrapolate")
    l_interp = interp1d(lower_x, lower_y, kind='linear', fill_value="extrapolate")

    y_up_fine, y_lo_fine = u_interp(s_fine), l_interp(s_fine)
    thickness = y_up_fine - y_lo_fine
    camber = (y_up_fine + y_lo_fine) / 2.0

    t_max_idx, c_max_idx = np.argmax(thickness), np.argmax(np.abs(camber))
    t_max, x_t_max = thickness[t_max_idx], s_fine[t_max_idx]
    c_max, x_c_max = camber[c_max_idx], s_fine[c_max_idx]

    # PROFOIL Circle fit for Leading Edge Radius
    if 0 < le_idx < X.shape[1] - 1:
        x1, y1 = X[0, le_idx-1], X[1, le_idx-1]
        x2, y2 = X[0, le_idx],   X[1, le_idx]
        x3, y3 = X[0, le_idx+1], X[1, le_idx+1]

        D = 2 * (x1*(y2 - y3) + x2*(y3 - y1) + x3*(y1 - y2))
        if abs(D) > 1e-12:
            ux = ((x1**2 + y1**2)*(y2 - y3) + (x2**2 + y2**2)*(y3 - y1) + (x3**2 + y3**2)*(y1 - y2)) / D
            uy = ((x1**2 + y1**2)*(x3 - x2) + (x2**2 + y2**2)*(x1 - x3) + (x3**2 + y3**2)*(x2 - x1)) / D
            le_radius = np.sqrt((x1 - ux)**2 + (y1 - uy)**2)
        else:
            le_radius = 0.0
    else:
        le_radius = 0.0

    return {"t_max": t_max, "x_t_max": x_t_max, "c_max": c_max, "x_c_max": x_c_max, "le_radius": le_radius}
