import numpy as np

def stratford_check(M):
    """
    Stratford's Separation Predictor (Early Warning Radar).
    Checks the inviscid pressure distribution for imminent massive separation
    on BOTH the upper and lower surfaces, correctly ignoring the stagnation region.
    """
    x = M.foil.x[0, :]
    cp = M.post.cp[:M.foil.N]
    
    ile = np.argmin(x)
    
    # 1. Find Stagnation Point (where Cp is maximum, theoretically 1.0)
    istag = np.argmax(cp)
    
    # XFOIL format: 0 to ile (Lower, TE to LE), ile to N-1 (Upper, LE to TE)
    # The flow branches at istag. 
    # Lower surface flow goes from istag towards 0
    # Upper surface flow goes from istag towards N-1
    
    if istag <= ile:
        # Stagnation is on the LOWER surface
        # Lower downstream: istag down to 0
        x_lower = x[:istag+1][::-1]
        cp_lower = cp[:istag+1][::-1]
        # Upper downstream: istag up to ile, then ile to N-1
        # Wait, from istag (lower) it goes to LE (ile) then along upper to TE (N-1)
        x_upper = np.concatenate((x[istag:ile+1], x[ile+1:]))
        cp_upper = np.concatenate((cp[istag:ile+1], cp[ile+1:]))
    else:
        # Stagnation is on the UPPER surface
        # Upper downstream: istag up to N-1
        x_upper = x[istag:]
        cp_upper = cp[istag:]
        # Lower downstream: istag down to ile, then ile down to 0
        x_lower = np.concatenate((x[ile:istag+1][::-1], x[:ile][::-1]))
        cp_lower = np.concatenate((cp[ile:istag+1][::-1], cp[:ile][::-1]))
        
    separation_flag = False
    sep_x = 1.0
    sep_side = ""
    
    def check_surface(x_surf, cp_surf, side_name):
        if len(cp_surf) < 3: return False, 1.0
        
        # Find suction peak (minimum Cp) DOWNSTREAM of stagnation point
        idx_m = np.argmin(cp_surf)
        if idx_m == len(cp_surf) - 1:
            return False, 1.0
            
        x_m = x_surf[idx_m]
        cp_m = cp_surf[idx_m]
        
        # Calculate separation parameter
        for i in range(idx_m + 1, len(x_surf)):
            dx = x_surf[i] - x_surf[i-1]
            if dx <= 0: continue
            
            dcp = cp_surf[i] - cp_surf[i-1]
            dcp_dx = dcp / dx
            
            cp_prime = (cp_surf[i] - cp_m) / (1.0 - cp_m)
            if cp_prime <= 0: continue
            
            dcp_prime_dx = dcp_dx / (1.0 - cp_m)
            if dcp_prime_dx <= 0: continue
            
            # Distance from stagnation point
            x_dist = np.abs(x_surf[i] - x_surf[0])  # x_surf[0] is the stagnation point!
            if x_dist <= 0: continue
            
            Re_x = M.oper.Re * x_dist
            if Re_x <= 0: continue
            
            S = cp_prime * np.sqrt(x_dist * dcp_prime_dx) * (max(1e-6, Re_x * 1e-6))**(-0.1)
            
            if S >= 0.39:
                return True, x_surf[i]
                
        return False, 1.0

    # Check Upper Surface
    sep_up, x_up = check_surface(x_upper, cp_upper, "Upper")
    if sep_up:
        separation_flag = True
        sep_x = x_up
        sep_side = "Upper"
        
    # Check Lower Surface
    sep_low, x_low = check_surface(x_lower, cp_lower, "Lower")
    if sep_low:
        if not separation_flag or x_low < sep_x:
            separation_flag = True
            sep_x = x_low
            sep_side = "Lower"
            
    if separation_flag and M.param.verb > 0:
        print(f"\033[93m[RADAR] Stratford Predictor: Imminent separation detected on {sep_side} surface at x/c = {sep_x:.3f}\033[0m")
        
    return separation_flag, sep_x
