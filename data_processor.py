import pandas as pd
import numpy as np
import io
from scipy.optimize import curve_fit

def parse_dat_file(file_content):
    """Parses Pfeiffer Vacuum .dat file and extracts AMU columns."""
    if isinstance(file_content, bytes):
        content = file_content.decode('utf-8')
    else:
        content = file_content
    lines = content.splitlines()
    header_idx = -1
    for i, line in enumerate(lines):
        if line.startswith("Time Relative"):
            header_idx = i
            break
    if header_idx == -1:
        raise ValueError("Could not find data block header.")
    df = pd.read_csv(io.StringIO("\n".join(lines[header_idx:])), sep='\t')
    amu_columns = [col for col in df.columns if "_amu_" in col]
    return df, amu_columns

def normalize_by_range(df, col, start_t, end_t):
    """Calculates C0 as the average signal in [start_t, end_t] and normalizes."""
    # Column 0 is assume to be the time column
    time_col = df.columns[0]
    plateau_data = df[(df[time_col] >= start_t) & (df[time_col] <= end_t)][col]
    c0 = plateau_data.mean() if not plateau_data.empty else df[col].max()
    if c0 == 0: return df[col]
    return df[col] / c0

def apply_dead_volume_correction(df, time_col, shift_val=0.0):
    """Corrects time for dead volume using a direct user shift."""
    return df[time_col] - shift_val

# --- Fitting Models ---
def thomas_model(t, k_th, q0m_c0q):
    """Thomas Model: C/C0 = 1 / (1 + exp(a - b*t))"""
    return 1.0 / (1.0 + np.exp(q0m_c0q - k_th * t))

def yoon_nelson_model(t, k_yn, tau):
    """Yoon-Nelson Model: C/C0 = 1 / (1 + exp(k_yn * (tau - t)))"""
    return 1.0 / (1.0 + np.exp(k_yn * (tau - t)))

def logistic_model(t, L, k, t0, b):
    """4-Parameter Logistic Model: y = b + (L / (1 + exp(-k*(t-t0))))"""
    return b + (L / (1.0 + np.exp(-k * (t - t0))))

def logistic5_model(t, a, d, b, c, g):
    """5-Parameter Logistic Model: y = d + (a-d) / (1 + (t/c)**b)**g"""
    # Protect against zero/negative c and t
    c_safe = np.maximum(c, 1e-9)
    tc_ratio = np.maximum(t / c_safe, 1e-9)
    return d + (a - d) / (1.0 + tc_ratio**b)**g

def richards_model(t, k, b, m, nu):
    """Richards Model (Type 1): y = k / (1 + exp(-b*(t-m)))**(1/nu)"""
    return k / (1.0 + np.exp(-b * (t - m)))**(1.0 / nu)

def richardson_model(t, a, k, xc, d):
    """
    Richardson Breakthrough Equation:
    if d < 1: y = (a^(1-d) - exp(-k*(t-xc)))^(1/(1-d))
    if d > 1: y = (a^(1-d) + exp(-k*(t-xc)))^(1/(1-d))
    if d == 1: NaN
    """
    if np.abs(d - 1.0) < 1e-6:
        return np.full_like(t, np.nan)
        
    exponent = 1.0 / (1.0 - d)
    # Using float64 to prevent overflow/underflow issues in complex powers
    a_term = np.power(a, 1.0 - d, dtype=np.float64)
    exp_term = np.exp(-k * (t - xc), dtype=np.float64)
    
    if d < 1.0:
        base = a_term - exp_term
    else:
        base = a_term + exp_term
        
    # Standard protection for power operations
    base = np.maximum(base, 1e-15)
    return np.power(base, exponent)

# --- Capacity Calculations ---
def calculate_capacity(weight, flow_rate_sccm, time_s, pressure_pa=101325, temp_k=298.15):
    """Calculates breakthrough capacity in mmol/g using simple point method."""
    R = 8.314  # J/(mol·K)
    # Total molar flow (mol/s) = (SCCM * 1e-6 / 60) * (P / RT)
    # Note: SCCM is defined at 0C (273.15K) or 25C (298.15K) depending on standard.
    # User provided 298.15K as T, so we use that for molar volume conversion.
    molar_flow = (flow_rate_sccm * 1e-6 / 60.0) * (pressure_pa / (R * temp_k))
    mmol_adsorbed = molar_flow * time_s * 1000.0
    return mmol_adsorbed / weight if weight > 0 else 0

def calculate_saturation_cap(df, time_col, val_col, weight, flow_rate_sccm, pressure_pa=101325, temp_k=298.15):
    """Calculates saturation capacity in mmol/g using area above the curve integration."""
    if df.empty or weight <= 0:
        return 0, 0
    
    # Sort by time
    df_sorted = df.sort_values(by=time_col)

    # Area above the curve: integral of (1 - C/C0) dt
    # Filter for time >= 0 (corrected axis) to ignore dead volume/pre-experiment noise
    mask = df_sorted[time_col] >= 0
    t = df_sorted[time_col][mask].values
    y = df_sorted[val_col][mask].values 
    
    # Area above the curve: integral of (1 - C/C0) dt
    area = np.trapezoid(1.0 - y, t)
    
    R = 8.314
    # Molar flow based on total flow (per user requirements)
    total_molar_flow = (flow_rate_sccm * 1e-6 / 60.0) * (pressure_pa / (R * temp_k))
    
    saturation_mmol_g = (total_molar_flow * area * 1000.0) / weight
    return saturation_mmol_g, area

def calculate_area_until_bt(df, time_col, val_col, bt_time):
    """Calculates the integral of (1 - C/C0) dt from 0 to bt_time."""
    if df.empty:
        return 0
    df_sorted = df.sort_values(by=time_col)
    # Mask for data between 0 and breakthrough time (Corrected Axis)
    mask = (df_sorted[time_col] >= 0) & (df_sorted[time_col] <= bt_time)
    t = df_sorted[time_col][mask].values
    y = df_sorted[val_col][mask].values
    
    if len(t) < 2:
        return 0
        
    # Numerical integration
    area = np.trapezoid(1.0 - y, t)
    return area

def get_calc_constants():
    """Returns the constants used in the user capacity formula."""
    P = 101325  # Pa
    R = 8.314   # J/(mol·K)
    T = 298.15  # K
    # Molar density in mol/cm3
    molar_density = P / (1000000 * R * T)
    return P, R, T, molar_density

def calculate_bt_cap(area_s, flow_sccm, weight_g):
    """
    Implements the specialized capacity formula exactly:
    Capacity = (Area_min * Flow_sccm * Density_mol_cm3 * 1000) / Weight
    
    Note: No concentration factor is used, per user requirement.
    """
    if weight_g <= 0:
        return 0
    
    _, _, _, molar_density = get_calc_constants()
    
    # Area (converted to min) * Flow (cm3/min) * Density (mol/cm3) * 1000 (mmol/mol) / weight (g)
    area_min = area_s / 60.0
    capacity = (area_min * flow_sccm * molar_density * 1000.0) / weight_g
    return capacity

def apply_pbp_correction(t_primary, y_primary, t_lag, y_lag, correction_range=(None, None)):
    """
    Applies Point-by-Point (PBP) correction: t_corr = t_primary - t_lag(y_primary).
    t_primary, y_primary: arrays from the breakthrough curve.
    t_lag, y_lag: arrays from the lag/blank curve.
    correction_range: tuple (start_x, end_x) defining the time range in the primary file to correct.
    """
    # Ensure arrays are numpy
    t_primary = np.array(t_primary)
    y_primary = np.array(y_primary)
    t_lag = np.array(t_lag)
    y_lag = np.array(y_lag)

    # Sort lag data by y to use it as the 'x' for interpolation to find t
    idx = np.argsort(y_lag)
    y_lag_sorted = y_lag[idx]
    t_lag_sorted = t_lag[idx]
    
    # Interpolate: for each y in primary, find corresponding t in lag curve
    # np.interp(x_new, x_old, y_old) where x is y_lag and y is t_lag
    t_to_subtract = np.interp(y_primary, y_lag_sorted, t_lag_sorted, left=t_lag_sorted[0], right=t_lag_sorted[-1])
    
    t_corr = np.copy(t_primary)
    
    # Apply range mask
    mask = np.ones_like(t_primary, dtype=bool)
    if correction_range[0] is not None:
        mask &= (t_primary >= correction_range[0])
    if correction_range[1] is not None:
        mask &= (t_primary <= correction_range[1])
        
    t_corr[mask] = t_primary[mask] - t_to_subtract[mask]
    
    return t_corr

def fit_data(x, y, model_type='Polynomial', degree=2):
    """
    Fits data and returns (y_fit, report_dict, error_msg)
    report_dict contains coefficients and R2.
    """
    try:
        # Filter NaNs
        mask = ~np.isnan(x) & ~np.isnan(y)
        xf, yf = x[mask], y[mask]
        
        if model_type == 'Polynomial':
            coeffs = np.polyfit(xf, yf, degree)
            p = np.poly1d(coeffs)
            y_fit = p(x)
            r_sq = 1 - (np.sum((yf - p(xf))**2) / np.sum((yf - np.mean(yf))**2))
            eq = "y = " + " + ".join([f"({c:.3e})x^{degree-i}" for i, c in enumerate(coeffs)])
            report = {"Model": "Polynomial", "Equation": eq, "R2": r_sq, "Params": list(coeffs)}
            return y_fit, report, None
        
        elif model_type == 'Thomas':
            popt, _ = curve_fit(thomas_model, xf, yf, p0=[0.01, 10], maxfev=10000)
            y_fit = thomas_model(x, *popt)
            r_sq = 1 - (np.sum((yf - thomas_model(xf, *popt))**2) / np.sum((yf - np.mean(yf))**2))
            eq = f"C/C0 = 1 / (1 + exp({popt[1]:.4f} - {popt[0]:.4f} * t))"
            report = {"Model": "Thomas", "Equation": eq, "R2": r_sq, "k_Th": popt[0], "a": popt[1]}
            return y_fit, report, None
            
        elif model_type == 'Yoon-Nelson':
            popt, _ = curve_fit(yoon_nelson_model, xf, yf, p0=[0.01, xf.mean()], maxfev=10000)
            y_fit = yoon_nelson_model(x, *popt)
            r_sq = 1 - (np.sum((yf - yoon_nelson_model(xf, *popt))**2) / np.sum((yf - np.mean(yf))**2))
            eq = f"C/C0 = 1 / (1 + exp({popt[0]:.4f} * ({popt[1]:.2f} - t)))"
            report = {"Model": "Yoon-Nelson", "Equation": eq, "R2": r_sq, "k_YN": popt[0], "tau": popt[1]}
            return y_fit, report, None

        elif model_type == 'Logistic':
            # Starting guesses: L=max(y), k=1, t0=median(x), b=min(y)
            p0 = [yf.max(), 0.1, np.median(xf), yf.min()]
            popt, _ = curve_fit(logistic_model, xf, yf, p0=p0, maxfev=10000)
            y_fit = logistic_model(x, *popt)
            r_sq = 1 - (np.sum((yf - logistic_model(xf, *popt))**2) / np.sum((yf - np.mean(yf))**2))
            eq = f"y = {popt[3]:.3f} + ({popt[0]:.3f} / (1 + exp(-{popt[1]:.4f}*(t - {popt[2]:.2f}))))"
            report = {"Model": "Logistic", "Equation": eq, "R2": r_sq, "L": popt[0], "k": popt[1], "t0": popt[2], "b": popt[3]}
            return y_fit, report, None

        elif model_type == '5-Point Logistic':
            # a: min, d: max, b: slope, c: center, g: asymmetry
            # Guesses: a=min, d=max, b=1, c=median, g=1
            p0 = [yf.min(), yf.max(), 1.0, np.median(xf), 1.0]
            # Bounds to keep parameters physical
            bounds = ([-2, 0.5, 0.1, xf.min(), 0.1], [0.5, 2.0, 20.0, xf.max(), 10.0])
            popt, _ = curve_fit(logistic5_model, xf, yf, p0=p0, bounds=bounds, maxfev=10000)
            y_fit = logistic5_model(x, *popt)
            r_sq = 1 - (np.sum((yf - logistic5_model(xf, *popt))**2) / np.sum((yf - np.mean(yf))**2))
            eq = f"y = {popt[1]:.3f} + ({popt[0]:.3f} - {popt[1]:.3f}) / (1 + (t/{popt[3]:.1f})^{popt[2]:.2f})^{popt[4]:.2f}"
            report = {"Model": "5-Point Logistic", "Equation": eq, "R2": r_sq, "a": popt[0], "d": popt[1], "b": popt[2], "c": popt[3], "g": popt[4]}
            return y_fit, report, None

        elif model_type == 'Richards Type 1':
            # k: max, b: growth rate, m: inflection, nu: asymmetry
            p0 = [yf.max(), 0.1, np.median(xf), 1.0]
            bounds = ([0.5, 0.0001, xf.min(), 0.1], [2.0, 1.0, xf.max(), 20.0])
            popt, _ = curve_fit(richards_model, xf, yf, p0=p0, bounds=bounds, maxfev=10000)
            y_fit = richards_model(x, *popt)
            r_sq = 1 - (np.sum((yf - richards_model(xf, *popt))**2) / np.sum((yf - np.mean(yf))**2))
            eq = f"y = {popt[0]:.3f} / (1 + exp(-{popt[1]:.4f}*(t - {popt[2]:.1f})))^(1/{popt[3]:.2f})"
            report = {"Model": "Richards Type 1", "Equation": eq, "R2": r_sq, "k": popt[0], "b": popt[1], "m": popt[2], "nu": popt[3]}
            return y_fit, report, None

        elif model_type == 'Richardson':
            # a: asymptote/conc, k: growth, xc: center, d: model parameter
            # Guessing d=0.5 (for d < 1 case) or d=1.5
            p0 = [yf.max(), 0.1, np.median(xf), 0.5]
            # Richardson can be very sensitive to d around 1.0
            bounds = ([0.1, 1e-5, xf.min(), 0.01], [2.0, 1.0, xf.max(), 5.0])
            
            # Since d=1.0 is a singularity, we try to avoid it in bounds
            popt, _ = curve_fit(richardson_model, xf, yf, p0=p0, bounds=bounds, maxfev=10000)
            y_fit = richardson_model(x, *popt)
            r_sq = 1 - (np.sum((yf - richardson_model(xf, *popt))**2) / np.sum((yf - np.mean(yf))**2))
            
            op = '-' if popt[3] < 1.0 else '+'
            eq = f"y = ({popt[0]:.2f}^(1-{popt[3]:.2f}) {op} exp(-{popt[1]:.4f}*(t-{popt[2]:.1f})))^(1/(1-{popt[3]:.2f}))"
            report = {"Model": "Richardson", "Equation": eq, "R2": r_sq, "a": popt[0], "k": popt[1], "xc": popt[2], "d": popt[3]}
            return y_fit, report, None

    except Exception as e:
        return None, None, str(e)
    return None, None, "Unsupported model"
