"""Dead-volume (lag) correction of breakthrough curves.

The analyser does not see the bed outlet. It sees the outlet delayed and smeared
by the piping, sampling line and mass spectrometer:

    measured(t) = integral E(s) * outlet(t - s) ds

``E`` is the system response, the derivative of a step (blank) run. Shifting the
measured curve by one time (e.g. the blank's 1 % time) removes part of the delay
and none of the smearing. Here the outlet curve is found instead by fitting a
sharp front plus a slow tail which, after passing through E, reproduces the raw
data.

All times must be counted from the feed valve opening of the run they belong to.

A blank is only usable for runs made on the same analyser line and settings.
``Correction.blank_ok`` is False when the measured front is sharper than the
blank allows, which is physically impossible and means the blank is the wrong one.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares


_LOGISTIC_5_95 = 2 * np.log(19.0)     # 5-95 % width of a logistic, in units of its scale
MIN_WIDTH = 1.0                       # s; a fit pinned here means "sharper than resolvable"


# --------------------------------------------------------------------------- curve helpers
def isotonic(y) -> np.ndarray:
    """Least-squares non-decreasing fit, so noise cannot cause an early crossing."""
    vals: List[float] = []
    wts: List[int] = []
    for v in np.asarray(y, float):
        vals.append(float(v))
        wts.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            w = wts[-2] + wts[-1]
            m = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / w
            vals[-2:], wts[-2:] = [m], [w]
    return np.repeat(vals, wts)


def crossing_time(t, c_mono, level: float) -> float:
    """First time a non-decreasing curve reaches *level*; NaN if it never does."""
    i = int(np.argmax(c_mono >= level))
    if c_mono[i] < level:
        return float("nan")
    if i == 0:
        return float(t[0])
    return float(t[i - 1] + (level - c_mono[i - 1]) * (t[i] - t[i - 1]) / (c_mono[i] - c_mono[i - 1]))


def smooth(t, y, seconds: float = 3.0) -> np.ndarray:
    dt = float(np.median(np.diff(t)))
    return gaussian_filter1d(np.asarray(y, float), max(seconds / dt, 0.5))


def suggest_windows(t, y) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """(baseline, plateau) windows for a rising signal.

    The baseline sits just before the front, because the first samples can still
    hold gas from the previous run. The plateau ends before the feed is switched
    off, if that was recorded.
    """
    t = np.asarray(t, float)
    s = smooth(t, y)
    level = float(np.median(np.sort(s)[int(0.85 * len(s)):]))
    top = int(np.argmax(s >= 0.5 * (level + s.min())))
    low = s[:top + 1].min()
    below = np.nonzero(s[:top + 1] < low + 0.05 * (level - low))[0]
    front = t[below[-1]] if len(below) else t[0]
    end = t[np.nonzero(s >= low + 0.9 * (level - low))[0][-1]]
    if end < t[-1] - 5:                      # the signal falls again: stay clear of the edge
        end -= 6
    base = (max(t[0], front - 40), max(t[0] + 5, front - 15))
    return base, (max(front, end - max(20.0, 0.15 * (end - front))), end)


def normalise(t, y, baseline: Tuple[float, float], plateau: Tuple[float, float]) -> np.ndarray:
    """0-1 curve from average baseline and plateau; samples before the baseline
    window are set to 0 (they belong to the previous run)."""
    t, y = np.asarray(t, float), np.asarray(y, float)
    b = (t >= baseline[0]) & (t <= baseline[1])
    p = (t >= plateau[0]) & (t <= plateau[1])
    if b.sum() < 3 or p.sum() < 3:
        raise ValueError("The baseline and plateau windows each need at least 3 samples.")
    lo, hi = np.median(y[b]), np.median(y[p])
    if lo == hi:
        raise ValueError("Baseline and plateau are equal: there is no step in this signal.")
    c = (y - lo) / (hi - lo)
    c[t < baseline[0]] = 0.0
    return c


def suggest_purge_windows(t, he, before: float):
    """Windows for the helium pushed out of the bed at the start of a run.
    *before*: the front of the gas of interest. None if there is no clear rise."""
    t, he = np.asarray(t, float), np.asarray(he, float)
    k = t < before
    if k.sum() < 20:
        return None
    tt, s = t[k], smooth(t[k], he[k], 1.5)
    top = int(np.argmax(s))
    lo = float(np.median(s[:max(3, int(np.argmax(np.gradient(s[:top + 1]))) // 2)])) if top > 6 else s[0]
    if s[top] < 1.3 * lo:
        return None
    rise = tt[int(np.argmax(s > lo + 0.05 * (s[top] - lo)))]
    if rise - tt[0] < 5:
        return None
    return (float(tt[0]), float(max(tt[0] + 3, rise - 4))), (float(tt[top] - 4), float(tt[top] + 4))


def response_from_purge(t, he, baseline, plateau, dt: float = 0.5) -> "Response":
    """Response from the in-run helium step (same clock as the run)."""
    t = np.asarray(t, float)
    s = normalise(t, he, baseline, plateau)
    s[t < baseline[1]], s[t > plateau[1]] = 0.0, 1.0
    return response_from_step(t, s, dt)


@dataclass
class Response:
    """System response E on a uniform grid; ``h`` sums to 1."""
    dt: float
    h: np.ndarray

    @property
    def t(self) -> np.ndarray:
        return np.arange(len(self.h)) * self.dt

    @property
    def mean(self) -> float:
        return float((self.h * self.t).sum())

    @property
    def sd(self) -> float:
        return float(np.sqrt((self.h * (self.t - self.mean) ** 2).sum()))

    def apply(self, y: np.ndarray) -> np.ndarray:
        """What the analyser shows for outlet curve *y* (same dt, starts at 0)."""
        return np.convolve(y, self.h)[:len(y)]


def response_from_step(t, c, dt: float = 0.5, smooth_s: float = 2.0) -> Response:
    """E from a 0-1 step run (blank), time from valve opening."""
    t, c = np.asarray(t, float), np.asarray(c, float)
    g = np.arange(0.0, t[-1], dt)
    s = gaussian_filter1d(np.interp(g, t, c, left=0.0), smooth_s / dt)
    s = np.maximum.accumulate(np.clip(s, 0.0, 1.0))
    s[s < 0.002] = 0.0
    h = np.diff(s, prepend=0.0)
    if h.sum() < 0.9:
        raise ValueError("the blank does not reach its plateau")
    return Response(dt, h / h.sum())


def lag_rule(pressure_bar, flow_nl_min, mean_lag):
    """Fit mean lag = a + b * P/Q over several blanks: a is the constant analyser
    delay [s], b the swept piping volume [s per (bar min/L)]. Returns (a, b)."""
    x = np.asarray(pressure_bar, float) / np.asarray(flow_nl_min, float)
    if np.ptp(x) == 0:
        raise ValueError("need blanks at two or more values of P/Q")
    b, a = np.polyfit(x, np.asarray(mean_lag, float), 1)
    return float(a), float(b)


def outlet_model(t, centre, width, tail=0.0, tau=60.0):
    """Sharp front (logistic, 5-95 % *width*) with a fraction *tail* arriving
    slowly (time constant *tau*), as when the bed cools behind the front."""
    x = np.clip((t - centre) * _LOGISTIC_5_95 / width, -60, 60)
    return (1 - tail * np.exp(-np.maximum(t - centre, 0) / tau)) / (1 + np.exp(-x))


@dataclass
class Correction:
    t: np.ndarray
    measured: np.ndarray
    outlet: np.ndarray           # corrected curve: C/C0 at the bed outlet
    refit: np.ndarray            # outlet passed through E; should lie on measured
    front: float
    width: float
    rmse: float
    width_resolved: bool         # False: the bed front is sharper than the analyser can show
    blank_ok: bool
    tail: float = 0.0            # fraction arriving slowly behind the front, and its time constant
    tau: float = 60.0

    def time_at(self, level: float) -> float:
        return crossing_time(self.t, isotonic(self.outlet), level)

    @property
    def t_star(self) -> float:
        return float(np.trapezoid(1 - self.outlet, self.t))


def correct(t, c, response: Response, t_end: Optional[float] = None,
            max_rmse: float = 0.03) -> Correction:
    """Bed-outlet curve from a measured 0-1 curve, time from valve opening."""
    t, c = np.asarray(t, float), np.asarray(c, float)
    g = np.arange(0.0, t_end or t[-1], response.dt)
    y = np.interp(g, t, c, left=0.0)
    t50 = crossing_time(g, isotonic(y), 0.5)
    guess = float(np.clip(t50 - response.mean, 1.0, g[-1] - 1.0))
    best = None
    for w0 in (5.0, 30.0):
        r = least_squares(lambda p: response.apply(outlet_model(g, *p)) - y,
                          [guess, w0, 0.03, 60.0], x_scale=[10, 10, 0.1, 50],
                          bounds=([0, MIN_WIDTH, 0, 10], [g[-1], g[-1], 0.4, 300]))
        if best is None or r.cost < best.cost:
            best = r
    out = outlet_model(g, *best.x)
    rmse = float(np.sqrt(np.mean(best.fun ** 2)))
    return Correction(g, y, out, response.apply(out), float(best.x[0]), float(best.x[1]), rmse,
                      bool(best.x[1] > 0.3 * response.sd), rmse <= max_rmse,
                      float(best.x[2]), float(best.x[3]))


@dataclass
class FrontRange:
    """Bed fronts that explain the data about equally well."""
    t: np.ndarray
    low: np.ndarray              # lowest and highest C/C0 at each time, over accepted fronts
    high: np.ndarray
    middle: np.ndarray           # an accepted front of intermediate width, for drawing
    middle_refit: np.ndarray
    limit: float                 # largest RMSE accepted
    table: List[dict]            # one row per width tried
    widths: Tuple[float, float]
    fronts: Tuple[float, float]
    t_stars: Tuple[float, float]
    t5: Tuple[float, float]      # time at which the outlet reaches 5 %
    area5: Tuple[float, float]   # area above the curve up to that time
    middle_params: Tuple[float, float, float, float]   # front time, width, tail, tau of *middle*


# A front is accepted when its misfit is at most 25 % above the best one, or 0.002 above
# it for very clean data. This is a convention, not a statistical confidence interval:
# the misfit comes mostly from the blank not matching the run exactly, not from noise.
ACCEPT_FACTOR, ACCEPT_FLOOR = 1.25, 0.002


def front_range(res: Correction, response: Response) -> FrontRange:
    """Refit the front at a series of fixed widths and keep those that fit about as
    well as the best one."""
    limit = max(res.rmse * ACCEPT_FACTOR, res.rmse + ACCEPT_FLOOR)
    g, y = res.t, res.measured

    def at_width(w):
        r = least_squares(lambda p: response.apply(outlet_model(g, p[0], w, p[1], p[2])) - y,
                          [res.front, 0.03, 60.0], x_scale=[10, 0.1, 50],
                          bounds=([0, 0, 10], [g[-1], 0.4, 300]))
        return outlet_model(g, r.x[0], w, r.x[1], r.x[2]), float(r.x[0]), float(np.sqrt(np.mean(r.fun ** 2))), float(r.x[1]), float(r.x[2])

    fits = {res.width: (res.outlet, res.front, res.rmse, res.tail, res.tau)}
    steps = [1, 5, 10, 15, 20, 25, 30, 40, 50, 60, 80, 100, 130, 160, 200]
    for w in [s for s in steps if s < res.width - 0.5][::-1]:          # outwards from the best width
        fits[float(w)] = at_width(w)
        if fits[float(w)][2] > limit:
            break
    for w in [s for s in steps if s > res.width + 0.5]:
        fits[float(w)] = at_width(w)
        if fits[float(w)][2] > limit:
            break
    ok = sorted(w for w, f in fits.items() if f[2] <= limit)
    curves = np.array([fits[w][0] for w in ok])
    target = 0.5 * (ok[0] + ok[-1])
    mid_w = min(ok, key=lambda w: abs(w - target))
    mid = fits[mid_w][0]
    t_stars = [float(np.trapezoid(1 - c, g)) for c in curves]
    fronts = [fits[w][1] for w in ok]
    t5 = [crossing_time(g, isotonic(c), 0.05) for c in curves]
    area5 = [float(np.trapezoid((1 - c)[g <= tb], g[g <= tb])) for c, tb in zip(curves, t5)]
    table = [{"width": w, "front": fits[w][1], "rmse": fits[w][2], "accepted": w in ok} for w in sorted(fits)]
    return FrontRange(g, curves.min(0), curves.max(0), mid, response.apply(mid), limit, table,
                      (ok[0], ok[-1]), (min(fronts), max(fronts)), (min(t_stars), max(t_stars)),
                      (min(t5), max(t5)), (min(area5), max(area5)),
                      (fits[mid_w][1], mid_w, fits[mid_w][3], fits[mid_w][4]))


# --------------------------------------------------------------------------- simpler corrections
def point_by_point(t, c, t_lag, c_lag, levels=None) -> Tuple[np.ndarray, np.ndarray]:
    """(corrected time, C/C0): at each level, time of the run minus time of the lag
    curve. Limited to 1-99 %, because on the flat ends the time of a level is only
    noise. The corrected time can run backwards; that is a flaw of the method."""
    levels = np.arange(1, 100) / 100 if levels is None else np.asarray(levels, float)
    ci, li = isotonic(c), isotonic(c_lag)
    tt = np.array([crossing_time(np.asarray(t), ci, v) - crossing_time(np.asarray(t_lag), li, v) for v in levels])
    k = np.isfinite(tt)
    return tt[k], levels[k]


def runs_backwards(times) -> float:
    """Largest step back in time along a corrected curve, in seconds."""
    times = np.asarray(times, float)
    return float(np.max(np.maximum.accumulate(times) - times))


# --------------------------------------------------------------------------- capacity
def capacity(t_star_s: float, flow_sccm: float, fraction: float, mass_g: float,
             std_temp_k: float = 298.15, void_mmol: float = 0.0) -> float:
    """mmol/g of the gas held by the bed: fed until t*, minus gas in the voids.
    *std_temp_k* is the reference temperature of the flow controller."""
    if mass_g <= 0:
        raise ValueError("adsorbent mass must be positive")
    mmol_s = flow_sccm / 60e6 * 101325 / (8.314 * std_temp_k) * 1000 * fraction
    return (mmol_s * t_star_s - void_mmol) / mass_g


def void_gas_mmol(diameter_cm, length_cm, total_voidage, pressure_bar, temp_c, fraction) -> float:
    vol = np.pi / 4 * (diameter_cm / 100) ** 2 * length_cm / 100
    return float(pressure_bar * 1e5 * vol * total_voidage / (8.314 * (temp_c + 273.15)) * 1000 * fraction)
