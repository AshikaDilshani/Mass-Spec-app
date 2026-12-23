"""Breakthrough curve lag correction: upload a run, choose the lag source, read the capacity.

    python -m streamlit run app.py
"""
import io

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import lag_correction as lc
from data_io import read_ms, sheets, valve_time
from data_processor import fit_data

INK, GREY, BLUE, ORANGE, AQUA, VIOLET = "#191919", "#8a8a8a", "#257de0", "#f47230", "#00a888", "#6a4ce2"
SHIFT, PBP, FIT = "Shifting", "Point by point (PBP)", "Lag model (estimated bed outlet)"
FILES = ["dat", "xlsx", "xlsm"]
BLANK, PURGE = "Blank run (tube or empty column)", "Helium at the start of this run"
MODELS = ["Logistic", "5-Point Logistic", "Richards Type 1", "Richardson", "Thomas", "Yoon-Nelson", "Polynomial"]

st.set_page_config(page_title="Breakthrough lag correction", page_icon="📈", layout="wide")


# --------------------------------------------------------------------------- helpers
@st.cache_data(show_spinner=False)
def load(name, raw, sheet):
    return read_ms(name, raw, sheet)


@st.cache_data(show_spinner="Fitting the bed outlet curve…")
def run_correction(t, c, rt, rc, is_purge, t_end):
    e = lc.response_from_step(np.array(rt), np.array(rc))
    r = lc.correct(np.array(t), np.array(c), e, t_end=t_end)
    return e, r, lc.front_range(r, e)


def chart(title_x="Time (s)", title_y="C/C0", height=440, **kw):
    f = go.Figure()
    f.update_layout(template="plotly_white", height=height, hovermode="x unified", margin=dict(t=30, b=10),
                    legend=dict(orientation="h", y=1.08, x=0), xaxis_title=title_x, yaxis_title=title_y, **kw)
    return f


def line(f, x, y, name, color, dash=None, width=2):
    f.add_trace(go.Scatter(x=x, y=y, name=name, mode="lines", line=dict(color=color, dash=dash, width=width),
                           hovertemplate="%{y:.3f}"))


def span(pair, digits=0):
    """'83–102', or one number when both ends round to the same value."""
    a, b = (f"{v:.{digits}f}" for v in pair)
    return a if a == b else f"{a}–{b}"


def width_text(pair):
    """The lower end is the smallest width the fit allows, so it is not a finding."""
    return f"up to {pair[1]:.0f}" if pair[0] <= lc.MIN_WIDTH + 0.5 else span(pair)


def levels(t, y, b, p):
    """Average raw signal in the baseline and plateau windows."""
    t, y = np.asarray(t), np.asarray(y)
    return tuple(float(np.median(y[(t >= w[0]) & (t <= w[1])])) for w in (b, p))


def pick(where, label, key):
    """File, sheet and valve inputs for one run -> (table, signals, clock, id) or None."""
    up = where.file_uploader(label, type=FILES, key=key)
    if up is None:
        return None
    raw = up.getvalue()
    names = sheets(up.name, raw)
    sheet = where.selectbox("Sheet", names, key=f"{key}_sheet") if len(names) > 1 else (names[0] if names else None)
    df, sig, clock = load(up.name, raw, sheet)
    return df, sig, clock, f"{up.name}|{len(raw)}|{sheet}", up.name


def valve_input(where, key, run):
    """Valve opening, from the PSA log when there is one, otherwise typed in."""
    _, _, clock, rid, _ = run
    log = where.file_uploader("PSA pressure log (.csv, optional)", type=["csv"], key=f"{key}_psa",
                              help="Used to find the moment the feed valve opened.")
    found = None
    if log is not None:
        if clock is None:
            where.warning("This run has no clock time, so the log cannot be matched to it.")
        else:
            found = valve_time(log.getvalue(), clock)
            if found is None:
                where.warning("No valve opening found near the start of this run. Is it the right log?")
            else:
                where.success(f"Valve opened {found:.0f} s after the MS started.")
    return where.number_input("Feed valve opened at (s after MS start)", value=float(found or 0.0), step=1.0,
                              key=f"{key}_valve|{rid}|{found}"), found is not None


def short(signal):
    """'16_amu_(Methane_/_CH4)' -> 'CH4'."""
    return signal.split("_/_")[-1].rstrip(")") if "_/_" in signal else signal


def index_of(signals, *words):
    for w in words:
        for i, s in enumerate(signals):
            if w.lower() in s.lower():
                return i
    return 0


def windows(where, t, y, key):
    """Baseline and plateau sliders with suggested positions."""
    b, p = lc.suggest_windows(t, y)
    lo, hi = float(t[0]), float(t[-1])
    b = where.slider("Baseline: just before the front (s)", lo, hi, b, key=f"{key}_b")
    p = where.slider("Plateau: feed level reached (s)", lo, hi, p, key=f"{key}_p")
    return b, p


def shade(f, b, p):
    f.add_vrect(*b, fillcolor=GREY, opacity=.15, line_width=0, annotation_text="baseline", annotation_position="top left")
    f.add_vrect(*p, fillcolor=BLUE, opacity=.10, line_width=0, annotation_text="plateau", annotation_position="top left")


# --------------------------------------------------------------------------- page
st.title("Breakthrough lag correction")
side = st.sidebar
side.header("1. Bed run")
bed = None
try:
    bed = pick(side, "MS file of the breakthrough run", "bed")
except Exception as exc:  # noqa: BLE001 - shown to the user
    side.error(f"Could not read this file: {exc}")
if bed is None:
    st.info("Upload the MS file of a breakthrough run in the sidebar to start (.dat or .xlsx).")
    st.markdown("""
**What you need**
1. The breakthrough run, uncorrected.
2. A lag source: a blank run on the *same* setup, pressure and flow, or a run whose bed was filled with helium.
3. If you have them, the PSA pressure logs. They give the moment the feed valve opened.
4. For capacity: flow, feed fraction and adsorbent mass.
""")
    st.stop()

df, signals, _, bed_id, bed_name = bed
gas = side.selectbox("Gas", signals, index=index_of(signals, "16_amu", "ch4", "44_amu", "co2"), format_func=lambda s: s.replace("_", " "),
                    key=f"gas|{bed_id}")

side.header("2. Lag source")
mode = side.radio("Where the lag comes from", [BLANK, PURGE], label_visibility="collapsed")
blank = None
bed_valve = 0.0
if mode == BLANK:
    try:
        bed_valve, _ = valve_input(side, "bed", bed)
        side.divider()
        blank = pick(side, "MS file of the blank run", "blank")
        if blank:
            blank_valve, _ = valve_input(side, "blank", blank)
            words = [gas] + ([w for w in ("CH4", "H2", "CO2", "N2") if w.lower() in gas.lower()][:1])
            blank_gas = side.selectbox("Gas in the blank", blank[1], index=index_of(blank[1], *words),
                                       key=f"bgas|{blank[3]}|{gas}")
    except Exception as exc:  # noqa: BLE001
        blank = None
        side.error(f"Could not read this file: {exc}")

t_raw, y_raw = df["time_s"].to_numpy(), df[gas].to_numpy()
tab_data, tab_lag, tab_final, tab_cap, tab_calc, tab_fit, tab_out = st.tabs(
    ["Data", "Lag correction", "Final curves", "Capacity", "Calculations", "Curve models", "Export"])

# ---- Data
with tab_data:
    st.subheader("Bed run")
    b_win, p_win = windows(st, t_raw, y_raw, f"bed|{bed_id}|{gas}")
    f = chart("Time from MS start (s)", "MS signal (A)")
    line(f, t_raw, y_raw, gas, BLUE)
    f.update_traces(hovertemplate="%{y:.3e}")
    shade(f, b_win, p_win)
    st.plotly_chart(f, width="stretch", key="bed_raw")
    try:
        c_raw = lc.normalise(t_raw, y_raw, b_win, p_win)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
    overshoot = float(np.percentile(lc.smooth(t_raw, c_raw)[t_raw <= p_win[1]], 99.5)) > 1.08
    k = (t_raw <= p_win[1]) & (t_raw >= bed_valve)
    t_bed, c_bed = t_raw[k] - bed_valve, c_raw[k]

    step = lag_levels = None
    bed_levels = levels(t_raw, y_raw, b_win, p_win)
    if mode == BLANK and blank:
        st.subheader("Blank run")
        tb, yb = blank[0]["time_s"].to_numpy(), blank[0][blank_gas].to_numpy()
        bb, bp = windows(st, tb, yb, f"blank|{blank[3]}|{blank_gas}")
        f = chart("Time from MS start (s)", "MS signal (A)", 340)
        line(f, tb, yb, blank_gas, ORANGE)
        f.update_traces(hovertemplate="%{y:.3e}")
        shade(f, bb, bp)
        st.plotly_chart(f, width="stretch", key="blank_raw")
        try:
            cb = lc.normalise(tb, yb, bb, bp)
            kb = (tb <= bp[1]) & (tb >= blank_valve)
            step, lag_levels = (tb[kb] - blank_valve, cb[kb]), levels(tb, yb, bb, bp)
        except ValueError as exc:
            st.error(str(exc))
    elif mode == PURGE:
        st.subheader("Helium pushed out of the bed")
        he_i = next((s for s in signals if "4_amu_(he" in s.lower() or s.lower().startswith("he")), None)
        front5 = lc.crossing_time(t_raw, lc.isotonic(c_raw), .05)
        guess = lc.suggest_purge_windows(t_raw, df[he_i].to_numpy(), front5 - 5) if he_i else None
        if guess is None:
            st.error("This run shows no clear helium step before the front, so it cannot supply its own lag. "
                     "Use a blank run instead.")
        else:
            th, yh = t_raw, df[he_i].to_numpy()
            lo, hi = float(th[0]), float(front5)
            hb = st.slider("Helium before the step (s)", lo, hi, guess[0], key=f"heb|{bed_id}")
            hp = st.slider("Helium after the step, before other gases dilute it (s)", lo, hi, guess[1], key=f"hep|{bed_id}")
            f = chart("Time from MS start (s)", "MS signal (A)", 340)
            line(f, th[th <= front5], yh[th <= front5], he_i, ORANGE)
            f.update_traces(hovertemplate="%{y:.3e}")
            shade(f, hb, hp)
            st.plotly_chart(f, width="stretch", key="he_raw")
            try:
                s = lc.normalise(th, yh, hb, hp)
                s[th < hb[1]], s[th > hp[1]] = 0.0, 1.0
                step, lag_levels = (th, s), levels(th, yh, hb, hp)
            except ValueError as exc:
                st.error(str(exc))

# ---- Lag correction
res = resp = rng = None
usable = False
with tab_lag:
    if overshoot:
        st.warning(f"{gas} rises above its feed level (roll-up). This correction is for the most strongly adsorbed "
                   "gas, which rises once to a plateau. Choose that gas in the sidebar.")
    elif step is None:
        st.info("Add a lag source in the sidebar to see the correction.")
    else:
        try:
            resp, res, rng = run_correction(tuple(t_bed), tuple(c_bed), tuple(step[0]), tuple(step[1]),
                                       mode == PURGE, float(t_bed[-1]))
        except ValueError as exc:
            st.error(f"The correction could not be made: {exc}")
    if res is not None:
        usable = res.blank_ok
        if not usable:
            st.error(f"**This lag source does not fit this run.** Even the best bed curve misses the data by "
                     f"{res.rmse:.3f} (limit 0.030). The usual cause is a blank recorded on a different sampling line: "
                     "a front cannot look sharper than the blank. Do not use the numbers below.")
        m = st.columns(4)
        m[0].metric("Corrected breakthrough", f"{res.front:.0f} s")
        m[1].metric("Average lag", f"{resp.mean:.0f} s")
        m[2].metric("Possible front width", f"{width_text(rng.widths)} s", help="5–95% widths that fit the data about equally well.")
        m[3].metric("Fit error (RMSE)", f"{res.rmse:.4f}")
        f = chart("Time from MS start (s)" if mode == PURGE else "Time from valve opening (s)")
        line(f, res.t, res.measured, "measured", BLUE)
        f.add_trace(go.Scatter(x=rng.t, y=rng.low, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
        f.add_trace(go.Scatter(x=rng.t, y=rng.high, mode="lines", line=dict(width=0), fill="tonexty",
                               fillcolor="rgba(244,114,48,0.30)", name="estimated bed outlet: possible range", hoverinfo="skip"))
        line(f, rng.t, rng.middle, "estimated: middle of the range", ORANGE, width=2)
        line(f, rng.t, rng.middle_refit, "check: middle + lag", INK, "dash", 1.5)
        st.plotly_chart(f, width="stretch", key="corr",
                        alt=f"Measured curve and estimated bed outlet, front at {res.front:.0f} s, width {width_text(rng.widths)} s")
        st.caption("Blue is measured. Orange is calculated, not measured: every front inside the shaded range explains the "
                   "data about equally well. The dashed line should lie on the blue one. See the Calculations tab.")
        if usable and not res.width_resolved:
            st.info(f"The lag smears the curve far more than the bed does, so the slope of the bed front cannot be measured "
                    f"here. It is probably {rng.widths[1]:.0f} s wide or less. Use the result for breakthrough time and "
                    "capacity, not for fitting mass transfer coefficients.")
        if mode == PURGE:
            st.info("The helium lag includes any wait before gas starts to flow out of the bed, "
                    "so the true breakthrough can be later than shown (about 10 s in a typical run).")
        elif bed_valve == 0 or blank_valve == 0:
            st.warning("A valve time is 0 s. If the valve opened after the MS started, enter that time in the sidebar: "
                       "any error goes straight into the breakthrough time.")

        with st.expander("Lag source curve"):
            f = chart("Time (s)", "Fraction of the step", 320)
            line(f, step[0], step[1], "lag source", ORANGE)
            st.plotly_chart(f, width="stretch", key="step")

# ---- Final curves
with tab_final:
    if res is None:
        st.info("Make the lag correction first.")
    else:
        if not usable:
            st.error("The lag source does not fit this run, so none of these corrections can be trusted.")
        src_iso = lc.isotonic(step[1])
        lag_1 = lc.crossing_time(step[0], src_iso, .01)
        a, b = st.columns([2, 1])
        show = a.pills("Curves to show", ["Measured", SHIFT, PBP, FIT], selection_mode="multi",
                       default=["Measured", SHIFT, PBP, FIT])
        by = b.selectbox("Shift by", ["1% time of the lag curve", "Average lag", "My own value"])
        if by == "My own value":
            shift = b.number_input("Shift (s)", value=round(resp.mean, 1), step=1.0)
        else:
            shift = lag_1 if by.startswith("1%") else resp.mean
        t_shift = res.t - shift
        t_pbp, c_pbp = lc.point_by_point(res.t, res.measured, step[0], step[1])

        f = chart("Corrected time (s)")
        if "Measured" in show:
            line(f, res.t, res.measured, "measured", BLUE, "dot", 1.5)
        if SHIFT in show:
            k = t_shift >= 0
            line(f, t_shift[k], res.measured[k], f"shifted by {shift:.1f} s", VIOLET, "dash")
        if PBP in show:
            line(f, t_pbp, c_pbp, "point by point", AQUA, "dashdot", 2.5)
        if FIT in show:
            f.add_trace(go.Scatter(x=rng.t, y=rng.low, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
            f.add_trace(go.Scatter(x=rng.t, y=rng.high, mode="lines", line=dict(width=0), fill="tonexty",
                                   fillcolor="rgba(244,114,48,0.25)", name="lag model: possible range", hoverinfo="skip"))
            line(f, rng.t, rng.middle, "lag model", ORANGE, width=2.5)
        f.update_layout(hovermode="closest")
        st.plotly_chart(f, width="stretch", key="final", alt="Measured curve and the corrected curves from the chosen methods")

        def row(name, t, c, mean):
            v = [lc.crossing_time(np.asarray(t), lc.isotonic(c), q) for q in (.05, .5, .95)]
            return {"Method": name, "5% (s)": v[0], "50% (s)": v[1], "95% (s)": v[2], "Average time t* (s)": mean}

        at_level = dict(zip(np.round(c_pbp, 2), t_pbp))
        mean_run = float(np.trapezoid(1 - res.measured, res.t))
        table = pd.DataFrame([
            row("Measured", res.t, res.measured, mean_run),
            row(f"Shifted by {shift:.1f} s", t_shift, res.measured, mean_run - shift),
            {"Method": "Point by point", "5% (s)": at_level.get(.05), "50% (s)": at_level.get(.5),
             "95% (s)": at_level.get(.95), "Average time t* (s)": mean_run - resp.mean},
            row("Lag model, middle of range", rng.t, rng.middle, float(np.trapezoid(1 - rng.middle, rng.t)))]).round(1)
        st.dataframe(table, hide_index=True, width="content")
        back = lc.runs_backwards(t_pbp)
        if back > 1 and PBP in show:
            st.warning(f"The point-by-point curve runs backwards in time by up to {back:.0f} s, which no real curve can do. "
                       "It happens when the bed run and the lag curve have nearly the same shape.")
        st.markdown("""
- **Shifting** moves the measured curve by one time. The smearing stays, so the curve looks wider than the real one.
- **Point by point** subtracts, at each C/C0, the time the lag curve needs to reach the same C/C0.
- **Lag model** calculates the bed outlet that gives the measured curve after the lag. It is an estimate, not measured points.
""")

# ---- Capacity
cap = None
with tab_cap:
    if res is None:
        st.info("Make the lag correction first.")
    elif not usable:
        st.error("No capacity is shown because the lag source does not fit this run.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        mass = c1.number_input("Adsorbent mass (g)", min_value=0.0, value=None, format="%.3f", placeholder="required")
        flow = c2.number_input("Total feed flow (sccm)", min_value=0.0, value=None, placeholder="required")
        frac = c3.number_input(f"Feed fraction of {short(gas)}", min_value=0.0,
                               max_value=1.0, value=None, format="%.3f", placeholder="required, e.g. 0.80",
                               help="Mole fraction in the total feed, including any helium.")
        std = c4.selectbox("Flow controller standard", ["25 °C", "0 °C"],
                           help="Reference temperature of sccm for your controller. 0 °C gives 9% more gas.")
        void = 0.0
        if st.checkbox("Subtract the gas held in the bed voids"):
            v = st.columns(5)
            args = [v[0].number_input("Bed diameter (cm)", value=2.5), v[1].number_input("Bed length (cm)", value=28.0),
                    v[2].number_input("Total voidage", value=0.58, max_value=1.0,
                                      help="Between particles + pores: Ei + (1 − Ei)·Ep"),
                    v[3].number_input("Pressure (bar abs)", value=3.0), v[4].number_input("Temperature (°C)", value=30.0)]
            void = lc.void_gas_mmol(*args, frac or 0.0)
        if mass and flow and frac:
            k25 = 298.15 if std.startswith("25") else 273.15
            q = lambda s: lc.capacity(s, flow, frac, mass, k25, void)  # noqa: E731
            cap = {"Breakthrough capacity (5%), mmol/g": span([q(s) for s in rng.area5], 2),
                   "Saturation capacity, mmol/g": f"{q(res.t_star):.2f}"}
            a, b = st.columns(2)
            a.metric("Breakthrough capacity (at 5%)", f"{list(cap.values())[0]} mmol/g",
                     help="A range, because it depends on the slope of the front.")
            b.metric("Saturation capacity", f"{list(cap.values())[1]} mmol/g")
            st.caption(f"Gas fed until t* = {res.t_star:.1f} s, divided by the mass"
                       + (f", minus {void:.1f} mmol in the voids." if void else ". Gas in the voids is still included."))
        else:
            st.info("Enter mass, flow and feed fraction to get the capacity.")

# ---- Calculations
with tab_calc:
    if res is None:
        st.info("Make the lag correction first.")
    else:
        if not usable:
            st.error("The lag source does not fit this run. These numbers are shown only to explain why.")
        src = "blank" if mode == BLANK else "helium"
        lag_iso = lc.isotonic(step[1])
        l5, l95 = (lc.crossing_time(step[0], lag_iso, v) for v in (.05, .95))
        mean_bed = float(np.trapezoid(1 - res.measured, res.t))

        st.subheader("1. Signal to C/C0")
        st.latex(r"\frac{C}{C_0}=\frac{S-S_{baseline}}{S_{plateau}-S_{baseline}}")
        st.dataframe(pd.DataFrame({"Curve": ["Bed run", f"Lag source ({src})"],
                                   "Baseline signal (A)": [f"{v[0]:.3e}" for v in (bed_levels, lag_levels)],
                                   "Plateau signal (A)": [f"{v[1]:.3e}" for v in (bed_levels, lag_levels)]}),
                     hide_index=True, width="content")
        st.caption("Each level is the median signal in the window chosen in the Data tab.")

        st.subheader(f"2. How much the lag smears: {l95 - l5:.0f} s")
        st.markdown(f"Read two times from the {src} curve: when it reaches 5% and when it reaches 95%.")
        st.latex(rf"t_{{95\%}}-t_{{5\%}}={l95:.1f}-{l5:.1f}={l95 - l5:.1f}\ \mathrm{{s}}")
        f = chart("Time (s)", f"C/C0 of the {src} curve", 340)
        line(f, step[0], step[1], src, BLUE)
        f.add_vrect(l5, l95, fillcolor=BLUE, opacity=.10, line_width=0)
        for x, y, text, ax in ((l5, .05, f"5% at {l5:.1f} s", -50), (l95, .95, f"95% at {l95:.1f} s", 60)):
            f.add_annotation(x=x, y=y, text=text, ax=ax, ay=30 if y > .5 else -30, arrowcolor=GREY)
        st.plotly_chart(f, width="stretch", key="calc_width", alt=f"The {src} curve rises from 5% at {l5:.0f} s to 95% at {l95:.0f} s")

        st.subheader(f"3. Average lag: {resp.mean:.1f} s")
        st.markdown(f"Gas arrives spread over time, so the average is the area above the {src} curve.")
        st.latex(rf"\bar t_{{lag}}=\int_0^\infty\left(1-\frac{{C}}{{C_0}}\right)_{{{src}}}dt={resp.mean:.1f}\ \mathrm{{s}}")

        st.subheader("4. Breakthrough time by hand")
        st.markdown("The same area for the bed run, minus the average lag. This needs no assumption about the shape of the front.")
        st.latex(rf"\bar t_{{bed\ run}}=\int_0^\infty\left(1-\frac{{C}}{{C_0}}\right)dt={mean_bed:.1f}\ \mathrm{{s}}")
        st.latex(rf"t^*={mean_bed:.1f}-{resp.mean:.1f}={mean_bed - resp.mean:.1f}\ \mathrm{{s}}")
        st.markdown(f"The fit in step 5 gives t* = **{res.t_star:.1f} s**, with the front at **{res.front:.1f} s**. "
                    "The two t* values should agree within a few seconds.")

        st.subheader("5. The estimated bed outlet")
        st.markdown("The lag turns the bed outlet into the measured curve:")
        st.latex(r"\left(\frac{C}{C_0}\right)_{measured}(t)=\int_0^t E(s)\,\left(\frac{C}{C_0}\right)_{outlet}(t-s)\,ds,"
                 rf"\qquad E(s)=\frac{{d}}{{ds}}\left(\frac{{C}}{{C_0}}\right)_{{{src}}}")
        st.markdown("The outlet is assumed to be an S-shaped front at time $t_0$ with 5–95% width $w$. "
                    "A small part $a$ may arrive slowly behind it:")
        st.latex(r"\left(\frac{C}{C_0}\right)_{outlet}=\frac{1-a\,e^{-(t-t_0)/\tau}}{1+e^{-5.89\,(t-t_0)/w}}"
                 r"\qquad(\text{for } t<t_0 \text{ the numerator is } 1-a)")
        st.markdown("The computer changes $t_0$, $w$, $a$ and $\\tau$ until the calculated curve is closest to the measured one:")
        st.latex(r"\mathrm{RMSE}=\sqrt{\frac{1}{N}\sum_{i=1}^{N}\left(calculated_i-measured_i\right)^2}")
        st.markdown(f"Best fit: $t_0$ = {res.front:.1f} s, $w$ = {res.width:.1f} s, $a$ = {res.tail:.3f}, "
                    + (f"$\\tau$ = {res.tau:.0f} s, " if res.tail > .002 else "") + f"RMSE = {res.rmse:.4f}")

        t0, w0, a0, tau0 = rng.middle_params
        st.markdown(f"**How the orange line is drawn.** It uses the middle of the range in step 6: $t_0$ = {t0:.1f} s and "
                    f"$w$ = {w0:.0f} s. Put a time into the equation to get one point of the line:")
        near = [t0 - .6 * w0, t0 - .3 * w0, t0, t0 + .3 * w0, t0 + .6 * w0]
        st.dataframe(pd.DataFrame({"Time t (s)": np.round(near, 1),
                                   "Estimated C/C0": np.round(lc.outlet_model(np.array(near), t0, w0, a0, tau0), 3)}),
                     hide_index=True, width="content")
        ex = near[1]
        if a0 < .002:
            st.latex(rf"\text{{Example: }}\frac{{1}}{{1+e^{{-5.89\,({ex:.1f}-{t0:.1f})/{w0:.0f}}}}}"
                     rf"={lc.outlet_model(np.array([ex]), t0, w0)[0]:.3f}")
        st.caption("The app does this every 0.5 s and joins the points.")

        st.subheader(f"6. The shaded range: {width_text(rng.widths)} s wide")
        st.markdown(f"The width $w$ is fixed at different values and the rest is fitted again. A front stays in the range "
                    f"when its RMSE is at most **{rng.limit:.4f}** (25% above the best, or 0.002 above it if that is more). "
                    "This limit is a chosen rule, not a statistical confidence interval.")
        st.dataframe(pd.DataFrame({"Front width w (s)": [round(r["width"], 1) for r in rng.table],
                                   "Front time t0 (s)": [round(r["front"], 1) for r in rng.table],
                                   "RMSE": [f"{r['rmse']:.4f}" for r in rng.table],
                                   "In the range": ["yes" if r["accepted"] else "no" for r in rng.table]}),
                     hide_index=True, width="content")

        st.subheader("7. Shifting and point by point")
        st.latex(rf"\text{{Shifting: }}\ t_{{corrected}}=t-{shift:.1f}\ \mathrm{{s}}")
        st.latex(r"\text{Point by point: }\ t_{corrected}(C/C_0)=t_{bed\ run}(C/C_0)-t_{lag}(C/C_0)")
        if .5 in at_level:
            b50, g50 = (lc.crossing_time(np.asarray(u), lc.isotonic(v), .5) for u, v in ((res.t, res.measured), step))
            st.latex(rf"\text{{Example at 50\%: }}\ {b50:.1f}-{g50:.1f}={b50 - g50:.1f}\ \mathrm{{s}}")

        st.subheader("8. Capacity")
        if not cap:
            st.markdown("Enter mass, flow and feed fraction in the Capacity tab to see this step.")
        else:
            mmol_s = lc.capacity(1.0, flow, frac, 1.0, k25)
            st.markdown(f"Flow of {short(gas)} into the bed:")
            st.latex(rf"\dot n=\frac{{{flow:.0f}\times10^{{-6}}}}{{60}}\cdot\frac{{101325}}{{8.314\times{k25:.2f}}}"
                     rf"\cdot{frac:g}\cdot1000={mmol_s:.4f}\ \mathrm{{mmol/s}}")
            st.markdown("Fed until t*, minus gas in the voids, divided by the mass:")
            st.latex(rf"q=\frac{{{mmol_s:.4f}\times{res.t_star:.1f}-{void:.2f}}}{{{mass:g}}}"
                     rf"={q(res.t_star):.2f}\ \mathrm{{mmol/g}}")

# ---- Curve models
with tab_fit:
    st.caption("These equations describe the measured curve, including the lag. Their parameters are not bed properties.")
    a, b = st.columns([1, 3])
    model = a.selectbox("Model", MODELS)
    degree = a.number_input("Degree", 1, 6, 3) if model == "Polynomial" else 0
    y_fit, report, err = fit_data(t_bed, c_bed, model_type=model, degree=degree)
    if err or y_fit is None:
        b.error(f"The fit failed: {err}")
    else:
        a.metric("R²", f"{report['R2']:.5f}")
        f = chart()
        line(f, t_bed, c_bed, "measured", BLUE)
        line(f, t_bed, y_fit, model, INK, "dash")
        b.plotly_chart(f, width="stretch", key="model")
        st.code(report["Equation"], language=None)

# ---- Export
with tab_out:
    if res is None:
        st.info("Make the lag correction first.")
    else:
        rows = [("Bed run", bed_name), ("Gas", gas), ("Lag source", f"{mode}: {blank[4]}" if blank else mode),
                ("Bed valve opening (s)", bed_valve if mode == BLANK else "not needed"),
                ("Blank valve opening (s)", blank_valve if blank else "not needed"),
                ("Baseline window (s)", "%.0f–%.0f" % b_win), ("Plateau window (s)", "%.0f–%.0f" % p_win),
                ("Lag source suitable", "yes" if usable else "NO - do not use these results"),
                ("Average lag (s)", round(resp.mean, 1)), ("Shift used in sheet Shifted (s)", round(shift, 1)), ("Corrected breakthrough (s)", round(res.front, 1)),
                ("t* (s)", round(res.t_star, 1)),
                ("Possible front width 5-95% (s)", width_text(rng.widths)), ("Outlet reaches 5% at (s)", span(rng.t5)),
                ("Fit error RMSE", round(res.rmse, 4))]
        if cap:
            rows += [("Mass (g)", mass), ("Total flow (sccm)", flow), ("Feed fraction", frac), ("sccm standard", std),
                     ("Void gas subtracted (mmol)", round(void, 2))] + list(cap.items())
        summary = pd.DataFrame(rows, columns=["Item", "Value"])
        curves = pd.DataFrame({"Time (s)": res.t, "Time minus average lag (s)": res.t - resp.mean,
                               "C/C0 measured": res.measured,
                               "Estimated outlet, middle of range": rng.middle, "Estimated outlet, lowest": rng.low,
                               "Estimated outlet, highest": rng.high, "Check: middle + lag": rng.middle_refit})
        st.dataframe(summary.astype(str), hide_index=True, width="stretch")
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as w:
            summary.to_excel(w, sheet_name="Summary", index=False)
            curves.to_excel(w, sheet_name="Curves", index=False)
            pd.DataFrame({"Shifted time (s)": t_shift, "C/C0": res.measured}).to_excel(w, sheet_name="Shifted", index=False)
            pd.DataFrame({"PBP time (s)": t_pbp, "C/C0": c_pbp}).to_excel(w, sheet_name="Point by point", index=False)
            pd.DataFrame(rng.table).to_excel(w, sheet_name="Front widths tried", index=False)
        st.download_button("Download Excel file", buf.getvalue(), file_name=f"{bed_name.rsplit('.', 1)[0]}_corrected.xlsx",
                           type="primary")
