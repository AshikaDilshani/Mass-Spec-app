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
from data_processor import apply_pbp_correction, fit_data

INK, GREY, BLUE, ORANGE = "#191919", "#8a8a8a", "#257de0", "#f47230"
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
    return e, lc.correct(np.array(t), np.array(c), e, t_end=t_end)


def chart(title_x="Time (s)", title_y="C/C0", height=440, **kw):
    f = go.Figure()
    f.update_layout(template="plotly_white", height=height, hovermode="x unified", margin=dict(t=30, b=10),
                    legend=dict(orientation="h", y=1.08, x=0), xaxis_title=title_x, yaxis_title=title_y, **kw)
    return f


def line(f, x, y, name, color, dash=None, width=2):
    f.add_trace(go.Scatter(x=x, y=y, name=name, mode="lines", line=dict(color=color, dash=dash, width=width),
                           hovertemplate="%{y:.3f}"))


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
tab_data, tab_lag, tab_cap, tab_fit, tab_out = st.tabs(
    ["Data", "Lag correction", "Capacity", "Curve models", "Export"])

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

    step = None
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
            step = (tb[kb] - blank_valve, cb[kb])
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
                step = (th, s)
            except ValueError as exc:
                st.error(str(exc))

# ---- Lag correction
res = resp = None
usable = False
with tab_lag:
    if overshoot:
        st.warning(f"{gas} rises above its feed level (roll-up). This correction is for the most strongly adsorbed "
                   "gas, which rises once to a plateau. Choose that gas in the sidebar.")
    elif step is None:
        st.info("Add a lag source in the sidebar to see the correction.")
    else:
        try:
            resp, res = run_correction(tuple(t_bed), tuple(c_bed), tuple(step[0]), tuple(step[1]),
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
        m[2].metric("Front width (5–95%)", f"{res.width:.0f} s" if res.width_resolved else "not resolved")
        m[3].metric("Fit error (RMSE)", f"{res.rmse:.4f}")
        f = chart("Time from MS start (s)" if mode == PURGE else "Time from valve opening (s)")
        line(f, res.t, res.measured, "measured", BLUE)
        line(f, res.t, res.outlet, "corrected (bed outlet)", ORANGE, width=3)
        line(f, res.t, res.refit, "check: corrected + lag", INK, "dash", 1.5)
        st.plotly_chart(f, width="stretch", key="corr")
        st.caption("The dashed line should lie on the measured curve. For the corrected curve, time 0 is the feed start.")
        if usable and not res.width_resolved:
            st.info("The bed front is sharper than the analyser can show. Use the corrected curve for breakthrough time "
                    "and capacity, not for fitting mass transfer coefficients.")
        if mode == PURGE:
            st.info("The helium lag includes any wait before gas starts to flow out of the bed, "
                    "so the true breakthrough can be later than shown (about 10 s in a typical run).")
        elif bed_valve == 0 or blank_valve == 0:
            st.warning("A valve time is 0 s. If the valve opened after the MS started, enter that time in the sidebar: "
                       "any error goes straight into the breakthrough time.")

        mi, si = lc.isotonic(res.measured), lc.isotonic(step[1])
        at = lambda t, c, v: lc.crossing_time(np.asarray(t), c, v)  # noqa: E731
        pbp = apply_pbp_correction(res.t, mi, step[0], si + np.arange(len(si)) * 1e-12)
        st.subheader("Compared with simpler methods")
        st.dataframe(pd.DataFrame({
            "Method": ["No correction (1% point)", "Subtract the 1% times", "Point by point (at 50%)", "This correction"],
            "Breakthrough (s)": [at(res.t, mi, .01), at(res.t, mi, .01) - at(step[0], si, .01),
                                 float(np.interp(.5, mi, pbp)), res.front]}).round(1),
            hide_index=True, width="content")
        with st.expander("Lag source curve"):
            f = chart("Time (s)", "Fraction of the step", 320)
            line(f, step[0], step[1], "lag source", ORANGE)
            st.plotly_chart(f, width="stretch", key="step")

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
            tb = res.time_at(.05)
            area = float(np.trapezoid((1 - res.outlet)[res.t <= tb], res.t[res.t <= tb]))
            cap = {"Breakthrough capacity (5%), mmol/g": lc.capacity(area, flow, frac, mass, k25, void),
                   "Saturation capacity, mmol/g": lc.capacity(res.t_star, flow, frac, mass, k25, void)}
            a, b = st.columns(2)
            a.metric("Breakthrough capacity (at 5%)", f"{list(cap.values())[0]:.2f} mmol/g")
            b.metric("Saturation capacity", f"{list(cap.values())[1]:.2f} mmol/g")
            st.caption(f"Gas fed until t* = {res.t_star:.1f} s, divided by the mass"
                       + (f", minus {void:.1f} mmol in the voids." if void else ". Gas in the voids is still included."))
        else:
            st.info("Enter mass, flow and feed fraction to get the capacity.")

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
                ("Average lag (s)", round(resp.mean, 1)), ("Corrected breakthrough (s)", round(res.front, 1)),
                ("t* (s)", round(res.t_star, 1)),
                ("Front width 5-95% (s)", round(res.width, 1) if res.width_resolved else "not resolved"),
                ("Fit error RMSE", round(res.rmse, 4))]
        if cap:
            rows += [("Mass (g)", mass), ("Total flow (sccm)", flow), ("Feed fraction", frac), ("sccm standard", std),
                     ("Void gas subtracted (mmol)", round(void, 2))] + [(k, round(v, 3)) for k, v in cap.items()]
        summary = pd.DataFrame(rows, columns=["Item", "Value"])
        curves = pd.DataFrame({"Time (s)": res.t, "C/C0 measured": res.measured,
                               "C/C0 corrected (bed outlet)": res.outlet, "Check: corrected + lag": res.refit})
        st.dataframe(summary.astype(str), hide_index=True, width="stretch")
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as w:
            summary.to_excel(w, sheet_name="Summary", index=False)
            curves.to_excel(w, sheet_name="Curves", index=False)
        st.download_button("Download Excel file", buf.getvalue(), file_name=f"{bed_name.rsplit('.', 1)[0]}_corrected.xlsx",
                           type="primary")
