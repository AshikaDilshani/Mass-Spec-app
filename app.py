import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from data_processor import (
    parse_dat_file, 
    normalize_by_range, 
    apply_dead_volume_correction,
    fit_data,
    calculate_capacity,
    calculate_saturation_cap,
    calculate_area_until_bt,
    calculate_bt_cap,
    get_calc_constants,
    apply_pbp_correction
)

# Page Setup
st.set_page_config(page_title="Professional Breakthrough Analyzer", page_icon="📈", layout="wide")

# Custom UI Styling
st.markdown("""
    <style>
    /* Professional White Theme */
    .stApp { background-color: #ffffff; color: #1e293b; }
    
    /* Headers and Text */
    h1, h2, h3, h4 { color: #0f172a !important; font-weight: 700; }
    p, span, label { color: #334155; }
    
    /* Buttons */
    div.stButton > button { 
        background-color: #2563eb !important; 
        color: white !important; 
        border: none; 
        border-radius: 8px;
        transition: all 0.3s ease;
    }
    div.stButton > button:hover { 
        background-color: #1d4ed8 !important; 
        box-shadow: 0 4px 6px -1px rgb(0 0 0 / 0.1);
        transform: translateY(-1px);
    }
    
    /* Cards/Expanders */
    div[data-testid="stExpander"] { 
        background-color: #f8fafc; 
        border: 1px solid #e2e8f0; 
        border-radius: 8px; 
    }
    
    /* Sidebar */
    [data-testid="stSidebar"] { background-color: #f1f5f9; }
    
    /* Report Box */
    .report-box { 
        border-left: 5px solid #2563eb; 
        background: #f8fafc; 
        padding: 20px; 
        font-family: 'Fira Code', 'Courier New', monospace;
        border-radius: 0 8px 8px 0;
        box-shadow: inset 0 2px 4px 0 rgb(0 0 0 / 0.05);
    }
    
    /* Metric Cards Styling */
    [data-testid="stMetricValue"] { color: #2563eb !important; font-size: 2rem; }
    
    /* Selectboxes and Inputs */
    div[data-baseweb="select"] > div { border-color: #e2e8f0; }
    </style>
""", unsafe_allow_html=True)

def main():
    if "fit_results" not in st.session_state:
        st.session_state.fit_results = None
    if "primary_cap_results" not in st.session_state:
        st.session_state.primary_cap_results = None
    if "pbp_cap_results" not in st.session_state:
        st.session_state.pbp_cap_results = None
    if "pbp_results" not in st.session_state:
        st.session_state.pbp_results = None

    st.title("🔬 Advanced Mass Spec Data Analysis")
    st.markdown("---")

    # --- SIDEBAR: Configuration ---
    st.sidebar.header("📂 Data Source")
    uploaded_file = st.sidebar.file_uploader("Upload Batch .dat Data", type=["dat"])

    if uploaded_file:
        try:
            # 1. Parsing
            content = uploaded_file.getvalue().decode("utf-8")
            df_raw, amu_cols = parse_dat_file(content)
            time_raw_col = df_raw.columns[0]
            
            # --- Sidebar: Correction & Normalization ---
            st.sidebar.markdown("### 🛠️ Corrections")
            time_shift = st.sidebar.number_input("Time Shift (s)", value=0.0, step=1.0, help="Value to subtract from Time Relative")
            
            st.sidebar.markdown("### 🧪 Normalization")
            max_t = float(df_raw[time_raw_col].max())
            c0_range = st.sidebar.slider(
                "Primary C0 Plateau Range (s)", 0.0, max_t, (max_t*0.9, max_t),
                help="Select range to calculate feed concentration (C0) for the primary file"
            )

            # --- DATA PROCESSING ---
            df = df_raw.copy()
            # Apply Initial Time Shift (Dead Volume)
            df[time_raw_col] = apply_dead_volume_correction(df, time_raw_col, time_shift)
            
            # Placeholder for final plotting time column
            plot_time_col = time_raw_col

            # --- MAIN SECTION 1: VISUALIZATION ---
            st.header("1. Experimental Results")
            selected_amus = st.multiselect("Select up to 5 AMUs to plot", options=amu_cols, max_selections=5)

            if not selected_amus:
                st.info("💡 Please select at least one AMU from the menu above to visualize.")
                return

            # Main Chart Trace Generation
            main_fig = go.Figure()
            for amu in selected_amus:
                df[f"{amu}_norm"] = normalize_by_range(df, amu, c0_range[0] - time_shift, c0_range[1] - time_shift)
                main_fig.add_trace(go.Scatter(
                    x=df[time_raw_col], y=df[f"{amu}_norm"],
                    name=f"{amu} (Normalized)", mode='lines'
                ))
            

            main_fig.update_layout(
                template="plotly_white", height=500,
                xaxis_title="Corrected Time (s)", yaxis_title="C/C0",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
            )
            st.plotly_chart(main_fig, use_container_width=True)

            # --- MAIN SECTION 2: FITTING DASHBOARD ---
            st.markdown("---")
            st.header("2. Numerical Fitting Engine")
            
            fit_col_l, fit_col_r = st.columns([1, 2])
            
            with fit_col_l:
                st.subheader("Model Config")
                target_amu = st.selectbox("AMU to Fit", selected_amus)
                model_choices = ["Logistic", "5-Point Logistic", "Richards Type 1", "Richardson", "Thomas", "Yoon-Nelson", "Polynomial"]
                model_choice = st.selectbox("Model Type", model_choices)
                degree = st.number_input("Degree", 1, 6, 3) if model_choice == "Polynomial" else 0
                
                # Execute fit automatically based on state or button
                execute = st.button("🚀 Run Fitting Analysis")

            fit_report = ""
            if execute:
                # Fit using primary time axis
                x_fit = df[time_raw_col].values
                y_fit, report, error = fit_data(
                    x_fit, df[f"{target_amu}_norm"].values,
                    model_type=model_choice, degree=degree
                )
                
                if y_fit is not None:
                    # Store in session state to persist through other button clicks
                    st.session_state.fit_results = {
                        "y_fit": y_fit,
                        "report": report,
                        "target_amu": target_amu,
                        "amu_norm_col": f"{target_amu}_norm",
                        "x_fit": x_fit  # Primary time axis
                    }
                    st.success("Analysis Complete! See results below.")
                else:
                    st.error(f"Fitting Failed: {error}")
            
            # --- DISPLAY RESULTS & CALCULATOR (PERSISTENT) ---
            if st.session_state.fit_results:
                fr = st.session_state.fit_results
                res_report = fr["report"]
                
                # Fitting Chart (Exp + Fit)
                with fit_col_r:
                    st.subheader(f"Fit Quality Check: {fr['target_amu']}")
                    fit_fig = go.Figure()
                    fit_fig.add_trace(go.Scatter(
                        x=fr["x_fit"], y=df[fr["amu_norm_col"]],
                        name="Experimental Data", mode='lines+markers',
                        marker=dict(size=4, opacity=0.4, color="#94a3b8")
                    ))
                    fit_fig.add_trace(go.Scatter(
                        x=fr["x_fit"], y=fr["y_fit"],
                        name=f"{res_report['Model']} Model", line=dict(color='#2563eb', width=3)
                    ))
                    fit_fig.update_layout(
                        template="plotly_white", height=450, margin=dict(t=20),
                        xaxis_title="Corrected Time (s)", yaxis_title="C/C0"
                    )
                    st.plotly_chart(fit_fig, use_container_width=True)

                # Report Display
                st.markdown("#### Analysis Report")
                report_str = f"MODEL ANALYSIS: {fr['target_amu']}\n" + "="*30 + "\n"
                report_str += f"Type: {res_report['Model']}\n"
                report_str += f"Equation: {res_report['Equation']}\n"
                report_str += f"R-squared: {res_report['R2']:.8f}\n"
                
                st.markdown(f"<div class='report-box'><pre>{report_str}</pre></div>", unsafe_allow_html=True)
                
                # --- DATA TABLE OF SELECTED GRAPH ---
                st.subheader(f"📊 Fit Data Points: {fr['target_amu']}")
                fit_data_table = pd.DataFrame({
                    "Corrected Time (s)": fr["x_fit"],
                    "Experimental C/C0": df[fr["amu_norm_col"]],
                    "Model C/C0": fr["y_fit"]
                })
                st.dataframe(fit_data_table, use_container_width=True, height=300)
                
                # --- CAPACITY CALCULATOR ---
                st.markdown("---")
                st.subheader("🏁 Breakthrough & Saturation Capacity")
                cap_col1, cap_col2, cap_col3 = st.columns(3)
                
                with cap_col1:
                    weight = st.number_input("Adsorbent Weight (g)", value=1.0, min_value=1e-5, step=0.1, format="%.3f")
                with cap_col2:
                    flow = st.number_input("Total Flow Rate (sccm)", value=5.0, step=1.0)
                
                # Define default BT time for the input field
                # If we have a fit, use its inflection point as default
                fit_default_bt = res_report.get('m', res_report.get('t0', res_report.get('tau', 0.0)))
                
                st.markdown("---")
                st.subheader("⏱️ Breakthrough Point Selection")
                
                # It's better to let user pick the time from the CORRECTED axis they see on the plot
                bt_time_input = st.number_input(
                    "Breakthrough Time (Corrected Scale, s)", 
                    value=float(fit_default_bt), 
                    step=1.0, 
                    help="Enter the time value from the X-axis of the 'Fit Quality Check' plot where breakthrough occurs."
                )
                corrected_bt_time = bt_time_input

                if st.button("🧮 Run Capacity Calculation"):
                    # Use fr["x_fit"] which contains the corrected time axis used for analysis
                    temp_df = pd.DataFrame({
                        "time": fr["x_fit"],
                        "val": df[fr["amu_norm_col"]]
                    })
                    
                    area_bt = calculate_area_until_bt(temp_df, "time", "val", corrected_bt_time)
                    user_cap = calculate_bt_cap(area_bt, flow, weight)
                    sat_cap, total_area = calculate_saturation_cap(
                        temp_df, "time", "val", weight, flow
                    )
                    
                    st.session_state.primary_cap_results = {
                        "area_bt": area_bt,
                        "user_cap": user_cap,
                        "sat_cap": sat_cap,
                        "corrected_bt_time": corrected_bt_time,
                        "flow": flow,
                        "weight": weight
                    }

                if st.session_state.primary_cap_results:
                    pcr = st.session_state.primary_cap_results
                    area_bt = pcr["area_bt"]
                    user_cap = pcr["user_cap"]
                    sat_cap = pcr["sat_cap"]
                    corrected_bt_time = pcr["corrected_bt_time"]
                    
                    # Get constants for info box
                    P_pa, R_j, T_k, mol_dens = get_calc_constants()

                    # 2. Enhance Plot with Shading for Breakthrough Area
                    with fit_col_r:
                        st.info(f"📍 Area Shading: The blue region represents the breakthrough area ({area_bt:.1f} s) calculated from experimental data.")
                        
                        temp_df_shade = pd.DataFrame({
                            "time": fr["x_fit"],
                            "val": df[fr["amu_norm_col"]]
                        })
                        mask = (temp_df_shade["time"] >= 0) & (temp_df_shade["time"] <= corrected_bt_time)
                        shade_x = temp_df_shade["time"][mask]
                        shade_y = temp_df_shade["val"][mask]

                        # Boundary line at C/C0 = 1.0
                        fit_fig.add_trace(go.Scatter(
                            x=shade_x, y=[1.0] * len(shade_x),
                            mode='lines', line=dict(width=0),
                            showlegend=False, hoverinfo='skip'
                        ))
                        # Experimental curve with fill up to the boundary
                        fit_fig.add_trace(go.Scatter(
                            x=shade_x, y=shade_y,
                            fill='tonexty', 
                            fillcolor='rgba(37, 99, 235, 0.25)',
                            mode='lines', line=dict(width=0),
                            name='Breakthrough Area',
                            showlegend=False
                        ))
                        
                        # Dash line at y=1 for reference
                        fit_fig.add_hline(y=1.0, line_dash="dash", line_color="#94a3b8")
                        st.plotly_chart(fit_fig, use_container_width=True)

                    res_c1, res_c2 = st.columns(2)
                    res_c1.metric("Breakthrough Capacity", f"{user_cap:.4f} mmol/g", help=f"Calculated from experimental area until corrected t={corrected_bt_time:.1f}s")
                    res_c2.metric("Saturation Capacity", f"{sat_cap:.4f} mmol/g", help="Total experimental area above the curve")
                    
                    with st.expander("📝 View Equation & Step-by-Step Math"):
                        st.info(f"""
                        **Formula**: `(Area_min * Flow_sccm * MolarDensity * 1000) / Weight`
                        
                        **Constants Used:**
                        - Pressure ($P$): `{P_pa}` Pa
                        - Temperature ($T$): `{T_k}` K
                        - Gas Constant ($R$): `{R_j}` J/(mol·K)
                        - Computed Molar Density: `{mol_dens:.8f}` mol/cm³
                        
                        **Your Calculation Steps:**
                        1. **Area until BT**: `{area_bt:.2f}` sec $\\rightarrow$ `{area_bt/60:.4f}` min (until corrected $t={corrected_bt_time:.1f}s$)
                        2. **Molar Flow**: `({pcr['flow']} sccm / 60) * {mol_dens:.8e} mol/cm³` ...
                        3. **Final Result**: `{user_cap:.4f}` mmol/g
                        """)

                st.download_button(
                    label="📥 Download Fit Report",
                    data=report_str,
                    file_name=f"fit_report_{fr['target_amu']}.txt",
                    mime="text/plain"
                )

            # --- DATA TABLE ---
            with st.expander("📊 Processed Data Table"):
                st.dataframe(df.head(100), use_container_width=True)

            # --- MAIN SECTION 3: PBP CORRECTION (NEW) ---
            st.markdown("---")
            st.header("3. Point-by-Point (PBP) Correction")
            st.info("💡 This section allows you to subtract the system lag time using a blank/lag run file.")
            
            pbp_col_l, pbp_col_r = st.columns([1, 2])
            
            with pbp_col_l:
                st.subheader("Lag File Configuration")
                lag_file = st.file_uploader("Upload Lag/Blank .dat Data", type=["dat"], key="pbp_file_uploader")
                
                if lag_file:
                    try:
                        lag_content = lag_file.getvalue().decode("utf-8")
                        df_lag_raw, lag_amu_cols = parse_dat_file(lag_content)
                        lag_time_raw_col = df_lag_raw.columns[0]
                        
                        st.success("✅ Lag file loaded.")
                        lag_amu_col = st.selectbox("Lag AMU for Correction", lag_amu_cols)
                        
                        lag_max_t = float(df_lag_raw[lag_time_raw_col].max())
                        lag_c0_range = st.slider(
                            "Lag C0 Plateau (s)", 0.0, lag_max_t, (lag_max_t*0.9, lag_max_t),
                            help="Range to calculate C0 for the lag file"
                        )
                        
                        # Use target_amu from section 2 if available
                        pbp_target_amu = st.selectbox("Target AMU to Correct", options=selected_amus, index=selected_amus.index(target_amu) if 'target_amu' in locals() else 0)
                        
                        correction_x_range = st.slider(
                            "Range to Correct (s)", 0.0, max_t, (0.0, max_t),
                            help="Time range in primary file to apply PBP"
                        )
                        
                        lag_time_shift = st.number_input("Lag Dead Volume Shift (s)", value=0.0, step=1.0)
                        
                        # Process Lag Data
                        df_lag = df_lag_raw.copy()
                        df_lag[lag_time_raw_col] = apply_dead_volume_correction(df_lag, lag_time_raw_col, lag_time_shift)
                        df_lag[f"{lag_amu_col}_norm"] = normalize_by_range(df_lag, lag_amu_col, lag_c0_range[0] - lag_time_shift, lag_c0_range[1] - lag_time_shift)
                        
                        if st.button("🚀 Apply PBP Correction"):
                            # Perform Correction
                            t_pbp = apply_pbp_correction(
                                df[time_raw_col], df[f"{pbp_target_amu}_norm"],
                                df_lag[lag_time_raw_col], df_lag[f"{lag_amu_col}_norm"],
                                correction_range=correction_x_range
                            )
                            
                            st.session_state.pbp_results = {
                                "t_pbp": t_pbp,
                                "target_amu": pbp_target_amu,
                                "lag_amu": lag_amu_col
                            }
                    except Exception as e:
                        st.error(f"PBP Error: {e}")

            if st.session_state.pbp_results:
                pbp_res = st.session_state.pbp_results
                
                with pbp_col_r:
                    st.subheader("PBP Corrected Curve")
                    pbp_fig = go.Figure()
                    # Raw
                    pbp_fig.add_trace(go.Scatter(
                        x=df[time_raw_col], y=df[f"{pbp_res['target_amu']}_norm"],
                        name="Original (Normalized)", line=dict(color='#94a3b8', dash='dot')
                    ))
                    # Corrected
                    pbp_fig.add_trace(go.Scatter(
                        x=pbp_res["t_pbp"], y=df[f"{pbp_res['target_amu']}_norm"],
                        name="PBP Corrected", line=dict(color='#2563eb', width=3)
                    ))
                    pbp_fig.update_layout(
                        template="plotly_white", height=450,
                        xaxis_title="Time (s)", yaxis_title="C/C0"
                    )
                    st.plotly_chart(pbp_fig, use_container_width=True)

                # --- PBP CAPACITY ---
                st.markdown("---")
                st.subheader("🏁 PBP-Corrected Capacity Calculation")
                pbp_c1, pbp_c2 = st.columns(2)
                
                with pbp_c1:
                    pbp_bt_time = st.number_input(
                        "PBP Corrected BT Time (s)", 
                        value=float(pbp_res["t_pbp"][np.argmin(np.abs(df[f"{pbp_res['target_amu']}_norm"] - 0.05))]), 
                        step=1.0,
                        key="pbp_bt_input"
                    )
                    
                if st.button("🧮 Calculate PBP Capacity"):
                    temp_pbp_df = pd.DataFrame({
                        "time": pbp_res["t_pbp"],
                        "val": df[f"{pbp_res['target_amu']}_norm"]
                    })
                    
                    area_bt_pbp = calculate_area_until_bt(temp_pbp_df, "time", "val", pbp_bt_time)
                    cap_bt_pbp = calculate_bt_cap(area_bt_pbp, flow, weight)
                    cap_sat_pbp, _ = calculate_saturation_cap(temp_pbp_df, "time", "val", weight, flow)
                    
                    st.session_state.pbp_cap_results = {
                        "cap_bt_pbp": cap_bt_pbp,
                        "cap_sat_pbp": cap_sat_pbp,
                        "area_bt_pbp": area_bt_pbp
                    }
                    
                if st.session_state.pbp_cap_results:
                    pcr_pbp = st.session_state.pbp_cap_results
                    st.metric("PBP Breakthrough Capacity", f"{pcr_pbp['cap_bt_pbp']:.4f} mmol/g")
                    st.metric("PBP Saturation Capacity", f"{pcr_pbp['cap_sat_pbp']:.4f} mmol/g")
                    st.success(f"PBP Area until BT: {pcr_pbp['area_bt_pbp']:.2f} s")

                # --- DOWNLOAD PBP DATA ---
                pbp_csv_data = pd.DataFrame({
                    "PBP_Corrected_Time_s": pbp_res["t_pbp"],
                    "Normalized_Intensity_C_C0": df[f"{pbp_res['target_amu']}_norm"]
                }).to_csv(index=False).encode('utf-8')
                
                st.download_button(
                    label="📥 Download PBP Corrected Data (CSV)",
                    data=pbp_csv_data,
                    file_name=f"pbp_corrected_{pbp_res['target_amu']}.csv",
                    mime="text/csv",
                    key="pbp_csv_download"
                )

            # --- FINAL SUMMARY REPORT ---
            st.markdown("---")
            st.header("📋 Complete Analysis Summary")
            
            if st.button("📝 Generate Full System Report"):
                full_report = "FULL BREAKTHROUGH ANALYSIS REPORT\n"
                full_report += "="*40 + "\n\n"
                
                # 1. Primary Analysis
                full_report += "1. PRIMARY ANALYSIS\n" + "-"*20 + "\n"
                if st.session_state.fit_results:
                    fr = st.session_state.fit_results
                    full_report += f"Target AMU: {fr['target_amu']}\n"
                    full_report += f"Model: {fr['report']['Model']}\n"
                    full_report += f"Equation: {fr['report']['Equation']}\n"
                    full_report += f"R-squared: {fr['report']['R2']:.6f}\n"
                else:
                    full_report += "No fitting analysis performed.\n"
                
                if st.session_state.primary_cap_results:
                    pcr = st.session_state.primary_cap_results
                    full_report += f"Breakthrough Capacity: {pcr['user_cap']:.4f} mmol/g\n"
                    full_report += f"Saturation Capacity: {pcr['sat_cap']:.4f} mmol/g\n"
                    full_report += f"BT Time (Corrected): {pcr['corrected_bt_time']:.2f} s\n"
                else:
                    full_report += "No primary capacity calculation performed.\n"
                
                # 2. PBP Analysis
                full_report += "\n2. PBP CORRECTION ANALYSIS\n" + "-"*20 + "\n"
                if st.session_state.pbp_results:
                    pbp_res = st.session_state.pbp_results
                    full_report += f"Lag AMU Used: {pbp_res['lag_amu']}\n"
                    if st.session_state.pbp_cap_results:
                        pcr_pbp = st.session_state.pbp_cap_results
                        full_report += f"PBP Breakthrough Capacity: {pcr_pbp['cap_bt_pbp']:.4f} mmol/g\n"
                        full_report += f"PBP Saturation Capacity: {pcr_pbp['cap_sat_pbp']:.4f} mmol/g\n"
                    else:
                        full_report += "PBP correction applied, but no capacity calculated.\n"
                else:
                    full_report += "PBP correction not performed.\n"
                
                st.markdown(f"<div class='report-box'><pre>{full_report}</pre></div>", unsafe_allow_html=True)
                
                st.download_button(
                    label="📥 Download Full Text Report",
                    data=full_report,
                    file_name="complete_analysis_report.txt",
                    mime="text/plain"
                )

        except Exception as e:
            st.error(f"Processing Error: {e}")
            st.exception(e)
    else:
        st.info("👋 Ready to process. Please upload a .dat file in the sidebar.")
        st.image("https://plus.unsplash.com/premium_photo-1664303228186-a61e7dc91597?auto=format&fit=crop&q=80&w=1200", caption="Mass Spectrometer Breakthrough Visualization System")

if __name__ == "__main__":
    main()
