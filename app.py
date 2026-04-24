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
    get_calc_constants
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
                "C0 Plateau Range (s)", 0.0, max_t, (max_t*0.9, max_t),
                help="Select range to calculate feed concentration (C0)"
            )

            # --- DATA PROCESSING ---
            df = df_raw.copy()
            # Apply Time Shift
            df[time_raw_col] = apply_dead_volume_correction(df, time_raw_col, time_shift)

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
                    name=f"{amu} (Raw)", mode='lines'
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
                y_fit, report, error = fit_data(
                    df[time_raw_col].values, df[f"{target_amu}_norm"].values,
                    model_type=model_choice, degree=degree
                )
                
                if y_fit is not None:
                    # Store in session state to persist through other button clicks
                    st.session_state.fit_results = {
                        "y_fit": y_fit,
                        "report": report,
                        "target_amu": target_amu,
                        "amu_norm_col": f"{target_amu}_norm"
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
                        x=df[time_raw_col], y=df[fr["amu_norm_col"]],
                        name="Experimental Data", mode='lines+markers',
                        marker=dict(size=4, opacity=0.4, color="#94a3b8")
                    ))
                    fit_fig.add_trace(go.Scatter(
                        x=df[time_raw_col], y=fr["y_fit"],
                        name=f"{res_report['Model']} Model", line=dict(color='#2563eb', width=3)
                    ))
                    fit_fig.update_layout(template="plotly_white", height=450, margin=dict(t=20))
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
                    "Corrected Time (s)": df[time_raw_col],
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
                
                # Default breakthrough time to inflection point if available (on raw scale)
                fit_default_bt = res_report.get('m', res_report.get('t0', res_report.get('tau', 0.0)))
                default_raw_bt = float(fit_default_bt) + time_shift
                
                raw_bt_time = st.number_input("BT Time Point (Raw, s)", value=default_raw_bt, step=1.0, help="Input the time from your raw data. The app will subtract the shift automatically.")
                
                # Deduct shift
                corrected_bt_time = raw_bt_time - time_shift
                st.caption(f"✅ Deduced Corrected Time: **{corrected_bt_time:.1f} s**")

                if st.button("🧮 Run Capacity Calculation"):
                    # 1. Integration Logic
                    area_bt = calculate_area_until_bt(df, time_raw_col, fr["amu_norm_col"], corrected_bt_time)
                    user_cap = calculate_bt_cap(area_bt, flow, weight)
                    sat_cap, total_area = calculate_saturation_cap(
                        df, time_raw_col, fr["amu_norm_col"], weight, flow
                    )
                    
                    # Get constants for info box
                    P_pa, R_j, T_k, mol_dens = get_calc_constants()

                    # 2. Enhance Plot with Shading for Breakthrough Area
                    with fit_col_r:
                        st.info(f"📍 Area Shading: The blue region represents the breakthrough area ({area_bt:.1f} s) calculated from experimental data.")
                        
                        # Filter data for the shading region (0 to corrected_bt_time)
                        mask = (df[time_raw_col] >= 0) & (df[time_raw_col] <= corrected_bt_time)
                        shade_x = df[time_raw_col][mask]
                        shade_y = df[fr["amu_norm_col"]][mask]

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
                        2. **Molar Flow**: `({flow} sccm / 60) * {mol_dens:.8e} mol/cm³` ...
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

        except Exception as e:
            st.error(f"Processing Error: {e}")
            st.exception(e)
    else:
        st.info("👋 Ready to process. Please upload a .dat file in the sidebar.")
        st.image("https://plus.unsplash.com/premium_photo-1664303228186-a61e7dc91597?auto=format&fit=crop&q=80&w=1200", caption="Mass Spectrometer Breakthrough Visualization System")

if __name__ == "__main__":
    main()
