# app.py
import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go

# Import your existing architecture
from src.fuzzy.defuzzification import run_inference
from src.cww.summariser import summarise_segment
from src.config import MF_PARAMS, UNIVERSE, RECOMMENDATIONS

st.set_page_config(page_title="Fuzzy Churn Inference", layout="wide", initial_sidebar_state="expanded")
st.title("Telecom Churn Risk: Fuzzy Inference System")
st.markdown("Interactive Proof-of-Concept demonstrating Mamdani inference, CWW, and automated risk analytics.")

# ==========================================
# HELPER FUNCTIONS FOR ROBUSTNESS
# ==========================================
def parse_contract(val) -> float:
    if pd.isna(val): return 0.0
    v = str(val).lower()
    if 'month' in v: return 0.0
    if 'quarter' in v: return 1.0
    if 'year' in v or 'annual' in v: return 2.0
    return 0.0 

def safe_extract(row, possible_cols, default=0.0) -> float:
    for col in possible_cols:
        if col in row.index and not pd.isna(row[col]):
            try:
                return float(row[col])
            except ValueError:
                pass
    return float(default)

# Create THREE tabs now
tab1, tab2, tab3 = st.tabs(["👤 Single Customer Profile", "📊 Bulk Data Dashboard", "⚙️ Engine Architecture (Math)"])

# ==========================================
# TAB 1: SINGLE CUSTOMER (Agent Co-Pilot)
# ==========================================
with tab1:
    st.sidebar.header("Customer Profile (Crisp Inputs)")
    
    tenure = st.sidebar.slider("Tenure (Months)", min_value=0, max_value=72, value=5)
    charges = st.sidebar.slider("Monthly Charges ($)", min_value=0.0, max_value=120.0, value=85.0)
    support_calls = st.sidebar.slider("Support Calls (Last 30 Days)", min_value=0, max_value=10, value=4)
    usage_rate = st.sidebar.slider("Usage Rate (Normalized)", min_value=0, max_value=10, value=5)
    num_services = st.sidebar.slider("Number of Services", min_value=0, max_value=8, value=1)
    
    contract_type_raw = st.sidebar.selectbox("Contract Type", ["Monthly", "Quarterly", "Annual"])
    contract_mapping = {"Monthly": 0.0, "Quarterly": 1.0, "Annual": 2.0}
    
    crisp_inputs = {
        "tenure": tenure,
        "MonthlyCharges": charges,
        "SupportCalls": support_calls,
        "UsageRate": usage_rate,
        "NumServices": num_services,
        "ContractType": contract_mapping[contract_type_raw] 
    }
    
    st.sidebar.divider()
    defuzz_method = st.sidebar.radio("Defuzzification Method", ["centroid", "mom"], index=0)
    
    try:
        results = run_inference(crisp_inputs, method=defuzz_method)
        score = results["churn_risk_score"]
        fired = results["fired_rules"]
        x_out = results["x_out"]
        aggregated = results["aggregated_mf"]
    except Exception as e:
        st.error(f"Engine Error: {e}")
        st.stop()

    if score > 0.65: risk_cat, risk_color = "high", "🔴 High Risk"
    elif score > 0.35: risk_cat, risk_color = "medium", "🟡 Medium Risk"
    else: risk_cat, risk_color = "low", "🟢 Low Risk"

    st.markdown("### Customer Status")
    kpi_col1, kpi_col2 = st.columns([1, 2])
    
    with kpi_col1:
        st.metric(label="Current Churn Risk Score", value=f"{score * 100:.1f}%", delta=risk_color, delta_color="off")
        
    with kpi_col2:
        st.markdown("**Suggested Retention Actions:**")
        for action in RECOMMENDATIONS[risk_cat]["actions"]:
            st.markdown(f"- {action}")

    st.divider()

    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("🔥 Active Fuzzy Rules")
        active_rules = sorted([r for r in fired if r["strength"] > 0], key=lambda x: x["strength"], reverse=True)
        if not active_rules:
            st.info("No rules triggered. Defaulting to 0.0 Risk.")
        else:
            for r in active_rules:
                with st.container(border=True):
                    st.markdown(f"**{r['id']}:** {r['description']}")
                    st.progress(r['strength'], text=f"Firing Strength: {r['strength']:.3f} (Weight: {r['weight']})")

    with col2:
        st.subheader("📊 Defuzzification Surface")
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(x_out, aggregated, color='#4a90e2', linewidth=2)
        ax.fill_between(x_out, 0, aggregated, alpha=0.3, color='#4a90e2')
        if aggregated.max() > 0:
            ax.axvline(x=score, color='#e74c3c', linestyle='--', linewidth=2.5, label=f"{defuzz_method.capitalize()} ({score:.2f})")
        ax.set_xlabel("Risk Level (0.0 to 1.0)")
        ax.set_ylabel("Degree of Membership (μ)")
        ax.set_ylim(0, 1.05)
        ax.set_xlim(0, 1.0)
        ax.legend()
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)

    st.divider()
    st.subheader("💡 Retention Simulator (What-If Analysis)")
    sim_col1, sim_col2, sim_col3 = st.columns(3)
    
    with sim_col1:
        if contract_type_raw != "Annual":
            sim_inputs = crisp_inputs.copy()
            sim_inputs["ContractType"] = 2.0 
            sim_score = run_inference(sim_inputs, method=defuzz_method)["churn_risk_score"]
            st.metric("If upgraded to Annual Contract", f"{sim_score * 100:.1f}%", f"-{(score - sim_score) * 100:.1f}% Risk", delta_color="inverse")
        else:
            st.info("Already on Annual contract.")

    with sim_col2:
        if charges > 30:
            sim_inputs = crisp_inputs.copy()
            sim_inputs["MonthlyCharges"] -= 20.0 
            sim_score = run_inference(sim_inputs, method=defuzz_method)["churn_risk_score"]
            st.metric("If offered $20/mo discount", f"{sim_score * 100:.1f}%", f"-{(score - sim_score) * 100:.1f}% Risk", delta_color="inverse")
        else:
            st.info("Charges already near minimum.")

    with sim_col3:
        if support_calls > 0:
            sim_inputs = crisp_inputs.copy()
            sim_inputs["SupportCalls"] = 0.0 
            sim_score = run_inference(sim_inputs, method=defuzz_method)["churn_risk_score"]
            st.metric("If support issues resolved", f"{sim_score * 100:.1f}%", f"-{(score - sim_score) * 100:.1f}% Risk", delta_color="inverse")
        else:
            st.info("No current support friction.")

    st.divider()
    st.subheader("📝 Computing With Words (CWW) Translation")
    cww_result = summarise_segment([score], segment_label="This specific profile")
    st.success(f"**Linguistic Conclusion:** {cww_result['headline']}")


# ==========================================
# TAB 2: BULK DATA UPLOAD & DASHBOARD
# ==========================================
with tab2:
    st.header("Upload Customer Dataset")
    uploaded_file = st.file_uploader("Upload CSV matching the config.py schema", type=["csv"])
    
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.success(f"Successfully loaded {len(df):,} customers!")
        
        with st.spinner("Running Fuzzy Inference Engine on all customers..."):
            scores, categories = [], []
            
            for index, row in df.iterrows():
                try:
                    t = safe_extract(row, ["Tenure", "tenure"], 0.0)
                    if "MonthlyCharges" in row.index:
                        mc = safe_extract(row, ["MonthlyCharges"])
                    else:
                        ts = safe_extract(row, ["Total Spend", "TotalCharges"], 0.0)
                        mc = ts / (t + 1)
                        
                    contract_val = row.get("Contract Length", row.get("Contract", row.get("ContractType", "Monthly")))
                    
                    inputs = {
                        "tenure": t,
                        "MonthlyCharges": mc,
                        "SupportCalls": safe_extract(row, ["Support Calls", "SupportCalls"], 0.0),
                        "UsageRate": safe_extract(row, ["Usage Frequency", "UsageRate"], 0.0),
                        "NumServices": safe_extract(row, ["NumServices", "Subscription Type"], 1.0),
                        "ContractType": parse_contract(contract_val)
                    }
                    
                    res = run_inference(inputs, method="centroid")
                    risk = res["churn_risk_score"]
                    scores.append(risk)
                    
                    if risk > 0.65: categories.append("High Risk")
                    elif risk > 0.35: categories.append("Medium Risk")
                    else: categories.append("Low Risk")
                        
                except Exception as e:
                    scores.append(0.0)
                    categories.append("Error")
            
            df["Fuzzy_Risk_Score"] = scores
            df["Risk_Category"] = categories
            df["Extracted_Monthly_Charges"] = [safe_extract(r, ["MonthlyCharges"]) if "MonthlyCharges" in r.index else safe_extract(r, ["Total Spend", "TotalCharges"])/(safe_extract(r, ["Tenure"])+1) for _, r in df.iterrows()]
            
        st.divider()
        st.subheader("Business Intelligence Dashboard")
        
        col_m1, col_m2, col_m3 = st.columns(3)
        col_m1.metric("Total Customers Processed", f"{len(df):,}")
        col_m2.metric("Average Churn Risk", f"{np.mean(scores)*100:.1f}%")
        col_m3.metric("High Risk Customers", f"{len(df[df['Risk_Category'] == 'High Risk']):,}")
        
        col_c1, col_c2 = st.columns([1, 1])
        with col_c1:
            st.markdown("**Risk Distribution**")
            risk_counts = df["Risk_Category"].value_counts()
            fig_bar, ax_bar = plt.subplots(figsize=(5, 3))
            color_map = {"High Risk": "#e74c3c", "Medium Risk": "#f1c40f", "Low Risk": "#2ecc71", "Error": "#bdc3c7"}
            bar_colors = [color_map.get(x, "#bdc3c7") for x in risk_counts.index]
            bars = ax_bar.bar(risk_counts.index, risk_counts.values, color=bar_colors)
            ax_bar.set_ylabel("Customers")
            ax_bar.spines['top'].set_visible(False)
            ax_bar.spines['right'].set_visible(False)
            st.pyplot(fig_bar)
            
        with col_c2:
            st.markdown("**Top Flight-Risk Customers**")
            high_risk_df = df.sort_values(by="Fuzzy_Risk_Score", ascending=False).head(8)
            st.dataframe(high_risk_df[["CustomerID", "Fuzzy_Risk_Score", "Risk_Category", "Tenure"]], use_container_width=True)

        # ── NEW: FEATURE SENSITIVITY ANALYSIS ──
        st.divider()
        st.subheader("🎯 Feature Sensitivity (Global Risk Drivers)")
        st.markdown("Mathematical correlation between inputs and final Fuzzy Risk Score.")
        
        # Calculate correlations
        tenure_col = "Tenure" if "Tenure" in df.columns else "tenure"
        support_col = "Support Calls" if "Support Calls" in df.columns else "SupportCalls"
        corr_cols = [tenure_col, "Extracted_Monthly_Charges", support_col, "Fuzzy_Risk_Score"]
        corr_cols = [c for c in corr_cols if c in df.columns]
        
        if len(corr_cols) > 1:
            corr_matrix = df[corr_cols].corr()
            risk_corrs = corr_matrix["Fuzzy_Risk_Score"].drop("Fuzzy_Risk_Score").sort_values()
            
            fig_corr, ax_corr = plt.subplots(figsize=(8, 3))
            colors = ['#e74c3c' if x > 0 else '#2ecc71' for x in risk_corrs.values]
            ax_corr.barh(risk_corrs.index, risk_corrs.values, color=colors)
            ax_corr.set_xlabel("Pearson Correlation with Churn Risk")
            ax_corr.spines['top'].set_visible(False)
            ax_corr.spines['right'].set_visible(False)
            st.pyplot(fig_corr)

        # ── INTERACTIVE 3D CONTROL SURFACE ──
        st.divider()
        st.subheader("🌐 3D Fuzzy Logic Control Surface")
        st.markdown("Interactive topographical map of the Rule Engine. Rotate to explore!")
        
        plot_df = df.dropna(subset=[tenure_col, "Extracted_Monthly_Charges", "Fuzzy_Risk_Score"]).copy()
        
        if len(plot_df) > 10:
            # We sample data so the browser doesn't crash on 440k points
            sample_df = plot_df.sample(n=min(5000, len(plot_df)), random_state=42)
            
            # Create Plotly 3D Scatter/Surface representation
            fig_3d = go.Figure(data=[go.Mesh3d(
                x=sample_df[tenure_col],
                y=sample_df["Extracted_Monthly_Charges"],
                z=sample_df["Fuzzy_Risk_Score"],
                opacity=0.7,
                color='rgba(243, 156, 18, 0.5)',
                colorscale='Viridis',
                intensity=sample_df["Fuzzy_Risk_Score"]
            )])
            
            fig_3d.update_layout(
                scene=dict(
                    xaxis_title='Tenure (Months)',
                    yaxis_title='Monthly Charges ($)',
                    zaxis_title='Risk Score'
                ),
                margin=dict(l=0, r=0, b=0, t=0),
                height=500
            )
            st.plotly_chart(fig_3d, use_container_width=True)

        # ── CWW SEGMENT SUMMARIES ──
        st.divider()
        st.subheader("📝 Computing With Words: Executive Segment Summaries")
        
        banned_cols = ["CustomerID", "Fuzzy_Risk_Score", "Risk_Category", "Total Spend", "Age", "MonthlyCharges", "Extracted_Monthly_Charges", "Usage Frequency", "Last Interaction", "Tenure"]
        available_segments = [col for col in df.columns if col not in banned_cols and df[col].nunique() < 20]
        
        if available_segments:
            segment_col = st.selectbox("Choose a feature to segment by:", available_segments, index=0)
            if segment_col:
                grouped = df.groupby(segment_col)
                for segment_name, group_df in grouped:
                    segment_scores = group_df["Fuzzy_Risk_Score"].tolist()
                    if len(segment_scores) > 5:
                        summary = summarise_segment(segment_scores, segment_label=f"{segment_col} = {segment_name}")
                        with st.container(border=True):
                            st.markdown(f"### {segment_name} (n={len(segment_scores):,})")
                            st.markdown(f"**{summary['headline']}**")

# ==========================================
# TAB 3: ENGINE ARCHITECTURE (Fuzzy Sets)
# ==========================================
with tab3:
    st.header("⚙️ Fuzzy Logic Engine Architecture")
    st.markdown("Visualizing the internal Membership Functions (MFs) defined in `config.py`.")
    st.info("This proves that inputs are mapped to continuous linguistic variables, overcoming the limitations of rigid boolean logic.")

    import skfuzzy as fuzz
    
    # Iterate through the config file and dynamically plot the fuzzy sets
    for var_name, terms in MF_PARAMS.items():
        with st.expander(f"Variable: {var_name.upper()}", expanded=True):
            fig_mf, ax_mf = plt.subplots(figsize=(8, 3))
            lo, hi = UNIVERSE[var_name]
            x_universe = np.linspace(lo, hi, 500)
            
            colors = ['#3498db', '#e67e22', '#2ecc71', '#9b59b6', '#e74c3c']
            color_idx = 0
            
            for term_name, mf_info in terms.items():
                mf_type, params = mf_info
                
                # Reconstruct the skfuzzy array based on the type
                if mf_type == "trimf":
                    mf_array = fuzz.trimf(x_universe, params)
                elif mf_type == "trapmf":
                    mf_array = fuzz.trapmf(x_universe, params)
                elif mf_type == "gaussmf":
                    mf_array = fuzz.gaussmf(x_universe, params[0], params[1])
                else:
                    continue
                
                ax_mf.plot(x_universe, mf_array, label=term_name, color=colors[color_idx % len(colors)], linewidth=2.5)
                ax_mf.fill_between(x_universe, 0, mf_array, alpha=0.1, color=colors[color_idx % len(colors)])
                color_idx += 1
                
            ax_mf.set_title(f"Membership Functions for {var_name}")
            ax_mf.set_ylabel("Degree of Membership (μ)")
            ax_mf.set_ylim(0, 1.05)
            ax_mf.set_xlim(lo, hi)
            ax_mf.legend(loc='upper right')
            ax_mf.grid(True, alpha=0.3)
            ax_mf.spines['top'].set_visible(False)
            ax_mf.spines['right'].set_visible(False)
            
            st.pyplot(fig_mf)