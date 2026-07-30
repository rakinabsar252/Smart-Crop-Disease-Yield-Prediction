"""
📊 Dashboard — aggregates evaluation results from all four modules.
Reads the metrics JSON / comparison charts each module's evaluate_*.py
script produces in reports/. Shows "not available yet" for any module
that hasn't been trained/evaluated, instead of erroring out.
"""

import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st

from utils.sidebar_theme import apply_sidebar_theme
import pandas as pd

from utils.dashboard_data import load_module_metrics, find_existing_charts
from utils.report_generator import generate_dashboard_pdf

st.set_page_config(page_title="AI Dashboard", page_icon="📊", layout="wide")

apply_sidebar_theme()

st.markdown("## 📊 AI Dashboard")
st.write("A live summary of every module's trained models and evaluation results.")
st.write("---")

metrics = load_module_metrics()
charts = find_existing_charts()

# ---------------------------------------------------------------------------
# KPI cards — one per module, showing its best model's primary metric
# ---------------------------------------------------------------------------
cols = st.columns(4)
for col, (module_name, entry) in zip(cols, metrics.items()):
    with col:
        if entry["available"]:
            value_pct = entry["best_value"] * 100
            st.markdown(
                f"""<div class="metric-card">
                <b>{module_name}</b><br>
                {entry['primary_label']}: <span style="color:#2E7D32;font-size:1.3rem;font-weight:700;">{value_pct:.1f}%</span><br>
                <span style="font-size:0.85rem;color:#555;">Best model: {entry['best_model']}</span>
                </div>""",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""<div class="metric-card">
                <b>{module_name}</b><br>
                <span style="color:#999;">Not trained yet</span>
                </div>""",
                unsafe_allow_html=True,
            )

st.write("")
st.write("---")

dl_col, _ = st.columns([1, 3])
with dl_col:
    dashboard_pdf = generate_dashboard_pdf(metrics)
    st.download_button(
        "📄 Download Dashboard Report (PDF)", data=dashboard_pdf,
        file_name="dashboard_summary_report.pdf",
        mime="application/pdf", use_container_width=True,
    )

st.write("---")

# ---------------------------------------------------------------------------
# Per-module detail tables + charts
# ---------------------------------------------------------------------------
st.markdown("### 📈 Model Comparison by Module")

tabs = st.tabs(list(metrics.keys()))

for tab, (module_name, entry) in zip(tabs, metrics.items()):
    with tab:
        if not entry["available"]:
            st.info(
                f"No evaluation results yet for **{module_name}**. "
                f"Train and evaluate its models first (see README), then reload this page."
            )
            continue

        df = pd.DataFrame(entry["models"]).T
        df.index.name = "Model"
        st.dataframe(
            df.style.format("{:.4f}").highlight_max(
                subset=[entry["primary_metric"]] if entry["primary_metric"] in df.columns else None,
                color="#A5D6A7",
            ),
            use_container_width=True,
        )

        # Native bar chart of the primary metric across models (always available)
        if entry["primary_metric"] in df.columns:
            st.bar_chart(df[entry["primary_metric"]])

        # Additional saved comparison chart image, if that module's
        # evaluate_*.py script has been run
        for chart_path in charts.get(module_name, []):
            if os.path.exists(chart_path):
                st.image(chart_path, use_column_width=True)

st.write("---")
st.caption(
    "This dashboard reflects whatever models have been trained and evaluated so far. "
    "Re-run the relevant `train_*` and `evaluate_*` scripts, then reload this page to refresh it."
)