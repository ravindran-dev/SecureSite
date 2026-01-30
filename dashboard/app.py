"""Streamlit dashboard for PPE detection demo."""
from __future__ import annotations

import json
from pathlib import Path

import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FRAME_PATH = ROOT / "outputs" / "annotated_frames" / "demo_frame.jpg"
METRICS_PATH = ROOT / "outputs" / "metrics.json"

st.set_page_config(page_title="SecureSite PPE Detection", layout="wide", initial_sidebar_state="collapsed")

# Custom CSS for compact layout
st.markdown("""
<style>
    .main > div {padding-top: 2rem;}
    h1 {font-size: 2rem; margin-bottom: 0.5rem;}
    h2 {font-size: 1.3rem; margin: 0.5rem 0;}
    h3 {font-size: 1.1rem; margin: 0.3rem 0;}
    .stMetric {background-color: rgba(28, 131, 225, 0.1); padding: 0.5rem; border-radius: 0.3rem;}
    .stMetric label {font-size: 0.8rem !important;}
    .stMetric [data-testid="stMetricValue"] {font-size: 1.3rem !important;}
    div[data-testid="stVerticalBlock"] > div {gap: 0.5rem;}
    .compact-text {font-size: 0.9rem; line-height: 1.4; margin: 0.2rem 0;}
    .status-box {padding: 0.8rem; border-radius: 0.5rem; background: rgba(0,0,0,0.2); margin: 0.5rem 0;}
</style>
""", unsafe_allow_html=True)

st.title("SecureSite: PPE & Zone Safety Monitor")

# Main layout
col_left, col_right = st.columns([1.4, 1], gap="medium")

with col_left:
    st.markdown("### Live Detection View")
    if FRAME_PATH.exists():
        st.image(Image.open(FRAME_PATH), use_container_width=True)
    else:
        st.info("Run `python -m app.main` to generate detection results")

with col_right:
    if METRICS_PATH.exists():
        data = json.loads(METRICS_PATH.read_text())
        preds = data.get("predictions", {})
        
        # Key metrics in compact row
        st.markdown("### Performance Metrics")
        m1, m2, m3 = st.columns(3)
        m1.metric("Accuracy", f"{data.get('accuracy', 0):.2f}", delta=None)
        m2.metric("Precision", f"{data.get('precision', 0):.2f}", delta=None)
        m3.metric("Recall", f"{data.get('recall', 0):.2f}", delta=None)
        
        # Detection counts
        st.markdown("### Detection Summary")
        d1, d2, d3 = st.columns(3)
        d1.metric("Workers", preds.get('person_count', 0))
        d2.metric("Helmets", preds.get('helmet_count', 0))
        d3.metric("Vests", preds.get('vest_count', 0))
        
        # PPE Compliance with progress bar
        st.markdown("### PPE Compliance")
        compliance = preds.get('ppe_compliance_ratio', 0)
        st.progress(compliance, text=f"{compliance*100:.0f}% Compliant")
        
        # Status indicators in compact format
        status_col1, status_col2 = st.columns(2)
        with status_col1:
            helmet_status = "Present" if preds.get('helmet_present') else "Missing"
            helmet_color = "green" if preds.get('helmet_present') else "orange"
            st.markdown(f'<div class="compact-text">Helmets: <span style="color:{helmet_color};font-weight:600">{helmet_status}</span></div>', unsafe_allow_html=True)
            vest_status = "Present" if preds.get('vest_present') else "Missing"
            vest_color = "green" if preds.get('vest_present') else "orange"
            st.markdown(f'<div class="compact-text">Vests: <span style="color:{vest_color};font-weight:600">{vest_status}</span></div>', unsafe_allow_html=True)
        
        with status_col2:
            zone_status = "Safe" if not preds.get('zone_violation') else "VIOLATION"
            zone_color = "green" if not preds.get('zone_violation') else "red"
            st.markdown(f'<div class="compact-text">Zone: <span style="color:{zone_color};font-weight:600">{zone_status}</span></div>', unsafe_allow_html=True)
            compliant = "Yes" if data.get('ppe_compliant') else "No"
            compliant_color = "green" if data.get('ppe_compliant') else "red"
            st.markdown(f'<div class="compact-text">Compliant: <span style="color:{compliant_color};font-weight:600">{compliant}</span></div>', unsafe_allow_html=True)
        
        # Expandable evaluation details
        with st.expander("Detailed Evaluation", expanded=False):
            eval_c1, eval_c2 = st.columns(2)
            with eval_c1:
                st.markdown(f"**Expected:**")
                st.markdown(f"- Helmets: {data.get('expected_helmets', 0)}")
                st.markdown(f"- Vests: {data.get('expected_vests', 0)}")
            with eval_c2:
                st.markdown(f"**Detection Rate:**")
                st.markdown(f"- Helmets: {data.get('helmet_detection_rate', 0)*100:.0f}%")
                st.markdown(f"- Vests: {data.get('vest_detection_rate', 0)*100:.0f}%")
    else:
        st.warning("No metrics available. Run detection first.")

# Footer
st.divider()
st.caption("Real-time PPE detection using YOLOv8 with color-based analysis | Single-frame demo for evaluation")
