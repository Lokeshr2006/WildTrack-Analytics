"""
dashboard/app.py - WildTrack Analytics Streamlit Dashboard
Run: streamlit run dashboard/app.py
"""
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from streamlit_folium import st_folium

from data.sample_data import (generate_tracking_data, generate_habitat_data,
                               generate_threat_data, generate_environmental_data,
                               build_feature_dataset)
from models.movement_model import WildTrackModel
from utils.gis_analysis import (generate_conservation_alerts, build_wildtrack_map,
                                 compute_species_summary, compute_zone_summary)

st.set_page_config(page_title="WildTrack Analytics", page_icon="🐆", layout="wide")
st.markdown("""<style>
.alert-critical{background:#3d0c0c;border-left:4px solid #e63946;padding:8px;border-radius:6px;margin:4px 0}
.alert-monitor{background:#3d2c00;border-left:4px solid #f4a261;padding:8px;border-radius:6px;margin:4px 0}
</style>""", unsafe_allow_html=True)

@st.cache_resource
def load_pipeline():
    tracking    = generate_tracking_data()
    habitat     = generate_habitat_data()
    threats     = generate_threat_data()
    environment = generate_environmental_data()
    features    = build_feature_dataset(tracking, habitat, threats, environment)
    model       = WildTrackModel()
    model.train(features)
    predictions = model.predict(features)
    alerts      = generate_conservation_alerts(predictions, threats)
    zone_sum    = compute_zone_summary(predictions)
    species_sum = compute_species_summary(tracking)
    migration   = model.detect_migration_patterns(tracking)
    return tracking, habitat, threats, environment, predictions, alerts, zone_sum, species_sum, migration, model

tracking, habitat, threats, environment, predictions, alerts, zone_sum, species_sum, migration, model = load_pipeline()

# Sidebar
with st.sidebar:
    st.markdown("## 🐆 WildTrack Analytics")
    st.markdown("**Wildlife Conservation | Panthera**")
    st.divider()
    threshold = st.slider("Alert Threshold", 0.4, 0.95, 0.65, 0.05)
    species_filter = st.multiselect("Filter Species",
        options=tracking["species"].unique().tolist(),
        default=tracking["species"].unique().tolist())
    st.divider()
    st.write(f"📍 Tracking Points: `{len(tracking)}`")
    st.write(f"🌿 Habitat Zones: `{len(habitat)}`")
    st.write(f"⚠️ Threat Records: `{len(threats)}`")
    st.write(f"🗺️ Grid Cells: `{len(predictions)}`")

# Header
st.markdown("# 🐆 WildTrack Analytics — Wildlife Conservation Dashboard")
st.caption("Developed for Panthera | GIS · ML · Animal Movement Analysis")
st.divider()

# KPIs
c1,c2,c3,c4,c5,c6 = st.columns(6)
c1.metric("🔴 Critical Zones",   zone_sum["critical_zones"])
c2.metric("🟡 Monitor Zones",    zone_sum["monitor_zones"])
c3.metric("🟢 Stable Zones",     zone_sum["stable_zones"])
c4.metric("🐾 Animals Tracked",  zone_sum["total_animals_tracked"])
c5.metric("⚠️ Total Threats",    zone_sum["total_threats"])
c6.metric("📈 Max Priority",     f"{zone_sum['max_priority']:.0%}")
st.divider()

# Map + Alerts
col_map, col_alerts = st.columns([3,1])
with col_map:
    st.subheader("🗺️ Conservation Zone Map")
    filtered_tracking = tracking[tracking["species"].isin(species_filter)]
    st_folium(build_wildtrack_map(predictions, filtered_tracking, threats), width=750, height=500)

with col_alerts:
    st.subheader("🚨 Active Alerts")
    filtered_alerts = alerts[alerts["priority_score"] >= threshold].head(15)
    for _, row in filtered_alerts.iterrows():
        css = "alert-critical" if row["alert_type"]=="MIGRATION HOTSPOT" else "alert-monitor"
        st.markdown(f"""<div class="{css}">
        <b>{row['alert_id']}</b><br>
        {row['alert_type']}<br>
        📍 ({row['lat']:.2f}, {row['lon']:.2f})<br>
        Priority: <b>{row['priority_score']:.0%}</b><br>
        ➡️ {row['action']}
        </div>""", unsafe_allow_html=True)

st.divider()

# Charts Row 1
st.subheader("📊 Species & Movement Analytics")
ch1, ch2, ch3 = st.columns(3)

with ch1:
    st.markdown("**Animals by Species**")
    fig, ax = plt.subplots(figsize=(4,3), facecolor="#0f1117")
    ax.set_facecolor("#0f1117")
    sc = tracking["species"].value_counts()
    colors = ["#e63946","#f4a261","#2a9d8f","#e9c46a","#a8dadc"]
    ax.barh(sc.index, sc.values, color=colors[:len(sc)])
    ax.tick_params(colors="white", labelsize=8)
    [s.set_visible(False) for s in ax.spines.values()]
    st.pyplot(fig)

with ch2:
    st.markdown("**Activity Distribution**")
    fig2, ax2 = plt.subplots(figsize=(4,3), facecolor="#0f1117")
    ax2.set_facecolor("#0f1117")
    ac = tracking["activity"].value_counts()
    ax2.pie(ac.values, labels=ac.index, autopct="%1.0f%%",
            colors=["#e63946","#f4a261","#2a9d8f","#e9c46a"],
            textprops={"color":"white","fontsize":8})
    st.pyplot(fig2)

with ch3:
    st.markdown("**Threat Types**")
    fig3, ax3 = plt.subplots(figsize=(4,3), facecolor="#0f1117")
    ax3.set_facecolor("#0f1117")
    tc = threats["threat_type"].value_counts()
    ax3.barh(tc.index, tc.values, color="#e63946")
    ax3.tick_params(colors="white", labelsize=8)
    [s.set_visible(False) for s in ax3.spines.values()]
    st.pyplot(fig3)

# Charts Row 2
st.subheader("🌿 Habitat & Environment")
ch4, ch5, ch6 = st.columns(3)

with ch4:
    st.markdown("**Feature Importance**")
    fi = model.feature_importance()
    fig4, ax4 = plt.subplots(figsize=(4,3), facecolor="#0f1117")
    ax4.set_facecolor("#0f1117")
    colors4 = ["#e63946" if i==0 else "#a8dadc" for i in range(len(fi))]
    ax4.barh(fi["feature"], fi["importance"], color=colors4)
    ax4.tick_params(colors="white", labelsize=7)
    [s.set_visible(False) for s in ax4.spines.values()]
    st.pyplot(fig4)

with ch5:
    st.markdown("**Habitat Quality by Type**")
    fig5, ax5 = plt.subplots(figsize=(4,3), facecolor="#0f1117")
    ax5.set_facecolor("#0f1117")
    hq = habitat.groupby("habitat_type")["quality_score"].mean().sort_values()
    ax5.barh(hq.index, hq.values, color="#2a9d8f")
    ax5.tick_params(colors="white", labelsize=8)
    [s.set_visible(False) for s in ax5.spines.values()]
    st.pyplot(fig5)

with ch6:
    st.markdown("**Temperature Trend**")
    fig6, ax6 = plt.subplots(figsize=(4,3), facecolor="#0f1117")
    ax6.set_facecolor("#0f1117")
    env_sample = environment.head(100)
    ax6.plot(range(len(env_sample)), env_sample["temperature_c"], color="#f4a261", linewidth=1.5)
    ax6.fill_between(range(len(env_sample)), env_sample["temperature_c"], alpha=0.3, color="#f4a261")
    ax6.tick_params(colors="white", labelsize=8)
    [s.set_visible(False) for s in ax6.spines.values()]
    st.pyplot(fig6)

st.divider()

# Migration Patterns Table
st.subheader("🦁 Migration Patterns")
st.dataframe(migration.sort_values("migration_score", ascending=False), use_container_width=True)

st.divider()

# Species Summary Table
st.subheader("📋 Species Summary")
st.dataframe(species_sum, use_container_width=True)

st.caption("WildTrack Analytics © 2024 | Panthera Wildlife Conservation")