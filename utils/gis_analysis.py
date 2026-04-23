"""
utils/gis_analysis.py - GIS analysis, maps, and alert generation
"""
import pandas as pd
import numpy as np
import folium
from folium.plugins import HeatMap, MarkerCluster
from datetime import datetime


def generate_conservation_alerts(predictions, threats, threshold=0.65):
    """Generate alerts for high-priority conservation zones."""
    alerts = predictions[predictions["priority_score"] >= threshold].copy()
    alerts = alerts.sort_values("priority_score", ascending=False).reset_index(drop=True)
    alerts["alert_id"]   = [f"WLD-{3000+i}" for i in range(len(alerts))]
    alerts["timestamp"]  = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    alerts["alert_type"] = alerts["priority_score"].apply(
        lambda s: "MIGRATION HOTSPOT" if s>=0.85 else "THREAT ZONE" if s>=0.75 else "MONITOR ZONE")
    alerts["action"]     = alerts["alert_type"].apply(
        lambda t: "Deploy patrol immediately" if t=="MIGRATION HOTSPOT"
                  else "Increase monitoring" if t=="THREAT ZONE"
                  else "Schedule survey")
    return alerts[["alert_id","lat","lon","priority_score","alert_type","action","timestamp",
                   "animal_count","threat_count"]]


def build_wildtrack_map(predictions, tracking, threats):
    """Build interactive conservation map."""
    m = folium.Map(
        location=[tracking["latitude"].mean(), tracking["longitude"].mean()],
        zoom_start=8, tiles="CartoDB positron"
    )

    # Heatmap of animal activity
    heat_data = [[r["latitude"],r["longitude"],0.8] for _,r in tracking.iterrows()]
    HeatMap(heat_data, name="Animal Activity", radius=15, blur=12,
            gradient={"0.3":"green","0.6":"yellow","0.9":"red"}).add_to(m)

    # Priority zone circles
    for _,r in predictions[predictions["priority_score"]>=0.65].iterrows():
        color = "red" if r["priority_score"]>=0.75 else "orange"
        folium.Circle(
            location=[r["lat"],r["lon"]], radius=8000,
            color=color, fill=True, fill_opacity=0.2,
            tooltip=f"Priority: {r['priority_score']:.0%} | Animals: {r['animal_count']} | Threats: {r['threat_count']}"
        ).add_to(m)

    # Animal tracking markers
    cluster = MarkerCluster(name="Animal Tracking").add_to(m)
    species_colors = {"Lion":"red","Leopard":"orange","Cheetah":"green",
                      "Snow Leopard":"blue","Tiger":"purple","Unknown":"gray"}
    for _,r in tracking.sample(min(200, len(tracking))).iterrows():
        folium.Marker(
            location=[r["latitude"],r["longitude"]],
            popup=f"{r['species']} | {r['animal_id']}<br>Activity: {r['activity']}<br>Speed: {r['speed_kmh']} km/h",
            icon=folium.Icon(color=species_colors.get(r["species"],"gray"), icon="paw", prefix="fa"),
        ).add_to(cluster)

    # Threat markers
    threat_cluster = MarkerCluster(name="Threats").add_to(m)
    threat_colors  = {"poaching":"red","habitat_loss":"orange","human_conflict":"darkred",
                      "disease":"purple","drought":"beige"}
    for _,r in threats.iterrows():
        folium.Marker(
            location=[r["latitude"],r["longitude"]],
            popup=f"THREAT: {r['threat_type'].upper()}<br>Severity: {r['severity']}<br>Species: {r['affected_species']}",
            icon=folium.Icon(color=threat_colors.get(r["threat_type"],"gray"), icon="warning-sign"),
        ).add_to(threat_cluster)

    folium.LayerControl().add_to(m)
    return m


def compute_species_summary(tracking):
    """Return per-species statistics."""
    summary = []
    for species, group in tracking.groupby("species"):
        summary.append({
            "species": species,
            "total_records": len(group),
            "unique_animals": group["animal_id"].nunique(),
            "avg_speed_kmh": round(group["speed_kmh"].mean(), 2),
            "dominant_activity": group["activity"].mode()[0],
            "lat_range": round((group["latitude"].max()-group["latitude"].min())*111, 1),
            "lon_range": round((group["longitude"].max()-group["longitude"].min())*111, 1),
        })
    return pd.DataFrame(summary)


def compute_zone_summary(predictions):
    """Return overall zone statistics."""
    critical = predictions[predictions["priority_score"]>=0.75]
    monitor  = predictions[(predictions["priority_score"]>=0.45)&(predictions["priority_score"]<0.75)]
    stable   = predictions[predictions["priority_score"]<0.45]
    return {
        "total_zones": len(predictions),
        "critical_zones": len(critical),
        "monitor_zones": len(monitor),
        "stable_zones": len(stable),
        "max_priority": round(predictions["priority_score"].max(), 3),
        "avg_priority": round(predictions["priority_score"].mean(), 3),
        "total_animals_tracked": int(predictions["animal_count"].sum()),
        "total_threats": int(predictions["threat_count"].sum()),
    }