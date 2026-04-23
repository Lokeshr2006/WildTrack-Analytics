"""
data/sample_data.py - Generates synthetic wildlife tracking data
"""
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random


def generate_tracking_data(n=500, seed=42):
    np.random.seed(seed); random.seed(seed)
    species_list = ["Lion", "Leopard", "Cheetah", "Snow Leopard", "Tiger"]
    animal_ids = [f"{s[:3].upper()}-{100+i}" for i, s in enumerate(random.choices(species_list, k=20))]
    records = []
    base_date = datetime(2022, 1, 1)
    for animal_id in animal_ids:
        sp = animal_id[:3]
        center_lat = np.random.uniform(-3.0, -1.0)
        center_lon = np.random.uniform(36.5, 38.5)
        for i in range(n // 20):
            lat = center_lat + np.random.normal(0, 0.15)
            lon = center_lon + np.random.normal(0, 0.15)
            date = base_date + timedelta(days=random.randint(0, 730), hours=random.randint(0, 23))
            records.append({
                "animal_id": animal_id,
                "species": next((s for s in species_list if s[:3].upper() == sp), "Unknown"),
                "latitude": round(lat, 6),
                "longitude": round(lon, 6),
                "timestamp": date,
                "speed_kmh": round(np.random.uniform(0, 60), 2),
                "activity": random.choices(["resting","hunting","moving","feeding"], weights=[40,20,30,10])[0],
                "collar_id": f"COL-{random.randint(1000,9999)}",
            })
    return pd.DataFrame(records).sort_values("timestamp").reset_index(drop=True)


def generate_habitat_data(n=300, seed=42):
    np.random.seed(seed); random.seed(seed)
    lats = np.random.uniform(-3.5, -0.5, n)
    lons = np.random.uniform(36.0, 39.0, n)
    habitat_types = random.choices(["savanna","forest","grassland","wetland","scrubland"],
                                    weights=[30,25,20,15,10], k=n)
    quality_map = {"savanna":0.8,"forest":0.9,"grassland":0.7,"wetland":0.6,"scrubland":0.5}
    return pd.DataFrame({
        "habitat_id": [f"HAB-{1000+i}" for i in range(n)],
        "latitude": lats, "longitude": lons,
        "habitat_type": habitat_types,
        "quality_score": [round(quality_map[h] + np.random.uniform(-0.1,0.1),2) for h in habitat_types],
        "vegetation_index": np.round(np.random.uniform(0.2, 0.9, n), 3),
        "water_proximity_km": np.round(np.random.uniform(0.1, 20.0, n), 2),
        "human_activity_index": np.round(np.random.uniform(0.0, 1.0, n), 2),
        "prey_density": random.choices(["low","medium","high"], weights=[30,40,30], k=n),
    })


def generate_threat_data(n=200, seed=42):
    np.random.seed(seed); random.seed(seed)
    lats = np.random.uniform(-3.5, -0.5, n)
    lons = np.random.uniform(36.0, 39.0, n)
    threat_types = random.choices(["poaching","habitat_loss","human_conflict","disease","drought"],
                                   weights=[35,25,20,10,10], k=n)
    severity = ["high" if t in ["poaching","human_conflict"] else "medium" if t=="habitat_loss" else "low"
                for t in threat_types]
    base_date = datetime(2022, 1, 1)
    return pd.DataFrame({
        "threat_id": [f"THR-{2000+i}" for i in range(n)],
        "latitude": lats, "longitude": lons,
        "threat_type": threat_types,
        "severity": severity,
        "date": [base_date + timedelta(days=random.randint(0,730)) for _ in range(n)],
        "reported_by": random.choices(["ranger","sensor","community","satellite"], k=n),
        "affected_species": random.choices(["Lion","Leopard","Cheetah","All"], weights=[25,25,25,25], k=n),
    })


def generate_environmental_data(n=400, seed=42):
    np.random.seed(seed); random.seed(seed)
    base_date = datetime(2022, 1, 1)
    dates = [base_date + timedelta(days=i*2) for i in range(n)]
    return pd.DataFrame({
        "date": dates,
        "temperature_c": np.round(np.random.uniform(15, 38, n), 1),
        "rainfall_mm": np.round(np.random.uniform(0, 120, n), 1),
        "humidity_pct": np.round(np.random.uniform(20, 90, n), 1),
        "drought_index": np.round(np.random.uniform(0, 1, n), 3),
        "ndvi_score": np.round(np.random.uniform(0.1, 0.9, n), 3),
    })


def build_feature_dataset(tracking, habitat, threats, environment):
    """Build ML-ready feature dataset by aggregating per grid cell."""
    lat_bins = np.arange(-3.5, -0.5, 0.15)
    lon_bins = np.arange(36.0, 39.0, 0.15)
    records = []
    for lat in lat_bins:
        for lon in lon_bins:
            tr = tracking[(tracking.latitude>=lat)&(tracking.latitude<lat+0.15)&
                          (tracking.longitude>=lon)&(tracking.longitude<lon+0.15)]
            ha = habitat[(habitat.latitude>=lat)&(habitat.latitude<lat+0.15)&
                         (habitat.longitude>=lon)&(habitat.longitude<lon+0.15)]
            th = threats[(threats.latitude>=lat)&(threats.latitude<lat+0.15)&
                         (threats.longitude>=lon)&(threats.longitude<lon+0.15)]
            animal_count     = tr["animal_id"].nunique() if len(tr)>0 else 0
            movement_freq    = len(tr)
            avg_speed        = round(tr["speed_kmh"].mean(),2) if len(tr)>0 else 0
            hunting_events   = len(tr[tr.activity=="hunting"]) if len(tr)>0 else 0
            habitat_quality  = round(ha["quality_score"].mean(),2) if len(ha)>0 else 0
            human_activity   = round(ha["human_activity_index"].mean(),2) if len(ha)>0 else 0
            water_proximity  = round(ha["water_proximity_km"].mean(),2) if len(ha)>0 else 0
            threat_count     = len(th)
            high_threats     = len(th[th.severity=="high"]) if len(th)>0 else 0
            label = 1 if (animal_count>=2 or threat_count>=2) else 0
            records.append({
                "lat": lat+0.075, "lon": lon+0.075,
                "animal_count": animal_count,
                "movement_freq": movement_freq,
                "avg_speed": avg_speed,
                "hunting_events": hunting_events,
                "habitat_quality": habitat_quality,
                "human_activity": human_activity,
                "water_proximity": water_proximity,
                "threat_count": threat_count,
                "high_threats": high_threats,
                "priority_label": label,
            })
    return pd.DataFrame(records)


if __name__ == "__main__":
    tracking    = generate_tracking_data()
    habitat     = generate_habitat_data()
    threats     = generate_threat_data()
    environment = generate_environmental_data()
    features    = build_feature_dataset(tracking, habitat, threats, environment)
    print(f"Tracking points : {len(tracking)}")
    print(f"Habitat zones   : {len(habitat)}")
    print(f"Threat records  : {len(threats)}")
    print(f"Grid cells      : {len(features)} | Priority cells: {features.priority_label.sum()}")