"""
main.py - WildTrack Analytics Main Pipeline
"""
import os
from data.sample_data import (generate_tracking_data, generate_habitat_data,
                               generate_threat_data, generate_environmental_data,
                               build_feature_dataset)
from models.movement_model import WildTrackModel
from utils.gis_analysis import (generate_conservation_alerts, build_wildtrack_map,
                                 compute_zone_summary)

def run_pipeline():
    print("=" * 60)
    print("🐆  WildTrack Analytics — Wildlife Conservation Pipeline")
    print("=" * 60)

    print("\n[1/4] Generating data...")
    tracking    = generate_tracking_data()
    habitat     = generate_habitat_data()
    threats     = generate_threat_data()
    environment = generate_environmental_data()
    features    = build_feature_dataset(tracking, habitat, threats, environment)
    print(f"      Tracking points : {len(tracking)}")
    print(f"      Habitat zones   : {len(habitat)}")
    print(f"      Threats         : {len(threats)}")
    print(f"      Grid cells      : {len(features)}")

    print("\n[2/4] Training model...")
    model = WildTrackModel()
    results = model.train(features)
    print(f"      Accuracy: {results['accuracy']:.2%}")
    os.makedirs("models", exist_ok=True)
    model.save("models/wildtrack_model.pkl")

    print("\n[3/4] Generating predictions and alerts...")
    predictions = model.predict(features)
    alerts      = generate_conservation_alerts(predictions, threats)
    summary     = compute_zone_summary(predictions)
    migration   = model.detect_migration_patterns(tracking)

    print(f"\n📊 ZONE SUMMARY")
    print(f"   🔴 Critical Zones  : {summary['critical_zones']}")
    print(f"   🟡 Monitor Zones   : {summary['monitor_zones']}")
    print(f"   🟢 Stable Zones    : {summary['stable_zones']}")
    print(f"   🐾 Animals Tracked : {summary['total_animals_tracked']}")
    print(f"   🚨 Active Alerts   : {len(alerts)}")
    print(f"\n🦁 MIGRATION PATTERNS DETECTED: {len(migration)}")
    print(migration[["animal_id","species","migration_score","avg_speed_kmh"]].head(5).to_string(index=False))

    print("\n[4/4] Generating map and outputs...")
    os.makedirs("outputs", exist_ok=True)
    risk_map = build_wildtrack_map(predictions, tracking, threats)
    risk_map.save("outputs/wildtrack_map.html")
    alerts.to_csv("outputs/conservation_alerts.csv", index=False)
    migration.to_csv("outputs/migration_patterns.csv", index=False)
    print("      ✅ Map    → outputs/wildtrack_map.html")
    print("      ✅ Alerts → outputs/conservation_alerts.csv")
    print("      ✅ Migration → outputs/migration_patterns.csv")

    print("\n" + "=" * 60)
    print("✅  Pipeline complete!")
    print("👉  Run dashboard: streamlit run dashboard/app.py")
    print("=" * 60)

if __name__ == "__main__":
    run_pipeline()