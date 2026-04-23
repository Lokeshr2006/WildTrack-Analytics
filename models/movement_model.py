"""
models/movement_model.py - Random Forest model for habitat priority prediction
"""
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import joblib, os

FEATURE_COLS = ["animal_count","movement_freq","avg_speed","hunting_events",
                "habitat_quality","human_activity","water_proximity",
                "threat_count","high_threats"]

class WildTrackModel:
    def __init__(self):
        self.model   = RandomForestClassifier(n_estimators=100, max_depth=8,
                                              random_state=42, class_weight="balanced")
        self.scaler  = StandardScaler()
        self.kmeans  = KMeans(n_clusters=4, random_state=42, n_init=10)
        self.is_trained = False

    def train(self, df):
        X = df[FEATURE_COLS].fillna(0)
        y = df["priority_label"]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y)
        X_train_s = self.scaler.fit_transform(X_train)
        X_test_s  = self.scaler.transform(X_test)
        self.model.fit(X_train_s, y_train)
        self.is_trained = True
        y_pred = self.model.predict(X_test_s)
        print("\n📊 Model Evaluation:")
        print(classification_report(y_test, y_pred, target_names=["Low Priority","High Priority"]))
        return {
            "accuracy": self.model.score(X_test_s, y_test),
            "report": classification_report(y_test, y_pred, output_dict=True),
            "confusion_matrix": confusion_matrix(y_test, y_pred),
        }

    def predict(self, df):
        if not self.is_trained:
            raise RuntimeError("Model not trained. Call train() first.")
        X = df[FEATURE_COLS].fillna(0)
        X_s = self.scaler.transform(X)
        df = df.copy()
        df["priority_score"]  = self.model.predict_proba(X_s)[:,1]
        df["priority_label"]  = self.model.predict(X_s)
        df["priority_level"]  = df["priority_score"].apply(
            lambda s: "🔴 CRITICAL" if s>=0.75 else "🟡 MONITOR" if s>=0.45 else "🟢 STABLE")
        # Movement clustering
        coords = df[["lat","lon"]].values
        df["zone_cluster"] = self.kmeans.fit_predict(coords)
        return df

    def feature_importance(self):
        return pd.DataFrame({
            "feature": FEATURE_COLS,
            "importance": self.model.feature_importances_
        }).sort_values("importance", ascending=False)

    def detect_migration_patterns(self, tracking_df):
        """Detect migration corridors from tracking data."""
        patterns = []
        for animal_id, group in tracking_df.groupby("animal_id"):
            group = group.sort_values("timestamp")
            if len(group) < 5:
                continue
            lat_range = group["latitude"].max() - group["latitude"].min()
            lon_range = group["longitude"].max() - group["longitude"].min()
            avg_speed = group["speed_kmh"].mean()
            patterns.append({
                "animal_id": animal_id,
                "species": group["species"].iloc[0],
                "total_points": len(group),
                "lat_range_km": round(lat_range * 111, 2),
                "lon_range_km": round(lon_range * 111, 2),
                "avg_speed_kmh": round(avg_speed, 2),
                "dominant_activity": group["activity"].mode()[0],
                "home_lat": round(group["latitude"].mean(), 4),
                "home_lon": round(group["longitude"].mean(), 4),
                "migration_score": round(min((lat_range + lon_range) * 50, 1.0), 3),
            })
        return pd.DataFrame(patterns)

    def save(self, path="models/wildtrack_model.pkl"):
        joblib.dump({"model":self.model,"scaler":self.scaler,"kmeans":self.kmeans}, path)
        print(f"✅ Model saved to {path}")

    def load(self, path="models/wildtrack_model.pkl"):
        if os.path.exists(path):
            data = joblib.load(path)
            self.model=data["model"]; self.scaler=data["scaler"]; self.kmeans=data["kmeans"]
            self.is_trained = True
        else:
            raise FileNotFoundError(f"No model at {path}")