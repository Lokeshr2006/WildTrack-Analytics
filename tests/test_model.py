"""
tests/test_model.py - Unit Tests for WildTrack Analytics
"""
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import unittest
import pandas as pd

from data.sample_data import (generate_tracking_data, generate_habitat_data,
                               generate_threat_data, generate_environmental_data,
                               build_feature_dataset)
from models.movement_model import WildTrackModel
from utils.gis_analysis import generate_conservation_alerts, compute_zone_summary


class TestData(unittest.TestCase):
    def test_tracking(self):
        df = generate_tracking_data(n=100)
        self.assertGreater(len(df), 0)
        self.assertIn("species", df.columns)
        self.assertIn("activity", df.columns)

    def test_habitat(self):
        df = generate_habitat_data(n=50)
        self.assertIn("quality_score", df.columns)

    def test_threats(self):
        df = generate_threat_data(n=50)
        self.assertIn("severity", df.columns)

    def test_features(self):
        features = build_feature_dataset(
            generate_tracking_data(100), generate_habitat_data(50),
            generate_threat_data(50), generate_environmental_data(50))
        self.assertIn("priority_label", features.columns)


class TestModel(unittest.TestCase):
    def setUp(self):
        features = build_feature_dataset(
            generate_tracking_data(200), generate_habitat_data(100),
            generate_threat_data(100), generate_environmental_data(100))
        self.model = WildTrackModel()
        self.model.train(features)
        self.preds = self.model.predict(features)

    def test_trained(self):
        self.assertTrue(self.model.is_trained)

    def test_scores(self):
        self.assertTrue((self.preds["priority_score"].between(0, 1)).all())

    def test_priority_levels(self):
        self.assertIn("priority_level", self.preds.columns)

    def test_migration(self):
        tracking = generate_tracking_data(200)
        migration = self.model.detect_migration_patterns(tracking)
        self.assertIn("migration_score", migration.columns)


class TestAlerts(unittest.TestCase):
    def test_zone_summary(self):
        dummy = pd.DataFrame({
            "priority_score": [0.9, 0.6, 0.3, 0.8, 0.1],
            "animal_count": [5, 2, 0, 3, 1],
            "threat_count": [3, 1, 0, 2, 0],
        })
        s = compute_zone_summary(dummy)
        self.assertEqual(s["critical_zones"], 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)