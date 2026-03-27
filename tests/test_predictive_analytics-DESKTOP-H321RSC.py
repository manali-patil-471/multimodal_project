"""
Unit tests for PredictiveAnalytics module (current API contract).
"""

import os
import sys
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from src.utils.predictive_analytics import PredictiveAnalytics, WeatherImpact


class TestPredictiveAnalytics(unittest.TestCase):
    def setUp(self):
        self.config = {
            "apis": {
                "fuel_price": {
                    "default_prices": {
                        "mumbai_petrol": 102.5,
                        "pune_petrol": 104.2,
                        "ahmedabad_petrol": 96.8,
                        "diesel": 89.5,
                    }
                }
            }
        }
        self.analytics = PredictiveAnalytics(self.config)

    def test_get_traffic_factor_returns_valid_tuple(self):
        congestion, speed_reduction = self.analytics.get_traffic_factor(
            "mumbai", datetime(2026, 3, 2, 8, 0)
        )
        self.assertGreater(congestion, 0.0)
        self.assertGreater(speed_reduction, 0.0)

    def test_get_weather_impact_without_api_key_returns_default(self):
        with patch.dict(os.environ, {"OPENWEATHER_API_KEY": ""}, clear=False):
            analytics = PredictiveAnalytics(self.config)
            impact = analytics.get_weather_impact(19.0760, 72.8777, datetime.now())

        self.assertIsInstance(impact, WeatherImpact)
        self.assertEqual(impact.condition, "clear")
        self.assertEqual(impact.road_impact_factor, 1.0)
        self.assertEqual(impact.rail_impact_factor, 1.0)

    def test_get_fuel_price_returns_positive_value(self):
        self.assertGreater(self.analytics.get_fuel_price("mumbai", "petrol"), 0.0)
        self.assertGreater(self.analytics.get_fuel_price("mumbai", "diesel"), 0.0)
        self.assertGreater(self.analytics.get_fuel_price("unknown_city", "petrol"), 0.0)

    def test_calculate_dynamic_cost_returns_positive_value(self):
        road_cost = self.analytics.calculate_dynamic_cost(1000, 120, "road", "mumbai")
        rail_cost = self.analytics.calculate_dynamic_cost(1000, 120, "rail", "mumbai")
        self.assertGreater(road_cost, 0.0)
        self.assertGreater(rail_cost, 0.0)

    def test_predict_route_performance_returns_expected_keys(self):
        segments = [
            {
                "mode": "road",
                "distance_km": 100.0,
                "base_time_h": 2.0,
                "base_cost": 1200.0,
                "location_type": "mumbai",
                "city": "mumbai",
                "lat": 19.0760,
                "lon": 72.8777,
            }
        ]

        prediction = self.analytics.predict_route_performance(segments, datetime.now())
        self.assertIn("predicted_time_h", prediction)
        self.assertIn("predicted_cost", prediction)
        self.assertIn("predicted_co2", prediction)
        self.assertIn("confidence_score", prediction)
        self.assertGreater(prediction["predicted_time_h"], 0.0)


if __name__ == "__main__":
    unittest.main()
