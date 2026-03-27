"""
Unit tests for EnhancedACOOptimizer module (current API contract).
"""

import sys
import unittest
from datetime import datetime
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from src.algorithms.enhanced_aco_optimizer import EnhancedACOConfig, EnhancedACOOptimizer
from src.models.graph_builder import MultiModalGraph
from src.utils.event_simulator import EventSimulator
from src.utils.predictive_analytics import PredictiveAnalytics


class TestEnhancedACOOptimizer(unittest.TestCase):
    def setUp(self):
        config = {
            "transfer_penalties": {
                "road_to_rail": {"time_hours": 6.0, "cost_rupees": 2000.0},
                "rail_to_road": {"time_hours": 0.5, "cost_rupees": 300.0},
            },
            "road": {"avg_speed_kmh": 60.0, "cost_per_km": 8.0, "co2_per_km": 0.12},
            "rail": {"avg_speed_kmh": 80.0, "cost_per_km": 3.0, "co2_per_km": 0.04},
        }
        self.graph = MultiModalGraph(config)

        # Small connected graph
        self.graph.add_node(1, 19.0760, 72.8777, "Mumbai")
        self.graph.add_node(2, 18.5204, 73.8567, "Pune")
        self.graph.add_node(3, 23.0225, 72.5714, "Ahmedabad")
        self.graph.add_edge(1, 2, "road", 150, 60, 1200, 18)
        self.graph.add_edge(2, 3, "road", 500, 60, 4000, 60)
        self.graph.add_edge(1, 3, "rail", 480, 80, 1440, 19.2)

        self.predictive = PredictiveAnalytics(config)
        self.events = EventSimulator(config)

        self.enhanced_config = EnhancedACOConfig(
            num_ants=5,
            num_iterations=5,
            time_weight=0.4,
            cost_weight=0.4,
            co2_weight=0.2,
            enforce_terminal_transfers=False,
            max_transfers=4,
            risk_tolerance=0.5,
            confidence_threshold=0.7,
        )
        self.optimizer = EnhancedACOOptimizer(
            self.graph, self.enhanced_config, self.predictive, self.events
        )

    def test_initialization_exposes_compat_fields(self):
        self.assertEqual(self.optimizer.risk_tolerance, 0.5)
        self.assertEqual(self.optimizer.confidence_threshold, 0.7)

    def test_optimize_with_predictions_returns_routes(self):
        routes = self.optimizer.optimize_with_predictions(1, 3, datetime.now())
        self.assertIsInstance(routes, list)
        self.assertGreater(len(routes), 0)

        route = routes[0]
        self.assertIn("path", route)
        self.assertIn("time", route)
        self.assertIn("cost", route)
        self.assertIn("co2", route)
        self.assertIn("total_time", route)
        self.assertIn("total_cost", route)
        self.assertIn("total_co2", route)
        self.assertIn("fitness", route)
        self.assertIn("confidence_score", route)
        self.assertIn("risk_assessment", route)
        self.assertIn("normalization_scales", route)
        self.assertIn("simulated_factors", route)
        self.assertIn("detour_ratio", route)

    def test_risk_assessment_shape(self):
        assessment = self.optimizer._assess_route_risk([1, 2, 3], datetime.now())
        self.assertIn("overall_risk", assessment)
        self.assertIn("risk_score", assessment)
        self.assertIn("traffic_risk", assessment)
        self.assertIn("weather_risk", assessment)
        self.assertIn("event_risk", assessment)

    def test_route_confidence_range(self):
        confidence = self.optimizer._calculate_route_confidence([1, 2, 3], datetime.now())
        self.assertGreaterEqual(confidence, 0.0)
        self.assertLessEqual(confidence, 1.0)

    def test_enhanced_fallback_not_called_when_candidates_exist(self):
        self.optimizer.config.num_iterations = 0
        self.optimizer.config.num_ants = 1

        route = {
            "path": [1, 3],
            "time": 8.0,
            "cost": 1400.0,
            "co2": 20.0,
            "distance": 480.0,
            "fitness": 1.0,
            "transfers": 0,
            "detour_ratio": 1.0,
            "normalization_scales": dict(self.optimizer.normalization_scales),
        }
        self.optimizer._get_enhanced_candidate_routes = lambda *_args, **_kwargs: [route]

        calls = {"count": 0}

        def _fallback(*_args, **_kwargs):
            calls["count"] += 1
            return None

        self.optimizer._build_shortest_path_solution = _fallback
        routes = self.optimizer.optimize_with_predictions(1, 3, datetime.now())
        self.assertGreater(len(routes), 0)
        self.assertEqual(calls["count"], 0)

    def test_dynamic_weight_is_lazy_cached(self):
        edge_attrs = {
            "mode": "road",
            "distance_km": 10.0,
            "start_lat": 19.0,
            "start_lon": 72.9,
        }
        now = datetime.now().replace(minute=15, second=0, microsecond=0)
        self.optimizer._update_dynamic_weights(now)
        self.assertEqual(len(self.optimizer.dynamic_weights), 0)

        value1 = self.optimizer._get_dynamic_weight((1, 2), edge_attrs, now)
        value2 = self.optimizer._get_dynamic_weight((1, 2), edge_attrs, now)
        self.assertGreater(value1, 0.0)
        self.assertEqual(value1, value2)
        self.assertEqual(len(self.optimizer.dynamic_weights), 1)


if __name__ == "__main__":
    unittest.main()
