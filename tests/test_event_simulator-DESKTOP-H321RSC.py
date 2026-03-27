"""
Unit tests for EventSimulator module (current API contract).
"""

import sys
import unittest
from datetime import datetime, timedelta
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from src.utils.event_simulator import EventSimulator, EventType, Severity, TransportEvent


class TestEventSimulator(unittest.TestCase):
    def setUp(self):
        self.simulator = EventSimulator(config={})

    def test_generate_daily_events_returns_list(self):
        events = self.simulator.generate_daily_events(datetime(2026, 3, 2, 10, 0))
        self.assertIsInstance(events, list)
        for event in events:
            self.assertIsInstance(event, TransportEvent)
            self.assertIsInstance(event.event_type, EventType)
            self.assertIsInstance(event.severity, Severity)

    def test_add_and_get_active_events(self):
        now = datetime.now()
        event = TransportEvent(
            event_id="test_event",
            event_type=EventType.TRAFFIC_CONGESTION,
            severity=Severity.MEDIUM,
            location="mumbai",
            affected_nodes=[],
            start_time=now - timedelta(minutes=5),
            duration_hours=1.0,
            impact_factors={"speed_reduction": 0.8},
            description="test",
        )
        self.simulator.add_event(event)

        active = self.simulator.get_active_events(now)
        self.assertTrue(any(e.event_id == "test_event" for e in active))

    def test_get_events_by_location_filters_correctly(self):
        now = datetime.now()
        event_a = TransportEvent(
            event_id="event_a",
            event_type=EventType.ACCIDENT,
            severity=Severity.LOW,
            location="mumbai",
            affected_nodes=[],
            start_time=now - timedelta(minutes=10),
            duration_hours=1.0,
            impact_factors={},
            description="a",
        )
        event_b = TransportEvent(
            event_id="event_b",
            event_type=EventType.ACCIDENT,
            severity=Severity.LOW,
            location="pune",
            affected_nodes=[],
            start_time=now - timedelta(minutes=10),
            duration_hours=1.0,
            impact_factors={},
            description="b",
        )
        self.simulator.add_event(event_a)
        self.simulator.add_event(event_b)

        mumbai_events = self.simulator.get_events_by_location("mumbai", now)
        self.assertTrue(all(e.location == "mumbai" for e in mumbai_events))

    def test_calculate_event_impact_returns_expected_shape(self):
        now = datetime.now()
        event = TransportEvent(
            event_id="impact_test",
            event_type=EventType.TRAFFIC_CONGESTION,
            severity=Severity.HIGH,
            location="mumbai",
            affected_nodes=[],
            start_time=now - timedelta(minutes=10),
            duration_hours=2.0,
            impact_factors={"speed_reduction": 0.5, "cost_increase": 1.5},
            description="impact",
        )
        self.simulator.add_event(event)

        segments = [{"mode": "road", "location": "mumbai", "distance_km": 10}]
        impact = self.simulator.calculate_event_impact(segments, now)

        self.assertIn("time_multiplier", impact)
        self.assertIn("cost_multiplier", impact)
        self.assertIn("co2_multiplier", impact)
        self.assertIn("affected_segments", impact)
        self.assertIn("warnings", impact)
        self.assertGreaterEqual(impact["time_multiplier"], 1.0)

    def test_rail_delay_event_increases_time_for_rail_segments(self):
        now = datetime.now()
        event = TransportEvent(
            event_id="rail_delay_test",
            event_type=EventType.RAIL_DELAY,
            severity=Severity.MEDIUM,
            location="mumbai",
            affected_nodes=[],
            start_time=now - timedelta(minutes=10),
            duration_hours=2.0,
            impact_factors={
                "delay_multiplier": 1.4,
                "yard_delay_hours": 2.0,
                "cost_increase": 1.2,
                "co2_increase": 1.05,
            },
            description="rail delay",
        )
        self.simulator.add_event(event)

        rail_segments = [{"mode": "rail", "location": "mumbai", "distance_km": 50}]
        impact = self.simulator.calculate_event_impact(rail_segments, now)
        self.assertGreater(impact["time_multiplier"], 1.0)
        self.assertGreater(impact["cost_multiplier"], 1.0)
        self.assertGreaterEqual(len(impact["affected_segments"]), 1)

    def test_random_generation_can_emit_rail_delay_events(self):
        self.simulator.event_probabilities = {EventType.RAIL_DELAY: 1.0}
        events = self.simulator._generate_random_events(datetime(2026, 3, 2, 10, 0))
        self.assertTrue(any(e.event_type == EventType.RAIL_DELAY for e in events))


if __name__ == "__main__":
    unittest.main()
