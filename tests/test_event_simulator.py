"""
Unit tests for EventSimulator module
"""

import unittest
from unittest.mock import Mock, patch
from datetime import datetime, timedelta
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from utils.event_simulator import EventSimulator, EventType, EventSeverity


class TestEventSimulator(unittest.TestCase):
    """Test cases for EventSimulator class"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.config = {
            'event_simulation': {
                'enabled': True,
                'realistic_events': True,
                'event_types': {
                    'traffic_congestion': {
                        'probability': 0.25,
                        'severity_distribution': [0.4, 0.3, 0.2, 0.1]
                    },
                    'accidents': {
                        'probability': 0.08,
                        'severity_distribution': [0.5, 0.3, 0.15, 0.05]
                    },
                    'maintenance': {
                        'road_probability': 0.05,
                        'rail_probability': 0.03
                    },
                    'weather_disruptions': {
                        'monsoon_probability': 0.4,
                        'normal_probability': 0.15
                    },
                    'industrial_strikes': {
                        'probability': 0.05,
                        'industrial_areas': ['mumbai', 'pune', 'ahmedabad']
                    },
                    'festival_traffic': {
                        'probability': 0.2,
                        'festival_months': [8, 9, 10, 11]
                    }
                },
                'seasonal_effects': {
                    'monsoon_months': [6, 7, 8, 9],
                    'festival_months': [8, 9, 10, 11],
                    'winter_months': [12, 1, 2]
                }
            },
            'location_profiles': {
                'mumbai': {
                    'population_density': 'very_high',
                    'industrial_activity': 'high',
                    'traffic_volume': 'very_high',
                    'accident_probability': 0.15,
                    'congestion_probability': 0.35
                }
            }
        }
        
        self.event_simulator = EventSimulator(self.config)
    
    def test_initialization(self):
        """Test EventSimulator initialization"""
        self.assertIsNotNone(self.event_simulator.config)
        self.assertTrue(self.event_simulator.enabled)
        self.assertTrue(self.event_simulator.realistic_events)
        self.assertIsNotNone(self.event_simulator.active_events)
        self.assertEqual(len(self.event_simulator.active_events), 0)
    
    def test_generate_random_event(self):
        """Test random event generation"""
        event = self.event_simulator.generate_random_event()
        
        if event:  # Event generation is probabilistic
            self.assertIsNotNone(event.id)
            self.assertIsNotNone(event.event_type)
            self.assertIsNotNone(event.severity)
            self.assertIsNotNone(event.location)
            self.assertGreater(event.duration_hours, 0)
            self.assertIsNotNone(event.start_time)
    
    def test_generate_traffic_congestion(self):
        """Test traffic congestion event generation"""
        event = self.event_simulator._generate_traffic_congestion('mumbai')
        
        self.assertIsNotNone(event)
        self.assertEqual(event.event_type, EventType.TRAFFIC_CONGESTION)
        self.assertIn(event.severity, [EventSeverity.LOW, EventSeverity.MEDIUM, 
                                       EventSeverity.HIGH, EventSeverity.CRITICAL])
        self.assertEqual(event.location, 'mumbai')
        self.assertGreater(event.duration_hours, 0)
    
    def test_generate_accident(self):
        """Test accident event generation"""
        event = self.event_simulator._generate_accident('mumbai')
        
        if event:  # Probabilistic generation
            self.assertEqual(event.event_type, EventType.ACCIDENT)
            self.assertIn(event.severity, [EventSeverity.LOW, EventSeverity.MEDIUM, 
                                           EventSeverity.HIGH, EventSeverity.CRITICAL])
            self.assertEqual(event.location, 'mumbai')
            self.assertGreater(event.duration_hours, 0)
    
    def test_generate_maintenance(self):
        """Test maintenance event generation"""
        # Test road maintenance
        road_event = self.event_simulator._generate_maintenance('mumbai', 'road')
        if road_event:
            self.assertEqual(road_event.event_type, EventType.MAINTENANCE)
            self.assertEqual(road_event.location, 'mumbai')
            self.assertGreater(road_event.duration_hours, 0)
        
        # Test rail maintenance
        rail_event = self.event_simulator._generate_maintenance('mumbai', 'rail')
        if rail_event:
            self.assertEqual(rail_event.event_type, EventType.MAINTENANCE)
            self.assertEqual(rail_event.location, 'mumbai')
            self.assertGreater(rail_event.duration_hours, 0)
    
    def test_generate_weather_disruption(self):
        """Test weather disruption event generation"""
        # Test monsoon season
        monsoon_time = datetime(2024, 7, 15)  # July
        event = self.event_simulator._generate_weather_disruption('mumbai', monsoon_time)
        
        if event:
            self.assertEqual(event.event_type, EventType.WEATHER_DISRUPTION)
            self.assertEqual(event.location, 'mumbai')
            self.assertGreater(event.duration_hours, 0)
        
        # Test normal season
        normal_time = datetime(2024, 3, 15)  # March
        event = self.event_simulator._generate_weather_disruption('mumbai', normal_time)
        
        if event:
            self.assertEqual(event.event_type, EventType.WEATHER_DISRUPTION)
    
    def test_generate_industrial_strike(self):
        """Test industrial strike event generation"""
        # Test industrial area
        event = self.event_simulator._generate_industrial_strike('mumbai')
        
        if event:
            self.assertEqual(event.event_type, EventType.INDUSTRIAL_STRIKE)
            self.assertEqual(event.location, 'mumbai')
            self.assertGreater(event.duration_hours, 0)
        
        # Test non-industrial area
        event = self.event_simulator._generate_industrial_strike('highway')
        self.assertIsNone(event)  # Should not generate in non-industrial area
    
    def test_generate_festival_traffic(self):
        """Test festival traffic event generation"""
        # Test festival month
        festival_time = datetime(2024, 10, 15)  # October
        event = self.event_simulator._generate_festival_traffic('mumbai', festival_time)
        
        if event:
            self.assertEqual(event.event_type, EventType.FESTIVAL_TRAFFIC)
            self.assertEqual(event.location, 'mumbai')
            self.assertGreater(event.duration_hours, 0)
        
        # Test non-festival month
        non_festival_time = datetime(2024, 3, 15)  # March
        event = self.event_simulator._generate_festival_traffic('mumbai', non_festival_time)
        
        if event:
            self.assertEqual(event.event_type, EventType.FESTIVAL_TRAFFIC)
    
    def test_add_event(self):
        """Test adding events to the simulator"""
        event = self.event_simulator.generate_random_event()
        
        if event:
            initial_count = len(self.event_simulator.active_events)
            self.event_simulator.add_event(event)
            self.assertEqual(len(self.event_simulator.active_events), initial_count + 1)
            self.assertIn(event, self.event_simulator.active_events)
    
    def test_remove_event(self):
        """Test removing events from the simulator"""
        event = self.event_simulator.generate_random_event()
        
        if event:
            self.event_simulator.add_event(event)
            initial_count = len(self.event_simulator.active_events)
            
            self.event_simulator.remove_event(event.id)
            self.assertEqual(len(self.event_simulator.active_events), initial_count - 1)
            self.assertNotIn(event, self.event_simulator.active_events)
    
    def test_get_active_events(self):
        """Test retrieving active events"""
        current_time = datetime.now()
        
        # Add some events
        for _ in range(5):
            event = self.event_simulator.generate_random_event()
            if event:
                self.event_simulator.add_event(event)
        
        active_events = self.event_simulator.get_active_events(current_time)
        
        # Should only return events that are still active
        for event in active_events:
            self.assertGreaterEqual(event.start_time, current_time - timedelta(hours=event.duration_hours))
    
    def test_get_events_by_location(self):
        """Test retrieving events by location"""
        # Add events at different locations
        locations = ['mumbai', 'pune', 'ahmedabad']
        for location in locations:
            event = self.event_simulator.generate_random_event()
            if event:
                event.location = location
                self.event_simulator.add_event(event)
        
        # Test location filtering
        mumbai_events = self.event_simulator.get_events_by_location('mumbai')
        for event in mumbai_events:
            self.assertEqual(event.location, 'mumbai')
    
    def test_get_events_by_type(self):
        """Test retrieving events by type"""
        # Add events of different types
        event_types = [EventType.TRAFFIC_CONGESTION, EventType.ACCIDENT, EventType.MAINTENANCE]
        for event_type in event_types:
            event = self.event_simulator.generate_random_event()
            if event:
                event.event_type = event_type
                self.event_simulator.add_event(event)
        
        # Test type filtering
        traffic_events = self.event_simulator.get_events_by_type(EventType.TRAFFIC_CONGESTION)
        for event in traffic_events:
            self.assertEqual(event.event_type, EventType.TRAFFIC_CONGESTION)
    
    def test_simulate_time_period(self):
        """Test simulating events over a time period"""
        initial_count = len(self.event_simulator.active_events)
        
        # Simulate 24 hours
        start_time = datetime.now()
        end_time = start_time + timedelta(hours=24)
        
        self.event_simulator.simulate_time_period(start_time, end_time)
        
        # Should have generated some events
        final_count = len(self.event_simulator.active_events)
        self.assertGreaterEqual(final_count, initial_count)
    
    def test_clear_expired_events(self):
        """Test clearing expired events"""
        current_time = datetime.now()
        
        # Add an expired event
        old_event = self.event_simulator.generate_random_event()
        if old_event:
            old_event.start_time = current_time - timedelta(hours=48)  # 2 days ago
            old_event.duration_hours = 1
            self.event_simulator.add_event(old_event)
        
        initial_count = len(self.event_simulator.active_events)
        
        self.event_simulator.clear_expired_events(current_time)
        
        # Should have removed expired events
        final_count = len(self.event_simulator.active_events)
        self.assertLess(final_count, initial_count)
    
    def test_disabled_simulator(self):
        """Test behavior when simulator is disabled"""
        disabled_config = {
            'event_simulation': {
                'enabled': False,
                'realistic_events': False
            }
        }
        
        disabled_simulator = EventSimulator(disabled_config)
        
        # Should handle disabled state gracefully
        event = disabled_simulator.generate_random_event()
        self.assertIsNone(event)
        
        active_events = disabled_simulator.get_active_events(datetime.now())
        self.assertEqual(len(active_events), 0)


if __name__ == '__main__':
    unittest.main()
