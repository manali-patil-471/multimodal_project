"""
Unit tests for PredictiveAnalytics module
"""

import unittest
from unittest.mock import Mock, patch
import pandas as pd
from datetime import datetime, timedelta
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from utils.predictive_analytics import PredictiveAnalytics


class TestPredictiveAnalytics(unittest.TestCase):
    """Test cases for PredictiveAnalytics class"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.config = {
            'predictive_analytics': {
                'enabled': True,
                'traffic_patterns': {
                    'enabled': True,
                    'data_source': 'historical',
                    'update_frequency_hours': 24
                },
                'weather_integration': {
                    'enabled': True,
                    'api_provider': 'openweathermap',
                    'update_frequency_hours': 6
                },
                'fuel_optimization': {
                    'enabled': True,
                    'update_frequency_hours': 12,
                    'price_sources': ['public_data', 'simulated']
                },
                'confidence_threshold': 0.7
            },
            'apis': {
                'fuel_price': {
                    'default_prices': {
                        'mumbai_petrol': 102.5,
                        'pune_petrol': 104.2,
                        'ahmedabad_petrol': 96.8,
                        'diesel': 89.5
                    }
                }
            }
        }
        
        self.predictive_analytics = PredictiveAnalytics(self.config)
    
    def test_initialization(self):
        """Test PredictiveAnalytics initialization"""
        self.assertIsNotNone(self.predictive_analytics.config)
        self.assertTrue(self.predictive_analytics.traffic_enabled)
        self.assertTrue(self.predictive_analytics.weather_enabled)
        self.assertTrue(self.predictive_analytics.fuel_enabled)
        self.assertEqual(self.predictive_analytics.confidence_threshold, 0.7)
    
    def test_get_traffic_factor(self):
        """Test traffic factor calculation"""
        # Test with different times
        morning_time = datetime(2024, 1, 1, 8, 0)  # 8 AM - rush hour
        evening_time = datetime(2024, 1, 1, 18, 0)  # 6 PM - rush hour
        night_time = datetime(2024, 1, 1, 2, 0)    # 2 AM - low traffic
        
        # Test Mumbai (high traffic area)
        congestion_morning, speed_morning = self.predictive_analytics.get_traffic_factor('mumbai', morning_time)
        congestion_evening, speed_evening = self.predictive_analytics.get_traffic_factor('mumbai', evening_time)
        congestion_night, speed_night = self.predictive_analytics.get_traffic_factor('mumbai', night_time)
        
        # Rush hour should have higher congestion and lower speed
        self.assertGreater(congestion_morning, congestion_night)
        self.assertGreater(congestion_evening, congestion_night)
        self.assertLess(speed_morning, speed_night)
        self.assertLess(speed_evening, speed_night)
        
        # Test highway (lower traffic area)
        congestion_highway, speed_highway = self.predictive_analytics.get_traffic_factor('highway', morning_time)
        
        # Highway should have less congestion than city
        self.assertLessEqual(congestion_highway, congestion_morning)
    
    def test_get_fuel_price(self):
        """Test fuel price retrieval"""
        # Test petrol prices
        mumbai_petrol = self.predictive_analytics.get_fuel_price('mumbai', 'petrol')
        pune_petrol = self.predictive_analytics.get_fuel_price('pune', 'petrol')
        ahmedabad_petrol = self.predictive_analytics.get_fuel_price('ahmedabad', 'petrol')
        
        # Should be positive values
        self.assertGreater(mumbai_petrol, 0)
        self.assertGreater(pune_petrol, 0)
        self.assertGreater(ahmedabad_petrol, 0)
        
        # Test diesel price
        diesel_price = self.predictive_analytics.get_fuel_price('mumbai', 'diesel')
        self.assertGreater(diesel_price, 0)
        
        # Test invalid fuel type
        invalid_fuel = self.predictive_analytics.get_fuel_price('mumbai', 'invalid')
        self.assertGreater(invalid_fuel, 0)  # Should default to petrol
    
    @patch('requests.get')
    def test_get_weather_impact(self, mock_get):
        """Test weather impact calculation"""
        # Mock API response
        mock_response = Mock()
        mock_response.json.return_value = {
            'main': {
                'temp': 25.0,
                'humidity': 60,
                'pressure': 1013
            },
            'weather': [
                {'main': 'Clear', 'description': 'clear sky'}
            ],
            'wind': {
                'speed': 5.0
            }
        }
        mock_response.raise_for_status.return_value = None
        mock_get.return_value = mock_response
        
        # Test weather impact
        impact = self.predictive_analytics.get_weather_impact('mumbai')
        
        # Should return a dictionary with impact factors
        self.assertIsInstance(impact, dict)
        self.assertIn('speed_factor', impact)
        self.assertIn('visibility_factor', impact)
        self.assertIn('risk_factor', impact)
        
        # Factors should be between 0 and 2 (1 = normal)
        self.assertGreaterEqual(impact['speed_factor'], 0)
        self.assertLessEqual(impact['speed_factor'], 2)
        self.assertGreaterEqual(impact['visibility_factor'], 0)
        self.assertLessEqual(impact['visibility_factor'], 2)
    
    def test_predict_route_performance(self):
        """Test route performance prediction"""
        # Sample route data
        route_data = {
            'path': ['node1', 'node2', 'node3'],
            'time': 2.5,
            'cost': 150.0,
            'co2': 25.0,
            'mode_sequence': ['road', 'road']
        }
        
        # Test prediction
        prediction = self.predictive_analytics.predict_route_performance(
            route_data, datetime.now()
        )
        
        # Should return enhanced route data
        self.assertIsInstance(prediction, dict)
        self.assertIn('predicted_time', prediction)
        self.assertIn('predicted_cost', prediction)
        self.assertIn('confidence_score', prediction)
        
        # Predicted values should be reasonable
        self.assertGreater(prediction['predicted_time'], 0)
        self.assertGreater(prediction['predicted_cost'], 0)
        self.assertGreaterEqual(prediction['confidence_score'], 0)
        self.assertLessEqual(prediction['confidence_score'], 1)
    
    def test_update_predictions(self):
        """Test prediction updates"""
        # Test update without errors
        try:
            self.predictive_analytics.update_predictions()
            update_successful = True
        except Exception:
            update_successful = False
        
        self.assertTrue(update_successful)
    
    def test_disabled_features(self):
        """Test behavior when features are disabled"""
        disabled_config = {
            'predictive_analytics': {
                'enabled': False,
                'traffic_patterns': {'enabled': False},
                'weather_integration': {'enabled': False},
                'fuel_optimization': {'enabled': False}
            }
        }
        
        disabled_analytics = PredictiveAnalytics(disabled_config)
        
        # Should handle disabled features gracefully
        congestion, speed = disabled_analytics.get_traffic_factor('mumbai', datetime.now())
        self.assertEqual(congestion, 1.0)  # Default values
        self.assertEqual(speed, 1.0)
        
        fuel_price = disabled_analytics.get_fuel_price('mumbai', 'petrol')
        self.assertGreater(fuel_price, 0)  # Should still return default


if __name__ == '__main__':
    unittest.main()
