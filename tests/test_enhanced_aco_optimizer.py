"""
Unit tests for EnhancedACOOptimizer module
"""

import unittest
from unittest.mock import Mock, patch, MagicMock
import networkx as nx
import pandas as pd
from datetime import datetime, timedelta
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from algorithms.enhanced_aco_optimizer import EnhancedACOOptimizer, EnhancedACOConfig
from models.graph_builder import MultiModalGraph
from utils.predictive_analytics import PredictiveAnalytics
from utils.event_simulator import EventSimulator


class TestEnhancedACOOptimizer(unittest.TestCase):
    """Test cases for EnhancedACOOptimizer class"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.config = {
            'aco': {
                'num_ants': 10,
                'num_iterations': 20,
                'alpha': 1.0,
                'beta': 2.0,
                'rho': 0.1,
                'q0': 0.9,
                'tau0': 0.1
            },
            'predictive_analytics': {
                'enabled': True,
                'confidence_threshold': 0.7
            }
        }
        
        # Create mock graph
        self.graph = Mock(spec=MultiModalGraph)
        self.graph.graph = nx.Graph()
        
        # Add some nodes and edges for testing
        self.graph.graph.add_nodes_from([1, 2, 3, 4])
        self.graph.graph.add_edges_from([(1, 2), (2, 3), (3, 4), (1, 4)])
        
        # Set edge attributes
        for edge in self.graph.graph.edges():
            self.graph.graph.edges[edge]['time'] = 1.0
            self.graph.graph.edges[edge]['cost'] = 10.0
            self.graph.graph.edges[edge]['co2'] = 5.0
            self.graph.graph.edges[edge]['mode'] = 'road'
        
        # Set node attributes
        for node in self.graph.graph.nodes():
            self.graph.graph.nodes[node]['lat'] = 19.0 + node * 0.1
            self.graph.graph.nodes[node]['lon'] = 72.0 + node * 0.1
        
        # Create mock components
        self.predictive_analytics = Mock(spec=PredictiveAnalytics)
        self.event_simulator = Mock(spec=EventSimulator)
        
        # Configure enhanced ACO
        self.enhanced_config = EnhancedACOConfig(
            num_ants=10,
            num_iterations=20,
            time_weight=0.4,
            cost_weight=0.4,
            co2_weight=0.2,
            risk_tolerance=0.5,
            confidence_threshold=0.7
        )
        
        self.enhanced_optimizer = EnhancedACOOptimizer(
            self.graph, self.enhanced_config,
            self.predictive_analytics, self.event_simulator
        )
    
    def test_initialization(self):
        """Test EnhancedACOOptimizer initialization"""
        self.assertIsNotNone(self.enhanced_optimizer.graph)
        self.assertIsNotNone(self.enhanced_optimizer.config)
        self.assertIsNotNone(self.enhanced_optimizer.predictive_analytics)
        self.assertIsNotNone(self.enhanced_optimizer.event_simulator)
        self.assertEqual(self.enhanced_optimizer.risk_tolerance, 0.5)
        self.assertEqual(self.enhanced_optimizer.confidence_threshold, 0.7)
    
    def test_enhanced_aco_config(self):
        """Test EnhancedACOConfig configuration"""
        config = EnhancedACOConfig(
            num_ants=20,
            num_iterations=50,
            alpha=1.5,
            beta=2.5,
            time_weight=0.5,
            cost_weight=0.3,
            co2_weight=0.2,
            risk_tolerance=0.7,
            confidence_threshold=0.8
        )
        
        self.assertEqual(config.num_ants, 20)
        self.assertEqual(config.num_iterations, 50)
        self.assertEqual(config.alpha, 1.5)
        self.assertEqual(config.beta, 2.5)
        self.assertEqual(config.time_weight, 0.5)
        self.assertEqual(config.cost_weight, 0.3)
        self.assertEqual(config.co2_weight, 0.2)
        self.assertEqual(config.risk_tolerance, 0.7)
        self.assertEqual(config.confidence_threshold, 0.8)
    
    def test_calculate_enhanced_edge_weight(self):
        """Test enhanced edge weight calculation"""
        departure_time = datetime.now()
        
        # Mock predictive analytics responses
        self.predictive_analytics.get_traffic_factor.return_value = (1.2, 0.8)
        self.predictive_analytics.get_weather_impact.return_value = {
            'speed_factor': 0.9,
            'visibility_factor': 1.0,
            'risk_factor': 1.1
        }
        self.predictive_analytics.get_fuel_price.return_value = 105.0
        
        # Mock event simulator
        self.event_simulator.get_events_by_location.return_value = []
        
        # Test enhanced weight calculation
        base_time = 1.0
        base_cost = 10.0
        base_co2 = 5.0
        edge_data = {
            'time': base_time,
            'cost': base_cost,
            'co2': base_co2,
            'mode': 'road'
        }
        
        enhanced_time, enhanced_cost, enhanced_co2 = self.enhanced_optimizer._calculate_enhanced_edge_weight(
            edge_data, 'mumbai', departure_time
        )
        
        # Should be different from base values due to predictions
        self.assertNotEqual(enhanced_time, base_time)
        self.assertNotEqual(enhanced_cost, base_cost)
        
        # Should be positive values
        self.assertGreater(enhanced_time, 0)
        self.assertGreater(enhanced_cost, 0)
        self.assertGreater(enhanced_co2, 0)
    
    def test_assess_route_risk(self):
        """Test route risk assessment"""
        route_path = [1, 2, 3, 4]
        departure_time = datetime.now()
        
        # Mock events
        mock_event = Mock()
        mock_event.severity.value = 'high'
        mock_event.event_type.value = 'accident'
        self.event_simulator.get_events_by_location.return_value = [mock_event]
        
        risk_assessment = self.enhanced_optimizer._assess_route_risk(route_path, departure_time)
        
        # Should return risk assessment dictionary
        self.assertIsInstance(risk_assessment, dict)
        self.assertIn('risk_score', risk_assessment)
        self.assertIn('overall_risk', risk_assessment)
        self.assertIn('warnings', risk_assessment)
        self.assertIn('event_count', risk_assessment)
        
        # Risk score should be between 0 and 1
        self.assertGreaterEqual(risk_assessment['risk_score'], 0)
        self.assertLessEqual(risk_assessment['risk_score'], 1)
        
        # Overall risk should be a valid category
        valid_risks = ['low', 'medium', 'high', 'critical']
        self.assertIn(risk_assessment['overall_risk'], valid_risks)
    
    def test_calculate_route_confidence(self):
        """Test route confidence calculation"""
        route_data = {
            'time': 2.5,
            'cost': 150.0,
            'co2': 25.0,
            'path': [1, 2, 3, 4]
        }
        departure_time = datetime.now()
        
        # Mock predictions
        self.predictive_analytics.predict_route_performance.return_value = {
            'predicted_time': 2.8,
            'predicted_cost': 160.0,
            'confidence_score': 0.8
        }
        
        confidence_score = self.enhanced_optimizer._calculate_route_confidence(
            route_data, departure_time
        )
        
        # Should return confidence between 0 and 1
        self.assertGreaterEqual(confidence_score, 0)
        self.assertLessEqual(confidence_score, 1)
    
    def test_optimize_with_predictions(self):
        """Test optimization with predictions"""
        source = 1
        destination = 4
        departure_time = datetime.now()
        
        # Mock predictive analytics
        self.predictive_analytics.get_traffic_factor.return_value = (1.1, 0.9)
        self.predictive_analytics.get_weather_impact.return_value = {
            'speed_factor': 0.95,
            'visibility_factor': 1.0,
            'risk_factor': 1.05
        }
        self.predictive_analytics.get_fuel_price.return_value = 102.0
        self.predictive_analytics.predict_route_performance.return_value = {
            'predicted_time': 2.2,
            'predicted_cost': 145.0,
            'confidence_score': 0.85
        }
        
        # Mock event simulator
        self.event_simulator.get_events_by_location.return_value = []
        
        # Mock the base optimization
        with patch.object(self.enhanced_optimizer, '_run_base_aco') as mock_aco:
            mock_aco.return_value = [
                {
                    'path': [1, 2, 3, 4],
                    'time': 2.0,
                    'cost': 140.0,
                    'co2': 20.0,
                    'fitness': 0.8,
                    'transfers': 0
                }
            ]
            
            routes = self.enhanced_optimizer.optimize_with_predictions(
                source, destination, departure_time
            )
            
            # Should return enhanced routes
            self.assertIsInstance(routes, list)
            self.assertGreater(len(routes), 0)
            
            # Check enhanced route properties
            route = routes[0]
            self.assertIn('confidence_score', route)
            self.assertIn('risk_assessment', route)
            self.assertIn('predicted_time', route)
            self.assertIn('predicted_cost', route)
    
    def test_apply_risk_adjustment(self):
        """Test risk adjustment to route fitness"""
        base_fitness = 0.8
        risk_assessment = {
            'risk_score': 0.3,
            'overall_risk': 'medium',
            'warnings': ['moderate_traffic']
        }
        
        # Test with different risk tolerances
        risk_averse_fitness = self.enhanced_optimizer._apply_risk_adjustment(
            base_fitness, risk_assessment, risk_tolerance=0.2
        )
        
        risk_seeking_fitness = self.enhanced_optimizer._apply_risk_adjustment(
            base_fitness, risk_assessment, risk_tolerance=0.8
        )
        
        # Risk-averse should penalize risky routes more
        self.assertLess(risk_averse_fitness, risk_seeking_fitness)
        
        # Both should be valid fitness values
        self.assertGreaterEqual(risk_averse_fitness, 0)
        self.assertLessEqual(risk_averse_fitness, 1)
        self.assertGreaterEqual(risk_seeking_fitness, 0)
        self.assertLessEqual(risk_seeking_fitness, 1)
    
    def test_filter_by_confidence(self):
        """Test filtering routes by confidence threshold"""
        routes = [
            {'fitness': 0.8, 'confidence_score': 0.9},
            {'fitness': 0.7, 'confidence_score': 0.6},
            {'fitness': 0.6, 'confidence_score': 0.8},
            {'fitness': 0.5, 'confidence_score': 0.4}
        ]
        
        filtered_routes = self.enhanced_optimizer._filter_by_confidence(routes, 0.7)
        
        # Should only include routes with confidence >= threshold
        for route in filtered_routes:
            self.assertGreaterEqual(route['confidence_score'], 0.7)
        
        # Should have fewer routes than original
        self.assertLess(len(filtered_routes), len(routes))
    
    def test_integrate_predictions(self):
        """Test integration of predictions into routes"""
        base_routes = [
            {
                'path': [1, 2, 3, 4],
                'time': 2.0,
                'cost': 140.0,
                'co2': 20.0,
                'fitness': 0.8,
                'transfers': 0
            }
        ]
        
        departure_time = datetime.now()
        
        # Mock predictions
        self.predictive_analytics.predict_route_performance.return_value = {
            'predicted_time': 2.2,
            'predicted_cost': 150.0,
            'confidence_score': 0.85
        }
        
        enhanced_routes = self.enhanced_optimizer._integrate_predictions(
            base_routes, departure_time
        )
        
        # Should have enhanced route data
        self.assertEqual(len(enhanced_routes), len(base_routes))
        
        enhanced_route = enhanced_routes[0]
        self.assertIn('predicted_time', enhanced_route)
        self.assertIn('predicted_cost', enhanced_route)
        self.assertIn('confidence_score', enhanced_route)
        self.assertIn('risk_assessment', enhanced_route)
    
    def test_disabled_components(self):
        """Test behavior with disabled components"""
        # Create optimizer with None components
        optimizer_no_components = EnhancedACOOptimizer(
            self.graph, self.enhanced_config, None, None
        )
        
        source = 1
        destination = 4
        departure_time = datetime.now()
        
        # Should handle missing components gracefully
        with patch.object(optimizer_no_components, '_run_base_aco') as mock_aco:
            mock_aco.return_value = [
                {
                    'path': [1, 2, 3, 4],
                    'time': 2.0,
                    'cost': 140.0,
                    'co2': 20.0,
                    'fitness': 0.8,
                    'transfers': 0
                }
            ]
            
            routes = optimizer_no_components.optimize_with_predictions(
                source, destination, departure_time
            )
            
            # Should still return routes but without enhanced features
            self.assertIsInstance(routes, list)
            self.assertGreater(len(routes), 0)
            
            # Routes should have default confidence and risk values
            route = routes[0]
            self.assertIn('confidence_score', route)
            self.assertIn('risk_assessment', route)


if __name__ == '__main__':
    unittest.main()
