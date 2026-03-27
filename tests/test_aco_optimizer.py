"""
Test cases for ACO Optimizer class
"""

import unittest
import sys
import os
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / 'src'))

from src.algorithms.aco_optimizer import ACOOptimizer, ACOConfig, Ant
from src.models.graph_builder import MultiModalGraph


class TestACOOptimizer(unittest.TestCase):
    """Test cases for ACO Optimizer functionality"""
    
    def setUp(self):
        """Set up test fixtures"""
        # Create test graph
        config = {
            'transfer_penalties': {
                'road_to_rail': {'time_hours': 6.0, 'cost_rupees': 2000.0},
                'rail_to_road': {'time_hours': 6.0, 'cost_rupees': 2000.0}
            },
            'road': {'avg_speed_kmh': 60.0, 'cost_per_km': 8.0, 'co2_per_km': 0.12},
            'rail': {'avg_speed_kmh': 80.0, 'cost_per_km': 3.0, 'co2_per_km': 0.04}
        }
        
        self.graph = MultiModalGraph(config)
        
        # Add test nodes
        self.node1 = self.graph.add_node(1, 19.0760, 72.8777, "Mumbai")
        self.node2 = self.graph.add_node(2, 18.5204, 73.8567, "Pune")
        self.node3 = self.graph.add_node(3, 23.0225, 72.5714, "Ahmedabad")
        
        # Add test edges
        self.graph.add_edge(self.node1, self.node2, 'road', 150, 60, 1200, 18)
        self.graph.add_edge(self.node2, self.node3, 'road', 500, 60, 4000, 60)
        self.graph.add_edge(self.node1, self.node3, 'rail', 480, 80, 1440, 19.2)
        
        # Add transfers
        self.graph.add_transfer_edge(self.node1, 'road', 'rail')
        self.graph.add_transfer_edge(self.node3, 'rail', 'road')
        
        # Create ACO config
        self.aco_config = ACOConfig(
            num_ants=5,
            num_iterations=10,
            time_weight=0.4,
            cost_weight=0.4,
            co2_weight=0.2
        )
        
        self.optimizer = ACOOptimizer(self.graph, self.aco_config)
    
    def test_aco_initialization(self):
        """Test ACO optimizer initialization"""
        self.assertIsNotNone(self.optimizer.graph)
        self.assertIsNotNone(self.optimizer.config)
        self.assertIsNotNone(self.optimizer.pheromones)
        self.assertIsNotNone(self.optimizer.heuristic)
    
    def test_ant_creation_and_reset(self):
        """Test ant creation and reset functionality"""
        ant = Ant(ant_id=1, current_node=self.node1)
        
        # Test initial state
        self.assertEqual(ant.ant_id, 1)
        self.assertEqual(ant.current_node, self.node1)
        self.assertEqual(ant.path, [self.node1])
        self.assertIn(self.node1, ant.visited_nodes)
        
        # Test reset
        ant.reset(self.node2)
        self.assertEqual(ant.current_node, self.node2)
        self.assertEqual(ant.path, [self.node2])
        self.assertEqual(ant.visited_nodes, {self.node2})
    
    def test_heuristic_calculation(self):
        """Test heuristic value calculation"""
        # Test road edge heuristic
        road_edge_data = {
            'travel_time_h': 2.5,
            'cost': 1200,
            'co2_emissions': 18
        }
        
        heuristic = self.optimizer._calculate_heuristic(road_edge_data)
        self.assertGreater(heuristic, 0)
        
        # Test rail edge heuristic (should be higher due to lower cost)
        rail_edge_data = {
            'travel_time_h': 6.0,
            'cost': 1440,
            'co2_emissions': 19.2
        }
        
        rail_heuristic = self.optimizer._calculate_heuristic(rail_edge_data)
        self.assertGreater(rail_heuristic, 0)
    
    def test_fitness_calculation(self):
        """Test fitness function calculation"""
        time = 8.0
        cost = 2000.0
        co2 = 30.0
        
        fitness = self.optimizer._calculate_fitness(time, cost, co2)
        expected = (time * 0.4) + (cost * 0.4 / 1000) + (co2 * 0.2)
        
        self.assertAlmostEqual(fitness, expected, places=5)
    
    def test_get_valid_neighbors(self):
        """Test getting valid neighbors for ant"""
        ant = Ant(ant_id=1, current_node=self.node1)
        ant.visited_nodes = {self.node1}
        
        neighbors = self.optimizer._get_valid_neighbors(ant)
        
        # Node1 should have neighbors (node2 via road, node3 via rail, transfer nodes)
        self.assertGreater(len(neighbors), 0)
        self.assertNotIn(self.node1, neighbors)  # Should not include current node
    
    def test_choose_next_node(self):
        """Test next node selection"""
        ant = Ant(ant_id=1, current_node=self.node1)
        ant.visited_nodes = {self.node1}
        
        neighbors = self.optimizer._get_valid_neighbors(ant)
        
        if neighbors:
            next_node = self.optimizer._choose_next_node(ant, neighbors)
            self.assertIn(next_node, neighbors)
    
    def test_move_ant(self):
        """Test ant movement and path updates"""
        ant = Ant(ant_id=1, current_node=self.node1)
        ant.visited_nodes = {self.node1}
        
        neighbors = self.optimizer._get_valid_neighbors(ant)
        
        if neighbors:
            next_node = neighbors[0]
            initial_time = ant.path_time
            initial_cost = ant.path_cost
            initial_co2 = ant.path_co2
            
            self.optimizer._move_ant(ant, next_node)
            
            # Check ant moved
            self.assertEqual(ant.current_node, next_node)
            self.assertIn(next_node, ant.visited_nodes)
            self.assertEqual(ant.path[-1], next_node)
            
            # Check metrics updated
            self.assertGreater(ant.path_time, initial_time)
            self.assertGreater(ant.path_cost, initial_cost)
            self.assertGreater(ant.path_co2, initial_co2)
    
    def test_optimization_run(self):
        """Test complete optimization run"""
        routes = self.optimizer.optimize(self.node1, self.node3)
        
        self.assertIsNotNone(routes)
        self.assertGreater(len(routes), 0)
        
        # Check route structure
        best_route = routes[0]
        self.assertIn('path', best_route)
        self.assertIn('time', best_route)
        self.assertIn('cost', best_route)
        self.assertIn('co2', best_route)
        self.assertIn('fitness', best_route)
        self.assertIn('transfers', best_route)
        
        # Check path validity
        path = best_route['path']
        self.assertEqual(path[0], self.node1)
        self.assertEqual(path[-1], self.node3)
        self.assertGreater(len(path), 1)
    
    def test_route_details(self):
        """Test detailed route information"""
        # Create a simple path
        path = [self.node1, self.node2, self.node3]
        
        details = self.optimizer.get_route_details(path)
        
        self.assertIn('path', details)
        self.assertIn('segments', details)
        self.assertIn('total_time', details)
        self.assertIn('total_cost', details)
        self.assertIn('total_co2', details)
        self.assertIn('total_distance', details)
        self.assertIn('transfers', details)
        
        # Check segments
        segments = details['segments']
        self.assertEqual(len(segments), 2)  # node1->node2, node2->node3


class TestACOConfig(unittest.TestCase):
    """Test cases for ACO configuration"""
    
    def test_default_config(self):
        """Test default configuration values"""
        config = ACOConfig()
        
        self.assertEqual(config.num_ants, 50)
        self.assertEqual(config.num_iterations, 100)
        self.assertEqual(config.alpha, 1.0)
        self.assertEqual(config.beta, 2.0)
        self.assertEqual(config.rho, 0.1)
        self.assertEqual(config.q0, 0.9)
        self.assertEqual(config.tau0, 0.1)
        
        self.assertEqual(config.time_weight, 0.4)
        self.assertEqual(config.cost_weight, 0.4)
        self.assertEqual(config.co2_weight, 0.2)
    
    def test_custom_config(self):
        """Test custom configuration values"""
        config = ACOConfig(
            num_ants=20,
            num_iterations=50,
            time_weight=0.5,
            cost_weight=0.3,
            co2_weight=0.2
        )
        
        self.assertEqual(config.num_ants, 20)
        self.assertEqual(config.num_iterations, 50)
        self.assertEqual(config.time_weight, 0.5)
        self.assertEqual(config.cost_weight, 0.3)
        self.assertEqual(config.co2_weight, 0.2)


if __name__ == '__main__':
    unittest.main()
