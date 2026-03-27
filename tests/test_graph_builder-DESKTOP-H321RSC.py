"""
Test cases for MultiModalGraph class
"""

import unittest
import sys
import os
from pathlib import Path
import pandas as pd

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / 'src'))

from src.models.graph_builder import MultiModalGraph, TransferPenalty, TransportMode


class TestMultiModalGraph(unittest.TestCase):
    """Test cases for MultiModalGraph functionality"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.config = {
            'graph': {'max_terminal_snap_km': 25.0},
            'transfer_penalties': {
                'road_to_rail': {'time_hours': 6.0, 'cost_rupees': 2000.0},
                'rail_to_road': {'time_hours': 6.0, 'cost_rupees': 2000.0}
            },
            'road': {'avg_speed_kmh': 60.0, 'cost_per_km': 8.0, 'co2_per_km': 0.12},
            'rail': {'avg_speed_kmh': 80.0, 'cost_per_km': 3.0, 'co2_per_km': 0.04}
        }
        self.graph = MultiModalGraph(self.config)
    
    def test_graph_initialization(self):
        """Test graph initialization"""
        self.assertIsNotNone(self.graph.graph)
        self.assertEqual(self.graph.graph.number_of_nodes(), 0)
        self.assertEqual(self.graph.graph.number_of_edges(), 0)
    
    def test_add_node(self):
        """Test adding nodes to graph"""
        node_id = self.graph.add_node(1, 19.0760, 72.8777, "Mumbai")
        self.assertEqual(node_id, 1)
        self.assertEqual(self.graph.graph.number_of_nodes(), 1)
        
        node_data = self.graph.graph.nodes[1]
        self.assertEqual(node_data['lat'], 19.0760)
        self.assertEqual(node_data['lon'], 72.8777)
        self.assertEqual(node_data['name'], "Mumbai")
    
    def test_add_edge(self):
        """Test adding edges to graph"""
        # Add nodes first
        node1 = self.graph.add_node(1, 19.0760, 72.8777, "Mumbai")
        node2 = self.graph.add_node(2, 18.5204, 73.8567, "Pune")
        
        # Add road edge
        self.graph.add_edge(node1, node2, 'road', 150, 60, 1200, 18)
        
        self.assertEqual(self.graph.graph.number_of_edges(), 1)
        
        # Check edge attributes
        edge_data = self.graph.graph.get_edge_data(node1, node2)
        self.assertIsNotNone(edge_data)
        
        # Handle multi-edge structure
        edge_attrs = list(edge_data.values())[0]
        self.assertEqual(edge_attrs['mode'], 'road')
        self.assertEqual(edge_attrs['distance_km'], 150)
        self.assertEqual(edge_attrs['speed_kmh'], 60)
        self.assertEqual(edge_attrs['cost'], 1200)
        self.assertEqual(edge_attrs['co2_emissions'], 18)
    
    def test_transfer_edge(self):
        """Test adding transfer edges"""
        # Add nodes
        node1 = self.graph.add_node(1, 19.0760, 72.8777, "Mumbai")
        node2 = self.graph.add_node(2, 18.5204, 73.8567, "Pune")
        
        # Add road and rail edges to enable transfers
        self.graph.add_edge(node1, node2, 'road', 150, 60, 1200, 18)
        self.graph.add_edge(node2, node1, 'rail', 150, 80, 450, 6)
        
        # Add transfer edge
        self.graph.add_transfer_edge(node1, 'road', 'rail')
        
        # Should have 3 edges now (road, rail, transfer)
        self.assertEqual(self.graph.graph.number_of_edges(), 3)
    
    def test_calculate_path_metrics(self):
        """Test path metrics calculation"""
        # Create simple path
        node1 = self.graph.add_node(1, 19.0760, 72.8777, "Mumbai")
        node2 = self.graph.add_node(2, 18.5204, 73.8567, "Pune")
        node3 = self.graph.add_node(3, 23.0225, 72.5714, "Ahmedabad")
        
        # Add edges
        self.graph.add_edge(node1, node2, 'road', 150, 60, 1200, 18)
        self.graph.add_edge(node2, node3, 'rail', 500, 80, 1500, 20)
        
        # Calculate metrics
        path = [node1, node2, node3]
        metrics = self.graph.calculate_path_metrics(path)
        
        self.assertEqual(metrics['time'], 150/60 + 500/80)  # 2.5 + 6.25 = 8.75 hours
        self.assertEqual(metrics['cost'], 1200 + 1500)  # 2700
        self.assertEqual(metrics['co2'], 18 + 20)  # 38 kg
        self.assertEqual(metrics['distance'], 150 + 500)  # 650 km
        self.assertEqual(metrics['transfers'], 1)  # road to rail
    
    def test_get_graph_stats(self):
        """Test graph statistics"""
        # Add some nodes and edges
        node1 = self.graph.add_node(1, 19.0760, 72.8777, "Mumbai")
        node2 = self.graph.add_node(2, 18.5204, 73.8567, "Pune")
        
        self.graph.add_edge(node1, node2, 'road', 150, 60, 1200, 18)
        self.graph.add_edge(node2, node1, 'rail', 150, 80, 450, 6)
        
        stats = self.graph.get_graph_stats()
        
        self.assertEqual(stats['total_nodes'], 2)
        self.assertEqual(stats['total_edges'], 2)
        self.assertEqual(stats['road_edges'], 1)
        self.assertEqual(stats['rail_edges'], 1)
        # Both endpoints inherit mode availability when an edge is added.
        self.assertEqual(stats['nodes_with_road'], 2)
        self.assertEqual(stats['nodes_with_rail'], 2)
        self.assertEqual(stats['nodes_with_both'], 2)

    def test_load_from_dataframes_maps_terminal_node_id(self):
        """Terminal node_id mapping should mark explicit terminal nodes."""
        nodes_df = pd.DataFrame(
            [
                {"id": 1, "lat": 19.0760, "lon": 72.8777, "name": "Mumbai"},
                {"id": 2, "lat": 18.5204, "lon": 73.8567, "name": "Pune"},
            ]
        )
        roads_df = pd.DataFrame(
            [
                {
                    "start_node": 1,
                    "end_node": 2,
                    "distance_km": 150.0,
                    "speed_kmh": 60.0,
                    "cost": 1200.0,
                    "co2_emissions": 18.0,
                }
            ]
        )
        rails_df = pd.DataFrame(
            [
                {
                    "start_node": 2,
                    "end_node": 1,
                    "distance_km": 150.0,
                    "speed_kmh": 80.0,
                    "cost": 450.0,
                    "co2_emissions": 6.0,
                }
            ]
        )
        terminals_df = pd.DataFrame(
            [{"terminal_id": "t1", "node_id": 1, "city": "mumbai", "lat": 19.0760, "lon": 72.8777}]
        )

        graph = MultiModalGraph(self.config)
        graph.load_from_dataframes(nodes_df, roads_df, rails_df, terminals_df=terminals_df)
        self.assertTrue(graph.is_terminal_node(1))
        self.assertFalse(graph.is_terminal_node(2))

    def test_load_from_dataframes_maps_terminal_by_coordinates(self):
        """Terminal fallback mapping should use nearest node when node_id is missing."""
        nodes_df = pd.DataFrame(
            [
                {"id": 11, "lat": 19.0000, "lon": 73.0000, "name": "A"},
                {"id": 22, "lat": 19.5000, "lon": 73.5000, "name": "B"},
            ]
        )
        roads_df = pd.DataFrame(
            [
                {
                    "start_node": 11,
                    "end_node": 22,
                    "distance_km": 50.0,
                    "speed_kmh": 40.0,
                    "cost": 400.0,
                    "co2_emissions": 6.0,
                }
            ]
        )
        rails_df = pd.DataFrame(
            [
                {
                    "start_node": 22,
                    "end_node": 11,
                    "distance_km": 55.0,
                    "speed_kmh": 35.0,
                    "cost": 165.0,
                    "co2_emissions": 2.2,
                }
            ]
        )
        terminals_df = pd.DataFrame(
            [{"terminal_id": "t2", "node_id": "", "city": "b", "lat": 19.48, "lon": 73.49}]
        )

        graph = MultiModalGraph(self.config)
        graph.load_from_dataframes(nodes_df, roads_df, rails_df, terminals_df=terminals_df)
        self.assertTrue(graph.is_terminal_node(22))

    def test_terminal_coordinate_mapping_rejects_far_snap(self):
        """Terminal coordinate fallback should reject mappings beyond configured snap threshold."""
        config = dict(self.config)
        config['graph'] = {'max_terminal_snap_km': 5.0}
        nodes_df = pd.DataFrame(
            [
                {"id": 101, "lat": 19.0000, "lon": 73.0000, "name": "A"},
                {"id": 202, "lat": 19.5000, "lon": 73.5000, "name": "B"},
            ]
        )
        roads_df = pd.DataFrame(
            [
                {
                    "start_node": 101,
                    "end_node": 202,
                    "distance_km": 50.0,
                    "speed_kmh": 40.0,
                    "cost": 400.0,
                    "co2_emissions": 6.0,
                }
            ]
        )
        rails_df = pd.DataFrame(
            [
                {
                    "start_node": 202,
                    "end_node": 101,
                    "distance_km": 55.0,
                    "speed_kmh": 35.0,
                    "cost": 165.0,
                    "co2_emissions": 2.2,
                }
            ]
        )
        terminals_df = pd.DataFrame(
            [{"terminal_id": "far_t", "node_id": "", "city": "far", "lat": 25.0, "lon": 80.0}]
        )

        graph = MultiModalGraph(config)
        graph.load_from_dataframes(nodes_df, roads_df, rails_df, terminals_df=terminals_df)
        self.assertEqual(len(graph.terminal_nodes), 0)
        self.assertGreater(int(graph.terminal_mapping_report.get("coordinate_rejected_far", 0)), 0)


if __name__ == '__main__':
    unittest.main()
