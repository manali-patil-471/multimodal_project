"""
Multi-Modal Graph Builder

Constructs and manages a unified transportation graph combining road and rail networks
with transfer penalties and multi-modal routing capabilities.
"""

import networkx as nx
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Set
import logging
from dataclasses import dataclass
import yaml

logger = logging.getLogger(__name__)


@dataclass
class TransferPenalty:
    """Transfer penalty configuration"""
    time_hours: float
    cost_rupees: float
    co2_kg: float = 0.0


@dataclass
class TransportMode:
    """Transport mode configuration"""
    avg_speed_kmh: float
    cost_per_km: float
    co2_per_km: float


class MultiModalGraph:
    """Multi-modal transportation graph with ACO optimization support"""
    
    def __init__(self, config: Optional[Dict] = None):
        self.config = config or self._load_default_config()
        self.graph = nx.MultiDiGraph()
        self.transfer_penalties = self._init_transfer_penalties()
        self.transport_modes = self._init_transport_modes()
        
        # Node and edge counters
        self.node_counter = 0
        self.transfer_nodes = {}  # Special nodes for mode transfers
        
    def _load_default_config(self) -> Dict:
        """Load default configuration"""
        try:
            with open('config/config.yaml', 'r') as f:
                return yaml.safe_load(f)
        except FileNotFoundError:
            logger.warning("Config file not found, using defaults")
            return self._get_default_config()
    
    def _get_default_config(self) -> Dict:
        """Get default configuration"""
        return {
            'transfer_penalties': {
                'road_to_rail': {'time_hours': 6.0, 'cost_rupees': 2000.0},
                'rail_to_road': {'time_hours': 6.0, 'cost_rupees': 2000.0}
            },
            'road': {'avg_speed_kmh': 60.0, 'cost_per_km': 8.0, 'co2_per_km': 0.12},
            'rail': {'avg_speed_kmh': 80.0, 'cost_per_km': 3.0, 'co2_per_km': 0.04}
        }
    
    def _init_transfer_penalties(self) -> Dict[str, TransferPenalty]:
        """Initialize transfer penalties"""
        penalties = {}
        for key, penalty_data in self.config['transfer_penalties'].items():
            penalties[key] = TransferPenalty(
                time_hours=penalty_data['time_hours'],
                cost_rupees=penalty_data['cost_rupees'],
                co2_kg=penalty_data.get('co2_kg', 0.0)
            )
        return penalties
    
    def _init_transport_modes(self) -> Dict[str, TransportMode]:
        """Initialize transport modes"""
        modes = {}
        for mode_name, mode_data in self.config.items():
            if mode_name in ['road', 'rail']:
                modes[mode_name] = TransportMode(
                    avg_speed_kmh=mode_data['avg_speed_kmh'],
                    cost_per_km=mode_data['cost_per_km'],
                    co2_per_km=mode_data['co2_per_km']
                )
        return modes
    
    def add_node(self, node_id: int, lat: float, lon: float, name: str = "") -> int:
        """Add a node to the graph"""
        self.graph.add_node(node_id, 
                           lat=lat, 
                           lon=lon, 
                           name=name,
                           modes=set())  # Available transport modes at this node
        return node_id
    
    def add_edge(self, start_node: int, end_node: int, mode: str, 
                 distance_km: float, speed_kmh: float, 
                 cost: float, co2_emissions: float, **kwargs):
        """Add a transport edge to the graph"""
        travel_time_h = distance_km / speed_kmh
        
        self.graph.add_edge(start_node, end_node,
                           mode=mode,
                           distance_km=distance_km,
                           speed_kmh=speed_kmh,
                           travel_time_h=travel_time_h,
                           cost=cost,
                           co2_emissions=co2_emissions,
                           **kwargs)
        
        # Update node modes
        if 'modes' in self.graph.nodes[start_node]:
            self.graph.nodes[start_node]['modes'].add(mode)
        if 'modes' in self.graph.nodes[end_node]:
            self.graph.nodes[end_node]['modes'].add(mode)
    
    def add_transfer_edge(self, node_id: int, from_mode: str, to_mode: str):
        """Add transfer edge between modes at a node"""
        transfer_key = f"{from_mode}_to_{to_mode}"
        if transfer_key not in self.transfer_penalties:
            logger.warning(f"No transfer penalty defined for {transfer_key}")
            return
        
        penalty = self.transfer_penalties[transfer_key]
        
        # Create transfer node
        transfer_node_id = f"transfer_{node_id}_{from_mode}_{to_mode}"
        
        # Add transfer edges with penalties
        self.graph.add_edge(node_id, transfer_node_id,
                           mode='transfer',
                           from_mode=from_mode,
                           to_mode=to_mode,
                           travel_time_h=penalty.time_hours,
                           cost=penalty.cost_rupees,
                           co2_emissions=penalty.co2_kg,
                           is_transfer=True)
        
        self.transfer_nodes[transfer_node_id] = node_id
    
    def load_from_dataframes(self, nodes_df: pd.DataFrame, 
                           road_edges_df: pd.DataFrame, 
                           rail_edges_df: pd.DataFrame):
        """Load graph from processed dataframes"""
        logger.info("Loading graph from dataframes")
        
        # Add nodes
        for _, node in nodes_df.iterrows():
            self.add_node(int(node['id']), node['lat'], node['lon'])
        
        # Add road edges
        for _, edge in road_edges_df.iterrows():
            self.add_edge(
                start_node=int(edge['start_node']),
                end_node=int(edge['end_node']),
                mode='road',
                distance_km=edge['distance_km'],
                speed_kmh=edge['speed_kmh'],
                cost=edge['cost'],
                co2_emissions=edge['co2_emissions']
            )
        
        # Add rail edges
        for _, edge in rail_edges_df.iterrows():
            self.add_edge(
                start_node=int(edge['start_node']),
                end_node=int(edge['end_node']),
                mode='rail',
                distance_km=edge['distance_km'],
                speed_kmh=edge['speed_kmh'],
                cost=edge['cost'],
                co2_emissions=edge['co2_emissions']
            )
        
        # Add transfer edges at major nodes (nodes with both road and rail)
        self._add_transfer_edges()
        
        logger.info(f"Graph loaded: {self.graph.number_of_nodes()} nodes, {self.graph.number_of_edges()} edges")
    
    def _add_transfer_edges(self):
        """Add transfer edges at nodes that support multiple modes"""
        for node_id in self.graph.nodes():
            node_modes = self.graph.nodes[node_id].get('modes', set())
            
            # Add transfers between road and rail if both available
            if 'road' in node_modes and 'rail' in node_modes:
                self.add_transfer_edge(node_id, 'road', 'rail')
                self.add_transfer_edge(node_id, 'rail', 'road')
    
    def get_neighbors(self, node_id: int, mode: Optional[str] = None) -> List[int]:
        """Get neighboring nodes, optionally filtered by transport mode"""
        neighbors = []
        
        for neighbor in self.graph.neighbors(node_id):
            edge_data = self.graph.get_edge_data(node_id, neighbor)
            
            # Handle multi-edges
            if edge_data:
                for edge_key, edge_attrs in edge_data.items():
                    if mode is None or edge_attrs.get('mode') == mode:
                        neighbors.append(neighbor)
                        break
        
        return neighbors
    
    def get_edge_attributes(self, start_node: int, end_node: int) -> Dict:
        """Get all attributes for edges between two nodes"""
        edge_data = self.graph.get_edge_data(start_node, end_node)
        if edge_data:
            return list(edge_data.values())
        return []
    
    def calculate_path_metrics(self, path: List[int]) -> Dict[str, float]:
        """Calculate total metrics for a given path"""
        if len(path) < 2:
            return {'time': 0, 'cost': 0, 'co2': 0, 'distance': 0, 'transfers': 0}
        
        total_time = 0
        total_cost = 0
        total_co2 = 0
        total_distance = 0
        transfers = 0
        current_mode = None
        
        for i in range(len(path) - 1):
            start_node = path[i]
            end_node = path[i + 1]
            
            edge_attrs = self.get_edge_attributes(start_node, end_node)
            if edge_attrs:
                edge = edge_attrs[0]  # Take first edge
                
                total_time += edge.get('travel_time_h', 0)
                total_cost += edge.get('cost', 0)
                total_co2 += edge.get('co2_emissions', 0)
                total_distance += edge.get('distance_km', 0)
                
                # Count transfers
                edge_mode = edge.get('mode')
                if edge_mode == 'transfer':
                    transfers += 1
                elif current_mode and current_mode != edge_mode:
                    transfers += 1
                current_mode = edge_mode
        
        return {
            'time': total_time,
            'cost': total_cost,
            'co2': total_co2,
            'distance': total_distance,
            'transfers': transfers
        }
    
    def get_subgraph(self, node_ids: List[int]) -> nx.MultiDiGraph:
        """Extract subgraph containing specified nodes"""
        return self.graph.subgraph(node_ids).copy()
    
    def get_graph_stats(self) -> Dict:
        """Get graph statistics"""
        road_edges = sum(1 for _, _, data in self.graph.edges(data=True) 
                        if data.get('mode') == 'road')
        rail_edges = sum(1 for _, _, data in self.graph.edges(data=True) 
                        if data.get('mode') == 'rail')
        transfer_edges = sum(1 for _, _, data in self.graph.edges(data=True) 
                           if data.get('mode') == 'transfer')
        
        nodes_with_road = sum(1 for _, data in self.graph.nodes(data=True) 
                            if 'road' in data.get('modes', set()))
        nodes_with_rail = sum(1 for _, data in self.graph.nodes(data=True) 
                            if 'rail' in data.get('modes', set()))
        
        return {
            'total_nodes': self.graph.number_of_nodes(),
            'total_edges': self.graph.number_of_edges(),
            'road_edges': road_edges,
            'rail_edges': rail_edges,
            'transfer_edges': transfer_edges,
            'nodes_with_road': nodes_with_road,
            'nodes_with_rail': nodes_with_rail,
            'nodes_with_both': len([n for n, d in self.graph.nodes(data=True) 
                                  if len(d.get('modes', set())) > 1])
        }


def main():
    """Test the graph builder"""
    # Create a simple test graph
    graph = MultiModalGraph()
    
    # Add some test nodes
    node1 = graph.add_node(1, 19.0760, 72.8777, "Mumbai")
    node2 = graph.add_node(2, 18.5204, 73.8567, "Pune")
    node3 = graph.add_node(3, 23.0225, 72.5714, "Ahmedabad")
    
    # Add road edges
    graph.add_edge(node1, node2, 'road', 150, 60, 1200, 18)
    graph.add_edge(node2, node3, 'road', 500, 60, 4000, 60)
    
    # Add rail edges
    graph.add_edge(node1, node3, 'rail', 480, 80, 1440, 19.2)
    
    # Add transfer edges
    graph.add_transfer_edge(node1, 'road', 'rail')
    graph.add_transfer_edge(node3, 'rail', 'road')
    
    # Print stats
    stats = graph.get_graph_stats()
    print("Graph Statistics:")
    for key, value in stats.items():
        print(f"  {key}: {value}")
    
    # Test path calculation
    path = [node1, node3]
    metrics = graph.calculate_path_metrics(path)
    print(f"\nPath metrics for {path}:")
    for key, value in metrics.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
