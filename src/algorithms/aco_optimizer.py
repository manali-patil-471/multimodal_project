"""
Ant Colony Optimization for Multi-Modal Route Optimization

Implements ACO algorithm to find Pareto-optimal routes balancing time, cost, and CO2 emissions
in multi-modal transportation networks.
"""

import numpy as np
import random
from typing import Dict, List, Tuple, Optional, Set
import logging
from dataclasses import dataclass, field
from collections import defaultdict
import networkx as nx

from ..models.graph_builder import MultiModalGraph

logger = logging.getLogger(__name__)


@dataclass
class Ant:
    """Represents an ant in the colony"""
    ant_id: int
    current_node: int
    visited_nodes: Set[int] = field(default_factory=set)
    path: List[int] = field(default_factory=list)
    path_cost: float = 0.0
    path_time: float = 0.0
    path_co2: float = 0.0
    fitness: float = 0.0
    
    def reset(self, start_node: int):
        """Reset ant for new iteration"""
        self.current_node = start_node
        self.visited_nodes = {start_node}
        self.path = [start_node]
        self.path_cost = 0.0
        self.path_time = 0.0
        self.path_co2 = 0.0
        self.fitness = 0.0


@dataclass
class ACOConfig:
    """ACO algorithm configuration"""
    num_ants: int = 50
    num_iterations: int = 100
    alpha: float = 1.0      # Pheromone importance
    beta: float = 2.0       # Heuristic importance
    rho: float = 0.1        # Evaporation rate
    q0: float = 0.9         # Exploration vs exploitation
    tau0: float = 0.1       # Initial pheromone level
    
    # Optimization weights
    time_weight: float = 0.4
    cost_weight: float = 0.4
    co2_weight: float = 0.2


class ACOOptimizer:
    """Ant Colony Optimization for multi-modal route finding"""
    
    def __init__(self, graph: MultiModalGraph, config: Optional[ACOConfig] = None):
        self.graph = graph
        self.config = config or ACOConfig()
        
        # Pheromone matrix: {(u, v): pheromone_level}
        self.pheromones = defaultdict(float)
        self.heuristic = {}  # Heuristic information
        
        # Best solutions found
        self.best_solution = None
        self.best_fitness = float('inf')
        self.pareto_solutions = []  # Pareto-optimal solutions
        
        # Initialize pheromones
        self._initialize_pheromones()
        
    def _initialize_pheromones(self):
        """Initialize pheromone levels on all edges"""
        for u, v, data in self.graph.graph.edges(data=True):
            edge_key = (u, v)
            self.pheromones[edge_key] = self.config.tau0
            
            # Calculate heuristic information (inverse of edge cost)
            self.heuristic[edge_key] = self._calculate_heuristic(data)
    
    def _calculate_heuristic(self, edge_data: Dict) -> float:
        """Calculate heuristic value for an edge"""
        # Combined cost based on optimization weights
        time_cost = edge_data.get('travel_time_h', 0) * self.config.time_weight
        cost_cost = edge_data.get('cost', 0) * self.config.cost_weight / 1000  # Normalize cost
        co2_cost = edge_data.get('co2_emissions', 0) * self.config.co2_weight
        
        total_cost = time_cost + cost_cost + co2_cost
        
        # Heuristic is inverse of cost (add small value to avoid division by zero)
        return 1.0 / (total_cost + 0.001)
    
    def optimize(self, source: int, destination: int) -> List[Dict]:
        """
        Run ACO optimization to find optimal routes
        
        Returns:
            List of best routes found, sorted by fitness
        """
        logger.info(f"Starting ACO optimization from {source} to {destination}")
        
        # Initialize ants
        ants = [Ant(ant_id=i, current_node=source) for i in range(self.config.num_ants)]
        
        for iteration in range(self.config.num_iterations):
            # Reset ants
            for ant in ants:
                ant.reset(source)
            
            # Construct solutions
            for ant in ants:
                self._construct_solution(ant, destination)
            
            # Update best solution
            self._update_best_solution(ants)
            
            # Update pheromones
            self._update_pheromones(ants)
            
            # Logging
            if iteration % 10 == 0:
                logger.info(f"Iteration {iteration}: Best fitness = {self.best_fitness:.4f}")
        
        # Return best solutions
        return self._get_best_routes()
    
    def _construct_solution(self, ant: Ant, destination: int):
        """Construct a solution for an ant"""
        while ant.current_node != destination:
            neighbors = self._get_valid_neighbors(ant)
            
            if not neighbors:
                # Dead end, restart ant
                ant.reset(self.graph.graph.nodes()[0])  # Restart from first node
                continue
            
            # Choose next node using ACO decision rule
            next_node = self._choose_next_node(ant, neighbors)
            
            # Move ant
            self._move_ant(ant, next_node)
            
            # Check for cycles (prevent infinite loops)
            if len(ant.path) > self.graph.graph.number_of_nodes():
                break
    
    def _get_valid_neighbors(self, ant: Ant) -> List[int]:
        """Get valid neighbors for the ant (excluding visited nodes)"""
        neighbors = []
        
        for neighbor in self.graph.graph.neighbors(ant.current_node):
            if neighbor not in ant.visited_nodes:
                # Check if edge exists
                edge_data = self.graph.graph.get_edge_data(ant.current_node, neighbor)
                if edge_data:
                    neighbors.append(neighbor)
        
        return neighbors
    
    def _choose_next_node(self, ant: Ant, neighbors: List[int]) -> int:
        """Choose next node using ACO decision rule"""
        if not neighbors:
            return ant.current_node
        
        # Calculate probabilities for each neighbor
        probabilities = []
        
        for neighbor in neighbors:
            edge_key = (ant.current_node, neighbor)
            
            # Get pheromone and heuristic values
            pheromone = self.pheromones.get(edge_key, self.config.tau0)
            heuristic = self.heuristic.get(edge_key, 0.001)
            
            # Calculate probability
            probability = (pheromone ** self.config.alpha) * (heuristic ** self.config.beta)
            probabilities.append(probability)
        
        # Normalize probabilities
        total_prob = sum(probabilities)
        if total_prob == 0:
            return random.choice(neighbors)
        
        probabilities = [p / total_prob for p in probabilities]
        
        # Choose next node (exploitation vs exploration)
        if random.random() < self.config.q0:
            # Exploitation: choose best neighbor
            best_idx = np.argmax(probabilities)
            return neighbors[best_idx]
        else:
            # Exploration: probabilistic choice
            return np.random.choice(neighbors, p=probabilities)
    
    def _move_ant(self, ant: Ant, next_node: int):
        """Move ant to next node and update path metrics"""
        # Get edge data
        edge_data = self.graph.graph.get_edge_data(ant.current_node, next_node)
        if not edge_data:
            return
        
        # Take first edge (handle multi-edges)
        edge_attrs = list(edge_data.values())[0]
        
        # Update ant path and metrics
        ant.path.append(next_node)
        ant.visited_nodes.add(next_node)
        ant.current_node = next_node
        
        ant.path_time += edge_attrs.get('travel_time_h', 0)
        ant.path_cost += edge_attrs.get('cost', 0)
        ant.path_co2 += edge_attrs.get('co2_emissions', 0)
        
        # Calculate fitness
        ant.fitness = self._calculate_fitness(ant.path_time, ant.path_cost, ant.path_co2)
    
    def _calculate_fitness(self, time: float, cost: float, co2: float) -> float:
        """Calculate fitness function for multi-objective optimization"""
        return (time * self.config.time_weight + 
                cost * self.config.cost_weight / 1000 +  # Normalize cost
                co2 * self.config.co2_weight)
    
    def _update_best_solution(self, ants: List[Ant]):
        """Update best solution found so far"""
        for ant in ants:
            if ant.fitness < self.best_fitness:
                self.best_solution = {
                    'path': ant.path.copy(),
                    'time': ant.path_time,
                    'cost': ant.path_cost,
                    'co2': ant.path_co2,
                    'fitness': ant.fitness,
                    'transfers': self._count_transfers(ant.path)
                }
                self.best_fitness = ant.fitness
        
        # Update Pareto front
        self._update_pareto_front(ants)
    
    def _count_transfers(self, path: List[int]) -> int:
        """Count number of mode transfers in a path"""
        if len(path) < 2:
            return 0
        
        transfers = 0
        current_mode = None
        
        for i in range(len(path) - 1):
            edge_data = self.graph.graph.get_edge_data(path[i], path[i + 1])
            if edge_data:
                edge_attrs = list(edge_data.values())[0]
                edge_mode = edge_attrs.get('mode')
                
                if edge_mode == 'transfer':
                    transfers += 1
                elif current_mode and current_mode != edge_mode:
                    transfers += 1
                
                current_mode = edge_mode
        
        return transfers
    
    def _update_pareto_front(self, ants: List[Ant]):
        """Update Pareto-optimal solutions"""
        for ant in ants:
            solution = {
                'path': ant.path.copy(),
                'time': ant.path_time,
                'cost': ant.path_cost,
                'co2': ant.path_co2,
                'fitness': ant.fitness,
                'transfers': self._count_transfers(ant.path)
            }
            
            # Check if solution is Pareto-optimal
            if self._is_pareto_optimal(solution):
                self.pareto_solutions.append(solution)
                
                # Remove dominated solutions
                self.pareto_solutions = [s for s in self.pareto_solutions 
                                       if not self._dominates(solution, s)]
    
    def _is_pareto_optimal(self, solution: Dict) -> bool:
        """Check if a solution is Pareto-optimal"""
        for existing in self.pareto_solutions:
            if self._dominates(existing, solution):
                return False
        return True
    
    def _dominates(self, sol1: Dict, sol2: Dict) -> bool:
        """Check if solution 1 dominates solution 2"""
        return (sol1['time'] <= sol2['time'] and 
                sol1['cost'] <= sol2['cost'] and 
                sol1['co2'] <= sol2['co2'] and
                (sol1['time'] < sol2['time'] or 
                 sol1['cost'] < sol2['cost'] or 
                 sol1['co2'] < sol2['co2']))
    
    def _update_pheromones(self, ants: List[Ant]):
        """Update pheromone levels on all edges"""
        # Evaporation
        for edge_key in self.pheromones:
            self.pheromones[edge_key] *= (1 - self.config.rho)
        
        # Deposit pheromones
        for ant in ants:
            if len(ant.path) > 1:
                pheromone_deposit = 1.0 / (ant.fitness + 0.001)
                
                for i in range(len(ant.path) - 1):
                    edge_key = (ant.path[i], ant.path[i + 1])
                    self.pheromones[edge_key] += pheromone_deposit
    
    def _get_best_routes(self) -> List[Dict]:
        """Get best routes found during optimization"""
        routes = []
        
        # Add best solution
        if self.best_solution:
            routes.append(self.best_solution)
        
        # Add Pareto-optimal solutions
        routes.extend(self.pareto_solutions)
        
        # Sort by fitness
        routes.sort(key=lambda x: x['fitness'])
        
        # Return top 10 routes
        return routes[:10]
    
    def get_route_details(self, path: List[int]) -> Dict:
        """Get detailed information about a route"""
        if len(path) < 2:
            return {}
        
        details = {
            'path': path,
            'segments': [],
            'total_time': 0,
            'total_cost': 0,
            'total_co2': 0,
            'total_distance': 0,
            'transfers': 0
        }
        
        current_mode = None
        
        for i in range(len(path) - 1):
            edge_data = self.graph.graph.get_edge_data(path[i], path[i + 1])
            if not edge_data:
                continue
            
            edge_attrs = list(edge_data.values())[0]
            
            segment = {
                'from': path[i],
                'to': path[i + 1],
                'mode': edge_attrs.get('mode'),
                'distance': edge_attrs.get('distance_km', 0),
                'time': edge_attrs.get('travel_time_h', 0),
                'cost': edge_attrs.get('cost', 0),
                'co2': edge_attrs.get('co2_emissions', 0)
            }
            
            details['segments'].append(segment)
            details['total_time'] += segment['time']
            details['total_cost'] += segment['cost']
            details['total_co2'] += segment['co2']
            details['total_distance'] += segment['distance']
            
            # Count transfers
            if segment['mode'] == 'transfer':
                details['transfers'] += 1
            elif current_mode and current_mode != segment['mode']:
                details['transfers'] += 1
            
            current_mode = segment['mode']
        
        return details


def main():
    """Test the ACO optimizer"""
    # Create a simple test graph
    from ..models.graph_builder import MultiModalGraph
    
    graph = MultiModalGraph()
    
    # Add test nodes
    node1 = graph.add_node(1, 19.0760, 72.8777, "Mumbai")
    node2 = graph.add_node(2, 18.5204, 73.8567, "Pune")
    node3 = graph.add_node(3, 23.0225, 72.5714, "Ahmedabad")
    
    # Add edges
    graph.add_edge(node1, node2, 'road', 150, 60, 1200, 18)
    graph.add_edge(node2, node3, 'road', 500, 60, 4000, 60)
    graph.add_edge(node1, node3, 'rail', 480, 80, 1440, 19.2)
    
    # Add transfers
    graph.add_transfer_edge(node1, 'road', 'rail')
    graph.add_transfer_edge(node3, 'rail', 'road')
    
    # Run ACO
    config = ACOConfig(num_ants=10, num_iterations=20)
    optimizer = ACOOptimizer(graph, config)
    
    routes = optimizer.optimize(node1, node3)
    
    print("Best routes found:")
    for i, route in enumerate(routes[:3]):
        print(f"Route {i+1}:")
        print(f"  Path: {route['path']}")
        print(f"  Time: {route['time']:.2f} hours")
        print(f"  Cost: ₹{route['cost']:.2f}")
        print(f"  CO2: {route['co2']:.2f} kg")
        print(f"  Fitness: {route['fitness']:.4f}")
        print()


if __name__ == "__main__":
    main()
