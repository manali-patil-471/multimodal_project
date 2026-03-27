"""
Enhanced ACO Optimizer with Predictive Analytics Integration

Integrates the original ACO algorithm with predictive analytics, event simulation,
and dynamic cost optimization for real-world route optimization.
"""

import numpy as np
import random
from typing import Dict, List, Tuple, Optional, Set
import logging
from dataclasses import dataclass, field
from collections import defaultdict
from datetime import datetime, timedelta
import networkx as nx

from .aco_optimizer import ACOOptimizer, ACOConfig, Ant
from ..models.graph_builder import MultiModalGraph
from ..utils.predictive_analytics import PredictiveAnalytics
from ..utils.event_simulator import EventSimulator, TransportEvent

logger = logging.getLogger(__name__)


@dataclass
class EnhancedACOConfig(ACOConfig):
    """Enhanced ACO configuration with predictive features"""
    # Predictive analytics weights
    traffic_weight: float = 0.3
    weather_weight: float = 0.2
    event_weight: float = 0.3
    
    # Dynamic optimization
    real_time_updates: bool = True
    prediction_horizon_hours: int = 24
    confidence_threshold: float = 0.7
    
    # Event simulation
    event_aware_optimization: bool = True
    risk_tolerance: float = 0.5  # 0 = risk-averse, 1 = risk-seeking


class EnhancedACOOptimizer(ACOOptimizer):
    """Enhanced ACO optimizer with predictive analytics integration"""
    
    def __init__(self, graph: MultiModalGraph, config: Optional[EnhancedACOConfig] = None,
                 predictive_analytics: Optional[PredictiveAnalytics] = None,
                 event_simulator: Optional[EventSimulator] = None):
        
        # Initialize base ACO
        super().__init__(graph, config or EnhancedACOConfig())
        
        # Enhanced components
        self.predictive_analytics = predictive_analytics
        self.event_simulator = event_simulator
        
        # Dynamic edge weights cache
        self.dynamic_weights = {}
        self.last_update_time = datetime.now()
        
        # Performance tracking
        self.prediction_accuracy = []
        self.event_impact_history = []
        
        logger.info("Enhanced ACO Optimizer initialized with predictive analytics")
    
    def optimize_with_predictions(self, source: int, destination: int, 
                                 departure_time: datetime) -> List[Dict]:
        """
        Run enhanced ACO optimization with predictive analytics
        
        Args:
            source: Source node ID
            destination: Destination node ID
            departure_time: Planned departure time
            
        Returns:
            List of optimized routes with predictive factors
        """
        logger.info(f"Starting enhanced ACO optimization from {source} to {destination}")
        logger.info(f"Departure time: {departure_time}")
        
        # Update dynamic weights
        self._update_dynamic_weights(departure_time)
        
        # Initialize enhanced ants
        ants = self._create_enhanced_ants(source, departure_time)
        
        # Run optimization iterations
        for iteration in range(self.config.num_iterations):
            # Reset ants
            for ant in ants:
                ant.reset(source)
                ant.departure_time = departure_time
            
            # Construct solutions with predictive factors
            for ant in ants:
                self._construct_enhanced_solution(ant, destination, departure_time)
            
            # Update best solution with predictive scoring
            self._update_enhanced_best_solution(ants, departure_time)
            
            # Update pheromones with dynamic factors
            self._update_enhanced_pheromones(ants, departure_time)
            
            # Logging
            if iteration % 10 == 0:
                logger.info(f"Iteration {iteration}: Best fitness = {self.best_fitness:.4f}")
        
        # Return enhanced routes with predictions
        return self._get_enhanced_routes(departure_time)
    
    def _create_enhanced_ants(self, source: int, departure_time: datetime) -> List['EnhancedAnt']:
        """Create enhanced ants with predictive capabilities"""
        return [EnhancedAnt(ant_id=i, current_node=source, departure_time=departure_time) 
                for i in range(self.config.num_ants)]
    
    def _update_dynamic_weights(self, departure_time: datetime):
        """Update dynamic edge weights based on predictions and events"""
        current_time = datetime.now()
        
        # Check if update is needed (every hour)
        if (current_time - self.last_update_time).total_seconds() < 3600:
            return
        
        logger.info("Updating dynamic edge weights...")
        
        # Update all edges with predictive factors
        for u, v, data in self.graph.graph.edges(data=True):
            edge_key = (u, v)
            
            # Get base heuristic
            base_heuristic = self.heuristic.get(edge_key, 0.001)
            
            # Apply predictive factors
            predictive_factor = self._calculate_predictive_factor(data, departure_time)
            event_factor = self._calculate_event_factor(data, departure_time)
            
            # Combined dynamic heuristic
            dynamic_heuristic = base_heuristic * predictive_factor * event_factor
            self.dynamic_weights[edge_key] = dynamic_heuristic
        
        self.last_update_time = current_time
    
    def _calculate_predictive_factor(self, edge_data: Dict, departure_time: datetime) -> float:
        """Calculate predictive factor for an edge"""
        if not self.predictive_analytics:
            return 1.0
        
        try:
            # Get edge location
            lat = edge_data.get('start_lat', 19.0)
            lon = edge_data.get('start_lon', 72.0)
            mode = edge_data.get('mode', 'road')
            
            # Traffic prediction
            location_type = self._get_location_type_from_edge(edge_data)
            congestion_factor, speed_reduction = self.predictive_analytics.get_traffic_factor(
                location_type, departure_time
            )
            
            # Weather prediction
            weather = self.predictive_analytics.get_weather_impact(lat, lon, departure_time)
            weather_factor = weather.road_impact_factor if mode == 'road' else weather.rail_impact_factor
            
            # Combined predictive factor
            traffic_factor = 1.0 / congestion_factor  # Higher congestion = lower heuristic
            combined_factor = (traffic_factor * 0.6 + weather_factor * 0.4)
            
            return max(0.1, combined_factor)  # Prevent zero/negative values
            
        except Exception as e:
            logger.warning(f"Error calculating predictive factor: {e}")
            return 1.0
    
    def _calculate_event_factor(self, edge_data: Dict, departure_time: datetime) -> float:
        """Calculate event impact factor for an edge"""
        if not self.event_simulator:
            return 1.0
        
        try:
            # Create segment for event analysis
            segment = {
                'mode': edge_data.get('mode', 'road'),
                'location': self._get_location_type_from_edge(edge_data),
                'distance_km': edge_data.get('distance_km', 10)
            }
            
            # Get event impact
            event_impact = self.event_simulator.calculate_event_impact([segment], departure_time)
            
            # Event factor (higher impact = lower heuristic)
            time_impact = event_impact['time_multiplier']
            cost_impact = event_impact['cost_multiplier']
            
            # Combined event factor (risk-adjusted)
            if self.config.risk_tolerance < 0.5:  # Risk-averse
                event_factor = 1.0 / (time_impact * 1.5 + cost_impact * 0.5)
            else:  # Risk-seeking
                event_factor = 1.0 / (time_impact * 0.5 + cost_impact * 1.5)
            
            return max(0.1, event_factor)
            
        except Exception as e:
            logger.warning(f"Error calculating event factor: {e}")
            return 1.0
    
    def _get_location_type_from_edge(self, edge_data: Dict) -> str:
        """Determine location type from edge data"""
        # Simple heuristic based on coordinates and road type
        lat = edge_data.get('start_lat', 19.0)
        lon = edge_data.get('start_lon', 72.0)
        
        # Mumbai region
        if 19.0 <= lat <= 19.3 and 72.7 <= lon <= 73.0:
            return 'mumbai'
        # Pune region
        elif 18.4 <= lat <= 18.6 and 73.7 <= lon <= 73.9:
            return 'pune'
        # Ahmedabad region
        elif 23.0 <= lat <= 23.1 and 72.5 <= lon <= 72.7:
            return 'ahmedabad'
        else:
            return 'highway'
    
    def _construct_enhanced_solution(self, ant: 'EnhancedAnt', destination: int, 
                                  departure_time: datetime):
        """Construct enhanced solution with predictive decision making"""
        current_time = departure_time
        
        while ant.current_node != destination:
            neighbors = self._get_valid_neighbors(ant)
            
            if not neighbors:
                ant.reset(self.graph.graph.nodes()[0])
                continue
            
            # Choose next node using enhanced decision rule
            next_node = self._choose_enhanced_next_node(ant, neighbors, current_time)
            
            # Move ant with time tracking
            self._move_enhanced_ant(ant, next_node, current_time)
            
            # Update current time
            edge_data = self.graph.graph.get_edge_data(ant.current_node, next_node)
            if edge_data:
                edge_attrs = list(edge_data.values())[0]
                travel_time = edge_attrs.get('travel_time_h', 1.0)
                current_time += timedelta(hours=travel_time)
            
            # Prevent infinite loops
            if len(ant.path) > self.graph.graph.number_of_nodes():
                break
    
    def _choose_enhanced_next_node(self, ant: 'EnhancedAnt', neighbors: List[int], 
                                 current_time: datetime) -> int:
        """Enhanced next node selection with predictive factors"""
        if not neighbors:
            return ant.current_node
        
        # Calculate enhanced probabilities
        probabilities = []
        
        for neighbor in neighbors:
            edge_key = (ant.current_node, neighbor)
            
            # Base pheromone and heuristic
            pheromone = self.pheromones.get(edge_key, self.config.tau0)
            base_heuristic = self.heuristic.get(edge_key, 0.001)
            dynamic_heuristic = self.dynamic_weights.get(edge_key, base_heuristic)
            
            # Enhanced probability calculation
            base_prob = (pheromone ** self.config.alpha) * (dynamic_heuristic ** self.config.beta)
            
            # Apply risk tolerance
            if self.config.risk_tolerance < 0.5:
                # Risk-averse: prefer more predictable routes
                risk_factor = 0.8
            else:
                # Risk-seeking: willing to take chances
                risk_factor = 1.2
            
            probability = base_prob * risk_factor
            probabilities.append(probability)
        
        # Normalize and choose
        total_prob = sum(probabilities)
        if total_prob == 0:
            return random.choice(neighbors)
        
        probabilities = [p / total_prob for p in probabilities]
        
        # Enhanced exploration vs exploitation
        exploration_rate = 1.0 - self.config.q0
        
        # Adjust exploration based on uncertainty
        if self.predictive_analytics:
            # Higher exploration when predictions are uncertain
            uncertainty_factor = 0.1  # Could be calculated from prediction confidence
            exploration_rate += uncertainty_factor
        
        if random.random() < (1.0 - exploration_rate):
            # Exploitation: choose best neighbor
            best_idx = np.argmax(probabilities)
            return neighbors[best_idx]
        else:
            # Exploration: probabilistic choice
            return np.random.choice(neighbors, p=probabilities)
    
    def _move_enhanced_ant(self, ant: 'EnhancedAnt', next_node: int, current_time: datetime):
        """Move enhanced ant with predictive metrics tracking"""
        # Get edge data
        edge_data = self.graph.graph.get_edge_data(ant.current_node, next_node)
        if not edge_data:
            return
        
        edge_attrs = list(edge_data.values())[0]
        
        # Update ant path and basic metrics
        ant.path.append(next_node)
        ant.visited_nodes.add(next_node)
        ant.current_node = next_node
        
        # Calculate enhanced metrics
        base_time = edge_attrs.get('travel_time_h', 0)
        base_cost = edge_attrs.get('cost', 0)
        base_co2 = edge_attrs.get('co2_emissions', 0)
        
        # Apply predictive factors
        location_type = self._get_location_type_from_edge(edge_attrs)
        
        # Traffic adjustments
        if self.predictive_analytics:
            congestion, speed_reduction = self.predictive_analytics.get_traffic_factor(
                location_type, current_time
            )
            adjusted_time = base_time * congestion
            adjusted_co2 = base_co2 * (1.0 / speed_reduction)  # Slower speed = more CO2 per km
        else:
            adjusted_time = base_time
            adjusted_co2 = base_co2
        
        # Cost adjustments
        if self.predictive_analytics:
            dynamic_cost = self.predictive_analytics.calculate_dynamic_cost(
                base_cost, edge_attrs.get('distance_km', 10), 
                edge_attrs.get('mode', 'road'), location_type
            )
        else:
            dynamic_cost = base_cost
        
        # Update ant metrics
        ant.path_time += adjusted_time
        ant.path_cost += dynamic_cost
        ant.path_co2 += adjusted_co2
        
        # Calculate enhanced fitness
        ant.fitness = self._calculate_enhanced_fitness(ant.path_time, ant.path_cost, 
                                                      ant.path_co2, current_time)
    
    def _calculate_enhanced_fitness(self, time: float, cost: float, co2: float, 
                                  current_time: datetime) -> float:
        """Calculate enhanced fitness with predictive weights"""
        base_fitness = (time * self.config.time_weight + 
                       cost * self.config.cost_weight / 1000 + 
                       co2 * self.config.co2_weight)
        
        # Apply predictive adjustments
        if self.predictive_analytics:
            # Future cost projections
            future_cost_multiplier = 1.1  # Could be based on fuel price trends
            adjusted_cost = cost * future_cost_multiplier
            
            # Environmental impact weighting
            environmental_bonus = 0.95 if co2 < 50 else 1.05  # Bonus for low CO2
            
            enhanced_fitness = (time * self.config.time_weight + 
                              adjusted_cost * self.config.cost_weight / 1000 + 
                              co2 * self.config.co2_weight * environmental_bonus)
        else:
            enhanced_fitness = base_fitness
        
        return enhanced_fitness
    
    def _update_enhanced_best_solution(self, ants: List['EnhancedAnt'], departure_time: datetime):
        """Update best solution with enhanced scoring"""
        for ant in ants:
            if ant.fitness < self.best_fitness:
                self.best_solution = {
                    'path': ant.path.copy(),
                    'time': ant.path_time,
                    'cost': ant.path_cost,
                    'co2': ant.path_co2,
                    'fitness': ant.fitness,
                    'transfers': self._count_transfers(ant.path),
                    'departure_time': departure_time,
                    'confidence_score': self._calculate_route_confidence(ant.path, departure_time),
                    'risk_assessment': self._assess_route_risk(ant.path, departure_time)
                }
                self.best_fitness = ant.fitness
    
    def _calculate_route_confidence(self, path: List[int], departure_time: datetime) -> float:
        """Calculate confidence score for route predictions"""
        if not self.predictive_analytics:
            return 0.8  # Default confidence
        
        try:
            confidence_sum = 0.0
            segment_count = 0
            
            for i in range(len(path) - 1):
                edge_data = self.graph.graph.get_edge_data(path[i], path[i + 1])
                if edge_data:
                    edge_attrs = list(edge_data.values())[0]
                    location_type = self._get_location_type_from_edge(edge_attrs)
                    
                    # Location-based confidence
                    if location_type in ['mumbai', 'pune']:
                        location_confidence = 0.9  # High confidence in major cities
                    else:
                        location_confidence = 0.7  # Lower confidence in highways
                    
                    confidence_sum += location_confidence
                    segment_count += 1
            
            return confidence_sum / segment_count if segment_count > 0 else 0.8
            
        except Exception as e:
            logger.warning(f"Error calculating route confidence: {e}")
            return 0.8
    
    def _assess_route_risk(self, path: List[int], departure_time: datetime) -> Dict:
        """Assess route risk factors"""
        risk_factors = {
            'traffic_risk': 'medium',
            'weather_risk': 'low',
            'event_risk': 'low',
            'overall_risk': 'medium',
            'risk_score': 0.5
        }
        
        if not self.event_simulator:
            return risk_factors
        
        try:
            # Create route segments for analysis
            segments = []
            for i in range(len(path) - 1):
                edge_data = self.graph.graph.get_edge_data(path[i], path[i + 1])
                if edge_data:
                    edge_attrs = list(edge_data.values())[0]
                    segments.append({
                        'mode': edge_attrs.get('mode', 'road'),
                        'location': self._get_location_type_from_edge(edge_attrs),
                        'distance_km': edge_attrs.get('distance_km', 10)
                    })
            
            # Get event impact
            event_impact = self.event_simulator.calculate_event_impact(segments, departure_time)
            
            # Calculate risk score
            time_risk = min(1.0, (event_impact['time_multiplier'] - 1.0) * 2)
            cost_risk = min(1.0, (event_impact['cost_multiplier'] - 1.0) * 2)
            
            risk_score = (time_risk + cost_risk) / 2
            
            # Categorize risk
            if risk_score < 0.3:
                overall_risk = 'low'
            elif risk_score < 0.7:
                overall_risk = 'medium'
            else:
                overall_risk = 'high'
            
            risk_factors.update({
                'event_risk': overall_risk,
                'overall_risk': overall_risk,
                'risk_score': risk_score,
                'warnings': event_impact.get('warnings', [])
            })
            
        except Exception as e:
            logger.warning(f"Error assessing route risk: {e}")
        
        return risk_factors
    
    def _update_enhanced_pheromones(self, ants: List['EnhancedAnt'], departure_time: datetime):
        """Update pheromones with enhanced factors"""
        # Base evaporation
        for edge_key in self.pheromones:
            self.pheromones[edge_key] *= (1 - self.config.rho)
        
        # Enhanced pheromone deposition
        for ant in ants:
            if len(ant.path) > 1:
                # Base pheromone deposit
                base_deposit = 1.0 / (ant.fitness + 0.001)
                
                # Confidence-based adjustment
                confidence = self._calculate_route_confidence(ant.path, departure_time)
                adjusted_deposit = base_deposit * confidence
                
                # Risk-based adjustment
                risk_assessment = self._assess_route_risk(ant.path, departure_time)
                risk_multiplier = 1.0 + (0.5 - risk_assessment['risk_score'])  # Bonus for low risk
                
                final_deposit = adjusted_deposit * risk_multiplier
                
                # Deposit pheromones
                for i in range(len(ant.path) - 1):
                    edge_key = (ant.path[i], ant.path[i + 1])
                    self.pheromones[edge_key] += final_deposit
    
    def _get_enhanced_routes(self, departure_time: datetime) -> List[Dict]:
        """Get enhanced routes with predictive information"""
        routes = []
        
        # Add best solution
        if self.best_solution:
            routes.append(self.best_solution)
        
        # Add Pareto-optimal solutions (simplified)
        for i in range(min(5, len(self.pareto_solutions))):
            route = self.pareto_solutions[i].copy()
            route.update({
                'departure_time': departure_time,
                'confidence_score': self._calculate_route_confidence(route['path'], departure_time),
                'risk_assessment': self._assess_route_risk(route['path'], departure_time)
            })
            routes.append(route)
        
        # Sort by enhanced fitness
        routes.sort(key=lambda x: x['fitness'])
        
        return routes[:10]  # Return top 10 enhanced routes


class EnhancedAnt(Ant):
    """Enhanced ant with predictive capabilities"""
    
    def __init__(self, ant_id: int, current_node: int, departure_time: datetime):
        super().__init__(ant_id, current_node)
        self.departure_time = departure_time
        self.predictive_metrics = {
            'traffic_encountered': 0.0,
            'weather_impact': 0.0,
            'events_encountered': []
        }
    
    def reset(self, start_node: int):
        """Reset enhanced ant"""
        super().reset(start_node)
        self.predictive_metrics = {
            'traffic_encountered': 0.0,
            'weather_impact': 0.0,
            'events_encountered': []
        }


def main():
    """Test the enhanced ACO optimizer"""
    # This would require the full system setup
    print("Enhanced ACO Optimizer - requires full system integration to test")


if __name__ == "__main__":
    main()
