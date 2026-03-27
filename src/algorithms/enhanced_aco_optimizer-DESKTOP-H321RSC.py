"""
Enhanced ACO Optimizer with Predictive Analytics Integration

Integrates the original ACO algorithm with predictive analytics, event simulation,
and dynamic cost optimization for real-world route optimization.
"""

import numpy as np
import random
from typing import Any, Dict, List, Tuple, Optional, Set
import logging
from dataclasses import dataclass, field
from collections import defaultdict
from datetime import datetime, timedelta
import networkx as nx

from .aco_optimizer import ACOOptimizer, ACOConfig, Ant, NeighborCandidate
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
        # Backwards-compatible direct attributes used by older callers/tests.
        self.risk_tolerance = self.config.risk_tolerance
        self.confidence_threshold = self.config.confidence_threshold
        
        # Dynamic edge weights cache
        self.dynamic_weights = {}
        self.last_update_time = datetime.min
        self._dynamic_cache_bucket: Optional[datetime] = None
        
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
        self._set_optimization_context(source, destination)
        self.best_solution = None
        self.best_fitness = float('inf')
        self.pareto_solutions = []
        self.solution_archive = []
        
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
                self._construct_enhanced_solution(ant, source, destination, departure_time)
            
            # Update best solution with predictive scoring
            self._update_enhanced_best_solution(ants, destination, departure_time)
            
            # Update pheromones with dynamic factors
            self._update_enhanced_pheromones(ants, destination, departure_time)
            
            # Logging
            if iteration % 10 == 0:
                logger.info(f"Iteration {iteration}: Best fitness = {self.best_fitness:.4f}")
        
        candidate_routes = self._get_enhanced_candidate_routes(departure_time)
        fallback_route = None

        if not candidate_routes:
            logger.warning(
                "Enhanced ACO did not find a complete route; using deterministic shortest-path fallback."
            )
            fallback_route = self._build_shortest_path_solution(source, destination)
            if fallback_route:
                fallback_route = self._decorate_route_with_enhanced_metadata(
                    fallback_route, departure_time
                )

        routes = self._assemble_output_routes(candidate_routes, fallback_route=fallback_route)
        if routes:
            return routes

        if fallback_route is None:
            fallback_route = self._build_shortest_path_solution(source, destination)
            if fallback_route:
                fallback_route = self._decorate_route_with_enhanced_metadata(
                    fallback_route, departure_time
                )
                routes = self._assemble_output_routes([], fallback_route=fallback_route)
                if routes:
                    return routes

        return []
    
    def _create_enhanced_ants(self, source: int, departure_time: datetime) -> List['EnhancedAnt']:
        """Create enhanced ants with predictive capabilities"""
        return [EnhancedAnt(ant_id=i, current_node=source, departure_time=departure_time) 
                for i in range(self.config.num_ants)]
    
    def _update_dynamic_weights(self, departure_time: datetime):
        """Update dynamic edge weights based on predictions and events"""
        current_time = datetime.now()
        current_bucket = departure_time.replace(minute=0, second=0, microsecond=0)
        
        # Lazy mode: clear cache only when bucket changes or cache expires.
        if (
            self.config.real_time_updates
            and self.dynamic_weights
            and self._dynamic_cache_bucket == current_bucket
            and (current_time - self.last_update_time).total_seconds() < 3600
        ):
            return
        
        logger.info("Refreshing enhanced dynamic-weight cache (lazy mode).")
        self.dynamic_weights = {}
        self._dynamic_cache_bucket = current_bucket
        self.last_update_time = current_time

    def _get_dynamic_weight(self, edge_key: Tuple[int, int], edge_data: Dict, departure_time: datetime) -> float:
        """Lazily compute and cache predictive/event factor for an edge and time bucket."""
        bucket = departure_time.replace(minute=0, second=0, microsecond=0)
        cache_key = (int(edge_key[0]), int(edge_key[1]), bucket.isoformat())
        cached = self.dynamic_weights.get(cache_key)
        if cached is not None:
            return float(cached)

        predictive_factor = self._calculate_predictive_factor(edge_data, departure_time)
        event_factor = self._calculate_event_factor(edge_data, departure_time)
        value = max(0.1, predictive_factor * event_factor)
        self.dynamic_weights[cache_key] = value
        return float(value)
    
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
    
    def _construct_enhanced_solution(self, ant: 'EnhancedAnt', source: int, destination: int, 
                                  departure_time: datetime):
        """Construct enhanced solution with predictive decision making"""
        current_time = departure_time
        max_steps = max(1, int(getattr(self.config, 'max_steps_per_ant', 1200)))
        steps = 0
        
        while ant.current_node != destination:
            if steps >= max_steps:
                break
            neighbors = self._get_valid_neighbor_candidates(ant)
            
            if not neighbors:
                ant.reset(source)
                break
            
            # Choose next node using enhanced decision rule
            next_candidate = self._choose_enhanced_next_node(ant, neighbors, current_time)
            if next_candidate is None:
                ant.reset(source)
                break
            
            # Move ant with time tracking
            travel_time = self._move_enhanced_ant(ant, next_candidate, current_time)
            if travel_time is None:
                ant.reset(source)
                break
            steps += 1
            
            # Update current time
            current_time += timedelta(hours=travel_time)
            
            # Prevent infinite loops
            if len(ant.path) > self.graph.graph.number_of_nodes():
                break
    
    def _choose_enhanced_next_node(
        self,
        ant: 'EnhancedAnt',
        neighbors: List['NeighborCandidate'],
        current_time: datetime
    ) -> Optional['NeighborCandidate']:
        """Enhanced next node selection with predictive factors"""
        if not neighbors:
            return None
        
        # Calculate enhanced probabilities
        probabilities = []
        
        for candidate in neighbors:
            edge_key = candidate.edge_key
            edge_attrs = candidate.edge_attrs
            
            # Base pheromone and heuristic
            pheromone = self.pheromones.get(edge_key, self.config.tau0)
            base_heuristic = max(0.0, float(candidate.heuristic))
            dynamic_heuristic = base_heuristic * self._get_dynamic_weight(edge_key, edge_attrs, current_time)
            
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
            # Exploration: choose by index to avoid mixed-type coercion to strings.
            idx = int(np.random.choice(len(neighbors), p=probabilities))
            return neighbors[idx]
    
    def _move_enhanced_ant(
        self,
        ant: 'EnhancedAnt',
        next_step: Any,
        current_time: datetime
    ) -> Optional[float]:
        """Move enhanced ant with predictive metrics tracking"""
        candidate = next_step
        if not isinstance(candidate, NeighborCandidate):
            return None
        edge_attrs = candidate.edge_attrs
        transition = candidate.transition
        base_time, base_cost, base_co2, transfer_inc = transition
        next_mode = edge_attrs.get('mode')
        
        # Update ant path and basic metrics
        ant.path.append(candidate.neighbor)
        ant.visited_nodes.add(candidate.neighbor)
        ant.current_node = candidate.neighbor
        
        # Calculate enhanced metrics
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
        ant.path_distance += float(edge_attrs.get('distance_km', 0.0) or 0.0)
        ant.transfer_count += transfer_inc
        ant.last_mode = next_mode
        
        # Calculate enhanced fitness
        ant.fitness = self._calculate_enhanced_fitness(ant.path_time, ant.path_cost, 
                                                      ant.path_co2, current_time)
        return float(adjusted_time)
    
    def _calculate_enhanced_fitness(self, time: float, cost: float, co2: float, 
                                  current_time: datetime) -> float:
        """Calculate enhanced fitness with predictive weights"""
        base_fitness = self._calculate_fitness(time, cost, co2)
        
        # Apply predictive adjustments
        if self.predictive_analytics:
            # Future cost projections
            future_cost_multiplier = 1.1  # Could be based on fuel price trends
            adjusted_cost = cost * future_cost_multiplier
            
            # Environmental impact weighting
            environmental_bonus = 0.95 if co2 < 50 else 1.05  # Bonus for low CO2
            time_norm, cost_norm, co2_norm = self._normalize_metrics(time, adjusted_cost, co2)
            enhanced_fitness = self._weighted_objective(
                time_norm, cost_norm, co2_norm * environmental_bonus
            )
        else:
            enhanced_fitness = base_fitness
        
        return enhanced_fitness
    
    def _update_enhanced_best_solution(self, ants: List['EnhancedAnt'], destination: int, departure_time: datetime):
        """Update best solution with enhanced scoring"""
        for ant in ants:
            if not self._is_complete_route(ant, destination):
                continue
            if ant.fitness < self.best_fitness:
                self.best_solution = {
                    'path': ant.path.copy(),
                    'time': ant.path_time,
                    'cost': ant.path_cost,
                    'co2': ant.path_co2,
                    'distance': ant.path_distance,
                    'fitness': ant.fitness,
                    'transfers': ant.transfer_count,
                    'detour_ratio': self._detour_ratio(ant.path_distance),
                    'normalization_scales': dict(self.normalization_scales),
                    'departure_time': departure_time,
                    'confidence_score': self._calculate_route_confidence(ant.path, departure_time),
                    'risk_assessment': self._assess_route_risk(ant.path, departure_time),
                    'simulated_factors': {
                        'predictive_analytics': bool(self.predictive_analytics),
                        'event_simulation': bool(self.event_simulator),
                    },
                }
                self.best_fitness = ant.fitness

        # Keep Pareto set in sync so enhanced route list can include alternatives.
        self._update_pareto_front(ants, destination)
    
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
    
    def _update_enhanced_pheromones(self, ants: List['EnhancedAnt'], destination: int, departure_time: datetime):
        """Update pheromones with enhanced factors"""
        # Base evaporation
        for edge_key in self.pheromones:
            self.pheromones[edge_key] *= (1 - self.config.rho)
        
        # Enhanced pheromone deposition
        for ant in ants:
            if len(ant.path) > 1 and self._is_complete_route(ant, destination):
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
    
    def _decorate_route_with_enhanced_metadata(
        self, route: Dict, departure_time: datetime
    ) -> Dict:
        """Attach enhanced metadata fields to a candidate route."""
        enhanced_route = dict(route)
        path = enhanced_route.get('path', []) or []
        enhanced_route.update(
            {
                'departure_time': departure_time,
                'confidence_score': self._calculate_route_confidence(path, departure_time),
                'risk_assessment': self._assess_route_risk(path, departure_time),
                'normalization_scales': dict(self.normalization_scales),
                'simulated_factors': {
                    'predictive_analytics': bool(self.predictive_analytics),
                    'event_simulation': bool(self.event_simulator),
                },
            }
        )
        return enhanced_route

    def _get_enhanced_candidate_routes(self, departure_time: datetime) -> List[Dict]:
        """Build enhanced route candidates from base best + Pareto sets."""
        candidates = []
        for route in self._collect_candidate_routes():
            candidates.append(self._decorate_route_with_enhanced_metadata(route, departure_time))
        return candidates

    def _get_enhanced_routes(self, departure_time: datetime) -> List[Dict]:
        """Compatibility helper for callers expecting enhanced route selection."""
        return self._assemble_output_routes(self._get_enhanced_candidate_routes(departure_time))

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
