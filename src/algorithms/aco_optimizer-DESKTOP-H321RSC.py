"""
Ant Colony Optimization for Multi-Modal Route Optimization

Implements ACO algorithm to find Pareto-optimal routes balancing time, cost, and CO2 emissions
in multi-modal transportation networks.
"""

import numpy as np
import random
import heapq
import time
from typing import Dict, List, Tuple, Optional, Set, Any
import logging
from dataclasses import dataclass, field
from collections import defaultdict
from math import radians, sin, cos, sqrt, atan2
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
    path_distance: float = 0.0
    fitness: float = 0.0
    last_mode: Optional[str] = None
    transfer_count: int = 0

    def __post_init__(self):
        """Initialize ant state from provided starting node."""
        self.reset(self.current_node)
    
    def reset(self, start_node: int):
        """Reset ant for new iteration"""
        self.current_node = start_node
        self.visited_nodes = {start_node}
        self.path = [start_node]
        self.path_cost = 0.0
        self.path_time = 0.0
        self.path_co2 = 0.0
        self.path_distance = 0.0
        self.fitness = 0.0
        self.last_mode = None
        self.transfer_count = 0


@dataclass
class ACOConfig:
    """ACO algorithm configuration"""
    num_ants: int = 20
    num_iterations: int = 30
    alpha: float = 1.0      # Pheromone importance
    beta: float = 2.0       # Heuristic importance
    rho: float = 0.1        # Evaporation rate
    q0: float = 0.6         # Exploitation probability (lower => more exploration)
    tau0: float = 0.1       # Initial pheromone level
    max_steps_per_ant: int = 1200
    stuck_restart_limit: int = 2
    allow_revisit_on_dead_end: bool = True
    revisit_heuristic_penalty: float = 0.10
    stagnation_patience: int = 12
    fallback_only_on_failure: bool = True
    normalization_sample_edges: int = 200000
    run_timeout_seconds: float = 30.0
    
    # Optimization weights
    time_weight: float = 0.4
    cost_weight: float = 0.4
    co2_weight: float = 0.2
    enforce_terminal_transfers: bool = True
    max_transfers: int = 2
    fitness_scaling: str = "p95"
    destination_heuristic_weight: float = 5.0
    destination_hop_weight: float = 1.5
    max_hop_regression: int = 6
    guidance_seed_enabled: bool = True
    guided_ant_fraction: float = 0.40
    guided_follow_probability: float = 0.90
    guidance_pheromone_boost: float = 100.0
    max_pareto_solutions: int = 50
    max_detour_ratio: float = 1.3
    max_returned_routes: int = 5
    diversity_filter_enabled: bool = True
    diversity_edge_jaccard_similarity_threshold: float = 0.95
    diversity_node_overlap_threshold: float = 0.95
    short_haul_km_threshold: float = 300.0
    short_haul_max_transfers: int = 2
    allow_gateway_fallback: bool = False


@dataclass
class NeighborCandidate:
    """Feasible transition candidate for one ant step."""
    neighbor: int
    edge_key: Tuple[int, int]
    edge_attrs: Dict
    transition: Tuple[float, float, float, int]
    heuristic: float
    projected_distance: float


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
        self.solution_archive: List[Dict] = []
        self.normalization_scales = self._compute_normalization_scales()
        self._current_source: Optional[int] = None
        self._current_destination: Optional[int] = None
        self._current_direct_od_km: Optional[float] = None
        self._reachable_to_destination: Optional[Set[int]] = None
        self._hops_to_destination: Optional[Dict[int, int]] = None
        self._guided_successor: Dict[int, int] = {}
        self._guided_ant_count: int = 0
        self._guided_path_hops: Optional[int] = None
        
        # Initialize sparse pheromone container.
        self._initialize_pheromones()
        
    def _initialize_pheromones(self):
        """Initialize sparse pheromone structures without pre-filling all edges."""
        self.pheromones = defaultdict(float)
        self.heuristic = {}

    def _compute_normalization_scales(self) -> Dict[str, float]:
        """
        Compute scaling factors for stable multi-objective weighting.
        Default strategy uses P95 over edge-level metrics.
        """
        times: List[float] = []
        costs: List[float] = []
        co2_values: List[float] = []

        sample_cap = max(1, int(getattr(self.config, 'normalization_sample_edges', 200000)))
        edge_count = max(0, int(self.graph.graph.number_of_edges()))
        step = 1
        if edge_count > sample_cap:
            step = max(1, edge_count // sample_cap)

        sampled = 0
        for idx, (_, _, data) in enumerate(self.graph.graph.edges(data=True)):
            if idx % step != 0:
                continue
            try:
                t = float(data.get('travel_time_h', 0.0) or 0.0)
                c = float(data.get('cost', 0.0) or 0.0)
                e = float(data.get('co2_emissions', 0.0) or 0.0)
            except Exception:
                continue
            if t > 0:
                times.append(t)
            if c > 0:
                costs.append(c)
            if e > 0:
                co2_values.append(e)
            sampled += 1
            if sampled >= sample_cap:
                break

        if str(getattr(self.config, 'fitness_scaling', 'p95')).lower() == 'p95':
            time_scale = float(np.percentile(times, 95)) if times else 1.0
            cost_scale = float(np.percentile(costs, 95)) if costs else 1.0
            co2_scale = float(np.percentile(co2_values, 95)) if co2_values else 1.0
        else:
            time_scale = max(times) if times else 1.0
            cost_scale = max(costs) if costs else 1.0
            co2_scale = max(co2_values) if co2_values else 1.0

        return {
            'time': max(time_scale, 1e-6),
            'cost': max(cost_scale, 1e-6),
            'co2': max(co2_scale, 1e-6),
        }

    def _normalize_metrics(self, time: float, cost: float, co2: float) -> Tuple[float, float, float]:
        """Normalize objective metrics using precomputed graph scales."""
        return (
            float(time) / self.normalization_scales['time'],
            float(cost) / self.normalization_scales['cost'],
            float(co2) / self.normalization_scales['co2'],
        )

    def _weighted_objective(self, time_norm: float, cost_norm: float, co2_norm: float) -> float:
        """Weighted objective score over normalized components."""
        return (
            time_norm * self.config.time_weight
            + cost_norm * self.config.cost_weight
            + co2_norm * self.config.co2_weight
        )
    
    def _calculate_heuristic(self, edge_data: Dict) -> float:
        """Calculate heuristic value for an edge"""
        total_cost = self._calculate_fitness(
            edge_data.get('travel_time_h', 0.0),
            edge_data.get('cost', 0.0),
            edge_data.get('co2_emissions', 0.0),
        )
        
        # Heuristic is inverse of cost (add small value to avoid division by zero)
        return 1.0 / (total_cost + 0.001)

    def _safe_node_coordinates(self, node_id: int) -> Optional[Tuple[float, float]]:
        """Return node (lat, lon) when available."""
        if node_id not in self.graph.graph:
            return None
        node_data = self.graph.graph.nodes[node_id]
        try:
            return float(node_data.get('lat')), float(node_data.get('lon'))
        except Exception:
            return None

    def _haversine_km(self, lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        """Great-circle distance in kilometers."""
        dlat = radians(lat2 - lat1)
        dlon = radians(lon2 - lon1)
        a = sin(dlat / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
        c = 2 * atan2(sqrt(a), sqrt(1 - a))
        return 6371.0 * c

    def _direct_distance_between_nodes(self, source: int, destination: int) -> Optional[float]:
        """Straight-line distance between two nodes, if coordinates exist."""
        src_coords = self._safe_node_coordinates(source)
        dst_coords = self._safe_node_coordinates(destination)
        if src_coords is None or dst_coords is None:
            return None
        return self._haversine_km(src_coords[0], src_coords[1], dst_coords[0], dst_coords[1])

    def _set_optimization_context(self, source: int, destination: int):
        """Store OD context for destination-aware heuristics and detour controls."""
        self._current_source = int(source)
        self._current_destination = int(destination)
        direct_km = self._direct_distance_between_nodes(source, destination)
        self._current_direct_od_km = float(direct_km) if direct_km and direct_km > 0 else None
        self._build_destination_reachability(destination)

    def _build_destination_reachability(self, destination: int):
        """Precompute nodes that can reach destination in directed graph for neighbor pruning."""
        try:
            reverse_graph = self.graph.graph.reverse(copy=False)
            reachable = set(nx.descendants(reverse_graph, int(destination)))
            reachable.add(int(destination))
            self._reachable_to_destination = reachable
            hop_lengths = nx.single_source_shortest_path_length(reverse_graph, int(destination))
            self._hops_to_destination = {int(node_id): int(hops) for node_id, hops in hop_lengths.items()}
        except Exception as exc:
            logger.debug("Could not compute destination reachability set: %s", exc)
            self._reachable_to_destination = None
            self._hops_to_destination = None

    def _can_reach_destination(self, node_id: int) -> bool:
        """Return True when node can potentially reach current destination."""
        reachable = self._reachable_to_destination
        if reachable is None:
            return True
        return int(node_id) in reachable

    def _effective_max_transfers(self) -> int:
        """Transfer cap adjusted by short-haul policy for current OD run."""
        configured_cap = max(0, int(self.config.max_transfers))
        direct_km = self._current_direct_od_km
        if direct_km is None:
            return configured_cap
        if direct_km <= float(self.config.short_haul_km_threshold):
            return max(0, min(configured_cap, int(self.config.short_haul_max_transfers)))
        return configured_cap

    def _max_route_distance_cap_km(self) -> Optional[float]:
        """Absolute distance cap derived from direct OD distance and detour ratio."""
        direct_km = self._current_direct_od_km
        if direct_km is None or direct_km <= 0:
            return None
        return float(self.config.max_detour_ratio) * direct_km

    def _detour_ratio(self, path_distance_km: float) -> Optional[float]:
        """Route detour ratio against direct OD distance."""
        direct_km = self._current_direct_od_km
        if direct_km is None or direct_km <= 0:
            return None
        return float(path_distance_km) / direct_km
    
    def optimize(self, source: int, destination: int) -> List[Dict]:
        """
        Run ACO optimization to find optimal routes
        
        Returns:
            List of best routes found, sorted by fitness
        """
        logger.info(f"Starting ACO optimization from {source} to {destination}")
        self._set_optimization_context(source, destination)
        self.best_solution = None
        self.best_fitness = float('inf')
        self.pareto_solutions = []
        self.solution_archive = []
        self._prepare_guidance_seed(source, destination)
        start_time = time.perf_counter()
        timeout_seconds = max(0.1, float(getattr(self.config, 'run_timeout_seconds', 30.0)))
        deadline = start_time + timeout_seconds
        stagnation_patience = max(1, int(getattr(self.config, 'stagnation_patience', 12)))
        stagnation_count = 0
        
        # Initialize ants
        ants = [Ant(ant_id=i, current_node=source) for i in range(self.config.num_ants)]
        
        for iteration in range(self.config.num_iterations):
            if time.perf_counter() >= deadline:
                logger.warning("ACO timeout reached after %.2fs; returning best available routes.", timeout_seconds)
                break

            # Reset ants
            for ant in ants:
                ant.reset(source)
            
            # Construct solutions
            for ant in ants:
                if time.perf_counter() >= deadline:
                    break
                self._construct_solution(ant, source, destination, deadline=deadline)
            
            prev_best = self.best_fitness
            # Update best solution
            self._update_best_solution(ants, destination)
            
            # Update pheromones
            self._update_pheromones(ants)

            if np.isfinite(self.best_fitness):
                if self.best_fitness + 1e-12 < prev_best:
                    stagnation_count = 0
                else:
                    stagnation_count += 1
                    if stagnation_count >= stagnation_patience:
                        logger.info(
                            "Early stopping after %s stagnant iterations (patience=%s).",
                            stagnation_count,
                            stagnation_patience,
                        )
                        break
            else:
                # Do not early-stop before first complete route is discovered.
                stagnation_count = 0
            
            # Logging
            if iteration % 10 == 0:
                completed = sum(1 for ant in ants if self._is_complete_route(ant, destination))
                logger.info(
                    "Iteration %s: Best fitness = %.4f, completed_ants = %s/%s",
                    iteration,
                    self.best_fitness,
                    completed,
                    len(ants),
                )
        
        candidate_routes = self._collect_candidate_routes()
        fallback_route = None
        fallback_only_on_failure = bool(getattr(self.config, 'fallback_only_on_failure', True))
        if not candidate_routes:
            logger.warning(
                "ACO fallback triggered after exploration failure; using deterministic shortest-path fallback."
            )
            fallback_route = self._build_shortest_path_solution(source, destination)

        routes = self._assemble_output_routes(candidate_routes, fallback_route=fallback_route)
        if routes:
            return routes

        # Last attempt if all stochastic candidates were invalid after normalization/filtering.
        if fallback_route is None and (not fallback_only_on_failure or not candidate_routes):
            logger.warning(
                "ACO fallback triggered after exploration failure; using deterministic shortest-path fallback."
            )
            fallback_route = self._build_shortest_path_solution(source, destination)
            routes = self._assemble_output_routes([], fallback_route=fallback_route)
            if routes:
                return routes
        elif fallback_route is None and candidate_routes:
            # Candidate list existed but all candidates failed normalization/dedup/diversity.
            logger.warning(
                "ACO fallback triggered after exploration failure; using deterministic shortest-path fallback."
            )
            fallback_route = self._build_shortest_path_solution(source, destination)
            routes = self._assemble_output_routes([], fallback_route=fallback_route)
            if routes:
                return routes

        return []

    def _prepare_guidance_seed(self, source: int, destination: int):
        """
        Warm-start ACO using constrained deterministic path:
        - boost pheromones on guide edges
        - route a fraction of ants along guide when possible
        """
        self._guided_successor = {}
        self._guided_ant_count = 0
        self._guided_path_hops = None

        if not bool(getattr(self.config, 'guidance_seed_enabled', True)):
            return

        try:
            path, _ = self._state_shortest_path(int(source), int(destination))
        except Exception as exc:
            logger.debug("Could not compute guidance seed path: %s", exc)
            path = None

        if not path or len(path) < 2:
            return

        for i in range(len(path) - 1):
            u = int(path[i])
            v = int(path[i + 1])
            self._guided_successor[u] = v

        self._guided_path_hops = max(1, len(path) - 1)
        fraction = float(getattr(self.config, 'guided_ant_fraction', 0.40))
        fraction = min(1.0, max(0.0, fraction))
        self._guided_ant_count = max(1, min(self.config.num_ants, int(round(self.config.num_ants * fraction))))

        boost_factor = max(1.0, float(getattr(self.config, 'guidance_pheromone_boost', 100.0)))
        seeded_tau = max(float(self.config.tau0), float(self.config.tau0) * boost_factor)
        for i in range(len(path) - 1):
            edge_key = (int(path[i]), int(path[i + 1]))
            self.pheromones[edge_key] = max(self.pheromones.get(edge_key, self.config.tau0), seeded_tau)

        logger.info(
            "ACO guidance seeded: hops=%s, guided_ants=%s/%s",
            self._guided_path_hops,
            self._guided_ant_count,
            self.config.num_ants,
        )
    
    def _construct_solution(
        self,
        ant: Ant,
        source: int,
        destination: int,
        deadline: Optional[float] = None,
    ):
        """Construct a solution for an ant within step/time bounds."""
        max_steps = max(1, int(getattr(self.config, 'max_steps_per_ant', 1200)))
        if self._guided_path_hops is not None:
            max_steps = max(max_steps, int(self._guided_path_hops * 1.30) + 20)

        if self._guided_ant_count > 0 and int(ant.ant_id) < int(self._guided_ant_count) and self._guided_successor:
            if self._construct_guided_solution(ant, source, destination, max_steps=max_steps, deadline=deadline):
                return
            ant.reset(source)

        restart_limit = max(0, int(getattr(self.config, 'stuck_restart_limit', 2)))
        restart_count = 0
        steps = 0
        while ant.current_node != destination:
            if deadline is not None and time.perf_counter() >= deadline:
                break
            if steps >= max_steps:
                break

            if not self._can_reach_destination(ant.current_node):
                if restart_count < restart_limit:
                    ant.reset(source)
                    restart_count += 1
                    continue
                break

            candidates = self._get_valid_neighbor_candidates(ant, allow_visited=False)
            if not candidates and bool(getattr(self.config, 'allow_revisit_on_dead_end', True)):
                # Dead-end recovery: allow revisits with strong heuristic penalty.
                candidates = self._get_valid_neighbor_candidates(ant, allow_visited=True)
                if len(candidates) > 1 and len(ant.path) >= 2:
                    prev_node = int(ant.path[-2])
                    non_backtrack = [c for c in candidates if int(c.neighbor) != prev_node]
                    if non_backtrack:
                        candidates = non_backtrack
            
            if not candidates:
                # Dead-end safeguard: restart ant from source a limited number of times.
                if restart_count < restart_limit:
                    ant.reset(source)
                    restart_count += 1
                    continue
                break
            
            # Choose next node using ACO decision rule
            next_candidate = self._choose_next_candidate(ant, candidates)
            if not next_candidate:
                if restart_count < restart_limit:
                    ant.reset(source)
                    restart_count += 1
                    continue
                break
            
            # Move ant
            self._move_ant(ant, next_candidate)
            steps += 1
            
            # Check for cycles (prevent infinite loops)
            if len(ant.path) > self.graph.graph.number_of_nodes():
                break

    def _construct_guided_solution(
        self,
        ant: Ant,
        source: int,
        destination: int,
        *,
        max_steps: int,
        deadline: Optional[float] = None,
    ) -> bool:
        """Deterministically follow seeded guide path for warm-start ants."""
        if ant.current_node != source:
            ant.reset(source)

        steps = 0
        while ant.current_node != destination:
            if deadline is not None and time.perf_counter() >= deadline:
                return False
            if steps >= max_steps:
                return False

            next_node = self._guided_successor.get(int(ant.current_node))
            if next_node is None:
                return False

            edge_selection = self._select_edge_candidate(
                ant.current_node,
                int(next_node),
                current_mode=ant.last_mode,
                transfer_count=ant.transfer_count,
            )
            if not edge_selection:
                return False

            edge_attrs, transition = edge_selection
            heuristic = self._calculate_transition_heuristic(
                ant.current_node,
                int(next_node),
                ant.last_mode,
                ant.transfer_count,
                edge_attrs=edge_attrs,
                transition=transition,
            )
            candidate = NeighborCandidate(
                neighbor=int(next_node),
                edge_key=(int(ant.current_node), int(next_node)),
                edge_attrs=edge_attrs,
                transition=transition,
                heuristic=float(max(heuristic, 0.0)),
                projected_distance=ant.path_distance + float(edge_attrs.get('distance_km', 0.0) or 0.0),
            )
            self._move_ant(ant, candidate)
            steps += 1

            if len(ant.path) > self.graph.graph.number_of_nodes():
                return False

        return ant.current_node == destination

    def _is_primary_mode(self, mode: Optional[str]) -> bool:
        return mode in ['road', 'rail']

    def _is_mode_switch(self, current_mode: Optional[str], next_mode: Optional[str]) -> bool:
        return self._is_primary_mode(current_mode) and self._is_primary_mode(next_mode) and current_mode != next_mode

    def _is_mode_switch_allowed(
        self,
        node_id: int,
        current_mode: Optional[str],
        next_mode: Optional[str],
        transfer_count: int,
    ) -> bool:
        """Validate if a road/rail switch can happen at the current node."""
        if not self._is_mode_switch(current_mode, next_mode):
            return True

        if transfer_count >= self._effective_max_transfers():
            return False

        if not bool(self.config.enforce_terminal_transfers):
            return True

        return self.graph.is_terminal_node(node_id)

    def _edge_transition_metrics(
        self,
        current_node: int,
        current_mode: Optional[str],
        transfer_count: int,
        edge_attrs: Dict,
    ) -> Optional[Tuple[float, float, float, int]]:
        """
        Compute edge + transfer-penalty metrics for a transition.
        Returns (time, cost, co2, transfer_increment) or None when disallowed.
        """
        next_mode = edge_attrs.get('mode')
        if not self._is_primary_mode(next_mode):
            return None

        transfer_increment = 1 if self._is_mode_switch(current_mode, next_mode) else 0
        if transfer_increment and not self._is_mode_switch_allowed(
            current_node, current_mode, next_mode, transfer_count
        ):
            return None

        edge_time = float(edge_attrs.get('travel_time_h', 0.0) or 0.0)
        edge_cost = float(edge_attrs.get('cost', 0.0) or 0.0)
        edge_co2 = float(edge_attrs.get('co2_emissions', 0.0) or 0.0)

        if transfer_increment:
            penalty_key = f"{current_mode}_to_{next_mode}"
            penalty = self.graph.transfer_penalties.get(penalty_key)
            if penalty:
                edge_time += float(penalty.time_hours)
                edge_cost += float(penalty.cost_rupees)
                edge_co2 += float(penalty.co2_kg)

        return edge_time, edge_cost, edge_co2, transfer_increment

    def _transition_incremental_score(self, time_h: float, cost_inr: float, co2_kg: float) -> float:
        """Normalized incremental objective score for one transition."""
        return self._calculate_fitness(time_h, cost_inr, co2_kg)

    def _remaining_distance_ratio(self, next_node: int) -> float:
        """
        Remaining-distance ratio to destination.
        Ratio is clipped for numeric stability in sparse/noisy networks.
        """
        destination = self._current_destination
        direct_od_km = self._current_direct_od_km
        if destination is None or direct_od_km is None or direct_od_km <= 0:
            return 0.0
        remaining = self._direct_distance_between_nodes(next_node, destination)
        if remaining is None:
            return 0.0
        return min(5.0, max(0.0, float(remaining) / direct_od_km))

    def _calculate_transition_heuristic(
        self,
        current_node: int,
        next_node: int,
        current_mode: Optional[str],
        transfer_count: int,
        edge_attrs: Optional[Dict] = None,
        transition: Optional[Tuple[float, float, float, int]] = None,
    ) -> float:
        """Destination-biased heuristic: (1/edge_distance) * (1/(distance_to_goal+1))^weight."""
        attrs = edge_attrs or self._select_edge_attributes(
            current_node,
            next_node,
            current_mode=current_mode,
            transfer_count=transfer_count,
        )
        if not attrs:
            return 0.0
        transition_metrics = transition or self._edge_transition_metrics(
            current_node,
            current_mode,
            transfer_count,
            attrs,
        )
        if transition_metrics is None:
            return 0.0
        edge_distance = max(1e-3, float(attrs.get('distance_km', 0.0) or 0.0))
        remaining_km = 0.0
        if self._current_destination is not None:
            remaining = self._direct_distance_between_nodes(next_node, int(self._current_destination))
            if remaining is not None and np.isfinite(remaining):
                remaining_km = max(0.0, float(remaining))

        destination_bias = 1.0 / (remaining_km + 1.0)
        edge_bias = 1.0 / edge_distance
        direction_weight = max(0.0, float(self.config.destination_heuristic_weight))
        hop_distance: Optional[int] = None
        if self._hops_to_destination is not None:
            hop_distance = self._hops_to_destination.get(int(next_node))
        hop_score = 1.0
        if hop_distance is not None:
            hop_score = 1.0 / (1.0 + (float(hop_distance) / 25.0))
        hop_weight = max(0.0, float(getattr(self.config, 'destination_hop_weight', 1.5)))
        return float(edge_bias * (destination_bias ** direction_weight) * (hop_score ** hop_weight))
    
    def _get_valid_neighbor_candidates(self, ant: Ant, allow_visited: bool = False) -> List[NeighborCandidate]:
        """Resolve feasible transition candidates once per ant step."""
        candidates: List[NeighborCandidate] = []
        max_distance_cap = self._max_route_distance_cap_km()
        revisit_penalty = float(getattr(self.config, 'revisit_heuristic_penalty', 0.10))
        revisit_penalty = min(1.0, max(1e-6, revisit_penalty))
        hop_map = self._hops_to_destination or {}
        current_hops = hop_map.get(int(ant.current_node))
        max_hop_regression = max(0, int(getattr(self.config, 'max_hop_regression', 6)))

        for neighbor in self.graph.graph.neighbors(ant.current_node):
            is_revisit = neighbor in ant.visited_nodes
            if is_revisit and not allow_visited:
                continue
            if not self._can_reach_destination(neighbor):
                continue
            neighbor_hops = hop_map.get(int(neighbor))
            if (
                current_hops is not None
                and neighbor_hops is not None
                and int(neighbor_hops) > int(current_hops) + max_hop_regression
            ):
                # Strongly discourage moves that drift far away in topological distance.
                continue

            edge_selection = self._select_edge_candidate(
                ant.current_node,
                neighbor,
                current_mode=ant.last_mode,
                transfer_count=ant.transfer_count,
            )
            if not edge_selection:
                continue

            edge_attrs, transition = edge_selection
            edge_distance = float(edge_attrs.get('distance_km', 0.0) or 0.0)
            projected_distance = ant.path_distance + edge_distance
            if max_distance_cap is not None and projected_distance > max_distance_cap:
                continue
            if max_distance_cap is not None and self._current_destination is not None:
                remaining_km = self._direct_distance_between_nodes(int(neighbor), int(self._current_destination))
                if remaining_km is not None and np.isfinite(remaining_km):
                    optimistic_total = projected_distance + max(0.0, float(remaining_km))
                    if optimistic_total > max_distance_cap:
                        continue

            heuristic = self._calculate_transition_heuristic(
                ant.current_node,
                int(neighbor),
                ant.last_mode,
                ant.transfer_count,
                edge_attrs=edge_attrs,
                transition=transition,
            )
            if is_revisit:
                heuristic *= revisit_penalty
            if heuristic <= 0:
                continue

            candidates.append(
                NeighborCandidate(
                    neighbor=int(neighbor),
                    edge_key=(int(ant.current_node), int(neighbor)),
                    edge_attrs=edge_attrs,
                    transition=transition,
                    heuristic=float(heuristic),
                    projected_distance=float(projected_distance),
                )
            )

        return candidates

    def _get_valid_neighbors(self, ant: Ant) -> List[int]:
        """Get valid neighbors for the ant (excluding visited nodes)"""
        return [candidate.neighbor for candidate in self._get_valid_neighbor_candidates(ant)]

    def _choose_next_candidate(
        self,
        ant: Ant,
        candidates: List[NeighborCandidate],
    ) -> Optional[NeighborCandidate]:
        """Choose next transition candidate using ACO decision rule."""
        if not candidates:
            return None

        # Destination progress guard: prefer neighbors that reduce hop-distance.
        hop_map = self._hops_to_destination or {}
        current_hops = hop_map.get(int(ant.current_node))
        if current_hops is not None:
            reducing = [
                c for c in candidates
                if hop_map.get(int(c.neighbor)) is not None and int(hop_map[int(c.neighbor)]) < int(current_hops)
            ]
            if reducing:
                candidates = reducing
            else:
                known = [c for c in candidates if hop_map.get(int(c.neighbor)) is not None]
                if known:
                    min_hops = min(int(hop_map[int(c.neighbor)]) for c in known)
                    candidates = [c for c in known if int(hop_map[int(c.neighbor)]) <= min_hops + 1]

        # Guided warm-start: a subset of ants follows deterministic guide when available.
        if self._guided_ant_count > 0 and int(ant.ant_id) < int(self._guided_ant_count):
            guided_neighbor = self._guided_successor.get(int(ant.current_node))
            if guided_neighbor is not None:
                guided_candidates = [c for c in candidates if int(c.neighbor) == int(guided_neighbor)]
                if guided_candidates:
                    follow_prob = float(getattr(self.config, 'guided_follow_probability', 0.90))
                    follow_prob = min(1.0, max(0.0, follow_prob))
                    if random.random() < follow_prob:
                        return guided_candidates[0]
        
        probabilities: List[float] = []
        for candidate in candidates:
            pheromone = self.pheromones.get(candidate.edge_key, self.config.tau0)
            probability = (pheromone ** self.config.alpha) * (candidate.heuristic ** self.config.beta)
            probabilities.append(probability)

        total_prob = sum(probabilities)
        if total_prob <= 0:
            return random.choice(candidates)

        probabilities = [p / total_prob for p in probabilities]
        effective_q0 = min(0.95, max(0.05, float(self.config.q0) - 0.10))
        if random.random() < effective_q0:
            best_idx = int(np.argmax(probabilities))
            return candidates[best_idx]

        idx = int(np.random.choice(len(candidates), p=probabilities))
        return candidates[idx]
    
    def _choose_next_node(self, ant: Ant, neighbors: List[int]) -> int:
        """Choose next node using ACO decision rule"""
        if not neighbors:
            return ant.current_node
        candidates = self._get_valid_neighbor_candidates(ant)
        if not candidates:
            return ant.current_node
        candidate = self._choose_next_candidate(ant, candidates)
        if not candidate:
            return ant.current_node
        return int(candidate.neighbor)

    def _select_edge_candidate(
        self,
        start_node: int,
        end_node: int,
        current_mode: Optional[str] = None,
        transfer_count: int = 0,
    ) -> Optional[Tuple[Dict, Tuple[float, float, float, int]]]:
        """Select best feasible edge and its transition metrics for current route state."""
        edge_data = self.graph.graph.get_edge_data(start_node, end_node)
        if not edge_data:
            return None
        candidates = list(edge_data.values())
        feasible: List[Tuple[float, Dict, Tuple[float, float, float, int]]] = []
        for edge_attrs in candidates:
            transition = self._edge_transition_metrics(start_node, current_mode, transfer_count, edge_attrs)
            if transition is None:
                continue
            score = self._calculate_fitness(transition[0], transition[1], transition[2])
            feasible.append((score, edge_attrs, transition))
        if not feasible:
            return None
        feasible.sort(key=lambda item: item[0])
        return feasible[0][1], feasible[0][2]
    
    def _select_edge_attributes(
        self,
        start_node: int,
        end_node: int,
        current_mode: Optional[str] = None,
        transfer_count: int = 0,
    ) -> Optional[Dict]:
        """Select the best feasible edge between two nodes for the current route state."""
        selected = self._select_edge_candidate(
            start_node,
            end_node,
            current_mode=current_mode,
            transfer_count=transfer_count,
        )
        if not selected:
            return None
        return selected[0]

    def _calculate_fitness_from_edge(self, edge_attrs: Dict) -> float:
        """Calculate weighted edge score for selecting among multi-edges."""
        return self._calculate_fitness(
            edge_attrs.get('travel_time_h', 0.0),
            edge_attrs.get('cost', 0.0),
            edge_attrs.get('co2_emissions', 0.0)
        )

    def _apply_transfer_penalty(self, ant: Ant, next_mode: str) -> bool:
        """
        Legacy compatibility method.
        Penalties are computed only inside _edge_transition_metrics.
        """
        if not self._is_mode_switch(ant.last_mode, next_mode):
            return True
        return self._is_mode_switch_allowed(
            ant.current_node, ant.last_mode, next_mode, ant.transfer_count
        )

    def _move_ant(self, ant: Ant, next_step: Any):
        """Move ant to next node and update path metrics."""
        candidate: Optional[NeighborCandidate] = None
        if isinstance(next_step, NeighborCandidate):
            candidate = next_step
        elif isinstance(next_step, dict) and 'neighbor' in next_step:
            try:
                candidate = NeighborCandidate(**next_step)
            except Exception:
                candidate = None
        else:
            next_node = int(next_step)
            edge_selection = self._select_edge_candidate(
                ant.current_node,
                next_node,
                current_mode=ant.last_mode,
                transfer_count=ant.transfer_count,
            )
            if edge_selection:
                edge_attrs, transition = edge_selection
                heuristic = self._calculate_transition_heuristic(
                    ant.current_node,
                    next_node,
                    ant.last_mode,
                    ant.transfer_count,
                    edge_attrs=edge_attrs,
                    transition=transition,
                )
                candidate = NeighborCandidate(
                    neighbor=next_node,
                    edge_key=(int(ant.current_node), int(next_node)),
                    edge_attrs=edge_attrs,
                    transition=transition,
                    heuristic=float(max(heuristic, 0.0)),
                    projected_distance=ant.path_distance + float(edge_attrs.get('distance_km', 0.0) or 0.0),
                )

        if candidate is None:
            return

        seg_time, seg_cost, seg_co2, transfer_inc = candidate.transition
        next_mode = candidate.edge_attrs.get('mode')
        
        # Update ant path and metrics
        ant.path.append(candidate.neighbor)
        ant.visited_nodes.add(candidate.neighbor)
        ant.current_node = candidate.neighbor
        
        ant.path_time += seg_time
        ant.path_cost += seg_cost
        ant.path_co2 += seg_co2
        ant.path_distance += float(candidate.edge_attrs.get('distance_km', 0.0) or 0.0)
        ant.transfer_count += transfer_inc
        ant.last_mode = next_mode
        
        # Calculate fitness
        ant.fitness = self._calculate_fitness(ant.path_time, ant.path_cost, ant.path_co2)
    
    def _calculate_fitness(self, time: float, cost: float, co2: float) -> float:
        """Calculate fitness function for multi-objective optimization"""
        time_norm, cost_norm, co2_norm = self._normalize_metrics(time, cost, co2)
        return self._weighted_objective(time_norm, cost_norm, co2_norm)
    
    def _is_complete_route(self, ant: Ant, destination: int) -> bool:
        """Only complete routes are eligible for ranking."""
        return len(ant.path) > 1 and ant.current_node == destination

    def _update_best_solution(self, ants: List[Ant], destination: int):
        """Update best solution found so far"""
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
                }
                self.best_fitness = ant.fitness
        
        # Update Pareto front
        self._update_pareto_front(ants, destination)
    
    def _count_transfers(self, path: List[int]) -> int:
        """Count number of mode transfers in a path"""
        if len(path) < 2:
            return 0
        
        transfers = 0
        current_mode = None
        
        for i in range(len(path) - 1):
            edge_data = self.graph.graph.get_edge_data(path[i], path[i + 1])
            if edge_data:
                edge_attrs = self._select_edge_attributes(
                    path[i], path[i + 1], current_mode=current_mode, transfer_count=transfers
                )
                if not edge_attrs:
                    continue
                edge_mode = edge_attrs.get('mode')
                
                if self._is_mode_switch(current_mode, edge_mode):
                    transfers += 1
                
                current_mode = edge_mode
        
        return transfers
    
    def _update_pareto_front(self, ants: List[Ant], destination: int):
        """Update Pareto-optimal solutions"""
        for ant in ants:
            if not self._is_complete_route(ant, destination):
                continue
            solution = {
                'path': ant.path.copy(),
                'time': ant.path_time,
                'cost': ant.path_cost,
                'co2': ant.path_co2,
                'distance': ant.path_distance,
                'fitness': ant.fitness,
                'transfers': ant.transfer_count,
                'detour_ratio': self._detour_ratio(ant.path_distance),
                'normalization_scales': dict(self.normalization_scales),
            }
            
            # Check if solution is Pareto-optimal
            if self._is_pareto_optimal(solution):
                self.pareto_solutions.append(solution)
                
                # Remove dominated solutions
                self.pareto_solutions = [s for s in self.pareto_solutions 
                                       if not self._dominates(solution, s)]
            self._archive_solution(solution)
        if self.pareto_solutions:
            self.pareto_solutions.sort(key=lambda s: float(s.get('fitness', float('inf'))))
            self.pareto_solutions = self.pareto_solutions[: max(1, int(self.config.max_pareto_solutions))]
    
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
        """Get ranked, schema-normalized, diverse routes for output."""
        return self._assemble_output_routes(self._collect_candidate_routes())

    def _archive_solution(self, solution: Dict):
        """Store completed ant routes as backup candidates for diversity output."""
        if not isinstance(solution, dict):
            return
        path = solution.get('path', []) or []
        if len(path) < 2:
            return
        self.solution_archive.append(solution)
        archive_cap = max(200, int(getattr(self.config, 'max_returned_routes', 5)) * 50)
        if len(self.solution_archive) > archive_cap:
            self.solution_archive.sort(key=lambda r: float(r.get('fitness', float('inf'))))
            self.solution_archive = self.solution_archive[:archive_cap]

    def _collect_candidate_routes(self) -> List[Dict]:
        """
        Collect candidates with Pareto-first policy for multi-route output.
        Prefer Pareto frontier routes, then fill with archived complete routes.
        """
        max_routes = max(1, int(getattr(self.config, 'max_returned_routes', 5)))
        routes: List[Dict] = list(self.pareto_solutions)
        if len(routes) < max_routes:
            routes.extend(self.solution_archive)
        if self.best_solution:
            routes.append(self.best_solution)
        return routes

    def _normalize_route_schema(self, route: Dict) -> Optional[Dict]:
        """
        Normalize route payload to a stable schema while preserving existing keys.
        Adds `total_*` aliases for compatibility.
        """
        if not isinstance(route, dict):
            return None

        normalized = dict(route)
        path = list(normalized.get('path', []) or [])
        if len(path) < 2:
            return None
        normalized['path'] = path

        try:
            time_val = float(normalized.get('time', normalized.get('total_time', 0.0)) or 0.0)
            cost_val = float(normalized.get('cost', normalized.get('total_cost', 0.0)) or 0.0)
            co2_val = float(normalized.get('co2', normalized.get('total_co2', 0.0)) or 0.0)
            distance_val = float(normalized.get('distance', 0.0) or 0.0)
        except Exception:
            return None

        fitness_val = normalized.get('fitness')
        if fitness_val is None:
            fitness_val = self._calculate_fitness(time_val, cost_val, co2_val)
        else:
            fitness_val = float(fitness_val)

        transfers_val = int(normalized.get('transfers', 0) or 0)
        detour_ratio = normalized.get('detour_ratio')
        if detour_ratio is None:
            detour_ratio = self._detour_ratio(distance_val)
        elif detour_ratio is not None:
            detour_ratio = float(detour_ratio)

        normalized.update(
            {
                'time': time_val,
                'cost': cost_val,
                'co2': co2_val,
                'total_time': time_val,
                'total_cost': cost_val,
                'total_co2': co2_val,
                'distance': distance_val,
                'fitness': fitness_val,
                'transfers': transfers_val,
                'detour_ratio': detour_ratio,
            }
        )
        normalized.setdefault('normalization_scales', dict(self.normalization_scales))
        return normalized

    def _route_path_signature(self, route: Dict) -> Tuple[Any, ...]:
        """Stable signature used to deduplicate exact path duplicates."""
        return tuple(route.get('path', []) or [])

    def _route_edge_set(self, route: Dict) -> Set[Tuple[Any, Any]]:
        """Directed edge signature for edge-Jaccard diversity filtering."""
        path = route.get('path', []) or []
        edges: Set[Tuple[Any, Any]] = set()
        if len(path) < 2:
            return edges
        for i in range(len(path) - 1):
            edges.add((path[i], path[i + 1]))
        return edges

    def _edge_jaccard_similarity(
        self,
        edge_set_a: Set[Tuple[Any, Any]],
        edge_set_b: Set[Tuple[Any, Any]],
    ) -> float:
        """Jaccard similarity over directed edge sets."""
        if not edge_set_a and not edge_set_b:
            return 1.0
        union = edge_set_a | edge_set_b
        if not union:
            return 0.0
        return float(len(edge_set_a & edge_set_b)) / float(len(union))

    def _objective_seed_routes(self, routes: List[Dict]) -> List[Dict]:
        """
        Keep objective-extreme candidates so Time/Cost/CO2 priorities can surface
        distinct alternatives when available.
        """
        if not routes:
            return []

        seeds: List[Dict] = []
        seen: Set[Tuple[Any, ...]] = set()
        for key in ('fitness', 'time', 'cost', 'co2'):
            try:
                best = min(routes, key=lambda r: float(r.get(key, float('inf'))))
            except Exception:
                continue
            signature = self._route_path_signature(best)
            if signature in seen:
                continue
            seen.add(signature)
            seeds.append(best)
        return seeds

    def _deduplicate_exact_paths(self, routes: List[Dict]) -> List[Dict]:
        """Drop exact path duplicates, keeping lower-fitness candidate first."""
        deduped: List[Dict] = []
        seen: Set[Tuple[Any, ...]] = set()
        for route in routes:
            signature = self._route_path_signature(route)
            if signature in seen:
                continue
            seen.add(signature)
            deduped.append(route)
        return deduped

    def _apply_diversity_filter(self, routes: List[Dict]) -> List[Dict]:
        """Greedy diversity filtering by directed edge-Jaccard similarity."""
        if not routes:
            return routes
        if not bool(getattr(self.config, 'diversity_filter_enabled', True)):
            return routes

        threshold = float(getattr(self.config, 'diversity_edge_jaccard_similarity_threshold', 0.95))
        threshold = min(max(threshold, 0.0), 1.0)

        selected: List[Dict] = []
        selected_edge_sets: List[Set[Tuple[Any, Any]]] = []

        for route in routes:
            route_edges = self._route_edge_set(route)
            is_similar = False
            for existing_edges in selected_edge_sets:
                similarity = self._edge_jaccard_similarity(route_edges, existing_edges)
                if similarity >= threshold:
                    is_similar = True
                    break
            if is_similar:
                continue
            selected.append(route)
            selected_edge_sets.append(route_edges)

        return selected if selected else routes[:1]

    def _assemble_output_routes(
        self,
        candidate_routes: List[Dict],
        fallback_route: Optional[Dict] = None,
    ) -> List[Dict]:
        """
        Assemble final route output:
          1) schema normalization
          2) exact path dedup
          3) fitness sort
          4) optional diversity filter
          5) configurable top-N cap
        """
        normalized_routes: List[Dict] = []
        for route in candidate_routes:
            normalized = self._normalize_route_schema(route)
            if normalized:
                normalized_routes.append(normalized)

        if fallback_route:
            normalized_fallback = self._normalize_route_schema(fallback_route)
            if normalized_fallback:
                normalized_routes.append(normalized_fallback)

        if not normalized_routes:
            return []

        normalized_routes.sort(key=lambda route: float(route.get('fitness', float('inf'))))
        deduped = self._deduplicate_exact_paths(normalized_routes)
        deduped.sort(key=lambda route: float(route.get('fitness', float('inf'))))

        # Primary output should come from Pareto/candidate ranking.
        diverse = self._apply_diversity_filter(deduped)
        # If diversity filtering collapses alternatives too aggressively, keep
        # top deduplicated candidates for analytics/comparison tabs.
        if len(diverse) < min(2, len(deduped)):
            diverse = deduped
        diverse.sort(key=lambda route: float(route.get('fitness', float('inf'))))

        max_routes = max(1, int(getattr(self.config, 'max_returned_routes', 5)))
        return diverse[:max_routes]

    def _build_physical_connectivity_graph(self) -> nx.DiGraph:
        """Build a lightweight directed connectivity graph over routable modes."""
        connectivity_graph = nx.DiGraph()
        for u, v, edge_data in self.graph.graph.edges(data=True):
            mode = edge_data.get('mode')
            if self._is_primary_mode(mode):
                connectivity_graph.add_edge(u, v)
        return connectivity_graph

    def _nearest_gateway_candidates(
        self,
        connectivity_graph: nx.DiGraph,
        node_id: int,
        role: str,
        top_k: int = 20,
    ) -> List[int]:
        """
        Get nearest candidate nodes around node_id for gateway expansion.
        role='source' requires outgoing edges; role='destination' requires incoming edges.
        """
        if node_id not in self.graph.graph:
            return []

        origin = self.graph.graph.nodes[node_id]
        olat = origin.get('lat')
        olon = origin.get('lon')
        if olat is None or olon is None:
            return [node_id]

        candidates = []
        for nid, data in self.graph.graph.nodes(data=True):
            lat = data.get('lat')
            lon = data.get('lon')
            if lat is None or lon is None:
                continue

            if role == 'source' and connectivity_graph.out_degree(nid) == 0:
                continue
            if role == 'destination' and connectivity_graph.in_degree(nid) == 0:
                continue

            try:
                d2 = (float(lat) - float(olat)) ** 2 + (float(lon) - float(olon)) ** 2
            except Exception:
                continue
            candidates.append((d2, nid))

        candidates.sort(key=lambda x: x[0])

        result = [node_id]
        for _, nid in candidates:
            if nid not in result:
                result.append(nid)
            if len(result) >= top_k:
                break
        return result

    def _find_gateway_path(
        self,
        connectivity_graph: nx.DiGraph,
        source: int,
        destination: int,
    ) -> Tuple[Optional[List[int]], Optional[int], Optional[int]]:
        """
        Expand around source/destination to find a connected gateway pair.
        Returns (path, gateway_source, gateway_destination).
        """
        src_candidates = self._nearest_gateway_candidates(connectivity_graph, source, role='source', top_k=20)
        dst_candidates = self._nearest_gateway_candidates(connectivity_graph, destination, role='destination', top_k=20)

        if not src_candidates or not dst_candidates:
            return None, None, None

        tiers = [3, 7, 12, 20]
        tried = set()

        for k in tiers:
            src_pool = src_candidates[: min(k, len(src_candidates))]
            dst_pool = dst_candidates[: min(k, len(dst_candidates))]

            for s in src_pool:
                for d in dst_pool:
                    if (s, d) in tried:
                        continue
                    tried.add((s, d))
                    if s == d:
                        continue
                    path, _ = self._state_shortest_path(s, d)
                    if not path or len(path) < 2:
                        continue
                    logger.warning(
                        "Using gateway-expanded fallback path: requested (%s -> %s), "
                        "gateway (%s -> %s)",
                        source,
                        destination,
                        s,
                        d,
                    )
                    return path, s, d

        return None, None, None

    def _state_shortest_path(self, source: int, destination: int) -> Tuple[Optional[List[int]], Optional[Dict[str, float]]]:
        """
        Deterministic constrained shortest path over implicit state:
        (node_id, current_mode, transfer_count).
        """
        if source not in self.graph.graph or destination not in self.graph.graph:
            return None, None

        if self._current_source != int(source) or self._current_destination != int(destination):
            self._set_optimization_context(source, destination)
        max_distance_cap = self._max_route_distance_cap_km()

        start_state: Tuple[int, Optional[str], int] = (source, None, 0)
        dist_score: Dict[Tuple[int, Optional[str], int], float] = {start_state: 0.0}
        dist_distance: Dict[Tuple[int, Optional[str], int], float] = {start_state: 0.0}
        prev: Dict[Tuple[int, Optional[str], int], Tuple[Tuple[int, Optional[str], int], Dict[str, Any]]] = {}
        pq: List[Tuple[float, float, int, Optional[str], int]] = [(0.0, 0.0, source, None, 0)]
        end_state: Optional[Tuple[int, Optional[str], int]] = None

        while pq:
            curr_score, curr_distance, curr_node, curr_mode, curr_transfers = heapq.heappop(pq)
            state = (curr_node, curr_mode, curr_transfers)
            if curr_score > dist_score.get(state, float('inf')) + 1e-12:
                continue
            if curr_distance > dist_distance.get(state, float('inf')) + 1e-12:
                continue

            if curr_node == destination and curr_mode in ['road', 'rail']:
                end_state = state
                break

            for neighbor in self.graph.graph.neighbors(curr_node):
                edge_attrs = self._select_edge_attributes(
                    curr_node,
                    neighbor,
                    current_mode=curr_mode,
                    transfer_count=curr_transfers,
                )
                if not edge_attrs:
                    continue

                transition = self._edge_transition_metrics(
                    curr_node, curr_mode, curr_transfers, edge_attrs
                )
                if transition is None:
                    continue

                edge_time, edge_cost, edge_co2, transfer_inc = transition
                next_mode = edge_attrs.get('mode')
                next_transfers = curr_transfers + transfer_inc
                next_state = (neighbor, next_mode, next_transfers)
                edge_distance = float(edge_attrs.get('distance_km', 0.0) or 0.0)
                next_distance = curr_distance + edge_distance

                if max_distance_cap is not None and next_distance > max_distance_cap:
                    continue

                edge_weight = self._transition_incremental_score(edge_time, edge_cost, edge_co2)
                next_score = curr_score + edge_weight
                prev_score = dist_score.get(next_state, float('inf'))
                prev_distance = dist_distance.get(next_state, float('inf'))
                if next_score > prev_score + 1e-12:
                    continue
                if abs(next_score - prev_score) <= 1e-12 and next_distance >= prev_distance - 1e-12:
                    continue

                dist_score[next_state] = next_score
                dist_distance[next_state] = next_distance
                prev[next_state] = (
                    state,
                    {
                        'distance': edge_distance,
                        'time': edge_time,
                        'cost': edge_cost,
                        'co2': edge_co2,
                        'transfer_inc': transfer_inc,
                    },
                )
                heapq.heappush(pq, (next_score, next_distance, neighbor, next_mode, next_transfers))

        if end_state is None:
            return None, None

        path_nodes: List[int] = [int(end_state[0])]
        total_time = 0.0
        total_cost = 0.0
        total_co2 = 0.0
        total_distance = 0.0
        total_transfers = 0
        cursor = end_state

        while cursor != start_state:
            link = prev.get(cursor)
            if not link:
                return None, None
            parent, seg = link
            path_nodes.append(int(parent[0]))
            total_distance += float(seg.get('distance', 0.0))
            total_time += float(seg.get('time', 0.0))
            total_cost += float(seg.get('cost', 0.0))
            total_co2 += float(seg.get('co2', 0.0))
            total_transfers += int(seg.get('transfer_inc', 0))
            cursor = parent

        path_nodes.reverse()
        metrics = {
            'time': total_time,
            'cost': total_cost,
            'co2': total_co2,
            'distance': total_distance,
            'transfers': total_transfers,
            'detour_ratio': self._detour_ratio(total_distance),
        }
        return path_nodes, metrics

    def _build_solution_from_path(
        self,
        path: List[int],
        requested_source: int,
        requested_destination: int,
        gateway_source: Optional[int] = None,
        gateway_destination: Optional[int] = None,
    ) -> Optional[Dict]:
        """Compute aggregate metrics for a resolved path."""
        if len(path) < 2:
            return None

        total_time = 0.0
        total_cost = 0.0
        total_co2 = 0.0
        total_distance = 0.0
        transfers = 0
        current_mode = None

        for i in range(len(path) - 1):
            edge_attrs = self._select_edge_attributes(
                path[i], path[i + 1], current_mode=current_mode, transfer_count=transfers
            )
            if not edge_attrs:
                return None

            transition = self._edge_transition_metrics(path[i], current_mode, transfers, edge_attrs)
            if transition is None:
                return None

            edge_time, edge_cost, edge_co2, transfer_inc = transition
            edge_mode = edge_attrs.get('mode')
            total_time += edge_time
            total_cost += edge_cost
            total_co2 += edge_co2
            total_distance += float(edge_attrs.get('distance_km', 0.0) or 0.0)
            transfers += transfer_inc
            current_mode = edge_mode

        solution = {
            'path': path,
            'time': total_time,
            'cost': total_cost,
            'co2': total_co2,
            'distance': total_distance,
            'fitness': self._calculate_fitness(total_time, total_cost, total_co2),
            'transfers': transfers,
            'detour_ratio': self._detour_ratio(total_distance),
            'normalization_scales': dict(self.normalization_scales),
        }

        gsrc = gateway_source if gateway_source is not None else requested_source
        gdst = gateway_destination if gateway_destination is not None else requested_destination
        if gsrc != requested_source or gdst != requested_destination:
            solution.update(
                {
                    'gateway_adjusted': True,
                    'requested_source': requested_source,
                    'requested_destination': requested_destination,
                    'gateway_source': gsrc,
                    'gateway_destination': gdst,
                }
            )

        return self._normalize_route_schema(solution)

    def _build_shortest_path_solution(self, source: int, destination: int) -> Optional[Dict]:
        """Build a deterministic fallback route using constrained state shortest path."""
        if source not in self.graph.graph or destination not in self.graph.graph:
            return None

        try:
            self._set_optimization_context(source, destination)
            path, _ = self._state_shortest_path(source, destination)
            if not path:
                if bool(getattr(self.config, 'allow_gateway_fallback', False)):
                    connectivity_graph = self._build_physical_connectivity_graph()
                    path, _, _ = self._find_gateway_path(connectivity_graph, source, destination)
                if not path:
                    logger.error("No full constrained path exists between source and destination.")
                    return None

            if int(path[0]) != int(source) or int(path[-1]) != int(destination):
                logger.error(
                    "Fallback candidate rejected: path endpoints do not match requested OD "
                    "(source=%s, destination=%s).",
                    source,
                    destination,
                )
                return None

            return self._build_solution_from_path(
                path=path,
                requested_source=source,
                requested_destination=destination,
            )
        except Exception as exc:
            logger.error(f"Fallback shortest-path failed: {exc}")
            return None
    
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
            'transfers': 0,
            'detour_ratio': None,
        }
        
        current_mode = None
        
        for i in range(len(path) - 1):
            edge_data = self.graph.graph.get_edge_data(path[i], path[i + 1])
            if not edge_data:
                continue
            edge_attrs = self._select_edge_attributes(
                path[i], path[i + 1], current_mode=current_mode, transfer_count=details['transfers']
            )
            if not edge_attrs:
                continue
            transition = self._edge_transition_metrics(
                path[i], current_mode, details['transfers'], edge_attrs
            )
            if transition is None:
                continue
            seg_time, seg_cost, seg_co2, transfer_inc = transition
            
            segment = {
                'from': path[i],
                'to': path[i + 1],
                'mode': edge_attrs.get('mode'),
                'distance': edge_attrs.get('distance_km', 0),
                'time': seg_time,
                'cost': seg_cost,
                'co2': seg_co2
            }
            
            details['segments'].append(segment)
            details['total_time'] += segment['time']
            details['total_cost'] += segment['cost']
            details['total_co2'] += segment['co2']
            details['total_distance'] += segment['distance']
            
            if transfer_inc:
                details['transfers'] += transfer_inc
            
            current_mode = segment['mode']

        details['detour_ratio'] = self._detour_ratio(details['total_distance'])
        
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
