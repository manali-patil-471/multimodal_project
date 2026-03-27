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
            co2_weight=0.2,
            enforce_terminal_transfers=False,
            max_transfers=4,
        )
        
        self.optimizer = ACOOptimizer(self.graph, self.aco_config)

    def _make_route(
        self,
        path,
        fitness,
        time=1.0,
        cost=100.0,
        co2=10.0,
        distance=10.0,
        transfers=0,
    ):
        return {
            'path': list(path),
            'time': float(time),
            'cost': float(cost),
            'co2': float(co2),
            'distance': float(distance),
            'fitness': float(fitness),
            'transfers': int(transfers),
            'detour_ratio': None,
            'normalization_scales': dict(self.optimizer.normalization_scales),
        }
    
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
        time_norm, cost_norm, co2_norm = self.optimizer._normalize_metrics(time, cost, co2)
        expected = self.optimizer._weighted_objective(time_norm, cost_norm, co2_norm)
        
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
        self.assertIn('normalization_scales', best_route)
        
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

    def test_terminal_only_transfer_blocks_non_terminal_switch(self):
        """Road->rail switch should fail when non-terminal transfers are enforced."""
        cfg = {
            'transfer_penalties': {
                'road_to_rail': {'time_hours': 4.0, 'cost_rupees': 1200.0},
                'rail_to_road': {'time_hours': 4.0, 'cost_rupees': 1200.0},
            },
            'road': {'avg_speed_kmh': 40.0, 'cost_per_km': 8.0, 'co2_per_km': 0.12},
            'rail': {'avg_speed_kmh': 35.0, 'cost_per_km': 3.0, 'co2_per_km': 0.04},
        }
        g = MultiModalGraph(cfg)
        g.add_node(1, 19.0, 72.0, "S")
        g.add_node(2, 19.5, 72.5, "X")
        g.add_node(3, 20.0, 73.0, "D")
        g.add_edge(1, 2, 'road', 100, 40, 800, 12)
        g.add_edge(2, 3, 'rail', 120, 35, 360, 4.8)

        opt = ACOOptimizer(
            g,
            ACOConfig(num_ants=2, num_iterations=2, enforce_terminal_transfers=True, max_transfers=2),
        )
        route = opt._build_shortest_path_solution(1, 3)
        self.assertIsNone(route)

    def test_terminal_only_transfer_allows_terminal_switch(self):
        """Road->rail switch should succeed when switch node is mapped terminal."""
        cfg = {
            'transfer_penalties': {
                'road_to_rail': {'time_hours': 4.0, 'cost_rupees': 1200.0},
                'rail_to_road': {'time_hours': 4.0, 'cost_rupees': 1200.0},
            },
            'road': {'avg_speed_kmh': 40.0, 'cost_per_km': 8.0, 'co2_per_km': 0.12},
            'rail': {'avg_speed_kmh': 35.0, 'cost_per_km': 3.0, 'co2_per_km': 0.04},
        }
        g = MultiModalGraph(cfg)
        g.add_node(1, 19.0, 72.0, "S")
        g.add_node(2, 19.5, 72.5, "T")
        g.add_node(3, 20.0, 73.0, "D")
        g.add_edge(1, 2, 'road', 100, 40, 800, 12)
        g.add_edge(2, 3, 'rail', 120, 35, 360, 4.8)
        g.terminal_nodes.add(2)
        g.graph.nodes[2]['is_terminal'] = True

        opt = ACOOptimizer(
            g,
            ACOConfig(num_ants=2, num_iterations=2, enforce_terminal_transfers=True, max_transfers=2),
        )
        route = opt._build_shortest_path_solution(1, 3)
        self.assertIsNotNone(route)
        self.assertLessEqual(int(route.get('transfers', 0)), 2)

    def test_transfer_cap_enforced(self):
        """Fallback route should fail when required transfers exceed max_transfers."""
        cfg = {
            'transfer_penalties': {
                'road_to_rail': {'time_hours': 4.0, 'cost_rupees': 1200.0},
                'rail_to_road': {'time_hours': 4.0, 'cost_rupees': 1200.0},
            },
            'road': {'avg_speed_kmh': 40.0, 'cost_per_km': 8.0, 'co2_per_km': 0.12},
            'rail': {'avg_speed_kmh': 35.0, 'cost_per_km': 3.0, 'co2_per_km': 0.04},
        }
        g = MultiModalGraph(cfg)
        g.add_node(1, 19.0, 72.0, "S")
        g.add_node(2, 19.3, 72.3, "T1")
        g.add_node(3, 19.6, 72.6, "T2")
        g.add_node(4, 19.9, 72.9, "D")
        g.add_edge(1, 2, 'road', 80, 40, 640, 9.6)
        g.add_edge(2, 3, 'rail', 120, 35, 360, 4.8)
        g.add_edge(3, 4, 'road', 90, 40, 720, 10.8)
        g.terminal_nodes.update({2, 3})
        g.graph.nodes[2]['is_terminal'] = True
        g.graph.nodes[3]['is_terminal'] = True

        opt_strict = ACOOptimizer(
            g,
            ACOConfig(
                num_ants=2,
                num_iterations=2,
                enforce_terminal_transfers=True,
                max_transfers=1,
                max_detour_ratio=3.0,
                short_haul_max_transfers=2,
            ),
        )
        strict_route = opt_strict._build_shortest_path_solution(1, 4)
        self.assertIsNone(strict_route)

        opt_relaxed = ACOOptimizer(
            g,
            ACOConfig(
                num_ants=2,
                num_iterations=2,
                enforce_terminal_transfers=True,
                max_transfers=2,
                max_detour_ratio=3.0,
                short_haul_max_transfers=2,
            ),
        )
        relaxed_route = opt_relaxed._build_shortest_path_solution(1, 4)
        self.assertIsNotNone(relaxed_route)
        self.assertEqual(int(relaxed_route.get('transfers', 0)), 2)

    def test_transfer_penalty_applied_once_on_mode_switch(self):
        """Transition metrics and movement should contribute exactly one transfer penalty."""
        cfg = {
            'transfer_penalties': {
                'road_to_rail': {'time_hours': 8.0, 'cost_rupees': 4000.0},
                'rail_to_road': {'time_hours': 8.0, 'cost_rupees': 4000.0},
            },
            'road': {'avg_speed_kmh': 40.0, 'cost_per_km': 8.0, 'co2_per_km': 0.12},
            'rail': {'avg_speed_kmh': 50.0, 'cost_per_km': 3.0, 'co2_per_km': 0.04},
        }
        g = MultiModalGraph(cfg)
        g.add_node(1, 19.0, 72.0, "S")
        g.add_node(2, 19.1, 72.1, "T")
        g.add_node(3, 19.2, 72.2, "D")
        g.add_edge(1, 2, 'road', 10, 40, 100, 1.2)
        g.add_edge(2, 3, 'rail', 20, 50, 80, 0.8)
        g.terminal_nodes.add(2)
        g.graph.nodes[2]['is_terminal'] = True

        opt = ACOOptimizer(g, ACOConfig(enforce_terminal_transfers=True, max_transfers=2))
        ant = Ant(ant_id=1, current_node=1)
        ant.last_mode = 'road'
        ant.path = [2]
        ant.current_node = 2
        ant.visited_nodes = {2}
        ant.path_time = 1.0
        ant.path_cost = 100.0
        ant.path_co2 = 2.0

        transition = opt._edge_transition_metrics(2, 'road', 0, list(g.graph.get_edge_data(2, 3).values())[0])
        self.assertIsNotNone(transition)
        trans_time, trans_cost, _, _ = transition

        opt._move_ant(ant, 3)
        self.assertAlmostEqual(ant.path_time, 1.0 + trans_time, places=5)
        self.assertAlmostEqual(ant.path_cost, 100.0 + trans_cost, places=5)

    def test_destination_heuristic_prefers_closer_remaining_distance(self):
        """With equal local edge metrics, next-step closer to destination gets higher heuristic."""
        cfg = {
            'transfer_penalties': {
                'road_to_rail': {'time_hours': 8.0, 'cost_rupees': 4000.0},
                'rail_to_road': {'time_hours': 8.0, 'cost_rupees': 4000.0},
            },
            'road': {'avg_speed_kmh': 40.0, 'cost_per_km': 8.0, 'co2_per_km': 0.12},
            'rail': {'avg_speed_kmh': 50.0, 'cost_per_km': 3.0, 'co2_per_km': 0.04},
        }
        g = MultiModalGraph(cfg)
        g.add_node(1, 19.00, 72.00, "S")
        g.add_node(2, 19.05, 72.05, "Near")
        g.add_node(3, 21.00, 74.00, "Far")
        g.add_node(4, 19.07, 72.07, "D")
        g.add_edge(1, 2, 'road', 10, 40, 100, 1.2)
        g.add_edge(1, 3, 'road', 10, 40, 100, 1.2)
        g.add_edge(2, 4, 'road', 5, 40, 50, 0.6)
        g.add_edge(3, 4, 'road', 400, 40, 3200, 48.0)

        opt = ACOOptimizer(g, ACOConfig(destination_heuristic_weight=0.7))
        opt._set_optimization_context(1, 4)
        h_near = opt._calculate_transition_heuristic(1, 2, None, 0)
        h_far = opt._calculate_transition_heuristic(1, 3, None, 0)
        self.assertGreater(h_near, h_far)

    def test_pareto_front_is_capped(self):
        cfg = {
            'transfer_penalties': {
                'road_to_rail': {'time_hours': 8.0, 'cost_rupees': 4000.0},
                'rail_to_road': {'time_hours': 8.0, 'cost_rupees': 4000.0},
            },
            'road': {'avg_speed_kmh': 40.0, 'cost_per_km': 8.0, 'co2_per_km': 0.12},
            'rail': {'avg_speed_kmh': 50.0, 'cost_per_km': 3.0, 'co2_per_km': 0.04},
        }
        g = MultiModalGraph(cfg)
        for node_id, lat in enumerate([19.0, 19.1, 19.2, 19.3, 19.4, 19.5], start=1):
            g.add_node(node_id, lat, 72.0 + lat - 19.0, f"N{node_id}")
        g.add_edge(1, 2, 'road', 10, 40, 100, 1.2)
        g.add_edge(2, 6, 'road', 30, 40, 300, 3.6)
        g.add_edge(1, 3, 'road', 12, 40, 120, 1.4)
        g.add_edge(3, 6, 'road', 26, 40, 260, 3.1)
        g.add_edge(1, 4, 'road', 14, 40, 140, 1.7)
        g.add_edge(4, 6, 'road', 24, 40, 240, 2.9)
        g.add_edge(1, 5, 'road', 16, 40, 160, 1.9)
        g.add_edge(5, 6, 'road', 22, 40, 220, 2.7)

        opt = ACOOptimizer(g, ACOConfig(num_ants=8, num_iterations=12, max_pareto_solutions=2))
        routes = opt.optimize(1, 6)
        self.assertGreater(len(routes), 0)
        self.assertLessEqual(len(opt.pareto_solutions), 2)

    def test_get_best_routes_returns_top_n_sorted(self):
        """Output route list should be sorted and capped by max_returned_routes."""
        opt = ACOOptimizer(
            self.graph,
            ACOConfig(
                max_returned_routes=3,
                diversity_filter_enabled=False,
                enforce_terminal_transfers=False,
            ),
        )
        opt.best_solution = self._make_route([1, 2, 3], fitness=4.0, time=3.0)
        opt.pareto_solutions = [
            self._make_route([1, 3], fitness=2.0, time=2.0),
            self._make_route([1, 4, 3], fitness=3.0, time=2.5),
            self._make_route([1, 5, 3], fitness=5.0, time=3.5),
        ]

        routes = opt._get_best_routes()
        self.assertEqual(len(routes), 3)
        fitness_values = [route['fitness'] for route in routes]
        self.assertEqual(fitness_values, sorted(fitness_values))

    def test_diversity_filter_removes_similar_routes(self):
        """Near-duplicate paths above threshold should be filtered out."""
        opt = ACOOptimizer(
            self.graph,
            ACOConfig(
                max_returned_routes=5,
                diversity_filter_enabled=True,
                diversity_edge_jaccard_similarity_threshold=0.80,
                enforce_terminal_transfers=False,
            ),
        )

        route_a = self._make_route([1, 2, 3, 4, 5, 6], fitness=1.0)
        route_b = self._make_route([1, 2, 3, 4, 5, 4, 5, 6], fitness=1.1)
        route_c = self._make_route([10, 11, 12], fitness=2.0)

        routes = opt._assemble_output_routes([route_a, route_b, route_c])
        self.assertEqual(len(routes), 2)
        returned_paths = [tuple(route['path']) for route in routes]
        self.assertIn(tuple(route_a['path']), returned_paths)
        self.assertIn(tuple(route_c['path']), returned_paths)

    def test_route_payload_contains_required_alias_fields(self):
        """Returned routes must include total_* aliases along with base fields."""
        route = self._make_route([1, 2, 3], fitness=1.2, time=6.5, cost=900.0, co2=15.0)
        routes = self.optimizer._assemble_output_routes([route])
        self.assertEqual(len(routes), 1)
        payload = routes[0]

        required_keys = {
            'time',
            'cost',
            'co2',
            'total_time',
            'total_cost',
            'total_co2',
            'transfers',
            'distance',
            'detour_ratio',
            'path',
            'fitness',
        }
        self.assertTrue(required_keys.issubset(set(payload.keys())))
        self.assertEqual(payload['total_time'], payload['time'])
        self.assertEqual(payload['total_cost'], payload['cost'])
        self.assertEqual(payload['total_co2'], payload['co2'])

    def test_fallback_single_route_when_no_candidates(self):
        """When stochastic candidates are absent, fallback route should still be returned."""
        fallback = self.optimizer._build_solution_from_path(
            path=[self.node1, self.node2, self.node3],
            requested_source=self.node1,
            requested_destination=self.node3,
        )
        routes = self.optimizer._assemble_output_routes([], fallback_route=fallback)
        self.assertEqual(len(routes), 1)
        self.assertEqual(routes[0]['path'][0], self.node1)
        self.assertEqual(routes[0]['path'][-1], self.node3)
        self.assertIn('total_time', routes[0])

    def test_fail_hard_fallback_rejects_partial_gateway_path(self):
        """Fallback should return None when destination is unreachable under constraints."""
        cfg = {
            'transfer_penalties': {
                'road_to_rail': {'time_hours': 8.0, 'cost_rupees': 4000.0},
                'rail_to_road': {'time_hours': 8.0, 'cost_rupees': 4000.0},
            },
            'road': {'avg_speed_kmh': 40.0, 'cost_per_km': 8.0, 'co2_per_km': 0.12},
            'rail': {'avg_speed_kmh': 50.0, 'cost_per_km': 3.0, 'co2_per_km': 0.04},
        }
        g = MultiModalGraph(cfg)
        g.add_node(1, 19.0, 72.0, "S")
        g.add_node(2, 19.1, 72.1, "X")
        g.add_node(3, 30.0, 80.0, "D")
        g.add_edge(1, 2, 'road', 20, 40, 160, 2.4)

        opt = ACOOptimizer(g, ACOConfig(allow_gateway_fallback=False))
        route = opt._build_shortest_path_solution(1, 3)
        self.assertIsNone(route)

    def test_detour_ratio_cap_blocks_excessive_path(self):
        """State fallback should prune routes exceeding max detour ratio."""
        cfg = {
            'transfer_penalties': {
                'road_to_rail': {'time_hours': 8.0, 'cost_rupees': 4000.0},
                'rail_to_road': {'time_hours': 8.0, 'cost_rupees': 4000.0},
            },
            'road': {'avg_speed_kmh': 40.0, 'cost_per_km': 8.0, 'co2_per_km': 0.12},
            'rail': {'avg_speed_kmh': 50.0, 'cost_per_km': 3.0, 'co2_per_km': 0.04},
        }
        g = MultiModalGraph(cfg)
        g.add_node(1, 19.0000, 72.0000, "S")
        g.add_node(2, 20.0000, 73.0000, "A")
        g.add_node(3, 19.0100, 72.0100, "D")
        g.add_edge(1, 2, 'road', 300, 40, 2400, 36.0)
        g.add_edge(2, 3, 'road', 300, 40, 2400, 36.0)

        opt = ACOOptimizer(g, ACOConfig(max_detour_ratio=1.5))
        route = opt._build_shortest_path_solution(1, 3)
        self.assertIsNone(route)

    def test_fallback_only_on_failure_skips_fallback_when_candidates_exist(self):
        """Fallback shortest path should not run when candidates already exist."""
        cfg = ACOConfig(
            num_ants=1,
            num_iterations=0,
            fallback_only_on_failure=True,
            diversity_filter_enabled=False,
            enforce_terminal_transfers=False,
        )
        opt = ACOOptimizer(self.graph, cfg)

        candidate_route = self._make_route([self.node1, self.node3], fitness=1.0, time=8.0, cost=1400, co2=20.0)
        opt._collect_candidate_routes = lambda: [candidate_route]

        calls = {'count': 0}

        def _fallback(*_args, **_kwargs):
            calls['count'] += 1
            return None

        opt._build_shortest_path_solution = _fallback
        routes = opt.optimize(self.node1, self.node3)
        self.assertGreater(len(routes), 0)
        self.assertEqual(calls['count'], 0)

    def test_max_steps_per_ant_is_enforced(self):
        """Ant construction must stop at configured max steps on cyclic paths."""
        cfg = {
            'transfer_penalties': {
                'road_to_rail': {'time_hours': 4.0, 'cost_rupees': 2000.0},
                'rail_to_road': {'time_hours': 4.0, 'cost_rupees': 2000.0},
            },
            'road': {'avg_speed_kmh': 40.0, 'cost_per_km': 8.0, 'co2_per_km': 0.12},
            'rail': {'avg_speed_kmh': 50.0, 'cost_per_km': 3.0, 'co2_per_km': 0.04},
        }
        g = MultiModalGraph(cfg)
        g.add_node(1, 19.0, 72.0, "A")
        g.add_node(2, 19.1, 72.1, "B")
        g.add_node(3, 19.2, 72.2, "C")
        g.add_edge(1, 2, 'road', 5, 40, 40, 0.6)
        g.add_edge(2, 3, 'road', 5, 40, 40, 0.6)
        g.add_edge(3, 1, 'road', 5, 40, 40, 0.6)

        opt = ACOOptimizer(
            g,
            ACOConfig(
                num_ants=1,
                num_iterations=1,
                max_steps_per_ant=2,
                enforce_terminal_transfers=False,
                max_detour_ratio=10.0,
            ),
        )
        ant = Ant(ant_id=1, current_node=1)
        opt._set_optimization_context(1, 99)  # Unreachable destination
        opt._construct_solution(ant, source=1, destination=99)
        self.assertLessEqual(len(ant.path), 3)

    def test_stagnation_patience_early_stops_iterations(self):
        """Optimization loop should stop early when fitness does not improve."""
        cfg = ACOConfig(
            num_ants=2,
            num_iterations=50,
            stagnation_patience=3,
            run_timeout_seconds=999.0,
            enforce_terminal_transfers=False,
        )
        opt = ACOOptimizer(self.graph, cfg)

        iteration_counter = {'count': 0}

        def _noop_construct(*_args, **_kwargs):
            return None

        def _noop_update(*_args, **_kwargs):
            return None

        def _count_pheromone(*_args, **_kwargs):
            iteration_counter['count'] += 1
            return None

        opt._construct_solution = _noop_construct
        opt._update_best_solution = _noop_update
        opt._update_pheromones = _count_pheromone
        opt._collect_candidate_routes = lambda: []
        opt._build_shortest_path_solution = lambda *_args, **_kwargs: None

        opt.optimize(self.node1, self.node3)
        self.assertLessEqual(iteration_counter['count'], 4)


class TestACOConfig(unittest.TestCase):
    """Test cases for ACO configuration"""
    
    def test_default_config(self):
        """Test default configuration values"""
        config = ACOConfig()
        
        self.assertEqual(config.num_ants, 20)
        self.assertEqual(config.num_iterations, 30)
        self.assertEqual(config.alpha, 1.0)
        self.assertEqual(config.beta, 2.0)
        self.assertEqual(config.rho, 0.1)
        self.assertEqual(config.q0, 0.9)
        self.assertEqual(config.tau0, 0.1)
        self.assertEqual(config.max_steps_per_ant, 1200)
        self.assertEqual(config.stagnation_patience, 12)
        self.assertTrue(config.fallback_only_on_failure)
        self.assertEqual(config.normalization_sample_edges, 200000)
        self.assertEqual(config.run_timeout_seconds, 30.0)
        
        self.assertEqual(config.time_weight, 0.4)
        self.assertEqual(config.cost_weight, 0.4)
        self.assertEqual(config.co2_weight, 0.2)
        self.assertEqual(config.destination_heuristic_weight, 0.35)
        self.assertEqual(config.max_pareto_solutions, 50)
        self.assertEqual(config.max_detour_ratio, 1.5)
        self.assertEqual(config.max_returned_routes, 5)
        self.assertTrue(config.diversity_filter_enabled)
        self.assertEqual(config.diversity_edge_jaccard_similarity_threshold, 0.80)
        self.assertEqual(config.diversity_node_overlap_threshold, 0.80)
        self.assertEqual(config.short_haul_km_threshold, 300.0)
        self.assertEqual(config.short_haul_max_transfers, 1)
        self.assertFalse(config.allow_gateway_fallback)
    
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
