"""
Main entry point for ACO-MORO Multi-Modal Route Optimization System

This script provides command-line interface for running the optimization system
and launching the interactive dashboard.
"""

import argparse
import sys
import os
import logging
from pathlib import Path
from typing import Optional, Tuple

# Add src to path
sys.path.append(str(Path(__file__).parent / 'src'))

from src.models.graph_builder import MultiModalGraph
from src.algorithms.aco_optimizer import ACOOptimizer, ACOConfig
from src.algorithms.enhanced_aco_optimizer import EnhancedACOOptimizer, EnhancedACOConfig
from src.utils.predictive_analytics import PredictiveAnalytics
from src.utils.event_simulator import EventSimulator
from src.data_pipeline import run_data_refresh, summarize_refresh_manifest, load_refresh_manifest

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/multimodal.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

# Known city coordinates used to map CLI city names to nearest graph node.
CITY_COORDINATES = {
    'mumbai': (19.0760, 72.8777),
    'pune': (18.5204, 73.8567),
    'nashik': (19.9975, 73.7898),
    'ahmedabad': (23.0225, 72.5714),
    'surat': (21.1702, 72.8311),
    'vadodara': (22.3072, 73.1812),
    'indore': (22.7196, 75.8577),
    'bhopal': (23.2599, 77.4126),
    'nagpur': (21.1458, 79.0882),
    'aurangabad': (19.8762, 75.3433),
    'jaipur': (26.9124, 75.7873),
    'udaipur': (24.5854, 73.7125),
    'kota': (25.2138, 75.8648),
    'ajmer': (26.4499, 74.6399),
    'vapi': (20.3700, 72.9075),
}


def setup_directories():
    """Create necessary directories"""
    directories = ['logs', 'data/processed', 'data/raw']
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
    logger.info("Directories created/verified")


def load_config():
    """Load configuration from YAML file"""
    import yaml
    try:
        with open('config/config.yaml', 'r') as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        logger.error("Configuration file not found: config/config.yaml")
        sys.exit(1)


def _get_processed_data_dir(config) -> Path:
    """Resolve processed-data directory from config with sensible fallback."""
    data_cfg = config.get('data', {}) if isinstance(config, dict) else {}
    processed_dir = data_cfg.get('processed_data_dir', 'data/processed')
    return Path(processed_dir)


def _get_refresh_processed_dir(config) -> Path:
    """Resolve processed dir used by refresh pipeline."""
    refresh_cfg = config.get('data_refresh', {}) if isinstance(config, dict) else {}
    return Path(refresh_cfg.get('processed_dir', _get_processed_data_dir(config)))


def process_osm_data(config):
    """Process OSM data and save to files"""
    logger.info("Starting OSM data processing...")
    
    try:
        from src.utils.osm_parser import OSMParser

        # Initialize parser
        parser = OSMParser(config)
        
        # Parse OSM file
        osm_file = config['data']['osm_file']
        if not os.path.exists(osm_file):
            logger.error(f"OSM file not found: {osm_file}")
            return False
        
        nodes_df, roads_df, rails_df = parser.parse_osm_file(osm_file)
        
        # Filter by bounding box
        bbox = config['graph']['bbox']
        nodes_df = parser.filter_by_bbox(nodes_df, bbox)
        
        # Calculate edge properties
        road_edges = parser.calculate_edge_properties(roads_df, nodes_df)
        rail_edges = parser.calculate_edge_properties(rails_df, nodes_df)
        
        # Save processed data
        parser.save_processed_data(nodes_df, road_edges, rail_edges, 'data/processed')
        
        logger.info(f"OSM data processed successfully:")
        logger.info(f"  Nodes: {len(nodes_df)}")
        logger.info(f"  Road edges: {len(road_edges)}")
        logger.info(f"  Rail edges: {len(rail_edges)}")
        
        return True
        
    except Exception as e:
        logger.error(f"Error processing OSM data: {str(e)}")
        return False


def _nearest_node_by_coordinates(nodes_df, lat: float, lon: float) -> Optional[int]:
    """Get nearest node id in nodes_df for a coordinate pair."""
    if nodes_df.empty or 'lat' not in nodes_df.columns or 'lon' not in nodes_df.columns:
        return None

    try:
        lat_series = nodes_df['lat'].astype(float)
        lon_series = nodes_df['lon'].astype(float)
        distances = (lat_series - lat) ** 2 + (lon_series - lon) ** 2
        idx = distances.idxmin()
        return int(nodes_df.loc[idx, 'id'])
    except Exception:
        return None


def _resolve_node_selector(selector: Optional[str], nodes_df, graph, label: str) -> Optional[int]:
    """
    Resolve user selector to node id.
    Supported selectors:
      - Numeric node id (e.g., 30509534)
      - Known city name (e.g., mumbai, pune)
      - Exact match in nodes.csv `name` column when available
    """
    if not selector:
        return None

    token = str(selector).strip()
    if not token:
        return None

    # Direct node id input.
    try:
        node_id = int(token)
        if node_id in graph.graph:
            return node_id
        logger.warning("%s node id %s not found in graph", label, node_id)
    except ValueError:
        pass

    token_lower = token.lower()

    # Exact `name` column match when available.
    if 'name' in nodes_df.columns:
        try:
            matches = nodes_df[nodes_df['name'].fillna('').astype(str).str.lower() == token_lower]
            if not matches.empty:
                node_id = int(matches.iloc[0]['id'])
                if node_id in graph.graph:
                    return node_id
        except Exception:
            pass

    # Known city fallback: map to nearest graph node.
    if token_lower in CITY_COORDINATES:
        lat, lon = CITY_COORDINATES[token_lower]
        node_id = _nearest_node_by_coordinates(nodes_df, lat, lon)
        if node_id is not None and node_id in graph.graph:
            logger.info("%s '%s' mapped to nearest node %s", label, token, node_id)
            return node_id

    logger.warning("Unable to resolve %s selector '%s'; using default", label, token)
    return None


def _select_source_destination(nodes_df, graph, source_selector: Optional[str], destination_selector: Optional[str]) -> Optional[Tuple[int, int]]:
    """Select source and destination nodes from selectors with safe defaults."""
    nodes = list(graph.graph.nodes())[:1000]
    if len(nodes) < 2:
        return None

    default_source = nodes[0]
    default_destination = nodes[1]

    source = _resolve_node_selector(source_selector, nodes_df, graph, 'Source') or default_source
    destination = _resolve_node_selector(destination_selector, nodes_df, graph, 'Destination') or default_destination

    if source == destination:
        # Pick another node to avoid a trivial same-node route.
        for candidate in nodes:
            if candidate != source:
                destination = candidate
                break

    return source, destination


def run_enhanced_demo(config, source_selector: Optional[str] = None, destination_selector: Optional[str] = None):
    """Run a demonstration of the enhanced optimization system"""
    logger.info("Running enhanced optimization demo...")
    
    try:
        # Load processed data
        import pandas as pd
        from datetime import datetime
        
        processed_dir = _get_processed_data_dir(config)
        nodes_df = pd.read_csv(processed_dir / 'nodes.csv')
        road_edges_df = pd.read_csv(processed_dir / 'roads.csv')
        rail_edges_df = pd.read_csv(processed_dir / 'rails.csv')
        terminals_path = processed_dir / 'intermodal_terminals.csv'
        terminals_df = pd.read_csv(terminals_path) if terminals_path.exists() else pd.DataFrame()
        
        # Build graph
        graph = MultiModalGraph(config)
        graph.load_from_dataframes(nodes_df, road_edges_df, rail_edges_df, terminals_df=terminals_df)
        
        logger.info(f"Graph loaded: {graph.graph.number_of_nodes()} nodes, {graph.graph.number_of_edges()} edges")
        
        # Initialize enhanced components
        predictive_analytics = PredictiveAnalytics(config)
        event_simulator = EventSimulator(config)
        
        # Configure Enhanced ACO
        aco_cfg = config.get('aco', {})
        num_ants = int(aco_cfg.get('num_ants', 20))
        num_iterations = int(aco_cfg.get('num_iterations', 30))
        max_returned_routes = int(aco_cfg.get('max_returned_routes', 5))
        diversity_filter_enabled = bool(aco_cfg.get('diversity_filter_enabled', True))
        diversity_threshold = float(aco_cfg.get('diversity_edge_jaccard_similarity_threshold', 0.95))
        diversity_node_overlap_threshold = float(
            aco_cfg.get('diversity_node_overlap_threshold', diversity_threshold)
        )
        enhanced_config = EnhancedACOConfig(
            num_ants=num_ants,
            num_iterations=num_iterations,
            time_weight=0.4,
            cost_weight=0.4,
            co2_weight=0.2,
            enforce_terminal_transfers=bool(aco_cfg.get('enforce_terminal_transfers', True)),
            max_transfers=int(aco_cfg.get('max_transfers', 2)),
            fitness_scaling=str(aco_cfg.get('fitness_scaling', 'p95')),
            destination_heuristic_weight=float(aco_cfg.get('destination_heuristic_weight', 5.0)),
            destination_hop_weight=float(aco_cfg.get('destination_hop_weight', 1.5)),
            max_hop_regression=int(aco_cfg.get('max_hop_regression', 6)),
            guidance_seed_enabled=bool(aco_cfg.get('guidance_seed_enabled', True)),
            guided_ant_fraction=float(aco_cfg.get('guided_ant_fraction', 0.40)),
            guided_follow_probability=float(aco_cfg.get('guided_follow_probability', 0.90)),
            guidance_pheromone_boost=float(aco_cfg.get('guidance_pheromone_boost', 100.0)),
            max_pareto_solutions=int(aco_cfg.get('max_pareto_solutions', 50)),
            max_detour_ratio=float(aco_cfg.get('max_detour_ratio', 1.3)),
            max_steps_per_ant=int(aco_cfg.get('max_steps_per_ant', 1200)),
            stuck_restart_limit=int(aco_cfg.get('stuck_restart_limit', 2)),
            allow_revisit_on_dead_end=bool(aco_cfg.get('allow_revisit_on_dead_end', True)),
            revisit_heuristic_penalty=float(aco_cfg.get('revisit_heuristic_penalty', 0.10)),
            stagnation_patience=int(aco_cfg.get('stagnation_patience', 12)),
            fallback_only_on_failure=bool(aco_cfg.get('fallback_only_on_failure', True)),
            normalization_sample_edges=int(aco_cfg.get('normalization_sample_edges', 200000)),
            run_timeout_seconds=float(aco_cfg.get('run_timeout_seconds', 30.0)),
            max_returned_routes=max_returned_routes,
            diversity_filter_enabled=diversity_filter_enabled,
            diversity_edge_jaccard_similarity_threshold=diversity_threshold,
            diversity_node_overlap_threshold=diversity_node_overlap_threshold,
            short_haul_km_threshold=float(aco_cfg.get('short_haul_km_threshold', 300.0)),
            short_haul_max_transfers=int(aco_cfg.get('short_haul_max_transfers', 1)),
            allow_gateway_fallback=bool(aco_cfg.get('allow_gateway_fallback', False)),
            risk_tolerance=0.5,
            confidence_threshold=0.7
        )
        
        # Initialize enhanced optimizer
        optimizer = EnhancedACOOptimizer(graph, enhanced_config, predictive_analytics, event_simulator)
        
        selected_nodes = _select_source_destination(nodes_df, graph, source_selector, destination_selector)
        if selected_nodes:
            source, destination = selected_nodes
            departure_time = datetime.now()
            
            logger.info(f"Optimizing enhanced route from node {source} to node {destination}")
            logger.info(f"Departure time: {departure_time}")
            
            # Run enhanced optimization
            routes = optimizer.optimize_with_predictions(source, destination, departure_time)
            
            # Display results
            logger.info(f"Found {len(routes)} enhanced optimal routes:")
            for i, route in enumerate(routes):
                logger.info(f"Route {i+1}:")
                logger.info(f"  Path: {route['path'][:5]}...")  # Show first 5 nodes
                logger.info(f"  Time: {route['time']:.2f} hours")
                logger.info(f"  Cost: Rs {route['cost']:.2f}")
                logger.info(f"  CO2: {route['co2']:.2f} kg")
                logger.info(f"  Fitness: {route['fitness']:.4f}")
                logger.info(f"  Transfers: {route['transfers']}")
                if 'confidence_score' in route:
                    logger.info(f"  Confidence: {route['confidence_score']:.1%}")
                if 'risk_assessment' in route:
                    logger.info(f"  Risk Level: {route['risk_assessment']['overall_risk']}")
            
            return True
        
        else:
            logger.error("Not enough nodes for enhanced optimization demo")
            return False
            
    except FileNotFoundError:
        logger.error("Processed data files not found. Please run 'python main.py --process' first.")
        return False
    except Exception as e:
        logger.error(f"Error in enhanced optimization demo: {str(e)}")
        return False


def run_optimization_demo(config, source_selector: Optional[str] = None, destination_selector: Optional[str] = None):
    """Run a demonstration of the optimization system"""
    logger.info("Running optimization demo...")
    
    try:
        # Load processed data
        import pandas as pd
        
        processed_dir = _get_processed_data_dir(config)
        nodes_df = pd.read_csv(processed_dir / 'nodes.csv')
        road_edges_df = pd.read_csv(processed_dir / 'roads.csv')
        rail_edges_df = pd.read_csv(processed_dir / 'rails.csv')
        terminals_path = processed_dir / 'intermodal_terminals.csv'
        terminals_df = pd.read_csv(terminals_path) if terminals_path.exists() else pd.DataFrame()
        
        # Build graph
        graph = MultiModalGraph(config)
        graph.load_from_dataframes(nodes_df, road_edges_df, rail_edges_df, terminals_df=terminals_df)
        
        logger.info(f"Graph loaded: {graph.graph.number_of_nodes()} nodes, {graph.graph.number_of_edges()} edges")
        
        # Configure ACO
        aco_cfg = config.get('aco', {})
        num_ants = int(aco_cfg.get('num_ants', 20))
        num_iterations = int(aco_cfg.get('num_iterations', 30))
        max_returned_routes = int(aco_cfg.get('max_returned_routes', 5))
        diversity_filter_enabled = bool(aco_cfg.get('diversity_filter_enabled', True))
        diversity_threshold = float(aco_cfg.get('diversity_edge_jaccard_similarity_threshold', 0.95))
        diversity_node_overlap_threshold = float(
            aco_cfg.get('diversity_node_overlap_threshold', diversity_threshold)
        )
        aco_config = ACOConfig(
            num_ants=num_ants,
            num_iterations=num_iterations,
            rho=float(aco_cfg.get('rho', 0.1)),
            q0=float(aco_cfg.get('q0', 0.7)),
            tau0=float(aco_cfg.get('tau0', 0.1)),
            time_weight=0.4,
            cost_weight=0.4,
            co2_weight=0.2,
            enforce_terminal_transfers=bool(aco_cfg.get('enforce_terminal_transfers', True)),
            max_transfers=int(aco_cfg.get('max_transfers', 2)),
            fitness_scaling=str(aco_cfg.get('fitness_scaling', 'p95')),
            destination_heuristic_weight=float(aco_cfg.get('destination_heuristic_weight', 5.0)),
            destination_hop_weight=float(aco_cfg.get('destination_hop_weight', 1.5)),
            max_hop_regression=int(aco_cfg.get('max_hop_regression', 6)),
            guidance_seed_enabled=bool(aco_cfg.get('guidance_seed_enabled', True)),
            guided_ant_fraction=float(aco_cfg.get('guided_ant_fraction', 0.40)),
            guided_follow_probability=float(aco_cfg.get('guided_follow_probability', 0.90)),
            guidance_pheromone_boost=float(aco_cfg.get('guidance_pheromone_boost', 100.0)),
            max_pareto_solutions=int(aco_cfg.get('max_pareto_solutions', 50)),
            max_detour_ratio=float(aco_cfg.get('max_detour_ratio', 1.3)),
            max_steps_per_ant=int(aco_cfg.get('max_steps_per_ant', 1200)),
            stuck_restart_limit=int(aco_cfg.get('stuck_restart_limit', 2)),
            allow_revisit_on_dead_end=bool(aco_cfg.get('allow_revisit_on_dead_end', True)),
            revisit_heuristic_penalty=float(aco_cfg.get('revisit_heuristic_penalty', 0.10)),
            stagnation_patience=int(aco_cfg.get('stagnation_patience', 12)),
            fallback_only_on_failure=bool(aco_cfg.get('fallback_only_on_failure', True)),
            normalization_sample_edges=int(aco_cfg.get('normalization_sample_edges', 200000)),
            run_timeout_seconds=float(aco_cfg.get('run_timeout_seconds', 30.0)),
            max_returned_routes=max_returned_routes,
            diversity_filter_enabled=diversity_filter_enabled,
            diversity_edge_jaccard_similarity_threshold=diversity_threshold,
            diversity_node_overlap_threshold=diversity_node_overlap_threshold,
            short_haul_km_threshold=float(aco_cfg.get('short_haul_km_threshold', 300.0)),
            short_haul_max_transfers=int(aco_cfg.get('short_haul_max_transfers', 1)),
            allow_gateway_fallback=bool(aco_cfg.get('allow_gateway_fallback', False)),
        )
        
        # Initialize optimizer
        optimizer = ACOOptimizer(graph, aco_config)
        
        selected_nodes = _select_source_destination(nodes_df, graph, source_selector, destination_selector)
        if selected_nodes:
            source, destination = selected_nodes
            
            logger.info(f"Optimizing route from node {source} to node {destination}")
            
            # Run optimization
            routes = optimizer.optimize(source, destination)
            
            # Display results
            logger.info(f"Found {len(routes)} optimal routes:")
            for i, route in enumerate(routes):
                logger.info(f"Route {i+1}:")
                logger.info(f"  Path: {route['path'][:5]}...")  # Show first 5 nodes
                logger.info(f"  Time: {route['time']:.2f} hours")
                logger.info(f"  Cost: Rs {route['cost']:.2f}")
                logger.info(f"  CO2: {route['co2']:.2f} kg")
                logger.info(f"  Fitness: {route['fitness']:.4f}")
                logger.info(f"  Transfers: {route['transfers']}")
            
            return True
        
        else:
            logger.error("Not enough nodes for optimization demo")
            return False
            
    except FileNotFoundError:
        logger.error("Processed data files not found. Please run 'python main.py --process' first.")
        return False
    except Exception as e:
        logger.error(f"Error in optimization demo: {str(e)}")
        return False


def launch_dashboard():
    """Launch the Streamlit dashboard"""
    logger.info("Launching Streamlit dashboard...")
    
    try:
        import subprocess
        import webbrowser
        import time
        
        # Start Streamlit in background
        process = subprocess.Popen([
            'streamlit', 'run', 
            'src/visualization/dashboard.py',
            '--server.port', '8501',
            '--server.headless', 'false'
        ])
        
        # Wait a moment for server to start
        time.sleep(3)
        
        # Open browser
        webbrowser.open('http://localhost:8501')
        
        logger.info("Dashboard launched at http://localhost:8501")
        logger.info("Press Ctrl+C to stop the dashboard")
        
        # Wait for process
        process.wait()
        
    except KeyboardInterrupt:
        logger.info("Dashboard stopped by user")
        process.terminate()
    except Exception as e:
        logger.error(f"Error launching dashboard: {str(e)}")


def main():
    """Main function"""
    parser = argparse.ArgumentParser(
        description='ACO-MORO: Multi-Modal Route Optimization System',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --setup                    # Setup directories
  python main.py --process                  # Process OSM data
  python main.py --demo                     # Run optimization demo
  python main.py --demo --source mumbai --destination pune
  python main.py --demo --source 30509534 --destination 30509539
  python main.py --enhanced-demo            # Run enhanced optimization demo
  python main.py --dashboard                # Launch dashboard
  python main.py --all                      # Run complete pipeline
        """
    )
    
    parser.add_argument('--setup', action='store_true',
                       help='Setup project directories')
    parser.add_argument('--process', action='store_true',
                       help='Process OSM data')
    parser.add_argument('--demo', action='store_true',
                       help='Run optimization demo')
    parser.add_argument('--enhanced-demo', action='store_true',
                       help='Run enhanced optimization demo with predictions')
    parser.add_argument('--dashboard', action='store_true',
                       help='Launch Streamlit dashboard')
    parser.add_argument('--all', action='store_true',
                       help='Run complete pipeline (setup -> process -> demo)')
    parser.add_argument('--sync-data', action='store_true',
                       help='Run web sync for network + reference datasets')
    parser.add_argument('--sync-network-only', action='store_true',
                       help='Run web sync for network dataset only')
    parser.add_argument('--sync-reference-only', action='store_true',
                       help='Run reference dataset sync only')
    parser.add_argument('--refresh-status', action='store_true',
                       help='Print latest data refresh status from manifest')
    parser.add_argument('--source', type=str, default='',
                       help='Source node id or city name (e.g., mumbai)')
    parser.add_argument('--destination', type=str, default='',
                       help='Destination node id or city name (e.g., pune)')
    
    args = parser.parse_args()
    
    if not any([
        args.setup, args.process, args.demo, args.enhanced_demo, args.dashboard, args.all,
        args.sync_data, args.sync_network_only, args.sync_reference_only, args.refresh_status
    ]):
        parser.print_help()
        return
    
    # Load configuration
    config = load_config()
    
    # Setup
    if args.setup or args.all:
        setup_directories()

    if args.refresh_status:
        refresh_dir = _get_refresh_processed_dir(config)
        manifest = load_refresh_manifest(refresh_dir)
        summary = summarize_refresh_manifest(manifest)
        logger.info("Refresh status (%s):\n%s", refresh_dir, summary)

    if args.sync_data or args.sync_network_only or args.sync_reference_only:
        sync_network = bool(args.sync_data or args.sync_network_only)
        sync_reference = bool(args.sync_data or args.sync_reference_only)
        refresh_result = run_data_refresh(
            config=config,
            sync_network=sync_network,
            sync_reference=sync_reference,
        )
        if refresh_result.get("success"):
            logger.info("Data refresh completed successfully.")
            if refresh_result.get("manifest_path"):
                logger.info("Manifest: %s", refresh_result.get("manifest_path"))
            for warning in refresh_result.get("warnings", []):
                logger.warning("Refresh warning: %s", warning)
        else:
            for warning in refresh_result.get("warnings", []):
                logger.warning("Refresh warning: %s", warning)
            for error in refresh_result.get("errors", []):
                logger.error("Refresh error: %s", error)
            if not args.all:
                sys.exit(1)
    
    # Process OSM data
    if args.process or args.all:
        if not process_osm_data(config):
            logger.error("OSM data processing failed")
            if not args.all:
                sys.exit(1)
    
    # Run demo
    if args.demo or args.all:
        if not run_optimization_demo(config, args.source, args.destination):
            logger.error("Optimization demo failed")
            if not args.all:
                sys.exit(1)
    
    # Run enhanced demo
    if args.enhanced_demo:
        if not run_enhanced_demo(config, args.source, args.destination):
            logger.error("Enhanced optimization demo failed")
            sys.exit(1)
    
    # Launch dashboard
    if args.dashboard:
        launch_dashboard()
    
    logger.info("Operations completed successfully!")


if __name__ == "__main__":
    main()
