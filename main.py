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

# Add src to path
sys.path.append(str(Path(__file__).parent / 'src'))

from src.models.graph_builder import MultiModalGraph
from src.algorithms.aco_optimizer import ACOOptimizer, ACOConfig
from src.algorithms.enhanced_aco_optimizer import EnhancedACOOptimizer, EnhancedACOConfig
from src.utils.predictive_analytics import PredictiveAnalytics
from src.utils.event_simulator import EventSimulator
from src.visualization.dashboard import RouteOptimizationDashboard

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
        
    except ImportError as e:
        logger.error(f"OSM processing dependencies are unavailable: {str(e)}")
        logger.error("Recreate the virtual environment with a Python version that matches the installed osmium wheel.")
        return False
    except Exception as e:
        logger.error(f"Error processing OSM data: {str(e)}")
        return False


def run_enhanced_demo(config):
    """Run a demonstration of the enhanced optimization system"""
    logger.info("Running enhanced optimization demo...")
    
    try:
        # Load processed data
        import pandas as pd
        from datetime import datetime
        
        nodes_df = pd.read_csv('data/processed/nodes.csv')
        road_edges_df = pd.read_csv('data/processed/roads.csv')
        rail_edges_df = pd.read_csv('data/processed/rails.csv')
        
        # Build graph
        graph = MultiModalGraph(config)
        graph.load_from_dataframes(nodes_df, road_edges_df, rail_edges_df)
        
        logger.info(f"Graph loaded: {graph.graph.number_of_nodes()} nodes, {graph.graph.number_of_edges()} edges")
        
        # Initialize enhanced components
        predictive_analytics = PredictiveAnalytics(config)
        event_simulator = EventSimulator(config)
        
        # Configure Enhanced ACO
        enhanced_config = EnhancedACOConfig(
            num_ants=30,
            num_iterations=50,
            time_weight=0.4,
            cost_weight=0.4,
            co2_weight=0.2,
            risk_tolerance=0.5,
            confidence_threshold=0.7
        )
        
        # Initialize enhanced optimizer
        optimizer = EnhancedACOOptimizer(graph, enhanced_config, predictive_analytics, event_simulator)
        
        # Select source and destination (first few nodes)
        nodes = list(graph.graph.nodes())[:10]
        if len(nodes) >= 2:
            source = nodes[0]
            destination = nodes[1]
            departure_time = datetime.now()
            
            logger.info(f"Optimizing enhanced route from node {source} to node {destination}")
            logger.info(f"Departure time: {departure_time}")
            
            # Run enhanced optimization
            routes = optimizer.optimize_with_predictions(source, destination, departure_time)
            
            # Display results
            logger.info(f"Found {len(routes)} enhanced optimal routes:")
            for i, route in enumerate(routes[:3]):
                logger.info(f"Route {i+1}:")
                logger.info(f"  Path: {route['path'][:5]}...")  # Show first 5 nodes
                logger.info(f"  Time: {route['time']:.2f} hours")
                logger.info(f"  Cost: ₹{route['cost']:.2f}")
                logger.info(f"  CO₂: {route['co2']:.2f} kg")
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


def run_optimization_demo(config):
    """Run a demonstration of the optimization system"""
    logger.info("Running optimization demo...")
    
    try:
        # Load processed data
        import pandas as pd
        
        nodes_df = pd.read_csv('data/processed/nodes.csv')
        road_edges_df = pd.read_csv('data/processed/roads.csv')
        rail_edges_df = pd.read_csv('data/processed/rails.csv')
        
        # Build graph
        graph = MultiModalGraph(config)
        graph.load_from_dataframes(nodes_df, road_edges_df, rail_edges_df)
        
        logger.info(f"Graph loaded: {graph.graph.number_of_nodes()} nodes, {graph.graph.number_of_edges()} edges")
        
        # Configure ACO
        aco_config = ACOConfig(
            num_ants=30,
            num_iterations=50,
            time_weight=0.4,
            cost_weight=0.4,
            co2_weight=0.2
        )
        
        # Initialize optimizer
        optimizer = ACOOptimizer(graph, aco_config)
        
        # Select source and destination (first few nodes)
        nodes = list(graph.graph.nodes())[:10]
        if len(nodes) >= 2:
            source = nodes[0]
            destination = nodes[1]
            
            logger.info(f"Optimizing route from node {source} to node {destination}")
            
            # Run optimization
            routes = optimizer.optimize(source, destination)
            
            # Display results
            logger.info(f"Found {len(routes)} optimal routes:")
            for i, route in enumerate(routes[:3]):
                logger.info(f"Route {i+1}:")
                logger.info(f"  Path: {route['path'][:5]}...")  # Show first 5 nodes
                logger.info(f"  Time: {route['time']:.2f} hours")
                logger.info(f"  Cost: ₹{route['cost']:.2f}")
                logger.info(f"  CO₂: {route['co2']:.2f} kg")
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
    
    args = parser.parse_args()
    
    if not any([args.setup, args.process, args.demo, args.enhanced_demo, args.dashboard, args.all]):
        parser.print_help()
        return
    
    # Load configuration
    config = load_config()
    
    # Setup
    if args.setup or args.all:
        setup_directories()
    
    # Process OSM data
    if args.process or args.all:
        if not process_osm_data(config):
            logger.error("OSM data processing failed")
            if not args.all:
                sys.exit(1)
    
    # Run demo
    if args.demo or args.all:
        if not run_optimization_demo(config):
            logger.error("Optimization demo failed")
            if not args.all:
                sys.exit(1)
    
    # Run enhanced demo
    if args.enhanced_demo:
        if not run_enhanced_demo(config):
            logger.error("Enhanced optimization demo failed")
            sys.exit(1)
    
    # Launch dashboard
    if args.dashboard:
        launch_dashboard()
    
    logger.info("Operations completed successfully!")


if __name__ == "__main__":
    main()
