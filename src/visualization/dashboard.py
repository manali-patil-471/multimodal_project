"""
Streamlit Dashboard for Multi-Modal Route Optimization

Interactive web interface for visualizing and analyzing optimized routes,
comparing different solutions, and generating carbon emission reports.
"""

import streamlit as st
import pandas as pd
import numpy as np
import folium
from folium import plugins
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import yaml
import logging
from typing import Dict, List, Optional
import sys
import os

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from models.graph_builder import MultiModalGraph
from algorithms.aco_optimizer import ACOOptimizer, ACOConfig
from algorithms.enhanced_aco_optimizer import EnhancedACOOptimizer, EnhancedACOConfig
from utils.predictive_analytics import PredictiveAnalytics
from utils.event_simulator import EventSimulator

logger = logging.getLogger(__name__)

# Configure logging
logging.basicConfig(level=logging.INFO)


class RouteOptimizationDashboard:
    """Main dashboard class for route optimization visualization"""
    
    def __init__(self):
        self.config = self._load_config()
        self.graph = None
        self.optimizer = None
        self.enhanced_optimizer = None
        self.predictive_analytics = None
        self.event_simulator = None
        self.current_routes = []
        
        # Initialize enhanced components
        self._initialize_enhanced_components()
        
        # Streamlit page configuration
        st.set_page_config(
            page_title="ACO-MORO Dashboard",
            page_icon="🚛",
            layout="wide",
            initial_sidebar_state="expanded"
        )
    
    def _initialize_enhanced_components(self):
        """Initialize predictive analytics and event simulation components"""
        try:
            if self.config.get('predictive_analytics', {}).get('enabled', False):
                self.predictive_analytics = PredictiveAnalytics(self.config)
                logger.info("Predictive analytics initialized")
            
            if self.config.get('event_simulation', {}).get('enabled', False):
                self.event_simulator = EventSimulator(self.config)
                logger.info("Event simulator initialized")
                
        except Exception as e:
            logger.warning(f"Failed to initialize enhanced components: {e}")
    
    def _load_config(self) -> Dict:
        """Load configuration from YAML file"""
        try:
            with open('config/config.yaml', 'r') as f:
                return yaml.safe_load(f)
        except FileNotFoundError:
            st.error("Configuration file not found!")
            return {}
    
    def run(self):
        """Run the dashboard"""
        st.title("🚛 ACO-MORO: Multi-Modal Route Optimization")
        st.markdown("*Ant Colony Optimization for Sustainable Transportation*")
        
        # Sidebar
        self._render_sidebar()
        
        # Main content
        if st.session_state.get('graph_loaded', False):
            self._render_main_content()
        else:
            self._render_welcome_screen()
    
    def _render_sidebar(self):
        """Render sidebar with controls"""
        st.sidebar.title("🎛️ Controls")
        
        # Graph loading section
        st.sidebar.subheader("📊 Data Loading")
        
        if st.sidebar.button("Load Processed Data", type="primary"):
            self._load_processed_data()
        
        if st.sidebar.button("Process OSM Data"):
            self._process_osm_data()
        
        # Optimization parameters
        if st.session_state.get('graph_loaded', False):
            st.sidebar.subheader("🔧 Optimization Settings")
            
            # Enhanced features toggle
            use_enhanced = st.sidebar.checkbox("🧠 Use Enhanced Features", value=True)
            st.session_state['use_enhanced'] = use_enhanced
            
            # Source and destination selection
            self._render_location_selection()
            
            # Departure time selection
            if use_enhanced:
                self._render_departure_time_selection()
            
            # Weight configuration
            self._render_weight_configuration()
            
            # ACO parameters
            self._render_aco_parameters()
            
            # Enhanced parameters
            if use_enhanced:
                self._render_enhanced_parameters()
            
            # Run optimization button
            if st.sidebar.button("🚀 Run Optimization", type="primary"):
                self._run_optimization()
    
    def _render_location_selection(self):
        """Render source and destination selection"""
        if self.graph:
            nodes = list(self.graph.graph.nodes())
            if nodes:
                # Create node options with coordinates
                node_options = []
                for node_id in nodes[:100]:  # Limit to first 100 nodes
                    node_data = self.graph.graph.nodes[node_id]
                    name = node_data.get('name', f"Node {node_id}")
                    lat = node_data.get('lat', 0)
                    lon = node_data.get('lon', 0)
                    node_options.append(f"{node_id}: {name} ({lat:.2f}, {lon:.2f})")
                
                if node_options:
                    source_idx = st.sidebar.selectbox(
                        "📍 Source Location",
                        range(len(node_options)),
                        format_func=lambda x: node_options[x]
                    )
                    st.session_state['source_node'] = int(node_options[source_idx].split(':')[0])
                    
                    dest_idx = st.sidebar.selectbox(
                        "🎯 Destination",
                        range(len(node_options)),
                        format_func=lambda x: node_options[x],
                        index=min(1, len(node_options)-1)
                    )
                    st.session_state['dest_node'] = int(node_options[dest_idx].split(':')[0])
    
    def _render_departure_time_selection(self):
        """Render departure time selection for enhanced optimization"""
        from datetime import datetime, timedelta
        
        st.sidebar.subheader("⏰ Departure Time")
        
        # Time selection
        departure_time = st.sidebar.time_input(
            "Departure Time",
            value=datetime.now().time()
        )
        
        # Date selection
        departure_date = st.sidebar.date_input(
            "Departure Date",
            value=datetime.now().date()
        )
        
        # Combine into datetime
        departure_datetime = datetime.combine(departure_date, departure_time)
        st.session_state['departure_time'] = departure_datetime
        
        # Show time-based predictions
        if self.predictive_analytics:
            location_type = 'mumbai'  # Default
            congestion, speed = self.predictive_analytics.get_traffic_factor(
                location_type, departure_datetime
            )
            
            st.sidebar.info(f"🚦 Predicted traffic: {congestion:.1f}x congestion")
            st.sidebar.info(f"⚡ Speed reduction: {(1-speed)*100:.0f}%")
    
    def _render_enhanced_parameters(self):
        """Render enhanced optimization parameters"""
        st.sidebar.subheader("🧠 Enhanced Settings")
        
        # Risk tolerance
        risk_tolerance = st.sidebar.slider(
            "🎲 Risk Tolerance",
            min_value=0.0,
            max_value=1.0,
            value=st.session_state.get('risk_tolerance', 0.5),
            step=0.1,
            help="0 = Risk-averse, 1 = Risk-seeking"
        )
        st.session_state['risk_tolerance'] = risk_tolerance
        
        # Prediction confidence threshold
        confidence_threshold = st.sidebar.slider(
            "🎯 Confidence Threshold",
            min_value=0.5,
            max_value=1.0,
            value=st.session_state.get('confidence_threshold', 0.7),
            step=0.05,
            help="Minimum confidence for route predictions"
        )
        st.session_state['confidence_threshold'] = confidence_threshold
        
        # Event awareness
        event_aware = st.sidebar.checkbox(
            "🚨 Event-Aware Optimization",
            value=st.session_state.get('event_aware', True),
            help="Consider current events in route planning"
        )
        st.session_state['event_aware'] = event_aware
    
    def _render_weight_configuration(self):
        """Render optimization weight configuration"""
        st.sidebar.subheader("⚖️ Optimization Weights")
        
        col1, col2, col3 = st.sidebar.columns(3)
        
        with col1:
            time_weight = st.slider(
                "⏱️ Time",
                min_value=0.0,
                max_value=1.0,
                value=st.session_state.get('time_weight', 0.4),
                step=0.1
            )
        
        with col2:
            cost_weight = st.slider(
                "💰 Cost",
                min_value=0.0,
                max_value=1.0,
                value=st.session_state.get('cost_weight', 0.4),
                step=0.1
            )
        
        with col3:
            co2_weight = st.slider(
                "🌱 CO₂",
                min_value=0.0,
                max_value=1.0,
                value=st.session_state.get('co2_weight', 0.2),
                step=0.1
            )
        
        # Normalize weights
        total = time_weight + cost_weight + co2_weight
        if total > 0:
            st.session_state['time_weight'] = time_weight / total
            st.session_state['cost_weight'] = cost_weight / total
            st.session_state['co2_weight'] = co2_weight / total
    
    def _render_aco_parameters(self):
        """Render ACO algorithm parameters"""
        st.sidebar.subheader("🐜 ACO Parameters")
        
        st.session_state['num_ants'] = st.sidebar.slider(
            "Number of Ants",
            min_value=10,
            max_value=100,
            value=st.session_state.get('num_ants', 50)
        )
        
        st.session_state['num_iterations'] = st.sidebar.slider(
            "Iterations",
            min_value=10,
            max_value=200,
            value=st.session_state.get('num_iterations', 100)
        )
        
        st.session_state['alpha'] = st.sidebar.slider(
            "α (Pheromone)",
            min_value=0.1,
            max_value=5.0,
            value=st.session_state.get('alpha', 1.0),
            step=0.1
        )
        
        st.session_state['beta'] = st.sidebar.slider(
            "β (Heuristic)",
            min_value=0.1,
            max_value=5.0,
            value=st.session_state.get('beta', 2.0),
            step=0.1
        )
    
    def _render_welcome_screen(self):
        """Render welcome screen when no data is loaded"""
        st.markdown("""
        ## Welcome to ACO-MORO! 🚛🚂
        
        This dashboard helps you optimize multi-modal transportation routes using Ant Colony Optimization.
        
        ### Getting Started:
        
        1. **Load Data**: Use the sidebar to load processed transportation data or process OSM data
        2. **Configure Weights**: Set your optimization preferences (time, cost, CO₂)
        3. **Select Locations**: Choose source and destination
        4. **Run Optimization**: Click "Run Optimization" to find optimal routes
        5. **Analyze Results**: Compare routes and view detailed analytics
        
        ### Features:
        
        - 🗺️ **Interactive Maps**: Visualize routes on interactive maps
        - 📊 **Route Comparison**: Compare multiple optimization criteria
        - 🌱 **Carbon Analysis**: Track environmental impact
        - 📈 **Performance Metrics**: View optimization statistics
        
        Use the controls on the left to get started!
        """)
    
    def _render_main_content(self):
        """Render main content area"""
        if not self.current_routes:
            st.info("👆 Configure optimization settings and click 'Run Optimization' to get started")
            return
        
        # Create tabs for different views
        if st.session_state.get('use_enhanced', False):
            tab1, tab2, tab3, tab4, tab5 = st.tabs(["🗺️ Route Map", "📊 Comparison", "🌱 Carbon Report", "📈 Analytics", "🧠 Predictive Insights"])
        else:
            tab1, tab2, tab3, tab4 = st.tabs(["🗺️ Route Map", "📊 Comparison", "🌱 Carbon Report", "📈 Analytics"])
        
        with tab1:
            self._render_route_map()
        
        with tab2:
            self._render_route_comparison()
        
        with tab3:
            self._render_carbon_report()
        
        with tab4:
            self._render_analytics()
        
        if st.session_state.get('use_enhanced', False):
            with tab5:
                self._render_predictive_insights()
    
    def _render_route_map(self):
        """Render interactive route map"""
        st.subheader("🗺️ Optimized Routes")
        
        if not self.current_routes:
            st.warning("No routes to display")
            return
        
        # Create base map
        center_lat = 20.0  # Center of Western India
        center_lon = 75.0
        m = folium.Map(location=[center_lat, center_lon], zoom_start=6)
        
        # Color scheme for different routes
        colors = ['blue', 'red', 'green', 'purple', 'orange', 'darkred', 'lightred', 
                 'beige', 'darkblue', 'darkgreen']
        
        # Add routes to map
        for i, route in enumerate(self.current_routes[:5]):  # Show top 5 routes
            color = colors[i % len(colors)]
            self._add_route_to_map(m, route, color, f"Route {i+1}")
        
        # Display map
        folium_static(m)
        
        # Route selection details
        selected_route = st.selectbox(
            "Select route for details:",
            options=range(len(self.current_routes)),
            format_func=lambda x: f"Route {x+1} (Fitness: {self.current_routes[x]['fitness']:.4f})"
        )
        
        if selected_route < len(self.current_routes):
            self._display_route_details(self.current_routes[selected_route])
    
    def _add_route_to_map(self, m: folium.Map, route: Dict, color: str, name: str):
        """Add a route to the folium map"""
        path = route['path']
        
        if len(path) < 2:
            return
        
        # Get coordinates for the path
        coordinates = []
        for node_id in path:
            node_data = self.graph.graph.nodes[node_id]
            lat = node_data.get('lat', 0)
            lon = node_data.get('lon', 0)
            if lat != 0 and lon != 0:
                coordinates.append([lat, lon])
        
        if len(coordinates) >= 2:
            # Add route line
            folium.PolyLine(
                coordinates,
                color=color,
                weight=4,
                opacity=0.8,
                popup=f"{name}<br>Time: {route['time']:.2f}h<br>Cost: ₹{route['cost']:.2f}<br>CO₂: {route['co2']:.2f}kg"
            ).add_to(m)
            
            # Add markers for start and end
            if coordinates:
                folium.Marker(
                    coordinates[0],
                    popup=f"Start: {name}",
                    icon=folium.Icon(color='green', icon='play')
                ).add_to(m)
                
                folium.Marker(
                    coordinates[-1],
                    popup=f"End: {name}",
                    icon=folium.Icon(color='red', icon='stop')
                ).add_to(m)
    
    def _display_route_details(self, route: Dict):
        """Display detailed information about a route"""
        st.subheader(f"Route Details")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("⏱️ Time", f"{route['time']:.2f} hours")
        
        with col2:
            st.metric("💰 Cost", f"₹{route['cost']:.2f}")
        
        with col3:
            st.metric("🌱 CO₂", f"{route['co2']:.2f} kg")
        
        with col4:
            st.metric("🔄 Transfers", route['transfers'])
        
        # Path information
        with st.expander("📍 Detailed Path"):
            st.write(f"Path: {' → '.join(map(str, route['path']))}")
            
            # Get detailed route segments
            if self.optimizer:
                details = self.optimizer.get_route_details(route['path'])
                if details.get('segments'):
                    segments_df = pd.DataFrame(details['segments'])
                    st.dataframe(segments_df, use_container_width=True)
    
    def _render_route_comparison(self):
        """Render route comparison charts"""
        st.subheader("📊 Route Comparison")
        
        if not self.current_routes:
            st.warning("No routes to compare")
            return
        
        # Create comparison data
        comparison_data = []
        for i, route in enumerate(self.current_routes):
            comparison_data.append({
                'Route': f'Route {i+1}',
                'Time (hours)': route['time'],
                'Cost (₹)': route['cost'],
                'CO₂ (kg)': route['co2'],
                'Transfers': route['transfers'],
                'Fitness': route['fitness']
            })
        
        df = pd.DataFrame(comparison_data)
        
        # Multi-metric comparison
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Time Comparison', 'Cost Comparison', 
                          'CO₂ Emissions', 'Fitness Scores'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # Time comparison
        fig.add_trace(
            go.Bar(x=df['Route'], y=df['Time (hours)'], name='Time', marker_color='blue'),
            row=1, col=1
        )
        
        # Cost comparison
        fig.add_trace(
            go.Bar(x=df['Route'], y=df['Cost (₹)'], name='Cost', marker_color='green'),
            row=1, col=2
        )
        
        # CO2 comparison
        fig.add_trace(
            go.Bar(x=df['Route'], y=df['CO₂ (kg)'], name='CO₂', marker_color='orange'),
            row=2, col=1
        )
        
        # Fitness comparison
        fig.add_trace(
            go.Bar(x=df['Route'], y=df['Fitness'], name='Fitness', marker_color='red'),
            row=2, col=2
        )
        
        fig.update_layout(height=600, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
        
        # Detailed comparison table
        st.subheader("📋 Detailed Comparison")
        st.dataframe(df, use_container_width=True)
    
    def _render_carbon_report(self):
        """Render carbon emission analysis"""
        st.subheader("🌱 Carbon Emission Report")
        
        if not self.current_routes:
            st.warning("No routes to analyze")
            return
        
        # Carbon analysis
        best_route = self.current_routes[0]
        worst_co2_route = max(self.current_routes, key=lambda x: x['co2'])
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric("🏆 Best CO₂ Route", f"{best_route['co2']:.2f} kg")
            st.metric("💰 Cost", f"₹{best_route['cost']:.2f}")
            st.metric("⏱️ Time", f"{best_route['time']:.2f} hours")
        
        with col2:
            st.metric("📈 CO₂ Savings", 
                     f"{worst_co2_route['co2'] - best_route['co2']:.2f} kg",
                     delta=f"{((worst_co2_route['co2'] - best_route['co2']) / worst_co2_route['co2'] * 100):.1f}%")
            st.metric("🌍 Equivalent Trees", f"{(worst_co2_route['co2'] - best_route['co2']) / 21:.1f}")
        
        # CO2 comparison chart
        co2_data = [(f"Route {i+1}", route['co2']) for i, route in enumerate(self.current_routes)]
        co2_df = pd.DataFrame(co2_data, columns=['Route', 'CO₂ (kg)'])
        
        fig = px.bar(co2_df, x='Route', y='CO₂ (kg)', 
                    title='CO₂ Emissions by Route',
                    color='CO₂ (kg)',
                    color_continuous_scale='RdYlGn_r')
        st.plotly_chart(fig, use_container_width=True)
        
        # Environmental impact summary
        st.subheader("🌍 Environmental Impact Summary")
        
        total_co2_saved = worst_co2_route['co2'] - best_route['co2']
        
        st.markdown(f"""
        **Carbon Savings Analysis:**
        
        - **CO₂ Reduction**: {total_co2_saved:.2f} kg compared to least efficient route
        - **Equivalent to**: {total_co2_saved / 21:.1f} trees planted for a year
        - **Car Miles Saved**: {total_co2_saved / 0.404:.1f} miles not driven
        - **Environmental Impact**: {'Significant' if total_co2_saved > 100 else 'Moderate' if total_co2_saved > 50 else 'Minor'}
        
        **Recommendation**: Route 1 provides the best balance of efficiency and environmental sustainability.
        """)
    
    def _render_analytics(self):
        """Render optimization analytics"""
        st.subheader("📈 Optimization Analytics")
        
        if not self.current_routes:
            st.warning("No optimization data to display")
            return
        
        # Performance metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("🐜 Routes Found", len(self.current_routes))
        
        with col2:
            st.metric("🏆 Best Fitness", f"{self.current_routes[0]['fitness']:.4f}")
        
        with col3:
            avg_time = np.mean([r['time'] for r in self.current_routes])
            st.metric("⏱️ Avg Time", f"{avg_time:.2f}h")
        
        with col4:
            avg_cost = np.mean([r['cost'] for r in self.current_routes])
            st.metric("💰 Avg Cost", f"₹{avg_cost:.2f}")
        
        # Optimization convergence (if available)
        if hasattr(self.optimizer, 'convergence_data'):
            st.subheader("📊 Optimization Convergence")
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=list(range(len(self.optimizer.convergence_data))),
                y=self.optimizer.convergence_data,
                mode='lines',
                name='Best Fitness',
                line=dict(color='blue', width=2)
            ))
            
            fig.update_layout(
                title='ACO Convergence',
                xaxis_title='Iteration',
                yaxis_title='Fitness Score'
            )
            
            st.plotly_chart(fig, use_container_width=True)
        
        # Route diversity analysis
        st.subheader("🔍 Route Diversity Analysis")
        
        # Calculate route similarities
        similarities = []
        for i, route1 in enumerate(self.current_routes):
            for j, route2 in enumerate(self.current_routes[i+1:], i+1):
                # Simple similarity based on common nodes
                common_nodes = len(set(route1['path']) & set(route2['path']))
                total_nodes = len(set(route1['path']) | set(route2['path']))
                similarity = common_nodes / total_nodes if total_nodes > 0 else 0
                similarities.append(similarity)
        
        if similarities:
            avg_similarity = np.mean(similarities)
            st.metric("🔗 Route Diversity", f"{(1-avg_similarity)*100:.1f}%")
        
        # Multi-objective analysis
        st.subheader("⚖️ Multi-Objective Analysis")
        
        # Create radar chart for objectives
        categories = ['Time', 'Cost', 'CO₂', 'Transfers']
        
        fig = go.Figure()
        
        for i, route in enumerate(self.current_routes[:3]):  # Top 3 routes
            # Normalize values for radar chart
            max_time = max(r['time'] for r in self.current_routes)
            max_cost = max(r['cost'] for r in self.current_routes)
            max_co2 = max(r['co2'] for r in self.current_routes)
            max_transfers = max(r['transfers'] for r in self.current_routes)
            
            values = [
                1 - (route['time'] / max_time),  # Lower is better
                1 - (route['cost'] / max_cost),  # Lower is better
                1 - (route['co2'] / max_co2),    # Lower is better
                1 - (route['transfers'] / max_transfers)  # Lower is better
            ]
            
            fig.add_trace(go.Scatterpolar(
                r=values + [values[0]],  # Close the radar chart
                theta=categories + [categories[0]],
                fill='toself',
                name=f'Route {i+1}'
            ))
        
        fig.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, 1]
                )),
            showlegend=True,
            title="Multi-Objective Performance"
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    def _load_processed_data(self):
        """Load processed transportation data"""
        try:
            # Load processed data files
            nodes_df = pd.read_csv('data/processed/nodes.csv')
            road_edges_df = pd.read_csv('data/processed/roads.csv')
            rail_edges_df = pd.read_csv('data/processed/rails.csv')
            
            # Build graph
            self.graph = MultiModalGraph(self.config)
            self.graph.load_from_dataframes(nodes_df, road_edges_df, rail_edges_df)
            
            st.session_state['graph_loaded'] = True
            st.success(f"✅ Graph loaded successfully!")
            st.info(f"📊 Graph has {self.graph.graph.number_of_nodes()} nodes and {self.graph.graph.number_of_edges()} edges")
            
        except FileNotFoundError:
            st.error("❌ Processed data files not found. Please process OSM data first.")
        except Exception as e:
            st.error(f"❌ Error loading data: {str(e)}")
    
    def _process_osm_data(self):
        """Process OSM data"""
        try:
            from utils.osm_parser import OSMParser

            with st.spinner("Processing OSM data... This may take several minutes."):
                # Initialize OSM parser
                parser = OSMParser(self.config)
                
                # Parse OSM file
                osm_file = self.config['data']['osm_file']
                nodes_df, roads_df, rails_df = parser.parse_osm_file(osm_file)
                
                # Filter by bounding box
                bbox = self.config['graph']['bbox']
                nodes_df = parser.filter_by_bbox(nodes_df, bbox)
                
                # Calculate edge properties
                road_edges = parser.calculate_edge_properties(roads_df, nodes_df)
                rail_edges = parser.calculate_edge_properties(rails_df, nodes_df)
                
                # Save processed data
                parser.save_processed_data(nodes_df, road_edges, rail_edges, 'data/processed')
                
                st.success("✅ OSM data processed successfully!")
                st.info("📊 Please click 'Load Processed Data' to continue.")
                
        except ImportError as e:
            st.error(f"❌ OSM processing dependencies are unavailable: {str(e)}")
            st.info("Use preprocessed CSV data or recreate the virtual environment with a Python version that matches osmium.")
        except Exception as e:
            st.error(f"❌ Error processing OSM data: {str(e)}")
    
    def _run_optimization(self):
        """Run route optimization"""
        if not self.graph:
            st.error("❌ Please load data first!")
            return
        
        if 'source_node' not in st.session_state or 'dest_node' not in st.session_state:
            st.error("❌ Please select source and destination!")
            return
        
        try:
            use_enhanced = st.session_state.get('use_enhanced', False)
            
            if use_enhanced:
                with st.spinner("🧠 Running Enhanced ACO optimization with predictive analytics..."):
                    # Configure Enhanced ACO
                    config = EnhancedACOConfig(
                        num_ants=st.session_state.get('num_ants', 50),
                        num_iterations=st.session_state.get('num_iterations', 100),
                        alpha=st.session_state.get('alpha', 1.0),
                        beta=st.session_state.get('beta', 2.0),
                        time_weight=st.session_state.get('time_weight', 0.4),
                        cost_weight=st.session_state.get('cost_weight', 0.4),
                        co2_weight=st.session_state.get('co2_weight', 0.2),
                        risk_tolerance=st.session_state.get('risk_tolerance', 0.5),
                        confidence_threshold=st.session_state.get('confidence_threshold', 0.7)
                    )
                    
                    # Initialize enhanced optimizer
                    self.enhanced_optimizer = EnhancedACOOptimizer(
                        self.graph, config, 
                        self.predictive_analytics, 
                        self.event_simulator
                    )
                    
                    from datetime import datetime
                    
                    # Get departure time
                    departure_time = st.session_state.get('departure_time', datetime.now())
                    
                    # Run enhanced optimization
                    source = st.session_state['source_node']
                    destination = st.session_state['dest_node']
                    
                    self.current_routes = self.enhanced_optimizer.optimize_with_predictions(
                        source, destination, departure_time
                    )
                    
                    st.success(f"✅ Enhanced optimization complete! Found {len(self.current_routes)} routes.")
                    
                    # Display summary
                    if self.current_routes:
                        best = self.current_routes[0]
                        st.info(f"🏆 Best route: {best['time']:.2f}h, ₹{best['cost']:.2f}, {best['co2']:.2f}kg CO₂")
                        if 'confidence_score' in best:
                            st.info(f"🎯 Confidence: {best['confidence_score']:.1%}")
                        if 'risk_assessment' in best:
                            st.info(f"🎲 Risk: {best['risk_assessment']['overall_risk']}")
            else:
                with st.spinner("🐜 Running standard ACO optimization..."):
                    # Configure standard ACO
                    config = ACOConfig(
                        num_ants=st.session_state.get('num_ants', 50),
                        num_iterations=st.session_state.get('num_iterations', 100),
                        alpha=st.session_state.get('alpha', 1.0),
                        beta=st.session_state.get('beta', 2.0),
                        time_weight=st.session_state.get('time_weight', 0.4),
                        cost_weight=st.session_state.get('cost_weight', 0.4),
                        co2_weight=st.session_state.get('co2_weight', 0.2)
                    )
                    
                    # Initialize standard optimizer
                    self.optimizer = ACOOptimizer(self.graph, config)
                    
                    # Run standard optimization
                    source = st.session_state['source_node']
                    destination = st.session_state['dest_node']
                    
                    self.current_routes = self.optimizer.optimize(source, destination)
                    
                    st.success(f"✅ Optimization complete! Found {len(self.current_routes)} routes.")
                    
                    # Display summary
                    if self.current_routes:
                        best = self.current_routes[0]
                        st.info(f"🏆 Best route: {best['time']:.2f}h, ₹{best['cost']:.2f}, {best['co2']:.2f}kg CO₂")
                
        except Exception as e:
            st.error(f"❌ Optimization failed: {str(e)}")
    
    def _render_predictive_insights(self):
        """Render predictive analytics insights"""
        st.subheader("🧠 Predictive Analytics Insights")
        
        if not self.current_routes:
            st.warning("No routes to analyze")
            return
        
        if not st.session_state.get('use_enhanced', False):
            st.info("Enable enhanced features to see predictive insights")
            return
        
        # Route confidence analysis
        if self.current_routes and 'confidence_score' in self.current_routes[0]:
            st.subheader("🎯 Route Confidence Analysis")
            
            confidence_data = []
            for i, route in enumerate(self.current_routes):
                confidence_data.append({
                    'Route': f'Route {i+1}',
                    'Confidence': route.get('confidence_score', 0.8),
                    'Fitness': route['fitness'],
                    'Time': route['time'],
                    'Cost': route['cost']
                })
            
            df_confidence = pd.DataFrame(confidence_data)
            
            # Confidence vs Fitness scatter
            fig = px.scatter(df_confidence, x='Confidence', y='Fitness', 
                           color='Route', size='Time',
                           title='Route Confidence vs Fitness',
                           hover_data=['Cost'])
            st.plotly_chart(fig, use_container_width=True)
        
        # Risk assessment
        if self.current_routes and 'risk_assessment' in self.current_routes[0]:
            st.subheader("🎲 Risk Assessment")
            
            risk_data = []
            for i, route in enumerate(self.current_routes[:5]):  # Top 5 routes
                risk_assessment = route.get('risk_assessment', {})
                risk_data.append({
                    'Route': f'Route {i+1}',
                    'Risk Score': risk_assessment.get('risk_score', 0.5),
                    'Overall Risk': risk_assessment.get('overall_risk', 'medium'),
                    'Time': route['time'],
                    'Cost': route['cost']
                })
            
            df_risk = pd.DataFrame(risk_data)
            
            # Risk distribution
            fig = px.bar(df_risk, x='Route', y='Risk Score', 
                        color='Overall Risk',
                        title='Route Risk Assessment')
            st.plotly_chart(fig, use_container_width=True)
            
            # Risk warnings
            for i, route in enumerate(self.current_routes[:3]):
                risk_assessment = route.get('risk_assessment', {})
                warnings = risk_assessment.get('warnings', [])
                if warnings:
                    st.warning(f"⚠️ Route {i+1} warnings: {', '.join(warnings)}")
        
        # Traffic predictions
        if self.predictive_analytics:
            st.subheader("🚦 Traffic Predictions")
            
            from datetime import datetime, timedelta
            
            # Generate 24-hour traffic forecast
            hours = list(range(24))
            traffic_factors = []
            
            departure_time = st.session_state.get('departure_time', datetime.now())
            location_type = 'mumbai'  # Default
            
            for hour in hours:
                test_time = departure_time.replace(hour=hour)
                congestion, speed = self.predictive_analytics.get_traffic_factor(location_type, test_time)
                traffic_factors.append({
                    'Hour': hour,
                    'Congestion Factor': congestion,
                    'Speed Reduction': (1 - speed) * 100
                })
            
            df_traffic = pd.DataFrame(traffic_factors)
            
            # Traffic pattern chart
            fig = make_subplots(
                rows=2, cols=1,
                subplot_titles=('Traffic Congestion Factor', 'Speed Reduction (%)'),
                vertical_spacing=0.1
            )
            
            fig.add_trace(
                go.Scatter(x=df_traffic['Hour'], y=df_traffic['Congestion Factor'],
                          mode='lines+markers', name='Congestion'),
                row=1, col=1
            )
            
            fig.add_trace(
                go.Scatter(x=df_traffic['Hour'], y=df_traffic['Speed Reduction'],
                          mode='lines+markers', name='Speed Reduction'),
                row=2, col=1
            )
            
            fig.update_layout(height=400, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        
        # Event simulation insights
        if self.event_simulator:
            st.subheader("🚨 Active Events")
            
            current_time = datetime.now()
            active_events = self.event_simulator.get_active_events(current_time)
            
            if active_events:
                event_data = []
                for event in active_events[:10]:  # Show top 10
                    event_data.append({
                        'Event Type': event.event_type.value,
                        'Location': event.location,
                        'Severity': event.severity.value,
                        'Duration (h)': event.duration_hours,
                        'Remaining (h)': event.get_remaining_duration(current_time)
                    })
                
                df_events = pd.DataFrame(event_data)
                st.dataframe(df_events, use_container_width=True)
                
                # Event impact chart
                event_counts = df_events['Event Type'].value_counts()
                fig = px.pie(values=event_counts.values, names=event_counts.index,
                            title='Active Events Distribution')
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("✅ No active events at the moment")
        
        # Fuel price trends
        if self.predictive_analytics:
            st.subheader("⛽ Fuel Price Analysis")
            
            # Current prices
            locations = ['mumbai', 'pune', 'ahmedabad']
            fuel_data = []
            
            for location in locations:
                petrol_price = self.predictive_analytics.get_fuel_price(location, 'petrol')
                diesel_price = self.predictive_analytics.get_fuel_price(location, 'diesel')
                
                fuel_data.append({
                    'Location': location.title(),
                    'Petrol (₹/L)': petrol_price,
                    'Diesel (₹/L)': diesel_price
                })
            
            df_fuel = pd.DataFrame(fuel_data)
            
            # Fuel price comparison
            fig = px.bar(df_fuel, x='Location', y=['Petrol (₹/L)', 'Diesel (₹/L)'],
                        title='Current Fuel Prices',
                        barmode='group')
            st.plotly_chart(fig, use_container_width=True)
            
            # Price trend simulation (last 7 days)
            dates = [datetime.now() - timedelta(days=i) for i in range(7, 0, -1)]
            price_history = []
            
            for date in dates:
                # Simulate historical prices
                base_price = 100
                variation = np.sin(date.toordinal() * 0.1) * 5 + np.random.normal(0, 2)
                price_history.append({
                    'Date': date.date(),
                    'Price': base_price + variation
                })
            
            df_history = pd.DataFrame(price_history)
            
            fig = px.line(df_history, x='Date', y='Price',
                         title='Simulated Fuel Price Trend (7 days)')
            st.plotly_chart(fig, use_container_width=True)


def folium_static(m, width=700, height=500):
    """Display folium map in streamlit"""
    from streamlit.components.v1 import html
    html(m._repr_html_(), width=width, height=height)


def main():
    """Main function to run the dashboard"""
    dashboard = RouteOptimizationDashboard()
    dashboard.run()


if __name__ == "__main__":
    main()
