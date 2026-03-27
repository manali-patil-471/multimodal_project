import streamlit as st
import pandas as pd
import numpy as np
import networkx as nx
import sys
from pathlib import Path
import logging

# Add src to path
sys.path.append(str(Path(__file__).parent / 'src'))

# Import ACO components
from src.algorithms.aco_optimizer import ACOOptimizer, ACOConfig
from src.algorithms.enhanced_aco_optimizer import EnhancedACOOptimizer, EnhancedACOConfig
from src.models.graph_builder import MultiModalGraph
from src.utils.predictive_analytics import PredictiveAnalytics
from src.utils.event_simulator import EventSimulator

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Streamlit app
st.set_page_config(
    page_title="ACO-MORO Multi-Modal Route Optimization",
    page_icon="🐜",
    layout="wide"
)

st.title("🐜 ACO-MORO Multi-Modal Route Optimization")
st.markdown("### Ant Colony Optimization for Multi-Modal Transportation Networks")

# Sidebar for ACO parameters
st.sidebar.header("🐜 ACO Algorithm Parameters")

# ACO Configuration
num_ants = st.sidebar.slider("Number of Ants", min_value=10, max_value=100, value=50)
num_iterations = st.sidebar.slider("Number of Iterations", min_value=50, max_value=200, value=100)
alpha = st.sidebar.slider("Alpha (Pheromone Importance)", min_value=0.1, max_value=3.0, value=1.0)
beta = st.sidebar.slider("Beta (Heuristic Importance)", min_value=0.1, max_value=5.0, value=2.0)
rho = st.sidebar.slider("Rho (Evaporation Rate)", min_value=0.1, max_value=0.9, value=0.5)
q0 = st.sidebar.slider("Q0 (Exploration Rate)", min_value=0.0, max_value=1.0, value=0.7)

# Priority Selection
st.subheader("🎛️ Optimization Priority")

col1, col2, col3 = st.columns(3)

with col1:
    if st.button("⏱️ Time Priority", type="primary"):
        st.session_state['optimization_priority'] = 'time'
        st.rerun()

with col2:
    if st.button("💰 Cost Priority", type="primary"):
        st.session_state['optimization_priority'] = 'cost'
        st.rerun()

with col3:
    if st.button("🌱 CO₂ Priority", type="primary"):
        st.session_state['optimization_priority'] = 'co2'
        st.rerun()

# Display current priority
current_priority = st.session_state.get('optimization_priority', 'none')
if current_priority != 'none':
    priority_info = {
        'time': ('⏱️ Time Priority', 'Fastest route', 'blue'),
        'cost': ('💰 Cost Priority', 'Cheapest route', 'green'),
        'co2': ('🌱 CO₂ Priority', 'Most eco-friendly', 'darkgreen')
    }
    
    title, desc, color = priority_info[current_priority]
    st.markdown(f"### {title}")
    st.info(f"📍 **Current Mode**: {desc}")

# Enhanced features toggle
use_enhanced = st.sidebar.checkbox("🚀 Use Enhanced Features", value=False)

if use_enhanced:
    st.sidebar.subheader("🚀 Enhanced Parameters")
    traffic_weight = st.sidebar.slider("Traffic Weight", 0.0, 1.0, 0.3)
    weather_weight = st.sidebar.slider("Weather Weight", 0.0, 1.0, 0.2)
    event_weight = st.sidebar.slider("Event Weight", 0.0, 1.0, 0.3)
    risk_tolerance = st.sidebar.slider("Risk Tolerance", 0.0, 1.0, 0.5)

# Data source selection
st.subheader("📊 Data Source")

data_source = st.selectbox(
    "Select Data Source",
    ["Sample Data", "OSM Processed Data", "Custom CSV Data"],
    help="Choose the data source for route optimization"
)

# Load data based on selection
def load_data(source):
    """Load transportation data"""
    try:
        if source == "Sample Data":
            return create_sample_graph()
        elif source == "OSM Processed Data":
            return load_osm_data()
        elif source == "Custom CSV Data":
            return load_csv_data()
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        return None

def create_sample_graph():
    """Create sample multi-modal graph for demonstration"""
    graph = MultiModalGraph()
    
    # Add sample nodes (Western India cities)
    cities = {
        1: "Mumbai", 2: "Pune", 3: "Nashik", 4: "Ahmedabad", 
        5: "Surat", 6: "Vadodara", 7: "Indore", 8: "Bhopal"
    }
    
    for node_id, city_name in cities.items():
        graph.add_node(node_id, name=city_name)
    
    # Add sample edges with realistic multi-modal data
    edges = [
        # Road connections
        (1, 2, {'mode': 'road', 'time': 4.5, 'cost': 7500, 'co2': 18.0, 'distance': 150}),
        (1, 3, {'mode': 'road', 'time': 4.0, 'cost': 8500, 'co2': 21.6, 'distance': 180}),
        (1, 4, {'mode': 'road', 'time': 10.0, 'cost': 26500, 'co2': 63.6, 'distance': 530}),
        (2, 3, {'mode': 'road', 'time': 5.0, 'cost': 10000, 'co2': 24.0, 'distance': 200}),
        (4, 5, {'mode': 'road', 'time': 5.0, 'cost': 13000, 'co2': 31.2, 'distance': 260}),
        (4, 6, {'mode': 'road', 'time': 2.5, 'cost': 5500, 'co2': 13.2, 'distance': 110}),
        
        # Rail connections
        (1, 2, {'mode': 'rail', 'time': 4.0, 'cost': 12000, 'co2': 6.0, 'distance': 120}),
        (1, 3, {'mode': 'rail', 'time': 10.0, 'cost': 10200, 'co2': 6.8, 'distance': 170}),
        (1, 4, {'mode': 'rail', 'time': 8.0, 'cost': 15900, 'co2': 19.6, 'distance': 490}),
        (2, 3, {'mode': 'rail', 'time': 12.0, 'cost': 12000, 'co2': 8.0, 'distance': 200}),
        (4, 5, {'mode': 'rail', 'time': 4.0, 'cost': 7800, 'co2': 10.4, 'distance': 260}),
        (4, 6, {'mode': 'rail', 'time': 3.0, 'cost': 4400, 'co2': 4.4, 'distance': 110}),
    ]
    
    for from_node, to_node, attrs in edges:
        graph.add_edge(from_node, to_node, **attrs)
        graph.add_edge(to_node, from_node, **attrs)  # Add reverse direction
    
    return graph

def load_osm_data():
    """Load OSM processed data"""
    try:
        # Try to load processed OSM data
        nodes_df = pd.read_csv('data/processed/nodes.csv')
        roads_df = pd.read_csv('data/processed/roads.csv')
        rails_df = pd.read_csv('data/processed/rails.csv')
        
        graph = MultiModalGraph()
        
        # Add nodes
        for _, node in nodes_df.iterrows():
            graph.add_node(node['id'], name=node['name'], lat=node['lat'], lon=node['lon'])
        
        # Add road edges
        for _, edge in roads_df.iterrows():
            graph.add_edge(edge['from'], edge['to'], mode='road', 
                         time=edge['time'], cost=edge['cost'], co2=edge['co2'], 
                         distance=edge['distance'])
        
        # Add rail edges
        for _, edge in rails_df.iterrows():
            graph.add_edge(edge['from'], edge['to'], mode='rail',
                         time=edge['time'], cost=edge['cost'], co2=edge['co2'],
                         distance=edge['distance'])
        
        return graph
    except FileNotFoundError:
        st.warning("OSM data not found. Using sample data instead.")
        return create_sample_graph()

def load_csv_data():
    """Load custom CSV data"""
    try:
        routes_df = pd.read_csv('data/custom_routes.csv')
        graph = MultiModalGraph()
        
        # Add nodes from routes
        unique_nodes = set(routes_df['from'].unique()) | set(routes_df['to'].unique())
        for node_id in unique_nodes:
            graph.add_node(node_id, name=f"Node_{node_id}")
        
        # Add edges
        for _, edge in routes_df.iterrows():
            graph.add_edge(edge['from'], edge['to'], mode=edge['mode'],
                         time=edge['time'], cost=edge['cost'], co2=edge['co2'],
                         distance=edge['distance'])
        
        return graph
    except FileNotFoundError:
        st.warning("Custom CSV data not found. Using sample data instead.")
        return create_sample_graph()

# Load the graph
graph = load_data(data_source)

if graph is None:
    st.error("Failed to load data. Please check data files.")
    st.stop()

# Display graph information
st.subheader("📊 Network Information")
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("🏙️ Nodes", graph.graph.number_of_nodes())
with col2:
    st.metric("🛣️ Edges", graph.graph.number_of_edges())
with col3:
    st.metric("🚂 Transport Modes", len(set([d['mode'] for _, _, d in graph.graph.edges(data=True)])))

# Node selection
st.subheader("📍 Select Route")

if graph.graph.number_of_nodes() > 0:
    nodes = list(graph.graph.nodes())
    node_names = {node: graph.graph.nodes[node].get('name', str(node)) for node in nodes}
    
    col1, col2 = st.columns(2)
    with col1:
        source = st.selectbox("🛫 Source Node", options=nodes, format_func=lambda x: node_names[x])
    with col2:
        destination = st.selectbox("🛬 Destination Node", options=nodes, format_func=lambda x: node_names[x])
    
    # Run ACO optimization
    if st.button("🚀 Run ACO Optimization", type="primary"):
        if current_priority == 'none':
            st.error("⚠️ Please select optimization priority first!")
        else:
            try:
                with st.spinner("🐜 Running Ant Colony Optimization..."):
                    # Create ACO configuration
                    if use_enhanced:
                        config = EnhancedACOConfig(
                            num_ants=num_ants,
                            num_iterations=num_iterations,
                            alpha=alpha,
                            beta=beta,
                            rho=rho,
                            q0=q0,
                            traffic_weight=traffic_weight,
                            weather_weight=weather_weight,
                            event_weight=event_weight,
                            risk_tolerance=risk_tolerance
                        )
                        
                        # Initialize enhanced components
                        predictive_analytics = PredictiveAnalytics()
                        event_simulator = EventSimulator()
                        
                        # Create enhanced optimizer
                        optimizer = EnhancedACOOptimizer(
                            graph, config, predictive_analytics, event_simulator
                        )
                    else:
                        config = ACOConfig(
                            num_ants=num_ants,
                            num_iterations=num_iterations,
                            alpha=alpha,
                            beta=beta,
                            rho=rho,
                            q0=q0
                        )
                        
                        optimizer = ACOOptimizer(graph, config)
                    
                    # Set optimization weights based on priority
                    if current_priority == 'time':
                        optimizer.time_weight = 1.0
                        optimizer.cost_weight = 0.0
                        optimizer.co2_weight = 0.0
                    elif current_priority == 'cost':
                        optimizer.time_weight = 0.0
                        optimizer.cost_weight = 1.0
                        optimizer.co2_weight = 0.0
                    else:  # co2
                        optimizer.time_weight = 0.0
                        optimizer.cost_weight = 0.0
                        optimizer.co2_weight = 1.0
                    
                    # Run optimization
                    if use_enhanced:
                        results = optimizer.optimize_with_predictions(source, destination)
                    else:
                        results = optimizer.optimize(source, destination)
                    
                    # Display results
                    st.success("✅ ACO Optimization Complete!")
                    
                    # Best route
                    if results['best_route']:
                        st.subheader("🏆 Best Route Found")
                        
                        best_route = results['best_route']
                        col1, col2, col3 = st.columns(3)
                        
                        with col1:
                            st.metric("⏱️ Time", f"{best_route['time']:.2f} hrs")
                        with col2:
                            st.metric("💰 Cost", f"₹{best_route['cost']:.0f}")
                        with col3:
                            st.metric("🌱 CO₂", f"{best_route['co2']:.2f} kg")
                        
                        # Route details
                        st.subheader("🛤️ Route Details")
                        route_path = best_route['path']
                        path_names = [node_names[node] for node in route_path]
                        
                        st.write(" → ".join(path_names))
                        
                        # Route table
                        route_data = []
                        for i in range(len(route_path) - 1):
                            from_node = route_path[i]
                            to_node = route_path[i + 1]
                            edge_data = graph.graph.get_edge_data(from_node, to_node, 0)
                            
                            route_data.append({
                                'From': node_names[from_node],
                                'To': node_names[to_node],
                                'Mode': edge_data['mode'].title(),
                                'Distance (km)': edge_data['distance'],
                                'Time (hrs)': edge_data['time'],
                                'Cost (₹)': edge_data['cost'],
                                'CO₂ (kg)': edge_data['co2']
                            })
                        
                        route_df = pd.DataFrame(route_data)
                        st.dataframe(route_df, use_container_width=True)
                    
                    # Pareto front
                    if results['pareto_front']:
                        st.subheader("📊 Pareto Front Solutions")
                        
                        pareto_data = []
                        for i, route in enumerate(results['pareto_front']):
                            pareto_data.append({
                                'Solution': i + 1,
                                'Time (hrs)': route['time'],
                                'Cost (₹)': route['cost'],
                                'CO₂ (kg)': route['co2'],
                                'Path': " → ".join([node_names[node] for node in route['path']])
                            })
                        
                        pareto_df = pd.DataFrame(pareto_data)
                        st.dataframe(pareto_df, use_container_width=True)
                    
                    # Convergence plot
                    if 'convergence' in results:
                        st.subheader("📈 Convergence Plot")
                        convergence_data = results['convergence']
                        
                        fig, ax = plt.subplots()
                        ax.plot(convergence_data)
                        ax.set_xlabel('Iteration')
                        ax.set_ylabel('Best Fitness')
                        ax.set_title('ACO Convergence')
                        st.pyplot(fig)
                    
                    # Algorithm statistics
                    st.subheader("🐜 Algorithm Statistics")
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric("Iterations", num_iterations)
                    with col2:
                        st.metric("Ants", num_ants)
                    with col3:
                        st.metric("Solutions Found", len(results.get('pareto_front', [])))
                    
            except Exception as e:
                st.error(f"❌ Error during optimization: {str(e)}")
                logger.error(f"ACO optimization error: {str(e)}")

# Algorithm information
st.subheader("🐜 About ACO-MORO")

col1, col2 = st.columns(2)

with col1:
    st.markdown("""
    ### 🎯 **Algorithm Features:**
    
    **🐜 Ant Colony Optimization:**
    - Population-based metaheuristic
    - Pheromone trail communication
    - Probabilistic path selection
    - Adaptive exploration/exploitation
    
    **🚀 Multi-Modal Routing:**
    - Road and rail networks
    - Transfer penalties
    - Mode switching optimization
    """)

with col2:
    st.markdown("""
    ### 📊 **Optimization Objectives:**
    
    **⏱️ Time Minimization:**
    - Fastest route selection
    - Traffic consideration
    - Transfer time penalties
    
    **💰 Cost Minimization:**
    - Transport cost optimization
    - Transfer cost penalties
    - Mode-specific pricing
    
    **🌱 CO₂ Minimization:**
    - Environmental impact
    - Mode emission factors
    - Green route selection
    """)

# Configuration display
with st.expander("⚙️ Current Configuration"):
    st.json({
        'aco_config': {
            'num_ants': num_ants,
            'num_iterations': num_iterations,
            'alpha': alpha,
            'beta': beta,
            'rho': rho,
            'q0': q0
        },
        'priority': current_priority,
        'enhanced_features': use_enhanced,
        'data_source': data_source
    })
