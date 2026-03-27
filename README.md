# ACO-MORO: Ant Colony Optimization for Multi-Modal Route Optimization

## Project Overview

ACO-MORO is an academic decision-support system that optimizes multi-modal transportation routes across Western India using Ant Colony Optimization algorithms. The system integrates road and rail networks to find Pareto-optimal routes balancing time, cost, and carbon emissions.

## Features

- **Multi-Modal Network**: Unified graph model combining road and rail transport
- **ACO Optimization**: Advanced ant colony optimization for multi-objective routing
- **Transfer Penalties**: Realistic penalties for mode switching (road↔rail)
- **Dynamic Simulation**: Event-based disruption modeling
- **Interactive Dashboard**: Streamlit-based visualization and analysis
- **Carbon Reporting**: Environmental impact analysis

## Project Structure

```
multimodal_project/
├── src/
│   ├── models/          # Data models and graph structures
│   ├── algorithms/      # ACO and optimization algorithms
│   ├── utils/           # Utilities and helpers
│   └── visualization/   # Dashboard and visualization
├── data/                # Processed datasets
├── tests/               # Unit tests
├── docs/                # Documentation
├── config/              # Configuration files
└── western-zone-latest.osm.pbf  # OpenStreetMap data
```

## Installation

1. Create virtual environment:
```bash
python -m venv venv_mm
source venv_mm/bin/activate  # On Windows: venv_mm\Scripts\activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Running the Dashboard
```bash
streamlit run src/visualization/dashboard.py
```

### Running Optimization
```python
from src.algorithms.aco_optimizer import ACOOptimizer
from src.models.graph_builder import MultiModalGraph

# Build graph from OSM data
graph = MultiModalGraph()
graph.load_from_osm("western-zone-latest.osm.pbf")

# Run optimization
optimizer = ACOOptimizer(graph)
routes = optimizer.optimize(source="Mumbai", destination="Ahmedabad", 
                           weights={"time": 0.4, "cost": 0.4, "co2": 0.2})
```

## Academic Contribution

- Demonstrates multi-modal transportation modeling
- Shows multi-objective optimization using metaheuristics
- Introduces sustainability factors in route planning
- Simulates real-world logistics challenges

## Technology Stack

- **Backend**: Python, NetworkX, Pandas, NumPy
- **OSM Processing**: Osmium, Overpy
- **Optimization**: Custom ACO implementation
- **Visualization**: Streamlit, Folium, Plotly
- **Web**: FastAPI, Uvicorn

## Scope

Current: Western India corridor (Mumbai-Pune-Ahmedabad)
Transport Modes: Road + Rail
Data Source: OpenStreetMap

## Future Enhancements

- Real-time railway API integration
- AI-based demand forecasting
- GIS heatmap visualization
- Full-country scale deployment

## License

MIT License
