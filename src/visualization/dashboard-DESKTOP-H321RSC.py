"""
Streamlit Dashboard for Multi-Modal Route Optimization

Interactive web interface for visualizing and analyzing optimized routes,
comparing different solutions, and generating environmental impact reports.
"""

import streamlit as st
import pandas as pd
import numpy as np
import folium
from folium import plugins
import plotly.express as px
import plotly.graph_objects as go
import networkx as nx
from plotly.subplots import make_subplots
import yaml
import logging
import heapq
import re
import traceback
from datetime import datetime
from typing import Dict, List, Optional, Tuple
import sys
from pathlib import Path

try:
    from scipy.spatial import cKDTree
except Exception:  # pragma: no cover
    cKDTree = None

# Ensure project root is available so imports via `src.*` work in all entry points.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.graph_builder import MultiModalGraph
from src.algorithms.aco_optimizer import ACOOptimizer, ACOConfig
from src.utils.osm_parser import OSMParser
from src.data_pipeline.refresh import run_data_refresh
from src.data_pipeline.manifest import load_refresh_manifest

logger = logging.getLogger(__name__)

# Configure logging
logging.basicConfig(level=logging.INFO)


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
    'latur': (18.4088, 76.5604),
}

CITY_ALIASES = {
    'bombay': 'mumbai',
    'baroda': 'vadodara',
    'laturcity': 'latur',
}

PLACE_SHP_CANDIDATES = [
    PROJECT_ROOT / "data/raw/transport_gis/western_zone/gis_osm_places_free_1.shp",
    PROJECT_ROOT / "data/raw/western-zone-260217-free.shp/gis_osm_places_free_1.shp",
]
GENERATED_CITIES_CSV = PROJECT_ROOT / "data/generate_data/cities_with_lat_lon.csv"


@st.cache_data(show_spinner=False)
def _load_dynamic_city_coordinates() -> Dict[str, Tuple[float, float]]:
    """
    Load city/town coordinates from OSM places shapefile.
    Falls back to empty dict if geopandas/shapefile is unavailable.
    """
    shp_path = next((p for p in PLACE_SHP_CANDIDATES if p.exists()), None)
    if shp_path is None:
        return {}

    try:
        import geopandas as gpd
    except Exception as exc:
        logger.warning("geopandas is unavailable; dynamic city list disabled: %s", exc)
        return {}

    try:
        gdf = gpd.read_file(str(shp_path))
    except Exception as exc:
        logger.warning("Failed to read places shapefile %s: %s", shp_path, exc)
        return {}

    required_cols = {'name', 'fclass', 'geometry'}
    if not required_cols.issubset(set(gdf.columns)):
        return {}

    allowed_classes = {'city', 'town'}
    cities: Dict[str, Tuple[float, float]] = {}

    for row in gdf.itertuples(index=False):
        name = str(getattr(row, 'name', '')).strip()
        fclass = str(getattr(row, 'fclass', '')).strip().lower()
        geom = getattr(row, 'geometry', None)

        if not name or fclass not in allowed_classes or geom is None:
            continue

        try:
            if hasattr(geom, 'y') and hasattr(geom, 'x'):
                lat = float(geom.y)
                lon = float(geom.x)
            else:
                center = geom.centroid
                lat = float(center.y)
                lon = float(center.x)
        except Exception:
            continue

        key = name.lower()
        if key not in cities:
            cities[key] = (lat, lon)

    return cities


@st.cache_data(show_spinner=False)
def _load_generated_city_coordinates(csv_signature: str = "") -> Dict[str, Tuple[float, float]]:
    """Load city coordinates from generated dataset when available."""
    _ = csv_signature  # cache key input
    if not GENERATED_CITIES_CSV.exists():
        return {}
    try:
        df = pd.read_csv(GENERATED_CITIES_CSV)
    except Exception as exc:
        logger.warning("Failed to read generated city coordinates %s: %s", GENERATED_CITIES_CSV, exc)
        return {}

    city_col = 'city' if 'city' in df.columns else None
    lat_col = 'latitude' if 'latitude' in df.columns else ('lat' if 'lat' in df.columns else None)
    lon_col = 'longitude' if 'longitude' in df.columns else ('lon' if 'lon' in df.columns else None)
    if not city_col or not lat_col or not lon_col:
        return {}

    lookup: Dict[str, Tuple[float, float]] = {}
    for row in df.itertuples(index=False):
        city_name = str(getattr(row, city_col, '')).strip().lower()
        if not city_name:
            continue
        try:
            lat = float(getattr(row, lat_col))
            lon = float(getattr(row, lon_col))
        except Exception:
            continue
        if city_name not in lookup:
            lookup[city_name] = (lat, lon)
    return lookup



def _resolve_processed_dir(config: Dict) -> Path:
    """Resolve processed data directory from config."""
    data_cfg = config.get('data', {}) if isinstance(config, dict) else {}
    processed_dir = data_cfg.get('processed_data_dir', 'data/processed')
    path = Path(processed_dir)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def _resolve_refresh_processed_dir(config: Dict) -> Path:
    """Resolve processed directory used by refresh pipeline."""
    refresh_cfg = config.get('data_refresh', {}) if isinstance(config, dict) else {}
    processed_dir = refresh_cfg.get('processed_dir')
    if not processed_dir:
        return _resolve_processed_dir(config)
    path = Path(processed_dir)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def _select_usecols(csv_path: Path, preferred_cols: List[str]) -> List[str]:
    """Read only required columns to reduce CSV load time and memory."""
    header = pd.read_csv(csv_path, nrows=0)
    available = set(header.columns)
    return [col for col in preferred_cols if col in available]


def _processed_files_signature(processed_dir: Path) -> str:
    """Build a lightweight signature so cache invalidates when CSV files change."""
    files = [
        processed_dir / 'nodes.csv',
        processed_dir / 'roads.csv',
        processed_dir / 'rails.csv',
        processed_dir / 'intermodal_terminals.csv',
        PROJECT_ROOT / 'data/generate_data/cities_with_lat_lon.csv',
        PROJECT_ROOT / 'data/generate_data/rail_terminals.csv',
        PROJECT_ROOT / 'data/generate_data/rail_edges.csv',
        PROJECT_ROOT / 'data/generate_data/city_terminal_mapping.csv',
    ]
    signature_parts = []
    for file_path in files:
        if file_path.exists():
            stat = file_path.stat()
            signature_parts.append(f"{file_path.name}:{int(stat.st_mtime)}:{stat.st_size}")
        else:
            signature_parts.append(f"{file_path.name}:missing")
    return '|'.join(signature_parts)


def _read_csv_memory_safe(csv_path: Path, usecols: List[str], dtype_map: Optional[Dict[str, str]] = None) -> pd.DataFrame:
    """
    Read large CSVs with memory-safe defaults.
    Falls back to Python engine if C parser runs out of memory.
    """
    dtypes = {k: v for k, v in (dtype_map or {}).items() if k in usecols}
    try:
        return pd.read_csv(csv_path, usecols=usecols, dtype=dtypes, low_memory=True)
    except pd.errors.ParserError as err:
        err_text = str(err).lower()
        if 'out of memory' in err_text:
            logger.warning(
                "C parser ran out of memory while reading %s; retrying with python engine.",
                csv_path
            )
            return pd.read_csv(
                csv_path,
                usecols=usecols,
                dtype=dtypes,
                engine='python',
                on_bad_lines='skip'
            )
        raise


def _load_processed_dataframes_cached(processed_dir: str, data_signature: str):
    """Load processed CSVs with reduced columns and cache in Streamlit."""
    base = Path(processed_dir)

    nodes_path = base / 'nodes.csv'
    roads_path = base / 'roads.csv'
    rails_path = base / 'rails.csv'
    terminals_path = base / 'intermodal_terminals.csv'

    if not nodes_path.exists() or not roads_path.exists() or not rails_path.exists():
        raise FileNotFoundError(f"Processed files not found in {base}")

    node_cols = _select_usecols(nodes_path, ['id', 'lat', 'lon', 'name'])
    road_cols = _select_usecols(
        roads_path,
        [
            'start_node',
            'end_node',
            'distance_km',
            'speed_kmh',
            'cost',
            'co2_emissions',
            'start_lat',
            'start_lon',
            'end_lat',
            'end_lon',
        ],
    )
    rail_cols = _select_usecols(
        rails_path,
        [
            'start_node',
            'end_node',
            'distance_km',
            'speed_kmh',
            'cost',
            'co2_emissions',
            'start_lat',
            'start_lon',
            'end_lat',
            'end_lon',
        ],
    )

    nodes_df = _read_csv_memory_safe(
        nodes_path,
        node_cols,
        dtype_map={
            'id': 'int64',
            'lat': 'float32',
            'lon': 'float32',
            'name': 'string',
        }
    )
    road_edges_df = _read_csv_memory_safe(
        roads_path,
        road_cols,
        dtype_map={
            'start_node': 'int64',
            'end_node': 'int64',
            'distance_km': 'float32',
            'speed_kmh': 'float32',
            'cost': 'float32',
            'co2_emissions': 'float32',
            'start_lat': 'float32',
            'start_lon': 'float32',
            'end_lat': 'float32',
            'end_lon': 'float32',
        }
    )
    rail_edges_df = _read_csv_memory_safe(
        rails_path,
        rail_cols,
        dtype_map={
            'start_node': 'int64',
            'end_node': 'int64',
            'distance_km': 'float32',
            'speed_kmh': 'float32',
            'cost': 'float32',
            'co2_emissions': 'float32',
            'start_lat': 'float32',
            'start_lon': 'float32',
            'end_lat': 'float32',
            'end_lon': 'float32',
        }
    )

    terminals_df = pd.DataFrame()
    if terminals_path.exists():
        terminal_cols = _select_usecols(terminals_path, ['terminal_id', 'node_id', 'city', 'lat', 'lon'])
        if terminal_cols:
            terminals_df = _read_csv_memory_safe(
                terminals_path,
                terminal_cols,
                dtype_map={
                    'terminal_id': 'string',
                    'node_id': 'string',
                    'city': 'string',
                    'lat': 'float32',
                    'lon': 'float32',
                },
            )

    return nodes_df, road_edges_df, rail_edges_df, terminals_df


@st.cache_resource(show_spinner=False)
def load_graph(config_yaml: str, processed_dir: str, data_signature: str):
    """Build and cache graph so Streamlit reruns do not rebuild every interaction."""
    config = yaml.safe_load(config_yaml) or {}
    nodes_df, road_edges_df, rail_edges_df, terminals_df = _load_processed_dataframes_cached(processed_dir, data_signature)

    graph = MultiModalGraph(config)
    graph.load_from_dataframes(nodes_df, road_edges_df, rail_edges_df, terminals_df=terminals_df)
    return graph


# Backward-compatible alias for older calls.
_build_cached_graph = load_graph


class RouteOptimizationDashboard:
    """Main dashboard class for route optimization visualization"""
    
    def __init__(self):
        self.config = self._load_config()
        self.graph = st.session_state.get('graph')
        self.optimizer = None
        self.predictive_analytics = None
        self.event_simulator = None
        self.current_routes = []
        self.priority_routes = {}
        st.session_state['use_enhanced'] = False
        
        # Enhanced mode disabled; keep standard ACO only.
        
        # Streamlit page configuration
        st.set_page_config(
            page_title="Marga Darshak Dashboard",
            page_icon="🚛",
            layout="wide",
            initial_sidebar_state="expanded"
        )
    
    def _initialize_enhanced_components(self):
        """Legacy no-op; enhanced mode is disabled in this dashboard."""
        return
    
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
        st.title("🚛 Marga Darshak: Multi-Modal Route Optimization")
        st.markdown("*Ant Colony Optimization for Sustainable Transportation*")

        # Restore cached graph object across Streamlit reruns.
        if self.graph is None and st.session_state.get('graph') is not None:
            self.graph = st.session_state.get('graph')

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
        
        if st.sidebar.button("Sync Data (Web)"):
            self._sync_data_web()

        if st.sidebar.button("Load Processed Data", type="primary"):
            self._load_processed_data()
        
        if st.sidebar.button("Process OSM Data (Slow)"):
            self._process_osm_data()

        self._render_refresh_status()
        
        # Optimization parameters
        if st.session_state.get('graph_loaded', False):
            st.sidebar.subheader("🔧 Optimization Settings")
            st.session_state['use_enhanced'] = False
            st.sidebar.caption("Mode: Standard ACO (single optimizer)")
            
            # Source and destination selection
            self._render_location_selection()
            
            # Weight configuration
            self._render_weight_configuration()
            
            # ACO parameters
            self._render_aco_parameters()
            
            # Run optimization button
            if st.sidebar.button("🚀 Run Optimization", type="primary"):
                self._run_optimization()
    
    def _get_routable_component_nodes(self) -> Optional[set]:
        """Get largest weakly-connected component for stable source/destination mapping."""
        if not self._use_component_filter_for_city_snap():
            return None
        cache_key = 'routable_component_nodes'
        if cache_key in st.session_state:
            return st.session_state[cache_key]

        if not self.graph or self.graph.graph.number_of_nodes() == 0:
            return None

        try:
            largest = max(nx.weakly_connected_components(self.graph.graph), key=len)
            st.session_state[cache_key] = set(largest)
            return st.session_state[cache_key]
        except Exception:
            return None

    def _use_component_filter_for_city_snap(self) -> bool:
        """Whether to restrict city snapping to largest weak component."""
        graph_cfg = self.config.get('graph', {}) if isinstance(self.config, dict) else {}
        return bool(graph_cfg.get('use_component_filter_for_city_snap', False))

    def _nearest_query_k(self) -> int:
        """Number of nearest index candidates to evaluate for city snapping."""
        graph_cfg = self.config.get('graph', {}) if isinstance(self.config, dict) else {}
        try:
            value = int(graph_cfg.get('nearest_query_k', 256))
        except Exception:
            value = 256
        return max(8, value)

    def _get_city_snap_index(self) -> Optional[Dict]:
        """Build/cache nearest-node index for fast source/destination snapping."""
        cache_key = 'city_snap_index'
        if cache_key in st.session_state:
            return st.session_state[cache_key]

        if not self.graph or self.graph.graph.number_of_nodes() == 0:
            return None

        routable_component = self._get_routable_component_nodes()
        ids: List[int] = []
        coords: List[Tuple[float, float]] = []

        for node_id, node_data in self.graph.graph.nodes(data=True):
            if routable_component and node_id not in routable_component:
                continue
            lat = node_data.get('lat')
            lon = node_data.get('lon')
            if lat is None or lon is None:
                continue
            try:
                ids.append(int(node_id))
                coords.append((float(lat), float(lon)))
            except Exception:
                continue

        if not coords:
            return None

        coords_arr = np.asarray(coords, dtype=np.float64)
        ids_arr = np.asarray(ids, dtype=np.int64)
        tree = cKDTree(coords_arr) if cKDTree is not None else None
        index = {
            'ids': ids_arr,
            'coords': coords_arr,
            'tree': tree,
        }
        st.session_state[cache_key] = index
        return index

    def _nearest_node_from_lat_lon(self, lat: float, lon: float, role: str = 'source') -> Optional[int]:
        """
        Return nearest routable graph node to coordinates.
        role='source' enforces outgoing connectivity; role='destination' enforces incoming connectivity.
        """
        if not self.graph or self.graph.graph.number_of_nodes() == 0:
            return None
        snap_index = self._get_city_snap_index()
        if not snap_index:
            return None

        ids = snap_index['ids']
        coords = snap_index['coords']
        tree = snap_index['tree']
        if len(ids) == 0:
            return None

        k = min(self._nearest_query_k(), len(ids))

        if tree is not None:
            _, idxs = tree.query(np.asarray([lat, lon], dtype=np.float64), k=k)
            idxs = np.atleast_1d(idxs)
        else:
            diffs = coords - np.asarray([lat, lon], dtype=np.float64)
            sq_dist = np.einsum('ij,ij->i', diffs, diffs)
            idxs = np.argpartition(sq_dist, min(k - 1, len(sq_dist) - 1))[:k]
            idxs = idxs[np.argsort(sq_dist[idxs])]

        fallback_node = None
        for idx in idxs:
            node_id = int(ids[int(idx)])
            if fallback_node is None:
                fallback_node = node_id
            if role == 'source' and self.graph.graph.out_degree(node_id) == 0:
                continue
            if role == 'destination' and self.graph.graph.in_degree(node_id) == 0:
                continue
            return node_id

        return fallback_node

    def _haversine_km(self, lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        """Approximate great-circle distance in km."""
        from math import radians, sin, cos, sqrt, atan2

        r = 6371.0
        dlat = radians(lat2 - lat1)
        dlon = radians(lon2 - lon1)
        a = sin(dlat / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
        c = 2 * atan2(sqrt(a), sqrt(1 - a))
        return r * c

    def _get_graph_bounds(self) -> Optional[Tuple[float, float, float, float]]:
        """Get graph bounds as (min_lat, max_lat, min_lon, max_lon)."""
        cache_key = 'graph_bounds'
        if cache_key in st.session_state:
            return st.session_state[cache_key]

        if not self.graph or self.graph.graph.number_of_nodes() == 0:
            return None

        min_lat = float('inf')
        max_lat = float('-inf')
        min_lon = float('inf')
        max_lon = float('-inf')
        for _, node_data in self.graph.graph.nodes(data=True):
            try:
                lat = float(node_data.get('lat'))
                lon = float(node_data.get('lon'))
            except Exception:
                continue
            min_lat = min(min_lat, lat)
            max_lat = max(max_lat, lat)
            min_lon = min(min_lon, lon)
            max_lon = max(max_lon, lon)
        if min_lat == float('inf'):
            return None
        bounds = (min_lat, max_lat, min_lon, max_lon)
        st.session_state[cache_key] = bounds
        return bounds

    def _get_city_lookup(self) -> Dict[str, Tuple[float, float]]:
        """City lookup sourced from graph city dataset mapping (primary)."""
        cache_key = 'city_lookup'
        if cache_key in st.session_state:
            return st.session_state[cache_key]

        lookup: Dict[str, Tuple[float, float]] = {}
        if self.graph is not None and hasattr(self.graph, 'get_city_lookup'):
            try:
                graph_lookup = self.graph.get_city_lookup() or {}
                for city_name, coords in graph_lookup.items():
                    try:
                        lat, lon = float(coords[0]), float(coords[1])
                    except Exception:
                        continue
                    lookup[str(city_name).strip().lower()] = (lat, lon)
            except Exception:
                lookup = {}

        if lookup:
            st.session_state[cache_key] = lookup
            return lookup

        # Fallback only when city dataset mapping is unavailable.
        lookup = dict(CITY_COORDINATES)
        generated_sig = "missing"
        if GENERATED_CITIES_CSV.exists():
            stat = GENERATED_CITIES_CSV.stat()
            generated_sig = f"{int(stat.st_mtime)}:{stat.st_size}"
        generated_lookup = _load_generated_city_coordinates(generated_sig)
        for city_name, coords in generated_lookup.items():
            if city_name not in lookup:
                lookup[city_name] = coords
        dynamic_lookup = _load_dynamic_city_coordinates()
        for city_name, coords in dynamic_lookup.items():
            if city_name not in lookup:
                lookup[city_name] = coords

        st.session_state[cache_key] = lookup
        return lookup

    def _resolve_generated_city_node(self, city_token: str) -> Optional[int]:
        """Resolve city name to mapped transport-network node from city dataset."""
        if not self.graph:
            return None

        graph_city_nodes = {}
        if hasattr(self.graph, 'get_city_to_node_map'):
            try:
                graph_city_nodes = self.graph.get_city_to_node_map() or {}
            except Exception:
                graph_city_nodes = {}
        elif hasattr(self.graph, 'city_to_node'):
            graph_city_nodes = getattr(self.graph, 'city_to_node', {}) or {}

        if not graph_city_nodes:
            return None

        token = str(city_token or '').strip().lower()
        token_compact = token.replace(' ', '').replace('-', '')
        if not token and not token_compact:
            return None

        node_id = graph_city_nodes.get(token)
        if node_id is not None and node_id in self.graph.graph:
            return int(node_id)

        for city_name, city_node in graph_city_nodes.items():
            city_key = str(city_name).strip().lower()
            if city_key.replace(' ', '').replace('-', '') == token_compact and city_node in self.graph.graph:
                return int(city_node)
        return None

    def _get_city_alias_lookup(self, city_lookup: Dict[str, Tuple[float, float]]) -> Dict[str, str]:
        """Alias map that resolves compact user input to city keys."""
        alias_lookup = dict(CITY_ALIASES)
        for city_key in city_lookup.keys():
            compact = city_key.replace(' ', '').replace('-', '')
            if compact and compact not in alias_lookup:
                alias_lookup[compact] = city_key
        return alias_lookup

    def _get_city_options_for_dropdown(self) -> List[str]:
        """City options filtered to loaded graph extent."""
        city_lookup = self._get_city_lookup()
        if not city_lookup:
            return []

        bounds = self._get_graph_bounds()
        if bounds is None:
            return sorted(city_lookup.keys())

        min_lat, max_lat, min_lon, max_lon = bounds
        margin = 0.75

        filtered = [
            city_name
            for city_name, (lat, lon) in city_lookup.items()
            if (min_lat - margin) <= float(lat) <= (max_lat + margin)
            and (min_lon - margin) <= float(lon) <= (max_lon + margin)
        ]

        if len(filtered) < 5:
            return sorted(city_lookup.keys())

        return sorted(filtered)

    def _selector_reference_coordinates(self, selector: str) -> Optional[Tuple[float, float]]:
        """Best-effort parse for reference coordinates from selector text."""
        if not selector:
            return None

        raw_token = str(selector).strip()
        if not raw_token:
            return None

        token = re.sub(r"[^a-zA-Z0-9,\-\.\s]", " ", raw_token)
        token = re.sub(r"\s+", " ", token).strip()
        if not token:
            return None

        token_lower = token.lower()
        token_compact = token_lower.replace(' ', '').replace('-', '')
        city_lookup = self._get_city_lookup()
        alias_lookup = self._get_city_alias_lookup(city_lookup)

        city_key = token_lower
        if city_key not in city_lookup:
            city_key = alias_lookup.get(token_compact, city_key)
        if city_key in city_lookup:
            return city_lookup[city_key]

        if ',' in token:
            try:
                lat_str, lon_str = token.split(',', 1)
                return float(lat_str.strip()), float(lon_str.strip())
            except Exception:
                return None

        return None

    def _snap_threshold_km(self) -> float:
        """Maximum acceptable selector->node snap distance before blocking optimization."""
        graph_cfg = self.config.get('graph', {}) if isinstance(self.config, dict) else {}
        try:
            threshold = float(graph_cfg.get('max_city_snap_km', 75.0))
        except Exception:
            threshold = 75.0
        return max(1.0, threshold)

    def _selector_snap_distance_km(self, selector: str, node_id: Optional[int]) -> Optional[float]:
        """Return haversine distance between selector reference coordinate and mapped node."""
        if node_id is None or not self.graph:
            return None
        reference = self._selector_reference_coordinates(selector)
        if reference is None:
            return None
        if node_id not in self.graph.graph:
            return None

        node = self.graph.graph.nodes[node_id]
        try:
            nlat = float(node.get('lat'))
            nlon = float(node.get('lon'))
        except Exception:
            return None

        return float(self._haversine_km(reference[0], reference[1], nlat, nlon))

    def _resolve_location_selector(self, selector: str, role: str = 'source') -> Optional[int]:
        """
        Resolve a user selector to node id.
        Supported:
          - node id: 30509534
          - city name: mumbai, latur
          - coordinates: 19.0760,72.8777
        """
        if not selector:
            return None

        raw_token = str(selector).strip()
        if not raw_token:
            return None

        # Normalize noisy input like "latur()" or "Mumbai!!!".
        token = re.sub(r"[^a-zA-Z0-9,\-\.\s]", " ", raw_token)
        token = re.sub(r"\s+", " ", token).strip()
        if not token:
            return None

        # Direct node id.
        try:
            node_id = int(token)
            if node_id in self.graph.graph:
                return node_id
        except Exception:
            pass

        token_lower = token.lower()
        token_compact = token_lower.replace(' ', '').replace('-', '')
        city_lookup = self._get_city_lookup()
        alias_lookup = self._get_city_alias_lookup(city_lookup)

        # Known city name and aliases.
        city_key = token_lower
        if city_key not in city_lookup:
            city_key = alias_lookup.get(token_compact, city_key)

        if city_key in city_lookup:
            mapped_city_node = self._resolve_generated_city_node(city_key)
            if mapped_city_node is not None:
                if role == 'source' and self.graph.graph.out_degree(mapped_city_node) > 0:
                    return mapped_city_node
                if role == 'destination' and self.graph.graph.in_degree(mapped_city_node) > 0:
                    return mapped_city_node
                if role not in ('source', 'destination') and self.graph.graph.degree(mapped_city_node) > 0:
                    return mapped_city_node
            lat, lon = city_lookup[city_key]
            return self._nearest_node_from_lat_lon(lat, lon, role=role)

        mapped_city_node = self._resolve_generated_city_node(token_lower)
        if mapped_city_node is not None:
            if role == 'source' and self.graph.graph.out_degree(mapped_city_node) > 0:
                return mapped_city_node
            if role == 'destination' and self.graph.graph.in_degree(mapped_city_node) > 0:
                return mapped_city_node
            if role not in ('source', 'destination') and self.graph.graph.degree(mapped_city_node) > 0:
                return mapped_city_node

        # Lat/Lon format.
        if ',' in token:
            try:
                lat_str, lon_str = token.split(',', 1)
                lat = float(lat_str.strip())
                lon = float(lon_str.strip())
                return self._nearest_node_from_lat_lon(lat, lon, role=role)
            except Exception:
                return None

        return None

    def _render_location_selection(self):
        """Render location selection with manual entry first and dropdown fallback."""
        if not self.graph:
            return

        routable_nodes = self._get_routable_component_nodes()
        if routable_nodes:
            nodes = list(routable_nodes)
        else:
            nodes = list(self.graph.graph.nodes())

        if not nodes:
            return

        st.sidebar.caption("Manual input is supported: city, node ID, or lat,lon")
        st.sidebar.caption("Examples: mumbai, latur, 30509534, 19.0760,72.8777")

        src_default = st.session_state.get('source_selector', '')
        dst_default = st.session_state.get('dest_selector', '')

        source_selector = st.sidebar.text_input("Source", value=src_default)
        destination_selector = st.sidebar.text_input("Destination", value=dst_default)

        # Quick pick by known city names.
        city_options = ['(none)'] + self._get_city_options_for_dropdown()
        st.sidebar.caption(f"Quick city list loaded: {max(0, len(city_options) - 1)} places")
        quick_src = st.sidebar.selectbox("Quick City Source", city_options, index=0)
        quick_dst = st.sidebar.selectbox("Quick City Destination", city_options, index=0)

        if quick_src != '(none)':
            source_selector = quick_src
        if quick_dst != '(none)':
            destination_selector = quick_dst

        # Support single-line style input like: "mumbai to latur".
        if source_selector and not destination_selector:
            lowered = source_selector.lower()
            if ' to ' in lowered:
                left, right = source_selector.split(' to ', 1)
                source_selector = left.strip()
                destination_selector = right.strip()

        st.session_state['source_selector'] = source_selector
        st.session_state['dest_selector'] = destination_selector

        source_node = self._resolve_location_selector(source_selector, role='source')
        dest_node = self._resolve_location_selector(destination_selector, role='destination')

        if source_selector and source_node is None:
            st.sidebar.warning("Source not recognized. Use known city, node ID, or lat,lon.")
        if destination_selector and dest_node is None:
            st.sidebar.warning("Destination not recognized. Use known city, node ID, or lat,lon.")

        # Optional dropdown fallback (sample only) for quick picking.
        with st.sidebar.expander("Or pick from sample dropdown"):
            node_options = []
            for node_id in nodes[:100]:
                node_data = self.graph.graph.nodes[node_id]
                node_name = str(node_data.get('name', '')).strip()
                lat = float(node_data.get('lat', 0) or 0)
                lon = float(node_data.get('lon', 0) or 0)
                label_name = node_name if node_name else f"Node {node_id}"
                node_options.append(f"{node_id}: {label_name} ({lat:.2f}, {lon:.2f})")

            sample_source = int(nodes[0])
            sample_dest = int(nodes[1] if len(nodes) > 1 else nodes[0])

            if node_options:
                source_idx = st.selectbox(
                    "Source Location",
                    range(len(node_options)),
                    format_func=lambda x: node_options[x],
                    key='source_dropdown_idx'
                )
                sample_source = int(node_options[source_idx].split(':')[0])

                dest_idx = st.selectbox(
                    "Destination",
                    range(len(node_options)),
                    format_func=lambda x: node_options[x],
                    index=min(1, len(node_options)-1),
                    key='dest_dropdown_idx'
                )
                sample_dest = int(node_options[dest_idx].split(':')[0])

        # Manual entries override dropdown when valid.
        final_source = int(source_node) if source_node is not None else sample_source
        final_dest = int(dest_node) if dest_node is not None else sample_dest

        st.session_state['source_node'] = final_source
        st.session_state['dest_node'] = final_dest

        try:
            sdata = self.graph.graph.nodes[final_source]
            ddata = self.graph.graph.nodes[final_dest]
            st.sidebar.caption(
                f"Source mapped: {final_source} ({sdata.get('lat', 0):.4f}, {sdata.get('lon', 0):.4f})"
            )
            st.sidebar.caption(
                f"Destination mapped: {final_dest} ({ddata.get('lat', 0):.4f}, {ddata.get('lon', 0):.4f})"
            )

            threshold_km = self._snap_threshold_km()
            src_gap_km = self._selector_snap_distance_km(source_selector, final_source)
            dst_gap_km = self._selector_snap_distance_km(destination_selector, final_dest)

            st.session_state['snap_threshold_km'] = threshold_km
            st.session_state['source_snap_km'] = src_gap_km
            st.session_state['destination_snap_km'] = dst_gap_km

            if src_gap_km is not None:
                st.sidebar.caption(f"Source snap distance: {src_gap_km:.1f} km")
                if src_gap_km > threshold_km:
                    st.sidebar.warning(
                        f"Source mapping exceeds snap threshold ({threshold_km:.0f} km)."
                    )

            if dst_gap_km is not None:
                st.sidebar.caption(f"Destination snap distance: {dst_gap_km:.1f} km")
                if dst_gap_km > threshold_km:
                    st.sidebar.warning(
                        f"Destination mapping exceeds snap threshold ({threshold_km:.0f} km)."
                    )
        except Exception:
            pass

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
        st.sidebar.subheader("Optimization Weights")

        priority_options = [
            "All (Balanced)",
            "Time Priority",
            "Cost Priority",
            "Environmental Impact Priority",
            "Custom",
        ]

        current_priority = st.session_state.get('priority_mode', "All (Balanced)")
        if current_priority == "CO2 Priority":
            current_priority = "Environmental Impact Priority"
        if current_priority not in priority_options:
            current_priority = "All (Balanced)"

        priority = st.sidebar.selectbox(
            "Priority Mode",
            priority_options,
            index=priority_options.index(current_priority),
            help="Choose a preset objective balance or use custom weights.",
        )
        st.session_state['priority_mode'] = priority
        st.sidebar.caption(
            "Run Optimization now evaluates all four priority profiles internally for comparison charts."
        )

        presets = {
            "All (Balanced)": (0.34, 0.33, 0.33),
            "Time Priority": (0.80, 0.10, 0.10),
            "Cost Priority": (0.10, 0.80, 0.10),
            "Environmental Impact Priority": (0.10, 0.10, 0.80),
        }

        if priority != "Custom":
            time_weight, cost_weight, co2_weight = presets[priority]
            st.session_state['time_weight'] = time_weight
            st.session_state['cost_weight'] = cost_weight
            st.session_state['co2_weight'] = co2_weight
            st.sidebar.caption(
                f"Applied weights: Time={time_weight:.2f}, Cost={cost_weight:.2f}, Environmental Impact={co2_weight:.2f}"
            )
            st.sidebar.caption(self._environmental_impact_tooltip())
            return

        col1, col2, col3 = st.sidebar.columns(3)

        with col1:
            time_weight = st.slider(
                "Time",
                min_value=0.0,
                max_value=1.0,
                value=st.session_state.get('time_weight', 0.4),
                step=0.1,
            )

        with col2:
            cost_weight = st.slider(
                "Cost",
                min_value=0.0,
                max_value=1.0,
                value=st.session_state.get('cost_weight', 0.4),
                step=0.1,
            )

        with col3:
            co2_weight = st.slider(
                "Environmental Impact",
                min_value=0.0,
                max_value=1.0,
                value=st.session_state.get('co2_weight', 0.2),
                step=0.1,
                help=self._environmental_impact_tooltip(),
            )

        total = time_weight + cost_weight + co2_weight
        if total > 0:
            st.session_state['time_weight'] = time_weight / total
            st.session_state['cost_weight'] = cost_weight / total
            st.session_state['co2_weight'] = co2_weight / total

    def _render_aco_parameters(self):
        """Render ACO algorithm parameters"""
        st.sidebar.subheader("🐜 ACO Parameters")
        aco_defaults = self.config.get('aco', {}) if isinstance(self.config, dict) else {}
        default_ants = int(aco_defaults.get('num_ants', 20))
        default_iterations = int(aco_defaults.get('num_iterations', 30))
        
        st.session_state['num_ants'] = st.sidebar.slider(
            "Number of Ants",
            min_value=10,
            max_value=100,
            value=st.session_state.get('num_ants', default_ants)
        )
        
        st.session_state['num_iterations'] = st.sidebar.slider(
            "Iterations",
            min_value=10,
            max_value=200,
            value=st.session_state.get('num_iterations', default_iterations)
        )
        st.sidebar.caption(
            f"Fast profile: ants={st.session_state['num_ants']}, iterations={st.session_state['num_iterations']}"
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
    
    def _origin_destination_distance_km(self, source_node: int, dest_node: int) -> float:
        """Estimate straight-line OD distance from currently mapped nodes."""
        try:
            sdata = self.graph.graph.nodes[source_node]
            ddata = self.graph.graph.nodes[dest_node]
            return self._haversine_km(
                float(sdata.get('lat', 0.0)),
                float(sdata.get('lon', 0.0)),
                float(ddata.get('lat', 0.0)),
                float(ddata.get('lon', 0.0)),
            )
        except Exception:
            return float('inf')

    def _road_co2_factor_kg_per_km(self) -> float:
        """Road emission factor used for road-only baseline CO2."""
        try:
            factor = float(self.config.get('road', {}).get('co2_per_km', 0.12))
            return max(0.0001, factor)
        except Exception:
            return 0.12

    def _road_only_shortest_distance_km(self, source_node: int, dest_node: int) -> Optional[float]:
        """
        Compute road-only shortest-path distance on current graph.
        Uses Dijkstra over road-mode edges only.
        """
        if not self.graph or source_node not in self.graph.graph or dest_node not in self.graph.graph:
            return None
        if int(source_node) == int(dest_node):
            return 0.0

        pq: List[Tuple[float, int]] = [(0.0, int(source_node))]
        best_dist: Dict[int, float] = {int(source_node): 0.0}
        visited = 0
        max_visits = 500000

        while pq:
            curr_dist, node = heapq.heappop(pq)
            if curr_dist > best_dist.get(node, float('inf')) + 1e-12:
                continue
            if node == int(dest_node):
                return float(curr_dist)

            visited += 1
            if visited > max_visits:
                break

            try:
                neighbors = self.graph.graph.successors(node)
            except Exception:
                continue

            for nxt in neighbors:
                edge_bundle = self.graph.graph.get_edge_data(node, nxt) or {}
                min_road_dist = None
                for attrs in edge_bundle.values():
                    if str(attrs.get('mode', '')).strip().lower() != 'road':
                        continue
                    d_km = float(attrs.get('distance_km', 0.0) or 0.0)
                    if d_km <= 0:
                        continue
                    if min_road_dist is None or d_km < min_road_dist:
                        min_road_dist = d_km
                if min_road_dist is None:
                    continue

                next_dist = curr_dist + float(min_road_dist)
                if next_dist + 1e-12 < best_dist.get(int(nxt), float('inf')):
                    best_dist[int(nxt)] = next_dist
                    heapq.heappush(pq, (next_dist, int(nxt)))

        return None

    def _road_baseline_metrics(self) -> Dict[str, float]:
        """
        Road-only baseline metrics for current OD pair.
        Returns distance/co2 and source of computation.
        """
        source_node = st.session_state.get('source_node')
        dest_node = st.session_state.get('dest_node')
        if source_node is None or dest_node is None:
            return {'distance_km': 0.0, 'co2_kg': 0.0, 'co2_per_km': self._road_co2_factor_kg_per_km()}

        cache = st.session_state.setdefault('road_baseline_cache', {})
        graph_sig = "0:0"
        if self.graph:
            graph_sig = f"{self.graph.graph.number_of_nodes()}:{self.graph.graph.number_of_edges()}"
        cache_key = f"{graph_sig}:{int(source_node)}:{int(dest_node)}"
        if cache_key in cache:
            return dict(cache[cache_key])

        road_co2_factor = self._road_co2_factor_kg_per_km()
        road_distance = self._road_only_shortest_distance_km(int(source_node), int(dest_node))
        basis = 'road_shortest_path'

        # Fallback when road-only path lookup fails.
        if road_distance is None:
            od_km = self._origin_destination_distance_km(int(source_node), int(dest_node))
            if np.isfinite(od_km) and od_km > 0:
                road_distance = float(od_km) * 1.25
                basis = 'od_geodesic_fallback'
            else:
                road_distance = 0.0
                basis = 'unavailable'

        baseline = {
            'distance_km': float(max(0.0, road_distance)),
            'co2_per_km': float(road_co2_factor),
            'co2_kg': float(max(0.0, road_distance)) * float(road_co2_factor),
            'basis': basis,
        }
        cache[cache_key] = dict(baseline)
        return baseline

    def _rank_routes_for_priority(self, routes: List[Dict]) -> List[Dict]:
        """
        Rank routes according to the selected priority mode.
        Routing realism constraints are enforced in optimizer, not in UI ranking.
        """
        if not routes:
            return routes

        ranked = list(routes)
        priority_mode = st.session_state.get('priority_mode', "All (Balanced)")

        if priority_mode == "Time Priority":
            ranked.sort(key=lambda r: (
                float(r.get('time', float('inf'))),
                int(r.get('transfers', 999)),
                float(r.get('cost', float('inf'))),
            ))
        elif priority_mode == "Cost Priority":
            ranked.sort(key=lambda r: (
                float(r.get('cost', float('inf'))),
                int(r.get('transfers', 999)),
                float(r.get('time', float('inf'))),
            ))
        elif priority_mode in {"CO2 Priority", "Environmental Impact Priority"}:
            ranked.sort(key=lambda r: (
                float(r.get('co2', float('inf'))),
                int(r.get('transfers', 999)),
                float(r.get('time', float('inf'))),
            ))
        else:
            ranked.sort(key=lambda r: (
                float(r.get('fitness', float('inf'))),
                float(r.get('time', float('inf'))),
                int(r.get('transfers', 999)),
            ))

        return ranked

    def _max_returned_routes(self) -> int:
        """Configured cap for returned/visualized route alternatives."""
        try:
            value = int(self.config.get('aco', {}).get('max_returned_routes', 5))
            return max(1, value)
        except Exception:
            return 5

    def _environmental_impact_tooltip(self) -> str:
        """Shared UI tooltip text for environmental impact metrics."""
        return (
            "Environmental impact values are estimated using energy-based emission factors "
            "for road and rail transport."
        )

    def _environmental_display_renames(self) -> Dict[str, str]:
        """Column rename map for UI display only."""
        return {
            'CO2 (kg)': 'Environmental Impact (energy-equivalent)',
            'CO2 Intensity (kg/km)': 'Environmental Impact Intensity (energy-equivalent/km)',
            'Baseline CO2 (kg)': 'Baseline Environmental Impact (energy-equivalent)',
            'CO2 Savings (kg)': 'Environmental Impact reduction (energy-equivalent)',
        }

    def _priority_profiles(self) -> List[Tuple[str, str, Tuple[float, float, float]]]:
        """Fixed priority profiles for cross-strategy comparison."""
        return [
            ('time', 'Time-optimal', (0.8, 0.1, 0.1)),
            ('cost', 'Cost-optimal', (0.1, 0.8, 0.1)),
            ('co2', 'Environmental Impact-optimal', (0.1, 0.1, 0.8)),
            ('balanced', 'Balanced', (0.34, 0.33, 0.33)),
        ]

    def _build_aco_config(
        self,
        *,
        time_weight: float,
        cost_weight: float,
        co2_weight: float,
    ) -> ACOConfig:
        """Build optimizer config with shared dashboard defaults and supplied weights."""
        aco_cfg_defaults = self.config.get('aco', {}) if isinstance(self.config, dict) else {}
        enforce_terminal_transfers = bool(aco_cfg_defaults.get('enforce_terminal_transfers', True))
        max_transfers = int(aco_cfg_defaults.get('max_transfers', 2))
        fitness_scaling = str(aco_cfg_defaults.get('fitness_scaling', 'p95'))
        destination_heuristic_weight = float(aco_cfg_defaults.get('destination_heuristic_weight', 5.0))
        destination_hop_weight = float(aco_cfg_defaults.get('destination_hop_weight', 1.5))
        max_hop_regression = int(aco_cfg_defaults.get('max_hop_regression', 6))
        guidance_seed_enabled = bool(aco_cfg_defaults.get('guidance_seed_enabled', True))
        guided_ant_fraction = float(aco_cfg_defaults.get('guided_ant_fraction', 0.40))
        guided_follow_probability = float(aco_cfg_defaults.get('guided_follow_probability', 0.90))
        guidance_pheromone_boost = float(aco_cfg_defaults.get('guidance_pheromone_boost', 100.0))
        max_pareto_solutions = int(aco_cfg_defaults.get('max_pareto_solutions', 50))
        max_detour_ratio = float(aco_cfg_defaults.get('max_detour_ratio', 1.3))
        rho = float(aco_cfg_defaults.get('rho', 0.1))
        q0 = float(aco_cfg_defaults.get('q0', 0.7))
        tau0 = float(aco_cfg_defaults.get('tau0', 0.1))
        max_steps_per_ant = int(aco_cfg_defaults.get('max_steps_per_ant', 1200))
        stuck_restart_limit = int(aco_cfg_defaults.get('stuck_restart_limit', 2))
        allow_revisit_on_dead_end = bool(aco_cfg_defaults.get('allow_revisit_on_dead_end', True))
        revisit_heuristic_penalty = float(aco_cfg_defaults.get('revisit_heuristic_penalty', 0.10))
        stagnation_patience = int(aco_cfg_defaults.get('stagnation_patience', 12))
        fallback_only_on_failure = bool(aco_cfg_defaults.get('fallback_only_on_failure', True))
        normalization_sample_edges = int(aco_cfg_defaults.get('normalization_sample_edges', 200000))
        run_timeout_seconds = float(aco_cfg_defaults.get('run_timeout_seconds', 30.0))
        max_returned_routes = int(aco_cfg_defaults.get('max_returned_routes', 5))
        diversity_filter_enabled = bool(aco_cfg_defaults.get('diversity_filter_enabled', True))
        diversity_threshold = float(
            aco_cfg_defaults.get('diversity_edge_jaccard_similarity_threshold', 0.95)
        )
        diversity_node_overlap_threshold = float(
            aco_cfg_defaults.get('diversity_node_overlap_threshold', diversity_threshold)
        )
        short_haul_km_threshold = float(aco_cfg_defaults.get('short_haul_km_threshold', 300.0))
        short_haul_max_transfers = int(aco_cfg_defaults.get('short_haul_max_transfers', 2))
        allow_gateway_fallback = bool(aco_cfg_defaults.get('allow_gateway_fallback', False))

        return ACOConfig(
            num_ants=st.session_state.get('num_ants', 50),
            num_iterations=st.session_state.get('num_iterations', 100),
            alpha=st.session_state.get('alpha', 1.0),
            beta=st.session_state.get('beta', 2.0),
            rho=rho,
            q0=q0,
            tau0=tau0,
            time_weight=float(time_weight),
            cost_weight=float(cost_weight),
            co2_weight=float(co2_weight),
            enforce_terminal_transfers=enforce_terminal_transfers,
            max_transfers=max_transfers,
            fitness_scaling=fitness_scaling,
            destination_heuristic_weight=destination_heuristic_weight,
            destination_hop_weight=destination_hop_weight,
            max_hop_regression=max_hop_regression,
            guidance_seed_enabled=guidance_seed_enabled,
            guided_ant_fraction=guided_ant_fraction,
            guided_follow_probability=guided_follow_probability,
            guidance_pheromone_boost=guidance_pheromone_boost,
            max_pareto_solutions=max_pareto_solutions,
            max_detour_ratio=max_detour_ratio,
            max_steps_per_ant=max_steps_per_ant,
            stuck_restart_limit=stuck_restart_limit,
            allow_revisit_on_dead_end=allow_revisit_on_dead_end,
            revisit_heuristic_penalty=revisit_heuristic_penalty,
            stagnation_patience=stagnation_patience,
            fallback_only_on_failure=fallback_only_on_failure,
            normalization_sample_edges=normalization_sample_edges,
            run_timeout_seconds=run_timeout_seconds,
            max_returned_routes=max_returned_routes,
            diversity_filter_enabled=diversity_filter_enabled,
            diversity_edge_jaccard_similarity_threshold=diversity_threshold,
            diversity_node_overlap_threshold=diversity_node_overlap_threshold,
            short_haul_km_threshold=short_haul_km_threshold,
            short_haul_max_transfers=short_haul_max_transfers,
            allow_gateway_fallback=allow_gateway_fallback,
        )

    def _select_profile_route(self, routes: List[Dict]) -> Optional[Dict]:
        """Select one representative route from a profile run (best fitness)."""
        if not routes:
            return None
        ranked = sorted(
            [r for r in routes if isinstance(r, dict)],
            key=lambda r: float(r.get('fitness', float('inf'))),
        )
        if not ranked:
            return None
        return dict(ranked[0])

    def _render_welcome_screen(self):
        """Render welcome screen when no data is loaded"""
        st.markdown("""
        ## Welcome to Marga Darshak! 🚛🚂
        
        This dashboard helps you optimize multi-modal transportation routes using Ant Colony Optimization.
        
        ### Getting Started:
        
        1. **Load Data**: Use the sidebar to load processed transportation data or process OSM data
        2. **Configure Weights**: Set your optimization preferences (time, cost, environmental impact)
        3. **Select Locations**: Choose source and destination
        4. **Run Optimization**: Click "Run Optimization" to find optimal routes
        5. **Analyze Results**: Compare routes and view detailed analytics
        
        ### Features:
        
        - 🗺️ **Interactive Maps**: Visualize routes on interactive maps
        - 📊 **Route Comparison**: Compare multiple optimization criteria
        - 🌱 **Environmental Impact Analysis**: Track environmental impact
        - 📈 **Performance Metrics**: View optimization statistics
        
        Use the controls on the left to get started!
        """)
    
    def _render_main_content(self):
        """Render main content area"""
        if not self.current_routes:
            st.info("👆 Configure optimization settings and click 'Run Optimization' to get started")
            return
        
        # Create tabs for standard ACO views
        tab1, tab2, tab3, tab4 = st.tabs(["🗺️ Route Map", "📊 Comparison", "🌱 Environmental Impact Analysis", "📈 Analytics"])
        
        with tab1:
            self._render_route_map()
        
        with tab2:
            self._render_route_comparison()
        
        with tab3:
            self._render_carbon_report()
        
        with tab4:
            self._render_analytics()
        
        # Enhanced/predictive tab intentionally disabled in standard-only mode.
    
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
        
        route_cap = self._max_returned_routes()

        # Add routes to map
        for i, route in enumerate(self.current_routes[:route_cap]):
            color = colors[i % len(colors)]
            route_label = str(route.get('priority_label', f"Route {i+1}"))
            self._add_route_to_map(m, route, color, route_label)
        
        # Display map
        folium_static(m)
        
        # Route selection details
        selected_route = st.selectbox(
            "Select route for details:",
            options=range(len(self.current_routes)),
            format_func=lambda x: (
                f"{self.current_routes[x].get('priority_label', f'Route {x+1}')} "
                f"(Fitness: {self.current_routes[x]['fitness']:.4f})"
            )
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
                popup=(
                    f"{name}<br>Time: {route['time']:.2f}h<br>Cost: ₹{route['cost']:.2f}<br>"
                    f"Environmental Impact: {route['co2']:.2f} kg"
                )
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

    def _node_display_name(self, node_id: int) -> str:
        """Resolve graph node id to a human-readable location name."""
        if not self.graph:
            return str(node_id)
        try:
            if hasattr(self.graph, 'get_node_display_name'):
                return str(self.graph.get_node_display_name(node_id))
            node_data = self.graph.graph.nodes[node_id]
            label = str(node_data.get('name', '')).strip()
            if label:
                return label.title()
        except Exception:
            pass
        return str(node_id)

    def _mode_display_label(self, mode: str) -> str:
        """Map internal mode to user-facing transport stage label."""
        mode_key = str(mode or '').strip().lower()
        if mode_key == 'road':
            return 'Truck'
        if mode_key == 'rail':
            return 'Rail'
        if mode_key == 'transfer':
            return 'Transfer'
        return mode_key.upper() if mode_key else 'Unknown'

    def _is_generic_node_label(self, label: str) -> bool:
        """Return True when a display label is a raw fallback like 'Node 12345'."""
        token = str(label or "").strip()
        if not token:
            return True
        return bool(re.fullmatch(r"(?i)(node|terminal)\s+\d+", token))

    def _build_compact_route_labels(self, path: List[int]) -> List[str]:
        """
        Build a compact, human-readable path label list.
        Keeps endpoints and non-generic named points, removes repetitive raw node labels.
        """
        labels = [self._node_display_name(node_id) for node_id in (path or [])]
        if len(labels) <= 2:
            return labels

        compact: List[str] = []
        for idx, label in enumerate(labels):
            is_endpoint = idx == 0 or idx == len(labels) - 1
            if is_endpoint or not self._is_generic_node_label(label):
                if not compact or compact[-1] != label:
                    compact.append(label)

        if not compact:
            return [labels[0], labels[-1]]
        if compact[0] != labels[0]:
            compact.insert(0, labels[0])
        if compact[-1] != labels[-1]:
            compact.append(labels[-1])
        return compact

    def _build_compact_stage_rows(self, segments: List[Dict]) -> List[Dict]:
        """
        Merge consecutive tiny node-level segments into readable transport legs.
        A leg is ended on mode-switch or when reaching a meaningful (non-generic) node label.
        """
        if not segments:
            return []

        compact_rows: List[Dict] = []
        active: Optional[Dict] = None

        for idx, segment in enumerate(segments):
            from_id = segment.get('from')
            to_id = segment.get('to')
            mode_raw = str(segment.get('mode', '')).strip().lower()
            mode_label = self._mode_display_label(mode_raw)
            from_name = self._node_display_name(from_id)
            to_name = self._node_display_name(to_id)

            distance = float(segment.get('distance', 0.0) or 0.0)
            time_h = float(segment.get('time', 0.0) or 0.0)
            cost = float(segment.get('cost', 0.0) or 0.0)
            co2 = float(segment.get('co2', 0.0) or 0.0)

            if active is None or str(active.get('mode_raw')) != mode_raw:
                if active is not None:
                    compact_rows.append(active)
                active = {
                    'Stage': mode_label,
                    'From': from_name,
                    'To': to_name,
                    'Mode': str(mode_raw).upper(),
                    'Distance (km)': 0.0,
                    'Time (h)': 0.0,
                    'Cost (Rs)': 0.0,
                    'CO2 (kg)': 0.0,
                    'from_node_id': from_id,
                    'to_node_id': to_id,
                    'mode_raw': mode_raw,
                }

            active['To'] = to_name
            active['to_node_id'] = to_id
            active['Distance (km)'] += distance
            active['Time (h)'] += time_h
            active['Cost (Rs)'] += cost
            active['CO2 (kg)'] += co2

            next_mode = None
            if idx + 1 < len(segments):
                next_mode = str(segments[idx + 1].get('mode', '')).strip().lower()
            end_of_mode = (next_mode != mode_raw)
            reached_named_stop = (not self._is_generic_node_label(to_name))
            end_of_path = (idx == len(segments) - 1)

            if end_of_mode or reached_named_stop or end_of_path:
                compact_rows.append(active)
                active = None

        if active is not None:
            compact_rows.append(active)

        for row in compact_rows:
            row.pop('mode_raw', None)

        return compact_rows

    def _node_display_meta(self, node_id: int) -> Dict:
        """Metadata used by UI path simplification logic."""
        meta = {}
        if self.graph and hasattr(self.graph, 'get_node_metadata'):
            try:
                meta = dict(self.graph.get_node_metadata(node_id) or {})
            except Exception:
                meta = {}
        if not meta and self.graph and node_id in self.graph.graph:
            node_data = self.graph.graph.nodes[node_id]
            meta = {
                'node_id': node_id,
                'node_type': node_data.get('node_type', 'network'),
                'name': node_data.get('name', ''),
                'city': node_data.get('city', ''),
                'station_code': node_data.get('station_code', ''),
            }

        label = self._node_display_name(node_id)
        node_type = str(meta.get('node_type', 'network') or 'network').strip().lower()
        is_generic = self._is_generic_node_label(label)
        is_terminal = node_type == 'terminal'
        is_named_city = (node_type == 'city') and (not is_generic)
        return {
            'node_id': node_id,
            'label': label,
            'node_type': node_type,
            'is_generic': is_generic,
            'is_terminal': is_terminal,
            'is_named_city': is_named_city,
        }

    def merge_transport_stages(self, stages: List[Dict]) -> List[Dict]:
        """
        Merge consecutive transport stages with the same mode.
        Metrics are summed; start node comes from first stage and end node from last stage.
        """
        if not stages:
            return []

        merged: List[Dict] = []
        active: Optional[Dict] = None

        for stage in stages:
            if not isinstance(stage, dict):
                continue

            mode = str(stage.get('Mode', '')).strip().upper()
            if not mode:
                mode = str(stage.get('Stage', '')).strip().upper()

            if active is None:
                active = dict(stage)
                active['Mode'] = mode
                continue

            active_mode = str(active.get('Mode', '')).strip().upper()
            if mode == active_mode:
                active['To'] = stage.get('To', active.get('To'))
                active['to_node_id'] = stage.get('to_node_id', active.get('to_node_id'))
                active['Distance (km)'] = float(active.get('Distance (km)', 0.0) or 0.0) + float(stage.get('Distance (km)', 0.0) or 0.0)
                active['Time (h)'] = float(active.get('Time (h)', 0.0) or 0.0) + float(stage.get('Time (h)', 0.0) or 0.0)
                active['Cost (Rs)'] = float(active.get('Cost (Rs)', 0.0) or 0.0) + float(stage.get('Cost (Rs)', 0.0) or 0.0)
                active['CO2 (kg)'] = float(active.get('CO2 (kg)', 0.0) or 0.0) + float(stage.get('CO2 (kg)', 0.0) or 0.0)
            else:
                merged.append(active)
                active = dict(stage)
                active['Mode'] = mode

        if active is not None:
            merged.append(active)
        return merged

    def simplify_route_path(self, route: Dict) -> Dict:
        """
        Simplify route display for UI only.
        - merge consecutive same-mode segments
        - absorb micro (<1 km) terminal/intermediate artifacts
        - keep meaningful labels in compact path
        """
        result = {
            'compact_path': [],
            'stages': [],
            'raw_segments': [],
        }
        if not isinstance(route, dict):
            return result

        path = route.get('path') or []
        if len(path) < 2 or not self.optimizer:
            return result

        details = self.optimizer.get_route_details(path)
        segments = details.get('segments') if isinstance(details, dict) else None
        if not segments:
            return result

        source_id = int(path[0])
        destination_id = int(path[-1])

        enriched_segments: List[Dict] = []
        raw_rows: List[Dict] = []
        for segment in segments:
            from_id = int(segment.get('from'))
            to_id = int(segment.get('to'))
            mode_raw = str(segment.get('mode', '')).strip().lower()
            mode_label = self._mode_display_label(mode_raw)
            distance = float(segment.get('distance', 0.0) or 0.0)
            time_h = float(segment.get('time', 0.0) or 0.0)
            cost = float(segment.get('cost', 0.0) or 0.0)
            co2 = float(segment.get('co2', 0.0) or 0.0)
            from_meta = self._node_display_meta(from_id)
            to_meta = self._node_display_meta(to_id)

            enriched_segments.append({
                'from_id': from_id,
                'to_id': to_id,
                'from_meta': from_meta,
                'to_meta': to_meta,
                'mode_raw': mode_raw,
                'mode_label': mode_label,
                'distance': distance,
                'time_h': time_h,
                'cost': cost,
                'co2': co2,
            })

            raw_rows.append({
                'Stage': mode_label,
                'From': from_meta['label'],
                'To': to_meta['label'],
                'Mode': str(mode_raw).upper(),
                'Distance (km)': distance,
                'Time (h)': time_h,
                'Cost (Rs)': cost,
                'CO2 (kg)': co2,
                'from_node_id': from_id,
                'to_node_id': to_id,
            })

        # Pass 1: merge consecutive same-mode segments, splitting only on mode changes,
        # terminal anchors, destination, and occasional named-city anchors to keep readability.
        merged_stages: List[Dict] = []
        active = None
        distance_since_anchor = 0.0

        for idx, seg in enumerate(enriched_segments):
            if active is not None and seg['mode_raw'] != active['mode_raw']:
                merged_stages.append(active)
                active = None
                distance_since_anchor = 0.0

            if active is None:
                active = {
                    'Stage': seg['mode_label'],
                    'From': seg['from_meta']['label'],
                    'To': seg['to_meta']['label'],
                    'Mode': str(seg['mode_raw']).upper(),
                    'Distance (km)': 0.0,
                    'Time (h)': 0.0,
                    'Cost (Rs)': 0.0,
                    'CO2 (kg)': 0.0,
                    'from_node_id': seg['from_id'],
                    'to_node_id': seg['to_id'],
                    'from_meta': seg['from_meta'],
                    'to_meta': seg['to_meta'],
                    'mode_raw': seg['mode_raw'],
                }

            active['To'] = seg['to_meta']['label']
            active['to_node_id'] = seg['to_id']
            active['to_meta'] = seg['to_meta']
            active['Distance (km)'] += seg['distance']
            active['Time (h)'] += seg['time_h']
            active['Cost (Rs)'] += seg['cost']
            active['CO2 (kg)'] += seg['co2']

            distance_since_anchor += seg['distance']
            to_meta = seg['to_meta']
            is_destination = int(to_meta['node_id']) == destination_id
            is_terminal_anchor = bool(to_meta['is_terminal']) and (not bool(to_meta['is_generic']))
            is_named_city_anchor = bool(to_meta['is_named_city']) and distance_since_anchor >= 80.0
            is_last_segment = idx == len(enriched_segments) - 1
            next_mode = None
            if idx + 1 < len(enriched_segments):
                next_mode = str(enriched_segments[idx + 1].get('mode_raw', '')).strip().lower()
            mode_changes_next = next_mode != active['mode_raw']

            if is_destination or is_terminal_anchor or is_named_city_anchor or is_last_segment or mode_changes_next:
                merged_stages.append(active)
                active = None
                distance_since_anchor = 0.0

        if active is not None:
            merged_stages.append(active)

        def _is_terminal_or_intermediate(stage_row: Dict, side: str) -> bool:
            meta = stage_row.get('from_meta') if side == 'from' else stage_row.get('to_meta')
            if not isinstance(meta, dict):
                return True
            if bool(meta.get('is_terminal', False)):
                return True
            return not bool(meta.get('is_named_city', False))

        def _merge_stage_metrics(base: Dict, addon: Dict):
            base['Distance (km)'] += float(addon.get('Distance (km)', 0.0) or 0.0)
            base['Time (h)'] += float(addon.get('Time (h)', 0.0) or 0.0)
            base['Cost (Rs)'] += float(addon.get('Cost (Rs)', 0.0) or 0.0)
            base['CO2 (kg)'] += float(addon.get('CO2 (kg)', 0.0) or 0.0)
            base['To'] = addon.get('To', base.get('To'))
            base['to_node_id'] = addon.get('to_node_id', base.get('to_node_id'))
            if 'to_meta' in addon:
                base['to_meta'] = addon.get('to_meta')

        # Pass 2: absorb micro artifacts (<1 km) when both ends are terminal/intermediate.
        cleaned_stages: List[Dict] = []
        idx = 0
        while idx < len(merged_stages):
            current = merged_stages[idx]
            curr_dist = float(current.get('Distance (km)', 0.0) or 0.0)
            micro_artifact = (
                curr_dist < 1.0
                and _is_terminal_or_intermediate(current, 'from')
                and _is_terminal_or_intermediate(current, 'to')
            )
            if not micro_artifact:
                cleaned_stages.append(current)
                idx += 1
                continue

            prev_stage = cleaned_stages[-1] if cleaned_stages else None
            next_stage = merged_stages[idx + 1] if idx + 1 < len(merged_stages) else None

            if prev_stage is not None and next_stage is not None and prev_stage.get('Mode') == next_stage.get('Mode'):
                _merge_stage_metrics(prev_stage, current)
                _merge_stage_metrics(prev_stage, next_stage)
                idx += 2
                continue

            if prev_stage is not None:
                _merge_stage_metrics(prev_stage, current)
                idx += 1
                continue

            if next_stage is not None:
                next_stage['Distance (km)'] += float(current.get('Distance (km)', 0.0) or 0.0)
                next_stage['Time (h)'] += float(current.get('Time (h)', 0.0) or 0.0)
                next_stage['Cost (Rs)'] += float(current.get('Cost (Rs)', 0.0) or 0.0)
                next_stage['CO2 (kg)'] += float(current.get('CO2 (kg)', 0.0) or 0.0)
                next_stage['From'] = current.get('From', next_stage.get('From'))
                next_stage['from_node_id'] = current.get('from_node_id', next_stage.get('from_node_id'))
                if 'from_meta' in current:
                    next_stage['from_meta'] = current.get('from_meta')
                cleaned_stages.append(next_stage)
                idx += 2
                continue

            cleaned_stages.append(current)
            idx += 1

        # Build compact path labels with meaningful points only.
        compact_labels: List[str] = []
        source_label = self._node_display_name(source_id)
        destination_label = self._node_display_name(destination_id)
        compact_labels.append(source_label)
        for stage_row in cleaned_stages:
            to_meta = stage_row.get('to_meta', {})
            to_label = str(stage_row.get('To', '') or '').strip()
            if not to_label:
                continue
            is_destination = int(to_meta.get('node_id', -1)) == destination_id
            keep_point = False
            if is_destination:
                keep_point = True
            elif bool(to_meta.get('is_terminal', False)) and (not bool(to_meta.get('is_generic', False))):
                keep_point = True
            elif bool(to_meta.get('is_named_city', False)) and float(stage_row.get('Distance (km)', 0.0) or 0.0) >= 60.0:
                keep_point = True
            if keep_point and compact_labels[-1] != to_label:
                compact_labels.append(to_label)

        if compact_labels[-1] != destination_label:
            compact_labels.append(destination_label)

        for row in cleaned_stages:
            row.pop('mode_raw', None)
            row.pop('from_meta', None)
            row.pop('to_meta', None)

        merged_stages = self.merge_transport_stages(cleaned_stages)
        if merged_stages:
            cleaned_stages = merged_stages

        # Rebuild compact path from merged transport stages.
        compact_labels = []
        if cleaned_stages:
            first_from = str(cleaned_stages[0].get('From', '') or '').strip()
            if first_from:
                compact_labels.append(first_from)
            for stage_row in cleaned_stages:
                to_label = str(stage_row.get('To', '') or '').strip()
                if to_label and (not compact_labels or compact_labels[-1] != to_label):
                    compact_labels.append(to_label)

        result['compact_path'] = compact_labels
        result['stages'] = cleaned_stages
        result['raw_segments'] = raw_rows
        return result
    
    def _display_route_details(self, route: Dict):
        """Display detailed information about a route"""
        st.subheader(f"Route Details")

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Time", f"{route['time']:.2f} hours")

        with col2:
            st.metric("Cost", f"Rs {route['cost']:.2f}")

        with col3:
            st.metric("Environmental Impact", f"{route['co2']:.2f} kg")

        with col4:
            st.metric("Transfers", route['transfers'])

        # Path information
        with st.expander("Detailed Path"):
            simplified = self.simplify_route_path(route)
            compact_labels = simplified.get('compact_path', []) or []
            if compact_labels:
                st.write(f"Path (compact): {' -> '.join(compact_labels)}")
            else:
                st.write("Path (compact): not available")

            compact_rows = simplified.get('stages', []) or []
            raw_rows = simplified.get('raw_segments', []) or []
            if compact_rows:
                stage_lines = [
                    f"{row['Stage']}: {row['From']} -> {row['To']} ({float(row['Distance (km)']):.1f} km)"
                    for row in compact_rows
                ]
                st.markdown("**Transport Stages**")
                for line in stage_lines:
                    st.write(f"- {line}")

                segments_df = pd.DataFrame(compact_rows)
                if 'Mode' in segments_df.columns and not segments_df.empty:
                    mode_distance = (
                        segments_df.groupby('Mode', dropna=False)['Distance (km)']
                        .sum()
                        .sort_values(ascending=False)
                    )
                    mode_time = (
                        segments_df.groupby('Mode', dropna=False)['Time (h)']
                        .sum()
                        .reindex(mode_distance.index)
                    )
                    primary_mode = str(mode_distance.index[0]).upper()
                    st.info(f"Primary transport mode: {primary_mode}")

                    mode_summary = pd.DataFrame({
                        'Mode': [str(m).upper() for m in mode_distance.index],
                        'Distance (km)': mode_distance.values,
                        'Time (h)': mode_time.values,
                    })
                    st.dataframe(mode_summary, width="stretch")

                preferred_cols = [
                    'Stage',
                    'From',
                    'To',
                    'Mode',
                    'Distance (km)',
                    'Time (h)',
                    'Cost (Rs)',
                    'CO2 (kg)',
                ]
                display_cols = [col for col in preferred_cols if col in segments_df.columns]
                if display_cols:
                    display_df = segments_df[display_cols].rename(columns=self._environmental_display_renames())
                    st.dataframe(display_df, width="stretch")
                else:
                    st.dataframe(segments_df, width="stretch")
                st.caption(self._environmental_impact_tooltip())

            raw_segments_df = pd.DataFrame(raw_rows)
            with st.expander(f"Raw node-level segments ({len(raw_segments_df)} rows)", expanded=False):
                st.caption(
                    "Raw OSM edge-level rows can be very large and include unnamed nodes "
                    "shown as Node <id>."
                )
                if len(raw_segments_df) > 400:
                    st.warning(
                        f"Showing first 400 of {len(raw_segments_df)} raw rows for performance."
                    )
                    st.dataframe(raw_segments_df.head(400), width="stretch")
                else:
                    st.dataframe(raw_segments_df, width="stretch")

    
    def _route_mode_breakdown(self, route: Dict) -> Dict[str, float]:
        """Compute route mode-wise distance/time summary from segment details."""
        summary = {
            'road_distance_km': 0.0,
            'rail_distance_km': 0.0,
            'road_time_h': 0.0,
            'rail_time_h': 0.0,
        }
        path = route.get('path') or []
        if len(path) < 2:
            return summary

        active_optimizer = self.optimizer
        if not active_optimizer:
            return summary

        try:
            details = active_optimizer.get_route_details(path)
        except Exception:
            return summary
        segments = details.get('segments') if isinstance(details, dict) else None
        if not segments:
            return summary

        for seg in segments:
            if not isinstance(seg, dict):
                continue
            mode = str(seg.get('mode', '')).strip().lower()
            distance = float(seg.get('distance', 0.0) or 0.0)
            time_h = float(seg.get('time', 0.0) or 0.0)
            if mode == 'rail':
                summary['rail_distance_km'] += distance
                summary['rail_time_h'] += time_h
            elif mode == 'road':
                summary['road_distance_km'] += distance
                summary['road_time_h'] += time_h
        return summary

    def _build_route_comparison_dataframe(self) -> pd.DataFrame:
        """Create enriched route comparison dataframe for dashboard tabs."""
        baseline = self._road_baseline_metrics()
        baseline_co2 = float(baseline.get('co2_kg', 0.0) or 0.0)
        rows = []
        for i, route in enumerate(self.current_routes):
            distance = float(route.get('distance', 0.0) or 0.0)
            co2 = float(route.get('co2', 0.0) or 0.0)
            cost = float(route.get('cost', 0.0) or 0.0)
            mode_summary = self._route_mode_breakdown(route)
            rail_distance = float(mode_summary['rail_distance_km'])
            road_distance = float(mode_summary['road_distance_km'])
            total_mode_distance = road_distance + rail_distance
            rail_share_pct = (rail_distance / total_mode_distance * 100.0) if total_mode_distance > 0 else 0.0
            co2_per_km = (co2 / distance) if distance > 0 else 0.0
            cost_per_km = (cost / distance) if distance > 0 else 0.0
            co2_savings = baseline_co2 - co2
            trees_equivalent = max(0.0, co2_savings) / 21.0

            rows.append({
                'Route': str(route.get('priority_label', f'Route {i + 1}')),
                'Priority': str(route.get('priority_key', f'route_{i+1}')),
                'Time (h)': float(route.get('time', 0.0) or 0.0),
                'Cost (Rs)': cost,
                'CO2 (kg)': co2,
                'Transfers': int(route.get('transfers', 0) or 0),
                'Distance (km)': distance,
                'Road Distance (km)': road_distance,
                'Rail Distance (km)': rail_distance,
                'Rail Share (%)': rail_share_pct,
                'CO2 Intensity (kg/km)': co2_per_km,
                'Cost per km (Rs/km)': cost_per_km,
                'Baseline CO2 (kg)': baseline_co2,
                'CO2 Savings (kg)': co2_savings,
                'Equivalent Trees': trees_equivalent,
                'Fitness': float(route.get('fitness', 0.0) or 0.0),
            })
        df = pd.DataFrame(rows)
        if not df.empty and 'Priority' in df.columns:
            order = ['time', 'cost', 'co2', 'balanced']
            df['Priority'] = pd.Categorical(df['Priority'], categories=order, ordered=True)
            df = df.sort_values('Priority').reset_index(drop=True)
        return df

    def _render_route_comparison(self):
        """Render route comparison charts."""
        st.subheader("Route Comparison")

        if not self.current_routes:
            st.warning("No routes to compare")
            return

        df = self._build_route_comparison_dataframe()
        if df.empty:
            st.warning("No routes to compare")
            return
        display_df = df.rename(columns=self._environmental_display_renames())
        impact_col = 'Environmental Impact (energy-equivalent)'
        impact_reduction_col = 'Environmental Impact reduction (energy-equivalent)'
        baseline_impact_col = 'Baseline Environmental Impact (energy-equivalent)'

        if len(df) == 1:
            st.info("Only one candidate route available for current constraints.")

        fig = make_subplots(
            rows=3, cols=2,
            subplot_titles=(
                'Time (hours)',
                'Cost (Rs)',
                'Environmental Impact (energy-equivalent)',
                'Transfers',
                'Rail Share (%)',
                '',
            ),
            specs=[
                [{"secondary_y": False}, {"secondary_y": False}],
                [{"secondary_y": False}, {"secondary_y": False}],
                [{"secondary_y": False}, None],
            ],
        )
        fig.add_trace(go.Bar(x=display_df['Route'], y=display_df['Time (h)'], name='Time', marker_color='blue'), row=1, col=1)
        fig.add_trace(go.Bar(x=display_df['Route'], y=display_df['Cost (Rs)'], name='Cost', marker_color='green'), row=1, col=2)
        fig.add_trace(
            go.Bar(
                x=display_df['Route'],
                y=display_df[impact_col],
                name='Environmental Impact',
                marker_color='orange',
            ),
            row=2,
            col=1,
        )
        fig.add_trace(go.Bar(x=display_df['Route'], y=display_df['Transfers'], name='Transfers', marker_color='teal'), row=2, col=2)
        fig.add_trace(
            go.Bar(x=display_df['Route'], y=display_df['Rail Share (%)'], name='Rail Share', marker_color='purple'),
            row=3,
            col=1,
        )
        if baseline_impact_col in display_df.columns and not display_df.empty:
            baseline_co2 = float(display_df[baseline_impact_col].iloc[0])
            fig.add_hline(
                y=baseline_co2,
                line_dash='dash',
                line_color='red',
                annotation_text='Road-only baseline environmental impact',
                annotation_position='top left',
                row=2,
                col=1,
            )
        fig.update_layout(height=880, showlegend=False)
        st.plotly_chart(fig, width="stretch")
        st.caption(self._environmental_impact_tooltip())

        if impact_reduction_col in display_df.columns:
            savings_fig = px.bar(
                display_df,
                x='Route',
                y=impact_reduction_col,
                title='Environmental Impact reduction vs Road-Only Baseline',
                color=impact_reduction_col,
                color_continuous_scale='Greens',
            )
            st.plotly_chart(savings_fig, width="stretch")

        st.subheader("Detailed Comparison")
        st.dataframe(display_df, width="stretch")

    def _render_carbon_report(self):
        """Render environmental impact analysis."""
        st.subheader("Environmental Impact Analysis")

        if not self.current_routes:
            st.warning("No routes to analyze")
            return

        df = self._build_route_comparison_dataframe()
        if df.empty:
            st.warning("No routes to analyze")
            return
        display_df = df.rename(columns=self._environmental_display_renames())
        impact_col = 'Environmental Impact (energy-equivalent)'
        impact_reduction_col = 'Environmental Impact reduction (energy-equivalent)'

        baseline = self._road_baseline_metrics()
        baseline_co2 = float(baseline.get('co2_kg', 0.0) or 0.0)
        baseline_basis = str(baseline.get('basis', 'road_shortest_path'))

        best_idx = int(df['CO2 (kg)'].idxmin())
        best_route = df.iloc[best_idx]
        optimized_co2 = float(best_route['CO2 (kg)'])
        co2_saved = baseline_co2 - optimized_co2
        co2_delta_pct = (co2_saved / baseline_co2 * 100.0) if baseline_co2 > 0 else 0.0
        trees_equivalent = max(0.0, co2_saved) / 21.0

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.metric('Baseline Environmental Impact', f"{baseline_co2:.2f} kg")
        with m2:
            st.metric('Optimized Environmental Impact', f"{optimized_co2:.2f} kg")
        with m3:
            st.metric('Environmental Impact reduction', f"{co2_saved:.2f} kg", delta=f"{co2_delta_pct:.1f}%")
        with m4:
            st.metric('Equivalent Trees', f"{trees_equivalent:.2f}")

        st.caption(
            f"Baseline assumption: road-only route ({baseline_basis}), road impact factor = "
            f"{self._road_co2_factor_kg_per_km():.4f} kg/km"
        )
        st.caption(self._environmental_impact_tooltip())

        c1, c2 = st.columns(2)
        with c1:
            st.metric('Best Environmental Impact Route', f"{best_route['Route']}")
            st.metric('Best Route Cost', f"Rs {float(best_route['Cost (Rs)']):.2f}")
            st.metric('Best Route Time', f"{float(best_route['Time (h)']):.2f} hours")
        with c2:
            st.metric('Road Baseline Distance', f"{float(baseline.get('distance_km', 0.0) or 0.0):.2f} km")
            st.metric('Best Rail Share', f"{float(best_route.get('Rail Share (%)', 0.0)):.1f}%")
            st.metric(
                'Best Environmental Impact Intensity',
                f"{float(best_route['CO2 Intensity (kg/km)']):.4f} kg/km",
            )

        # Build route-level carbon summary (road baseline + all priority routes).
        carbon_rows = [
            {
                'Route': 'Road-only baseline',
                'CO2 (kg)': baseline_co2,
                'CO2 Savings (kg)': 0.0,
                'Equivalent Trees': 0.0,
            }
        ]
        for _, row in df.iterrows():
            carbon_rows.append({
                'Route': str(row['Route']),
                'CO2 (kg)': float(row['CO2 (kg)']),
                'CO2 Savings (kg)': float(row['CO2 Savings (kg)']),
                'Equivalent Trees': float(row['Equivalent Trees']),
            })
        st.subheader("Environmental Impact Summary by Strategy")
        st.dataframe(
            pd.DataFrame(carbon_rows).rename(columns=self._environmental_display_renames()),
            width="stretch",
        )

        fig = px.bar(
            display_df,
            x='Route',
            y=impact_col,
            title='Environmental Impact (energy-equivalent) by Route',
            color=impact_col,
            color_continuous_scale='RdYlGn_r'
        )
        fig.add_hline(
            y=baseline_co2,
            line_dash='dash',
            line_color='red',
            annotation_text='Road-only baseline',
            annotation_position='top left',
        )
        st.plotly_chart(fig, width="stretch")

        if impact_reduction_col in display_df.columns:
            savings_fig = px.bar(
                display_df,
                x='Route',
                y=impact_reduction_col,
                title='Environmental Impact reduction by Route vs Road Baseline',
                color=impact_reduction_col,
                color_continuous_scale='Greens',
            )
            st.plotly_chart(savings_fig, width="stretch")

    def _render_analytics(self):
        """Render optimization analytics."""
        st.subheader("Analytics & Environmental Impact Analysis")
        st.caption(self._environmental_impact_tooltip())

        if not self.current_routes:
            st.warning("No optimization data to display")
            return

        df = self._build_route_comparison_dataframe()
        if df.empty:
            st.warning("No optimization data to display")
            return
        display_df = df.rename(columns=self._environmental_display_renames())
        impact_reduction_col = 'Environmental Impact reduction (energy-equivalent)'
        if len(df) == 1:
            st.info("Only one candidate route available; run with higher ants/iterations to increase alternatives.")

        expected_profiles = len(self._priority_profiles())
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric('Routes Evaluated', expected_profiles)
        with col2:
            st.metric('Routes Found', len(df))
        with col3:
            st.metric('Best Fitness', f"{float(df['Fitness'].min()):.4f}")
        with col4:
            avg_time = float(df['Time (h)'].mean())
            st.metric('Avg Time', f"{avg_time:.2f}h")

        col5, col6 = st.columns(2)
        with col5:
            avg_cost = float(df['Cost (Rs)'].mean())
            st.metric('Avg Cost', f"Rs {avg_cost:.2f}")
        with col6:
            avg_rail = float(df['Rail Share (%)'].mean()) if not df.empty else 0.0
            st.metric('Avg Rail Share', f"{avg_rail:.1f}%")

        baseline_co2 = float(df['Baseline CO2 (kg)'].iloc[0]) if 'Baseline CO2 (kg)' in df.columns else 0.0
        best_co2 = float(df['CO2 (kg)'].min())
        baseline_savings = baseline_co2 - best_co2
        trees_equivalent = max(0.0, baseline_savings) / 21.0
        b1, b2, b3, b4 = st.columns(4)
        with b1:
            st.metric('Road Baseline Environmental Impact', f"{baseline_co2:.2f} kg")
        with b2:
            st.metric('Best Optimized Environmental Impact', f"{best_co2:.2f} kg")
        with b3:
            st.metric('Savings vs Baseline', f"{baseline_savings:.2f} kg")
        with b4:
            st.metric('Trees Equivalent', f"{trees_equivalent:.2f}")

        ext1, ext2, ext3 = st.columns(3)
        multimodal_count = int((df['Rail Distance (km)'] > 0.0).sum()) if not df.empty else 0
        avg_rail_share = float(df['Rail Share (%)'].mean()) if not df.empty else 0.0
        avg_transfers = float(df['Transfers'].mean()) if not df.empty else 0.0
        with ext1:
            st.metric('Multimodal Routes', multimodal_count)
        with ext2:
            st.metric('Avg Rail Share', f"{avg_rail_share:.1f}%")
        with ext3:
            st.metric('Avg Transfers', f"{avg_transfers:.2f}")

        st.subheader('Priority Strategy Table')
        analytics_display_cols = [
            'Route',
            'Time (h)',
            'Cost (Rs)',
            'Environmental Impact (energy-equivalent)',
            'Transfers',
            'Rail Share (%)',
        ]
        table_cols = [col for col in analytics_display_cols if col in display_df.columns]
        st.dataframe(display_df[table_cols], width="stretch")

        if hasattr(self.optimizer, 'convergence_data'):
            st.subheader('Optimization Convergence')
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
            st.plotly_chart(fig, width="stretch")

        st.subheader('Route Diversity Analysis')
        similarities = []
        for i, route1 in enumerate(self.current_routes):
            for route2 in self.current_routes[i + 1:]:
                common_nodes = len(set(route1['path']) & set(route2['path']))
                total_nodes = len(set(route1['path']) | set(route2['path']))
                similarity = common_nodes / total_nodes if total_nodes > 0 else 0.0
                similarities.append(similarity)
        if similarities:
            avg_similarity = float(np.mean(similarities))
            st.metric('Route Diversity', f"{(1.0 - avg_similarity) * 100.0:.1f}%")

        st.subheader('Multi-Objective Analysis')
        categories = ['Time', 'Cost', 'Environmental Impact', 'Transfers']
        fig = go.Figure()

        max_time = float(df['Time (h)'].max()) if not df.empty else 0.0
        max_cost = float(df['Cost (Rs)'].max()) if not df.empty else 0.0
        max_co2 = float(df['CO2 (kg)'].max()) if not df.empty else 0.0
        max_transfers = float(df['Transfers'].max()) if not df.empty else 0.0
        denom_time = max_time if max_time > 0 else 1.0
        denom_cost = max_cost if max_cost > 0 else 1.0
        denom_co2 = max_co2 if max_co2 > 0 else 1.0
        denom_transfers = max_transfers if max_transfers > 0 else 1.0

        for _, row in df.iterrows():
            values = [
                1 - (float(row.get('Time (h)', 0.0)) / denom_time),
                1 - (float(row.get('Cost (Rs)', 0.0)) / denom_cost),
                1 - (float(row.get('CO2 (kg)', 0.0)) / denom_co2),
                1 - (float(row.get('Transfers', 0.0)) / denom_transfers),
            ]
            fig.add_trace(go.Scatterpolar(
                r=values + [values[0]],
                theta=categories + [categories[0]],
                fill='toself',
                name=str(row.get('Route', 'Route'))
            ))

        fig.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
            showlegend=True,
            title='Multi-Objective Performance'
        )
        st.plotly_chart(fig, width="stretch")

        if impact_reduction_col in display_df.columns:
            st.subheader('Environmental Impact reduction Distribution')
            savings_fig = px.bar(
                display_df,
                x='Route',
                y=impact_reduction_col,
                title='Route-wise Environmental Impact reduction vs Road Baseline',
                color=impact_reduction_col,
                color_continuous_scale='Greens'
            )
            st.plotly_chart(savings_fig, width="stretch")

    def _load_processed_data(self):
        """Load processed transportation data"""
        try:
            processed_dir = _resolve_processed_dir(self.config)
            config_yaml = yaml.safe_dump(self.config or {}, sort_keys=True)

            with st.spinner("Loading processed graph... First load may take several minutes."):
                data_signature = _processed_files_signature(processed_dir)
                self.graph = load_graph(config_yaml, str(processed_dir), data_signature)

            st.session_state['graph'] = self.graph
            st.session_state['graph_loaded'] = True
            st.session_state.pop('routable_component_nodes', None)
            st.session_state.pop('graph_bounds', None)
            st.session_state.pop('city_snap_index', None)
            st.session_state.pop('city_lookup', None)
            st.session_state.pop('road_baseline_cache', None)

            st.success(f"✅ Graph loaded successfully from {processed_dir}!")
            st.info(
                f"📊 Graph has {self.graph.graph.number_of_nodes()} nodes and "
                f"{self.graph.graph.number_of_edges()} edges"
            )

        except FileNotFoundError:
            st.error("❌ Processed data files not found. Please process OSM data first.")
        except Exception as e:
            err_text = str(e).strip() or repr(e)
            st.error(f"❌ Error loading data: {type(e).__name__}: {err_text}")
            with st.expander("Show error details"):
                st.code(traceback.format_exc())


    def _process_osm_data(self):
        """Process OSM data"""
        try:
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
                output_dir = _resolve_processed_dir(self.config)
                parser.save_processed_data(nodes_df, road_edges, rail_edges, str(output_dir))
                st.session_state.pop('routable_component_nodes', None)
                st.session_state.pop('graph_bounds', None)
                st.session_state.pop('city_snap_index', None)
                st.session_state.pop('city_lookup', None)
                st.session_state.pop('road_baseline_cache', None)

                st.success("✅ OSM data processed successfully!")
                st.info(f"📂 Saved to: {output_dir}")
                st.info("📊 Please click 'Load Processed Data' to continue.")
                
        except Exception as e:
            st.error(f"❌ Error processing OSM data: {str(e)}")
    
    def _sync_data_web(self):
        """Run web-backed data sync and clear cached graph state."""
        try:
            with st.spinner("Syncing data from web sources... this may take several minutes."):
                result = run_data_refresh(
                    config=self.config,
                    sync_network=True,
                    sync_reference=True,
                )

            if result.get('success'):
                st.success("Data sync completed successfully.")
                for warning in result.get('warnings', []):
                    st.warning(str(warning))

                self.graph = None
                st.session_state.pop('graph', None)
                st.session_state['graph_loaded'] = False
                st.session_state.pop('routable_component_nodes', None)
                st.session_state.pop('graph_bounds', None)
                st.session_state.pop('city_snap_index', None)
                try:
                    load_graph.clear()
                except Exception:
                    pass

                st.info("Sync complete. Click 'Load Processed Data' to reload latest snapshot.")
            else:
                for warning in result.get('warnings', []):
                    st.warning(str(warning))
                errors = [str(e) for e in result.get('errors', [])]
                if errors:
                    st.error("Data sync failed:\n- " + "\n- ".join(errors))
                else:
                    st.error("Data sync failed.")
        except Exception as e:
            st.error(f"Error during data sync: {str(e)}")

    def _render_refresh_status(self):
        """Display latest refresh status from manifest."""
        st.sidebar.subheader("Refresh Status")
        manifest = load_refresh_manifest(_resolve_refresh_processed_dir(self.config))
        if not manifest:
            st.sidebar.caption("No refresh manifest found yet.")
            return

        status = str(manifest.get("status", "unknown")).upper()
        finished_at = manifest.get("finished_at", "")
        qa_info = manifest.get("qa", {})
        warnings = manifest.get("warnings", [])
        fallback_flags = manifest.get("fallback_flags", {})
        reference_sources = (
            manifest.get("sources", {})
            .get("reference", {})
            .get("sources_used", {})
        )

        st.sidebar.caption(f"Status: {status}")
        if finished_at:
            st.sidebar.caption(f"Last refresh: {finished_at}")
            parsed = None
            for fmt in ("%Y-%m-%dT%H:%M:%S.%fZ", "%Y-%m-%dT%H:%M:%SZ"):
                try:
                    parsed = datetime.strptime(str(finished_at), fmt)
                    break
                except Exception:
                    continue
            if parsed is not None:
                age_hours = max(0.0, (datetime.utcnow() - parsed).total_seconds() / 3600.0)
                st.sidebar.caption(f"Freshness age: {age_hours:.1f} hours")
        st.sidebar.caption(f"QA passed: {bool(qa_info.get('passed', False))}")

        manual_refs = [name for name, source in reference_sources.items() if str(source).strip().lower() == "manual_file"]
        active_fallbacks = [name for name, enabled in fallback_flags.items() if enabled]
        if active_fallbacks:
            st.sidebar.warning("Fallback active for: " + ", ".join(active_fallbacks))
        elif manual_refs:
            st.sidebar.caption("Using manual reference data: " + ", ".join(manual_refs))
        else:
            st.sidebar.caption("Fallback active: none")

        if warnings:
            with st.sidebar.expander("Warnings"):
                for warning in warnings[:10]:
                    st.write("- " + str(warning))

    def _run_optimization(self):
        """Run route optimization"""
        if not self.graph:
            st.error("❌ Please load data first!")
            return
        
        if 'source_node' not in st.session_state or 'dest_node' not in st.session_state:
            st.error("❌ Please select source and destination!")
            return

        threshold_km = float(st.session_state.get('snap_threshold_km', self._snap_threshold_km()))
        src_snap_km = st.session_state.get('source_snap_km')
        dst_snap_km = st.session_state.get('destination_snap_km')
        snap_issues = []
        if src_snap_km is not None and float(src_snap_km) > threshold_km:
            snap_issues.append(f"source snap distance is {float(src_snap_km):.1f} km")
        if dst_snap_km is not None and float(dst_snap_km) > threshold_km:
            snap_issues.append(f"destination snap distance is {float(dst_snap_km):.1f} km")
        if snap_issues:
            st.error(
                "Routing blocked because selected locations map too far from graph nodes "
                f"(threshold {threshold_km:.0f} km): " + "; ".join(snap_issues)
            )
            return
        
        try:
            source = st.session_state['source_node']
            destination = st.session_state['dest_node']
            profiles = self._priority_profiles()
            selected_routes: List[Dict] = []
            self.priority_routes = {}
            profile_status: List[str] = []
            last_successful_optimizer: Optional[ACOOptimizer] = None

            with st.spinner("Running optimization across all priorities (Time, Cost, Environmental Impact, Balanced)..."):
                for priority_key, priority_label, (time_w, cost_w, co2_w) in profiles:
                    config = self._build_aco_config(
                        time_weight=time_w,
                        cost_weight=cost_w,
                        co2_weight=co2_w,
                    )
                    optimizer = ACOOptimizer(self.graph, config)
                    profile_candidates = optimizer.optimize(source, destination)
                    self.priority_routes[priority_key] = profile_candidates

                    representative = self._select_profile_route(profile_candidates)
                    if representative is None:
                        profile_status.append(f"{priority_label}: no route")
                        continue

                    representative['time'] = float(representative.get('time', 0.0) or 0.0)
                    representative['cost'] = float(representative.get('cost', 0.0) or 0.0)
                    representative['co2'] = float(representative.get('co2', 0.0) or 0.0)
                    representative['transfers'] = int(representative.get('transfers', 0) or 0)
                    representative['distance'] = float(representative.get('distance', 0.0) or 0.0)
                    representative['detour_ratio'] = float(representative.get('detour_ratio', 1.0) or 1.0)
                    representative['path'] = list(representative.get('path', []) or [])
                    representative['fitness'] = float(representative.get('fitness', float('inf')))
                    representative['total_time'] = representative['time']
                    representative['total_cost'] = representative['cost']
                    representative['total_co2'] = representative['co2']
                    representative['priority_key'] = priority_key
                    representative['priority_label'] = priority_label
                    representative['priority_weights'] = {
                        'time': float(time_w),
                        'cost': float(cost_w),
                        'co2': float(co2_w),
                    }
                    selected_routes.append(representative)
                    last_successful_optimizer = optimizer
                    profile_status.append(f"{priority_label}: ok")

            self.current_routes = selected_routes
            st.session_state['priority_routes'] = self.priority_routes

            if last_successful_optimizer is not None:
                self.optimizer = last_successful_optimizer

            profile_order = {key: idx for idx, (key, _, _) in enumerate(profiles)}
            self.current_routes.sort(key=lambda r: profile_order.get(str(r.get('priority_key', '')), 999))

            if self.current_routes:
                st.success(
                    f"Optimization complete. Found routes for {len(self.current_routes)}/{len(profiles)} priorities."
                )
                st.caption(" | ".join(profile_status))

                if len(self.current_routes) == 1:
                    st.info("Only one strategy produced a feasible route under current constraints.")

                best_route = min(
                    self.current_routes,
                    key=lambda r: float(r.get('fitness', float('inf'))),
                )
                st.info(
                    f"Best fitness strategy: {best_route.get('priority_label', 'Route')} "
                    f"({best_route['time']:.2f}h, Rs {best_route['cost']:.2f}, "
                    f"{best_route['co2']:.2f}kg Environmental Impact)"
                )
            else:
                st.warning("No route found between selected nodes for any priority profile.")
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
            st.plotly_chart(fig, width="stretch")
        
        # Risk assessment
        if self.current_routes and 'risk_assessment' in self.current_routes[0]:
            st.subheader("🎲 Risk Assessment")
            
            risk_data = []
            route_cap = self._max_returned_routes()
            for i, route in enumerate(self.current_routes[:route_cap]):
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
            st.plotly_chart(fig, width="stretch")
            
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
            st.plotly_chart(fig, width="stretch")
        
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
                st.dataframe(df_events, width="stretch")
                
                # Event impact chart
                event_counts = df_events['Event Type'].value_counts()
                fig = px.pie(values=event_counts.values, names=event_counts.index,
                            title='Active Events Distribution')
                st.plotly_chart(fig, width="stretch")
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
            st.plotly_chart(fig, width="stretch")
            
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
            st.plotly_chart(fig, width="stretch")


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



