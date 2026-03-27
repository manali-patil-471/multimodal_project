"""
Multi-Modal Graph Builder

Constructs and manages a unified transportation graph combining road and rail networks
with transfer penalties and multi-modal routing capabilities.
"""

import networkx as nx
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Set, Any
import logging
from dataclasses import dataclass
from math import radians, sin, cos, sqrt, atan2
import yaml
from pathlib import Path

try:
    from scipy.spatial import cKDTree
except Exception:  # pragma: no cover
    cKDTree = None

logger = logging.getLogger(__name__)


@dataclass
class TransferPenalty:
    """Transfer penalty configuration"""
    time_hours: float
    cost_rupees: float
    co2_kg: float = 0.0


@dataclass
class TransportMode:
    """Transport mode configuration"""
    avg_speed_kmh: float
    cost_per_km: float
    co2_per_km: float


class MultiModalGraph:
    """Multi-modal transportation graph with ACO optimization support"""
    
    def __init__(self, config: Optional[Dict] = None):
        self.config = config or self._load_default_config()
        self.graph = nx.MultiDiGraph()
        self.transfer_penalties = self._init_transfer_penalties()
        self.transport_modes = self._init_transport_modes()
        self.reference_calibration = self._load_reference_calibration()
        
        # Node and edge counters
        self.node_counter = 0
        self.transfer_nodes = {}  # Special nodes for mode transfers
        self.terminal_nodes: Set[int] = set()
        self.terminal_mapping_report: Dict[str, int] = {}
        self.city_nodes: Dict[str, int] = {}
        self.city_to_node: Dict[str, int] = {}
        self.city_coordinates: Dict[str, Tuple[float, float]] = {}
        self.rail_terminal_nodes: Dict[str, int] = {}
        self._synthetic_node_counter: int = -1

    def _resolve_processed_dir(self) -> Path:
        """Resolve processed-data directory from configuration."""
        data_cfg = self.config.get('data', {}) if isinstance(self.config, dict) else {}
        processed_dir = data_cfg.get('processed_data_dir', 'data/processed1')
        path = Path(processed_dir)
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[2] / path
        return path

    def _resolve_generated_data_dir(self) -> Path:
        """Resolve optional generated multimodal dataset directory."""
        data_cfg = self.config.get('data', {}) if isinstance(self.config, dict) else {}
        generate_dir = data_cfg.get('generate_data_dir', 'data/generate_data')
        path = Path(generate_dir)
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[2] / path
        return path

    def _resolve_city_dataset_path(self) -> Optional[Path]:
        """
        Resolve city dataset path.
        Preferred file: cities_with_coordinates.csv
        Backward compatible fallback: cities_with_lat_lon.csv
        """
        base_dir = self._resolve_generated_data_dir()
        candidates = [
            base_dir / "cities_with_coordinates.csv",
            base_dir / "cities_with_lat_lon.csv",
        ]
        for path in candidates:
            if path.exists():
                return path
        return None

    def _new_synthetic_node_id(self) -> int:
        """Generate a unique negative node id for synthetic city/terminal nodes."""
        node_id = int(self._synthetic_node_counter)
        while node_id in self.graph:
            self._synthetic_node_counter -= 1
            node_id = int(self._synthetic_node_counter)
        self._synthetic_node_counter -= 1
        return node_id

    def _safe_text(self, value: object, default: str = "") -> str:
        """Safe text normalization helper."""
        if value is None:
            return default
        try:
            token = str(value).strip()
            return token if token else default
        except Exception:
            return default

    def _load_reference_calibration(self) -> Dict[str, Dict[str, float]]:
        """
        Load optional logistics calibration factors from processed reference tables.

        Expected files in processed dir:
          - rail_freight_reference.csv (speed/cost baselines by mode)
          - emission_factors.csv (co2 factors by mode)
          - fuel_prices.csv (diesel index for road-cost adjustment)
        """
        calibration = {
            'road': {},
            'rail': {},
            'diesel_multiplier': 1.0,
            'payload_tons': 1.0,
        }

        try:
            logistics_cfg = self.config.get('logistics', {}) if isinstance(self.config, dict) else {}
            payload_tons = float(logistics_cfg.get('default_payload_tons', 1.0))
            calibration['payload_tons'] = max(0.1, payload_tons)
        except Exception:
            calibration['payload_tons'] = 1.0

        processed_dir = self._resolve_processed_dir()
        freight_path = processed_dir / 'rail_freight_reference.csv'
        emissions_path = processed_dir / 'emission_factors.csv'
        fuel_path = processed_dir / 'fuel_prices.csv'

        # Start from config defaults so behavior remains stable when reference files are missing.
        for mode in ('road', 'rail'):
            mode_cfg = self.config.get(mode, {}) if isinstance(self.config, dict) else {}
            calibration[mode]['speed_kmh'] = float(mode_cfg.get('avg_speed_kmh', 40.0 if mode == 'road' else 50.0))
            calibration[mode]['cost_per_km'] = float(mode_cfg.get('cost_per_km', 8.0 if mode == 'road' else 3.0))
            calibration[mode]['co2_per_km'] = float(mode_cfg.get('co2_per_km', 0.12 if mode == 'road' else 0.04))

        # Corridor calibration.
        if freight_path.exists():
            try:
                freight_df = pd.read_csv(freight_path)
                if not freight_df.empty and 'mode' in freight_df.columns:
                    grouped = freight_df.copy()
                    grouped['mode'] = grouped['mode'].astype(str).str.strip().str.lower()
                    for mode in ('road', 'rail'):
                        rows = grouped[grouped['mode'] == mode]
                        if rows.empty:
                            continue
                        if 'avg_speed_kmh' in rows.columns:
                            speed = pd.to_numeric(rows['avg_speed_kmh'], errors='coerce').dropna()
                            if not speed.empty:
                                calibration[mode]['speed_kmh'] = float(speed.mean())
                        if 'cost_inr_per_tkm' in rows.columns:
                            cost_tkm = pd.to_numeric(rows['cost_inr_per_tkm'], errors='coerce').dropna()
                            if not cost_tkm.empty:
                                calibration[mode]['cost_per_km'] = float(cost_tkm.mean()) * float(calibration['payload_tons'])
                        if 'co2_kg_per_tkm' in rows.columns:
                            co2_tkm = pd.to_numeric(rows['co2_kg_per_tkm'], errors='coerce').dropna()
                            if not co2_tkm.empty:
                                calibration[mode]['co2_per_km'] = float(co2_tkm.mean()) * float(calibration['payload_tons'])
            except Exception as exc:
                logger.warning("Failed to load rail_freight_reference calibration: %s", exc)

        # Emission factors override co2 baselines when available.
        if emissions_path.exists():
            try:
                emissions_df = pd.read_csv(emissions_path)
                if not emissions_df.empty and {'mode', 'co2_kg_per_tkm'}.issubset(set(emissions_df.columns)):
                    emissions_df = emissions_df.copy()
                    emissions_df['mode'] = emissions_df['mode'].astype(str).str.strip().str.lower()
                    for mode in ('road', 'rail'):
                        rows = emissions_df[emissions_df['mode'] == mode]
                        if rows.empty:
                            continue
                        co2_vals = pd.to_numeric(rows['co2_kg_per_tkm'], errors='coerce').dropna()
                        if not co2_vals.empty:
                            calibration[mode]['co2_per_km'] = float(co2_vals.mean()) * float(calibration['payload_tons'])
            except Exception as exc:
                logger.warning("Failed to load emission_factors calibration: %s", exc)

        # Fuel-price index can gently adjust road costs over time.
        if fuel_path.exists():
            try:
                fuel_df = pd.read_csv(fuel_path)
                if 'diesel_inr_per_l' in fuel_df.columns:
                    diesel_vals = pd.to_numeric(fuel_df['diesel_inr_per_l'], errors='coerce').dropna()
                    if not diesel_vals.empty:
                        mean_diesel = float(diesel_vals.mean())
                        base_diesel = 90.0
                        multiplier = mean_diesel / base_diesel if base_diesel > 0 else 1.0
                        calibration['diesel_multiplier'] = float(np.clip(multiplier, 0.6, 1.8))
            except Exception as exc:
                logger.warning("Failed to load fuel_prices calibration: %s", exc)

        logger.info(
            "Reference calibration loaded: road(speed=%.1f,cost/km=%.2f,co2/km=%.4f) "
            "rail(speed=%.1f,cost/km=%.2f,co2/km=%.4f) diesel_multiplier=%.3f payload_tons=%.2f",
            calibration['road'].get('speed_kmh', 0.0),
            calibration['road'].get('cost_per_km', 0.0),
            calibration['road'].get('co2_per_km', 0.0),
            calibration['rail'].get('speed_kmh', 0.0),
            calibration['rail'].get('cost_per_km', 0.0),
            calibration['rail'].get('co2_per_km', 0.0),
            calibration.get('diesel_multiplier', 1.0),
            calibration.get('payload_tons', 1.0),
        )
        return calibration

    def _apply_reference_metrics(
        self,
        mode: str,
        distance_km: float,
        speed_kmh: float,
        cost: float,
        co2_emissions: float,
    ) -> Tuple[float, float, float]:
        """
        Calibrate edge speed/cost/co2 from reference tables.
        If no calibration is available, preserves incoming values.
        """
        mode_key = str(mode).strip().lower()
        mode_cal = self.reference_calibration.get(mode_key, {})
        if not mode_cal:
            return speed_kmh, cost, co2_emissions

        ref_speed = float(mode_cal.get('speed_kmh', speed_kmh or 1.0))
        ref_cost_per_km = float(mode_cal.get('cost_per_km', 0.0))
        ref_co2_per_km = float(mode_cal.get('co2_per_km', 0.0))

        if mode_key == 'road':
            ref_cost_per_km *= float(self.reference_calibration.get('diesel_multiplier', 1.0))

        calibrated_speed = max(1.0, ref_speed)
        calibrated_cost = float(distance_km) * max(0.0, ref_cost_per_km)
        calibrated_co2 = float(distance_km) * max(0.0, ref_co2_per_km)
        return calibrated_speed, calibrated_cost, calibrated_co2
        
    def _load_default_config(self) -> Dict:
        """Load default configuration"""
        try:
            with open('config/config.yaml', 'r') as f:
                return yaml.safe_load(f)
        except FileNotFoundError:
            logger.warning("Config file not found, using defaults")
            return self._get_default_config()
    
    def _get_default_config(self) -> Dict:
        """Get default configuration"""
        return {
            'graph': {'max_terminal_snap_km': 25.0},
            'transfer_penalties': {
                'road_to_rail': {'time_hours': 4.0, 'cost_rupees': 2000.0},
                'rail_to_road': {'time_hours': 4.0, 'cost_rupees': 2000.0}
            },
            'road': {'avg_speed_kmh': 40.0, 'max_freight_speed_kmh': 45.0, 'cost_per_km': 8.0, 'co2_per_km': 0.12},
            'rail': {'avg_speed_kmh': 50.0, 'cost_per_km': 3.0, 'co2_per_km': 0.04}
        }
    
    def _init_transfer_penalties(self) -> Dict[str, TransferPenalty]:
        """Initialize transfer penalties"""
        penalties = {}
        for key, penalty_data in self.config['transfer_penalties'].items():
            penalties[key] = TransferPenalty(
                time_hours=penalty_data['time_hours'],
                cost_rupees=penalty_data['cost_rupees'],
                co2_kg=penalty_data.get('co2_kg', 0.0)
            )
        return penalties
    
    def _init_transport_modes(self) -> Dict[str, TransportMode]:
        """Initialize transport modes"""
        modes = {}
        for mode_name, mode_data in self.config.items():
            if mode_name in ['road', 'rail']:
                modes[mode_name] = TransportMode(
                    avg_speed_kmh=mode_data['avg_speed_kmh'],
                    cost_per_km=mode_data['cost_per_km'],
                    co2_per_km=mode_data['co2_per_km']
                )
        return modes
    
    def add_node(
        self,
        node_id: int,
        lat: float,
        lon: float,
        name: str = "",
        node_type: str = "network",
        **kwargs,
    ) -> int:
        """Add a node to the graph with consistent metadata."""
        self.graph.add_node(
            node_id,
            node_id=node_id,
            node_type=str(node_type),
            lat=float(lat),
            lon=float(lon),
            name=str(name) if name is not None else "",
            modes=set(),
            is_terminal=(str(node_type).lower() == 'terminal'),
            **kwargs,
        )  # Available transport modes at this node
        return node_id
    
    def add_edge(self, start_node: int, end_node: int, mode: str, 
                 distance_km: float, speed_kmh: float, 
                 cost: float, co2_emissions: float, **kwargs):
        """Add a transport edge to the graph"""
        for endpoint in (start_node, end_node):
            if endpoint not in self.graph:
                self.add_node(
                    node_id=int(endpoint),
                    lat=0.0,
                    lon=0.0,
                    name=str(endpoint),
                    node_type='network',
                    source='auto_placeholder',
                )
        speed_kmh, cost, co2_emissions = self._apply_reference_metrics(
            mode=mode,
            distance_km=distance_km,
            speed_kmh=speed_kmh,
            cost=cost,
            co2_emissions=co2_emissions,
        )
        travel_time_h = distance_km / speed_kmh
        
        self.graph.add_edge(start_node, end_node,
                           mode=mode,
                           distance_km=distance_km,
                           speed_kmh=speed_kmh,
                           travel_time_h=travel_time_h,
                           cost=cost,
                           co2_emissions=co2_emissions,
                           **kwargs)
        
        # Update node modes
        if 'modes' in self.graph.nodes[start_node]:
            self.graph.nodes[start_node]['modes'].add(mode)
        if 'modes' in self.graph.nodes[end_node]:
            self.graph.nodes[end_node]['modes'].add(mode)
    
    def add_transfer_edge(self, node_id: int, from_mode: str, to_mode: str):
        """Add transfer edge between modes at a node"""
        transfer_key = f"{from_mode}_to_{to_mode}"
        if transfer_key not in self.transfer_penalties:
            logger.warning(f"No transfer penalty defined for {transfer_key}")
            return
        
        penalty = self.transfer_penalties[transfer_key]
        
        # Create transfer node
        transfer_node_id = f"transfer_{node_id}_{from_mode}_{to_mode}"
        if transfer_node_id not in self.graph:
            base = self.graph.nodes[node_id] if node_id in self.graph else {}
            self.graph.add_node(
                transfer_node_id,
                node_id=transfer_node_id,
                node_type='terminal',
                lat=float(base.get('lat', 0.0) or 0.0),
                lon=float(base.get('lon', 0.0) or 0.0),
                name=f"Transfer {from_mode}->{to_mode}",
                modes=set(['transfer']),
                is_terminal=True,
                is_transfer_node=True,
            )
        
        # Add transfer edges with penalties
        self.graph.add_edge(node_id, transfer_node_id,
                           mode='transfer',
                           from_mode=from_mode,
                           to_mode=to_mode,
                           travel_time_h=penalty.time_hours,
                           cost=penalty.cost_rupees,
                           co2_emissions=penalty.co2_kg,
                           is_transfer=True)
        
        self.transfer_nodes[transfer_node_id] = node_id
    
    def load_from_dataframes(self, nodes_df: pd.DataFrame,
                           road_edges_df: pd.DataFrame,
                           rail_edges_df: pd.DataFrame,
                           terminals_df: Optional[pd.DataFrame] = None):
        """Load graph from processed dataframes"""
        logger.info("Loading graph from dataframes")

        self.city_nodes = {}
        self.city_to_node = {}
        self.city_coordinates = {}
        self.terminal_nodes = set()
        self.rail_terminal_nodes = {}

        node_lookup = {}
        has_name = 'name' in nodes_df.columns

        # Faster node loading with itertuples.
        for node in nodes_df.itertuples(index=False):
            try:
                node_id = int(getattr(node, 'id'))
                lat = float(getattr(node, 'lat'))
                lon = float(getattr(node, 'lon'))
            except Exception:
                continue

            name = str(getattr(node, 'name', "")) if has_name else ""
            self.add_node(node_id, lat=lat, lon=lon, name=name, node_type='network', source='osm')
            node_lookup[node_id] = {'lat': lat, 'lon': lon, 'name': name}

        self._add_edges_from_dataframe_fast(road_edges_df, 'road', node_lookup)
        self._add_edges_from_dataframe_fast(rail_edges_df, 'rail', node_lookup)
        self._load_city_dataset_and_mapping(node_lookup)
        self._load_terminal_nodes(terminals_df, node_lookup)
        self._integrate_generated_multimodal_data(node_lookup=node_lookup)

        # Transfer penalties are applied during optimization when mode changes.
        logger.info(f"Graph loaded: {self.graph.number_of_nodes()} nodes, {self.graph.number_of_edges()} edges")
        self._log_multimodal_summary()

    def _load_city_dataset_and_mapping(self, node_lookup: Dict[int, Dict]):
        """
        Load city dataset and map each city to nearest transport-network node.
        Cities are NOT added as graph nodes; they remain selector metadata only.
        """
        self.city_to_node = {}
        self.city_coordinates = {}
        if not node_lookup:
            return

        city_path = self._resolve_city_dataset_path()
        if city_path is None:
            logger.warning(
                "City dataset not found. Expected data/generate_data/cities_with_coordinates.csv "
                "(or cities_with_lat_lon.csv fallback)."
            )
            return

        try:
            cities_df = pd.read_csv(city_path)
        except Exception as exc:
            logger.warning("Failed to read city dataset %s: %s", city_path, exc)
            return

        city_col = 'city' if 'city' in cities_df.columns else None
        lat_col = 'latitude' if 'latitude' in cities_df.columns else ('lat' if 'lat' in cities_df.columns else None)
        lon_col = 'longitude' if 'longitude' in cities_df.columns else ('lon' if 'lon' in cities_df.columns else None)
        if not city_col or not lat_col or not lon_col:
            logger.warning(
                "City dataset %s missing required columns (city, latitude/lat, longitude/lon).",
                city_path.name,
            )
            return

        query_coords: List[Tuple[float, float]] = []
        query_names: List[str] = []
        query_names_display: List[str] = []
        for row in cities_df.itertuples(index=False):
            city_name = self._safe_text(getattr(row, city_col, ""))
            if not city_name:
                continue
            lat = self._safe_float(getattr(row, lat_col, np.nan), default=np.nan)
            lon = self._safe_float(getattr(row, lon_col, np.nan), default=np.nan)
            if np.isnan(lat) or np.isnan(lon):
                continue

            city_key = city_name.lower()
            if city_key in self.city_coordinates:
                continue
            self.city_coordinates[city_key] = (float(lat), float(lon))
            query_names.append(city_key)
            query_names_display.append(city_name)
            query_coords.append((float(lat), float(lon)))

        if not query_coords:
            logger.warning("City dataset %s loaded but no valid coordinates found.", city_path.name)
            return

        nearest_results = self._nearest_nodes_batch_by_coordinates(query_coords, node_lookup)
        mapped = 0
        for idx, nearest in enumerate(nearest_results):
            if nearest is None:
                continue
            node_id, _ = nearest
            city_key = query_names[idx]
            display_name = query_names_display[idx]
            self.city_to_node[city_key] = int(node_id)
            self.city_nodes[city_key] = int(node_id)  # compatibility alias
            mapped += 1

            if node_id in self.graph:
                node_data = self.graph.nodes[node_id]
                mapped_cities = node_data.get('mapped_cities', [])
                if not isinstance(mapped_cities, list):
                    mapped_cities = [str(mapped_cities)]
                if display_name not in mapped_cities:
                    mapped_cities.append(display_name)
                node_data['mapped_cities'] = mapped_cities

        logger.info(
            "Loaded city dataset from %s: %s cities, mapped %s to transport nodes.",
            city_path.name,
            len(self.city_coordinates),
            mapped,
        )

    def _load_terminal_nodes(self, terminals_df: Optional[pd.DataFrame], node_lookup: Dict[int, Dict]):
        """
        Load intermodal terminal anchors.
        Priority:
          1) explicit node_id when valid
          2) nearest graph node from terminal lat/lon
        """
        self.terminal_nodes = set()
        self.terminal_mapping_report = {
            'rows_total': 0,
            'node_id_hits': 0,
            'coordinate_hits': 0,
            'coordinate_rejected_far': 0,
            'invalid_rows': 0,
        }
        if terminals_df is None or terminals_df.empty:
            return

        self.terminal_mapping_report['rows_total'] = int(len(terminals_df))
        mapped_nodes: Set[int] = set()
        snap_threshold_km = self._terminal_snap_threshold_km()

        # Preferred explicit node_id mapping.
        if 'node_id' in terminals_df.columns:
            for value in terminals_df['node_id']:
                node_id = self._safe_int(value, default=0)
                if node_id and node_id in self.graph:
                    mapped_nodes.add(node_id)
                    self.terminal_mapping_report['node_id_hits'] += 1

        # Coordinate fallback mapping for missing/invalid node_id rows.
        lat_col = 'lat' if 'lat' in terminals_df.columns else None
        lon_col = 'lon' if 'lon' in terminals_df.columns else None
        if lat_col and lon_col:
            unresolved_coords: List[Tuple[float, float]] = []
            for row in terminals_df.itertuples(index=False):
                node_id = self._safe_int(getattr(row, 'node_id', 0), default=0)
                if node_id and node_id in self.graph:
                    continue

                lat = self._safe_float(getattr(row, lat_col, None), default=np.nan)
                lon = self._safe_float(getattr(row, lon_col, None), default=np.nan)
                if np.isnan(lat) or np.isnan(lon):
                    self.terminal_mapping_report['invalid_rows'] += 1
                    continue
                unresolved_coords.append((float(lat), float(lon)))

            if unresolved_coords:
                nearest_results = self._nearest_nodes_batch_by_coordinates(unresolved_coords, node_lookup)
                for nearest in nearest_results:
                    if nearest is None:
                        self.terminal_mapping_report['invalid_rows'] += 1
                        continue
                    nearest_id, snap_km = nearest
                    if snap_km > snap_threshold_km:
                        self.terminal_mapping_report['coordinate_rejected_far'] += 1
                        continue
                    mapped_nodes.add(nearest_id)
                    self.terminal_mapping_report['coordinate_hits'] += 1

        for node_id in mapped_nodes:
            if node_id in self.graph:
                node_data = self.graph.nodes[node_id]
                node_data['is_terminal'] = True
                node_data['node_type'] = 'terminal'
                node_data['node_id'] = int(node_id)
                if 'name' not in node_data:
                    node_data['name'] = ""
                if 'lat' not in node_data:
                    node_data['lat'] = np.nan
                if 'lon' not in node_data:
                    node_data['lon'] = np.nan

        self.terminal_nodes = mapped_nodes
        self.terminal_mapping_report['mapped_unique_nodes'] = int(len(self.terminal_nodes))
        if self.terminal_nodes:
            logger.info("Loaded %s intermodal terminal nodes", len(self.terminal_nodes))
        else:
            logger.warning("intermodal_terminals.csv found but no terminal nodes could be mapped.")

    def _integrate_generated_multimodal_data(self, node_lookup: Optional[Dict[int, Dict]] = None):
        """
        Integrate optional generated multimodal datasets:
          - cities_with_coordinates.csv / cities_with_lat_lon.csv
          - rail_terminals.csv
          - rail_edges.csv
          - city_terminal_mapping.csv
        Existing OSM road/rail graph remains unchanged; these are additive.
        """
        base_dir = self._resolve_generated_data_dir()
        cities_path = self._resolve_city_dataset_path()
        terminals_path = base_dir / 'rail_terminals.csv'
        rail_edges_path = base_dir / 'rail_edges.csv'
        city_map_path = base_dir / 'city_terminal_mapping.csv'

        required = [terminals_path, rail_edges_path, city_map_path]
        if cities_path is None:
            required = [base_dir / 'cities_with_coordinates.csv'] + required
        else:
            required = [cities_path] + required
        missing = [str(p.name) for p in required if not p.exists()]
        if missing:
            logger.info(
                "Generated multimodal dataset not fully available in %s (missing: %s). Skipping additive city-terminal integration.",
                base_dir,
                ", ".join(missing),
            )
            return

        try:
            cities_df = pd.read_csv(cities_path) if cities_path is not None and cities_path.exists() else pd.DataFrame()
            terminals_df = pd.read_csv(terminals_path)
            rail_df = pd.read_csv(rail_edges_path)
            city_map_df = pd.read_csv(city_map_path)
        except Exception as exc:
            logger.warning("Failed to read generated multimodal datasets from %s: %s", base_dir, exc)
            return

        self._add_generated_terminal_nodes(terminals_df)
        self._add_generated_terminal_fallback_nodes(cities_df, city_map_df, rail_df)
        self._add_generated_rail_edges(rail_df)
        self._add_generated_city_terminal_edges(city_map_df)

    def _add_generated_city_nodes(self, cities_df: pd.DataFrame):
        """Legacy no-op: cities are mapped to existing transport nodes, not added as graph nodes."""
        _ = cities_df
        return

    def _add_generated_terminal_nodes(self, terminals_df: pd.DataFrame):
        """Add synthetic rail terminal nodes from generated terminal dataset."""
        if terminals_df is None or terminals_df.empty:
            return

        city_col = 'city' if 'city' in terminals_df.columns else None
        code_col = 'station_code' if 'station_code' in terminals_df.columns else (
            'terminal' if 'terminal' in terminals_df.columns else None
        )
        lat_col = 'lat' if 'lat' in terminals_df.columns else ('latitude' if 'latitude' in terminals_df.columns else None)
        lon_col = 'lon' if 'lon' in terminals_df.columns else ('longitude' if 'longitude' in terminals_df.columns else None)
        if not code_col or not lat_col or not lon_col:
            logger.warning("rail_terminals.csv missing required columns (station_code/terminal, lat/lon).")
            return

        for row in terminals_df.itertuples(index=False):
            station_code = self._safe_text(getattr(row, code_col, "")).upper()
            if not station_code or station_code in self.rail_terminal_nodes:
                continue

            terminal_city = self._safe_text(getattr(row, city_col, "")).lower() if city_col else ""
            lat = self._safe_float(getattr(row, lat_col, np.nan), default=np.nan)
            lon = self._safe_float(getattr(row, lon_col, np.nan), default=np.nan)
            if np.isnan(lat) or np.isnan(lon):
                continue

            node_id = self._new_synthetic_node_id()
            city_display = terminal_city.title() if terminal_city else station_code
            terminal_name = f"{city_display} Terminal"
            self.add_node(
                node_id=node_id,
                lat=float(lat),
                lon=float(lon),
                name=terminal_name,
                node_type='terminal',
                station_code=station_code,
                city=terminal_city,
                source='generate_data',
            )
            self.graph.nodes[node_id]['modes'] = {'rail'}
            self.rail_terminal_nodes[station_code] = int(node_id)
            self.terminal_nodes.add(int(node_id))

    def _add_generated_terminal_fallback_nodes(
        self,
        cities_df: pd.DataFrame,
        city_map_df: pd.DataFrame,
        rail_df: pd.DataFrame,
    ):
        """
        Add missing terminal nodes from city-terminal mapping when rail_terminals.csv lacks station rows.
        Uses city coordinates from cities_with_lat_lon.csv.
        """
        if cities_df is None or cities_df.empty or city_map_df is None or city_map_df.empty:
            return

        city_col = 'city' if 'city' in cities_df.columns else None
        lat_col = 'latitude' if 'latitude' in cities_df.columns else ('lat' if 'lat' in cities_df.columns else None)
        lon_col = 'longitude' if 'longitude' in cities_df.columns else ('lon' if 'lon' in cities_df.columns else None)
        if not city_col or not lat_col or not lon_col:
            return

        city_coords: Dict[str, Tuple[float, float]] = {}
        for row in cities_df.itertuples(index=False):
            city_name = self._safe_text(getattr(row, city_col, "")).lower()
            if not city_name or city_name in city_coords:
                continue
            lat = self._safe_float(getattr(row, lat_col, np.nan), default=np.nan)
            lon = self._safe_float(getattr(row, lon_col, np.nan), default=np.nan)
            if np.isnan(lat) or np.isnan(lon):
                continue
            city_coords[city_name] = (float(lat), float(lon))

        map_city_col = 'city' if 'city' in city_map_df.columns else None
        terminal_col = 'terminal' if 'terminal' in city_map_df.columns else (
            'station_code' if 'station_code' in city_map_df.columns else None
        )
        if not map_city_col or not terminal_col:
            return

        fallback_added = 0
        added_codes: Set[str] = set()

        def _add_terminal_node(terminal_code: str, city_name: str, coords: Tuple[float, float], source_tag: str) -> bool:
            nonlocal fallback_added
            if terminal_code in self.rail_terminal_nodes:
                return False
            node_id = self._new_synthetic_node_id()
            city_display = city_name.title() if city_name else terminal_code
            terminal_name = f"{city_display} Terminal"
            self.add_node(
                node_id=node_id,
                lat=float(coords[0]),
                lon=float(coords[1]),
                name=terminal_name,
                node_type='terminal',
                station_code=terminal_code,
                city=city_name,
                source=source_tag,
            )
            self.graph.nodes[node_id]['modes'] = {'rail'}
            self.rail_terminal_nodes[terminal_code] = int(node_id)
            self.terminal_nodes.add(int(node_id))
            fallback_added += 1
            added_codes.add(terminal_code)
            return True

        for row in city_map_df.itertuples(index=False):
            city_name = self._safe_text(getattr(row, map_city_col, "")).lower()
            terminal_code = self._safe_text(getattr(row, terminal_col, "")).upper()
            if not city_name or not terminal_code:
                continue
            coords = city_coords.get(city_name)
            if not coords:
                continue

            _add_terminal_node(terminal_code, city_name, coords, 'generate_data_fallback')

        # Add remaining station codes seen in rail_edges.csv using conservative code->city aliases.
        code_city_alias = {
            'ANND': 'anand',
            'BH': 'bharuch',
            'DD': 'daund',
            'JBP': 'jabalpur',
            'KRD': 'karad',
            'MSH': 'mehsana',
            'PBR': 'porbandar',
            'PNU': 'palanpur',
            'STR': 'satara',
            'SUR': 'surat',
            'VAPI': 'vapi',
        }
        if rail_df is not None and not rail_df.empty:
            from_col = 'from_station' if 'from_station' in rail_df.columns else None
            to_col = 'to_station' if 'to_station' in rail_df.columns else None
            if from_col and to_col:
                station_codes: Set[str] = set()
                for row in rail_df.itertuples(index=False):
                    code_from = self._safe_text(getattr(row, from_col, "")).upper()
                    code_to = self._safe_text(getattr(row, to_col, "")).upper()
                    if code_from:
                        station_codes.add(code_from)
                    if code_to:
                        station_codes.add(code_to)

                for code in sorted(station_codes):
                    if code in self.rail_terminal_nodes:
                        continue
                    city_name = code_city_alias.get(code)
                    if not city_name:
                        continue
                    coords = city_coords.get(city_name)
                    if not coords:
                        continue
                    _add_terminal_node(code, city_name, coords, 'generate_data_alias')

                # Final fallback: infer missing station coordinates from connected known stations.
                pending = {code for code in station_codes if code not in self.rail_terminal_nodes}
                if pending:
                    edge_pairs: List[Tuple[str, str]] = []
                    for row in rail_df.itertuples(index=False):
                        code_from = self._safe_text(getattr(row, from_col, "")).upper()
                        code_to = self._safe_text(getattr(row, to_col, "")).upper()
                        if code_from and code_to:
                            edge_pairs.append((code_from, code_to))

                    progress = True
                    while pending and progress:
                        progress = False
                        for code in sorted(list(pending)):
                            neighbor_coords: List[Tuple[float, float]] = []
                            for code_from, code_to in edge_pairs:
                                neighbor_code = None
                                if code_from == code and code_to in self.rail_terminal_nodes:
                                    neighbor_code = code_to
                                elif code_to == code and code_from in self.rail_terminal_nodes:
                                    neighbor_code = code_from
                                if not neighbor_code:
                                    continue
                                neighbor_node = self.rail_terminal_nodes.get(neighbor_code)
                                if neighbor_node is None or neighbor_node not in self.graph:
                                    continue
                                node_data = self.graph.nodes[neighbor_node]
                                lat = self._safe_float(node_data.get('lat', np.nan), default=np.nan)
                                lon = self._safe_float(node_data.get('lon', np.nan), default=np.nan)
                                if np.isnan(lat) or np.isnan(lon):
                                    continue
                                neighbor_coords.append((float(lat), float(lon)))

                            if not neighbor_coords:
                                continue
                            lat_mean = float(np.mean([p[0] for p in neighbor_coords]))
                            lon_mean = float(np.mean([p[1] for p in neighbor_coords]))
                            if _add_terminal_node(code, code.lower(), (lat_mean, lon_mean), 'generate_data_inferred'):
                                pending.remove(code)
                                progress = True
                    if pending:
                        logger.warning(
                            "Unable to infer coordinates for %s terminal codes from generated datasets: %s",
                            len(pending),
                            ", ".join(sorted(list(pending))[:20]),
                        )

        if fallback_added:
            logger.info(
                "Added %s fallback terminal nodes (mapping + aliases). Codes: %s",
                fallback_added,
                ", ".join(sorted(added_codes)[:25]),
            )

    def _add_generated_rail_edges(self, rail_df: pd.DataFrame):
        """Add rail edges between generated terminal nodes."""
        if rail_df is None or rail_df.empty:
            return

        from_col = 'from_station' if 'from_station' in rail_df.columns else None
        to_col = 'to_station' if 'to_station' in rail_df.columns else None
        dist_col = 'distance_km' if 'distance_km' in rail_df.columns else None
        time_col = 'time_hr' if 'time_hr' in rail_df.columns else ('time_h' if 'time_h' in rail_df.columns else None)
        if not from_col or not to_col or not dist_col:
            logger.warning("rail_edges.csv missing required columns (from_station, to_station, distance_km).")
            return

        rail_mode = self.transport_modes.get('rail', TransportMode(50.0, 3.0, 0.04))

        for row in rail_df.itertuples(index=False):
            from_station = self._safe_text(getattr(row, from_col, "")).upper()
            to_station = self._safe_text(getattr(row, to_col, "")).upper()
            if not from_station or not to_station:
                continue
            if from_station not in self.rail_terminal_nodes or to_station not in self.rail_terminal_nodes:
                continue

            distance_km = self._safe_float(getattr(row, dist_col, 0.0), default=0.0)
            if distance_km <= 0:
                continue
            time_hr = self._safe_float(getattr(row, time_col, 0.0), default=0.0) if time_col else 0.0
            speed_kmh = (distance_km / time_hr) if time_hr > 0 else float(rail_mode.avg_speed_kmh)
            if speed_kmh <= 0:
                speed_kmh = float(rail_mode.avg_speed_kmh)

            self.add_edge(
                start_node=self.rail_terminal_nodes[from_station],
                end_node=self.rail_terminal_nodes[to_station],
                mode='rail',
                distance_km=float(distance_km),
                speed_kmh=float(speed_kmh),
                cost=float(distance_km) * float(rail_mode.cost_per_km),
                co2_emissions=float(distance_km) * float(rail_mode.co2_per_km),
                transport='rail',
                dataset='generate_data',
                from_station=from_station,
                to_station=to_station,
                transfer=False,
            )

    def _add_generated_city_terminal_edges(self, city_map_df: pd.DataFrame):
        """Add bidirectional road-transfer edges between mapped city network nodes and rail terminals."""
        if city_map_df is None or city_map_df.empty:
            return

        city_col = 'city' if 'city' in city_map_df.columns else None
        terminal_col = 'terminal' if 'terminal' in city_map_df.columns else (
            'station_code' if 'station_code' in city_map_df.columns else None
        )
        dist_col = 'distance_km' if 'distance_km' in city_map_df.columns else None
        if not city_col or not terminal_col or not dist_col:
            logger.warning("city_terminal_mapping.csv missing required columns (city, terminal, distance_km).")
            return

        road_mode = self.transport_modes.get('road', TransportMode(40.0, 8.0, 0.12))

        for row in city_map_df.itertuples(index=False):
            city_name = self._safe_text(getattr(row, city_col, ""))
            terminal_code = self._safe_text(getattr(row, terminal_col, "")).upper()
            if not city_name or not terminal_code:
                continue

            city_node = self.city_to_node.get(city_name.lower())
            terminal_node = self.rail_terminal_nodes.get(terminal_code)
            if city_node is None or terminal_node is None:
                continue

            distance_km = self._safe_float(getattr(row, dist_col, 0.0), default=0.0)
            if distance_km <= 0:
                continue

            speed_kmh = float(road_mode.avg_speed_kmh)
            cost = float(distance_km) * float(road_mode.cost_per_km)
            co2 = float(distance_km) * float(road_mode.co2_per_km)

            # city -> terminal
            self.add_edge(
                start_node=int(city_node),
                end_node=int(terminal_node),
                mode='road',
                distance_km=float(distance_km),
                speed_kmh=speed_kmh,
                cost=cost,
                co2_emissions=co2,
                transport='road',
                transfer=True,
                dataset='generate_data',
            )
            # terminal -> city
            self.add_edge(
                start_node=int(terminal_node),
                end_node=int(city_node),
                mode='road',
                distance_km=float(distance_km),
                speed_kmh=speed_kmh,
                cost=cost,
                co2_emissions=co2,
                transport='road',
                transfer=True,
                dataset='generate_data',
            )

    def _city_backbone_snap_threshold_km(self) -> float:
        """Max allowed generated-city to OSM-backbone connector distance in km."""
        try:
            value = float(self.config.get('graph', {}).get('max_city_snap_km', 75.0))
            return max(1.0, value)
        except Exception:
            return 75.0

    def _connect_generated_cities_to_osm_backbone(self, node_lookup: Dict[int, Dict]):
        """
        Connect each generated city node to nearest OSM graph node.
        This keeps city selectors routable over full road backbone while preserving
        city->terminal multimodal paths.
        """
        if not self.city_nodes or not node_lookup:
            return

        road_mode = self.transport_modes.get('road', TransportMode(40.0, 8.0, 0.12))
        max_snap_km = self._city_backbone_snap_threshold_km()
        city_items = sorted(self.city_nodes.items(), key=lambda x: x[0])
        coords: List[Tuple[float, float]] = []
        city_node_ids: List[int] = []

        for _, city_node in city_items:
            if city_node not in self.graph:
                continue
            node_data = self.graph.nodes[city_node]
            lat = self._safe_float(node_data.get('lat', np.nan), default=np.nan)
            lon = self._safe_float(node_data.get('lon', np.nan), default=np.nan)
            if np.isnan(lat) or np.isnan(lon):
                continue
            city_node_ids.append(int(city_node))
            coords.append((float(lat), float(lon)))

        if not coords:
            return

        nearest = self._nearest_nodes_batch_by_coordinates(coords, node_lookup)
        added_links = 0
        skipped_far = 0
        for idx, result in enumerate(nearest):
            city_node = city_node_ids[idx]
            if result is None:
                continue
            osm_node, snap_km = result
            if int(osm_node) == int(city_node):
                continue
            if float(snap_km) > max_snap_km:
                skipped_far += 1
                continue

            forward_existing = self.graph.get_edge_data(int(city_node), int(osm_node)) or {}
            if any(bool(attrs.get('is_city_connector', False)) for attrs in forward_existing.values()):
                continue

            connector_km = max(0.1, float(snap_km))
            speed_kmh = max(5.0, float(road_mode.avg_speed_kmh))
            cost = connector_km * float(road_mode.cost_per_km)
            co2 = connector_km * float(road_mode.co2_per_km)

            self.add_edge(
                start_node=int(city_node),
                end_node=int(osm_node),
                mode='road',
                distance_km=connector_km,
                speed_kmh=speed_kmh,
                cost=cost,
                co2_emissions=co2,
                transport='road',
                transfer=False,
                is_city_connector=True,
                dataset='generate_data_connector',
            )
            self.add_edge(
                start_node=int(osm_node),
                end_node=int(city_node),
                mode='road',
                distance_km=connector_km,
                speed_kmh=speed_kmh,
                cost=cost,
                co2_emissions=co2,
                transport='road',
                transfer=False,
                is_city_connector=True,
                dataset='generate_data_connector',
            )
            added_links += 2

        logger.info(
            "Generated city backbone connectors: added_edges=%s skipped_far=%s threshold_km=%.1f",
            added_links,
            skipped_far,
            max_snap_km,
        )

    def _log_multimodal_summary(self):
        """Log graph composition summary including generated city-terminal overlays."""
        road_edges = sum(1 for _, _, data in self.graph.edges(data=True) if data.get('mode') == 'road')
        rail_edges = sum(1 for _, _, data in self.graph.edges(data=True) if data.get('mode') == 'rail')
        transfer_edges = sum(
            1 for _, _, data in self.graph.edges(data=True)
            if bool(data.get('transfer', False)) or data.get('mode') == 'transfer'
        )
        city_count = int(len(self.city_to_node))
        transport_nodes = int(self.graph.number_of_nodes())
        terminal_nodes = sum(1 for _, data in self.graph.nodes(data=True) if data.get('node_type') == 'terminal')

        logger.info("Graph summary:")
        logger.info("Cities: %s", city_count)
        logger.info("Transport nodes: %s", transport_nodes)
        logger.info("Terminals: %s", terminal_nodes)
        logger.info("Road edges: %s", road_edges)
        logger.info("Rail edges: %s", rail_edges)
        logger.info("Transfer edges: %s", transfer_edges)

    def _terminal_snap_threshold_km(self) -> float:
        """Max allowed terminal coordinate->node snap distance in km."""
        try:
            value = float(self.config.get('graph', {}).get('max_terminal_snap_km', 25.0))
            return max(1.0, value)
        except Exception:
            return 25.0

    def _haversine_km(self, lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        """Great-circle distance in kilometers."""
        dlat = radians(lat2 - lat1)
        dlon = radians(lon2 - lon1)
        a = sin(dlat / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
        c = 2 * atan2(sqrt(a), sqrt(1 - a))
        return 6371.0 * c

    def _nearest_node_by_coordinates(
        self, lat: float, lon: float, node_lookup: Dict[int, Dict]
    ) -> Optional[Tuple[int, float]]:
        """Find nearest graph node id and snap distance (km) to the provided coordinates."""
        best_node = None
        best_dist = float('inf')
        for node_id, info in node_lookup.items():
            nlat = info.get('lat')
            nlon = info.get('lon')
            if nlat is None or nlon is None:
                continue
            try:
                dist = self._haversine_km(float(lat), float(lon), float(nlat), float(nlon))
            except Exception:
                continue
            if dist < best_dist:
                best_dist = dist
                best_node = node_id
        if best_node is None:
            return None
        return int(best_node), float(best_dist)

    def _nearest_nodes_batch_by_coordinates(
        self, coords: List[Tuple[float, float]], node_lookup: Dict[int, Dict]
    ) -> List[Optional[Tuple[int, float]]]:
        """Batch nearest-node resolution for many coordinates."""
        if not coords:
            return []

        if cKDTree is None:
            return [self._nearest_node_by_coordinates(lat, lon, node_lookup) for lat, lon in coords]

        node_ids: List[int] = []
        node_points: List[Tuple[float, float]] = []
        for node_id, info in node_lookup.items():
            nlat = info.get('lat')
            nlon = info.get('lon')
            if nlat is None or nlon is None:
                continue
            try:
                node_ids.append(int(node_id))
                node_points.append((float(nlat), float(nlon)))
            except Exception:
                continue

        if not node_points:
            return [None] * len(coords)

        points_arr = np.asarray(node_points, dtype=np.float64)
        query_arr = np.asarray(coords, dtype=np.float64)
        tree = cKDTree(points_arr)
        _, idxs = tree.query(query_arr, k=1)
        idxs = np.atleast_1d(idxs)

        results: List[Optional[Tuple[int, float]]] = []
        for i, idx in enumerate(idxs):
            try:
                point_idx = int(idx)
                nearest_id = int(node_ids[point_idx])
                qlat, qlon = coords[i]
                nlat, nlon = points_arr[point_idx]
                snap_km = self._haversine_km(float(qlat), float(qlon), float(nlat), float(nlon))
                results.append((nearest_id, float(snap_km)))
            except Exception:
                results.append(None)

        return results

    def is_terminal_node(self, node_id: int) -> bool:
        """Return True when node is mapped as intermodal terminal."""
        try:
            return int(node_id) in self.terminal_nodes
        except Exception:
            return False

    def _add_edges_from_dataframe_fast(self, edges_df: pd.DataFrame, mode: str, node_lookup: Dict[int, Dict]):
        """Load edges using faster tuple iteration; fallback to legacy normalizer when needed."""
        if edges_df is None or edges_df.empty:
            return

        canonical_required = {'start_node', 'end_node', 'distance_km', 'speed_kmh', 'cost', 'co2_emissions'}

        if canonical_required.issubset(edges_df.columns):
            default_speed = self.transport_modes.get(mode, TransportMode(60.0, 8.0, 0.12)).avg_speed_kmh

            for idx, edge in enumerate(edges_df.itertuples(index=False), start=1):
                start_node = self._safe_int(getattr(edge, 'start_node', 0))
                end_node = self._safe_int(getattr(edge, 'end_node', 0))
                if start_node == 0 and end_node == 0:
                    continue

                distance_km = self._safe_float(getattr(edge, 'distance_km', 0.0))
                speed_kmh = self._safe_float(getattr(edge, 'speed_kmh', default_speed), default_speed)
                if speed_kmh <= 0:
                    speed_kmh = default_speed

                cost = self._safe_float(getattr(edge, 'cost', 0.0))
                co2_emissions = self._safe_float(getattr(edge, 'co2_emissions', 0.0))

                start_info = node_lookup.get(start_node, {})
                end_info = node_lookup.get(end_node, {})

                self.add_edge(
                    start_node=start_node,
                    end_node=end_node,
                    mode=mode,
                    distance_km=distance_km,
                    speed_kmh=speed_kmh,
                    cost=cost,
                    co2_emissions=co2_emissions,
                    way_id=getattr(edge, 'way_id', ''),
                    way_name=getattr(edge, 'way_name', ''),
                    highway_type=getattr(edge, 'highway_type', ''),
                    railway_type=getattr(edge, 'railway_type', ''),
                    start_lat=self._safe_float(getattr(edge, 'start_lat', start_info.get('lat', 0.0))),
                    start_lon=self._safe_float(getattr(edge, 'start_lon', start_info.get('lon', 0.0))),
                    end_lat=self._safe_float(getattr(edge, 'end_lat', end_info.get('lat', 0.0))),
                    end_lon=self._safe_float(getattr(edge, 'end_lon', end_info.get('lon', 0.0))),
                )

                if idx % 300000 == 0:
                    logger.info("Loaded %s %s edges", idx, mode)
            return

        # Legacy schema fallback.
        for _, edge in edges_df.iterrows():
            edge_data = self._normalize_edge_row(edge, mode, node_lookup)
            self.add_edge(**edge_data)


    def _safe_float(self, value: Optional[float], default: float = 0.0) -> float:
        """Convert value to float with a default fallback."""
        try:
            if pd.isna(value):
                return default
            return float(value)
        except Exception:
            return default

    def _safe_int(self, value: Optional[int], default: int = 0) -> int:
        """Convert value to int with a default fallback."""
        try:
            if pd.isna(value):
                return default
            return int(value)
        except Exception:
            return default

    def _normalize_edge_row(self, edge: pd.Series, mode: str, node_lookup: Dict[int, Dict]) -> Dict:
        """
        Normalize canonical and legacy edge schemas into the add_edge signature.
        Supported canonical columns:
          - start_node, end_node, distance_km, speed_kmh, cost, co2_emissions
        Supported legacy columns:
          - from, to, distance, time, cost, co2
        """
        edge_dict = edge.to_dict()

        # Node IDs
        if 'start_node' in edge_dict and 'end_node' in edge_dict:
            start_node = self._safe_int(edge_dict.get('start_node'))
            end_node = self._safe_int(edge_dict.get('end_node'))
        else:
            start_node = self._safe_int(edge_dict.get('from'))
            end_node = self._safe_int(edge_dict.get('to'))

        # Distances/times/speed
        if 'distance_km' in edge_dict:
            distance_km = self._safe_float(edge_dict.get('distance_km'))
        else:
            distance_km = self._safe_float(edge_dict.get('distance'))

        if 'speed_kmh' in edge_dict:
            speed_kmh = self._safe_float(edge_dict.get('speed_kmh'))
        else:
            travel_time_h = self._safe_float(
                edge_dict.get('travel_time_h', edge_dict.get('time')),
                default=0.0
            )
            default_speed = self.transport_modes.get(mode, TransportMode(60.0, 8.0, 0.12)).avg_speed_kmh
            speed_kmh = (distance_km / travel_time_h) if travel_time_h > 0 else default_speed
            if speed_kmh <= 0:
                speed_kmh = default_speed

        # Cost and emissions
        cost = self._safe_float(edge_dict.get('cost'))
        if 'co2_emissions' in edge_dict:
            co2_emissions = self._safe_float(edge_dict.get('co2_emissions'))
        else:
            co2_emissions = self._safe_float(edge_dict.get('co2'))

        # Preserve metadata and ensure coordinates are available for enhanced analytics.
        kwargs = {
            'way_id': edge_dict.get('way_id', ''),
            'way_name': edge_dict.get('way_name', ''),
            'highway_type': edge_dict.get('highway_type', ''),
            'railway_type': edge_dict.get('railway_type', '')
        }

        start_info = node_lookup.get(start_node, {})
        end_info = node_lookup.get(end_node, {})

        kwargs['start_lat'] = self._safe_float(edge_dict.get('start_lat', start_info.get('lat', 0.0)))
        kwargs['start_lon'] = self._safe_float(edge_dict.get('start_lon', start_info.get('lon', 0.0)))
        kwargs['end_lat'] = self._safe_float(edge_dict.get('end_lat', end_info.get('lat', 0.0)))
        kwargs['end_lon'] = self._safe_float(edge_dict.get('end_lon', end_info.get('lon', 0.0)))

        return {
            'start_node': start_node,
            'end_node': end_node,
            'mode': mode,
            'distance_km': distance_km,
            'speed_kmh': speed_kmh,
            'cost': cost,
            'co2_emissions': co2_emissions,
            **kwargs
        }
    
    def _add_transfer_edges(self):
        """Legacy utility for synthetic transfer-edge injection (not used by runtime optimizer)."""
        for node_id in self.graph.nodes():
            node_modes = self.graph.nodes[node_id].get('modes', set())
            
            # Add transfers between road and rail if both available
            if 'road' in node_modes and 'rail' in node_modes:
                self.add_transfer_edge(node_id, 'road', 'rail')
                self.add_transfer_edge(node_id, 'rail', 'road')

    def get_node_metadata(self, node_id: int) -> Dict[str, Any]:
        """Return node metadata with stable keys for UI display."""
        if node_id not in self.graph:
            return {
                'node_id': node_id,
                'node_type': 'network',
                'name': str(node_id),
                'lat': np.nan,
                'lon': np.nan,
            }
        data = self.graph.nodes[node_id]
        return {
            'node_id': data.get('node_id', node_id),
            'node_type': data.get('node_type', 'network'),
            'name': data.get('name', ''),
            'lat': data.get('lat', np.nan),
            'lon': data.get('lon', np.nan),
            'station_code': data.get('station_code', ''),
            'city': data.get('city', ''),
        }

    def get_city_lookup(self) -> Dict[str, Tuple[float, float]]:
        """City coordinate lookup loaded from dedicated city dataset."""
        return dict(self.city_coordinates)

    def get_city_to_node_map(self) -> Dict[str, int]:
        """City -> nearest transport node mapping."""
        return dict(self.city_to_node)

    def get_node_display_name(self, node_id: int) -> str:
        """Human-readable node label for UI route rendering."""
        meta = self.get_node_metadata(node_id)
        node_type = str(meta.get('node_type', 'network')).strip().lower()
        raw_name = str(meta.get('name', '') or '').strip()
        station_code = str(meta.get('station_code', '') or '').strip()
        city_name = str(meta.get('city', '') or '').strip()

        def _title(text: str) -> str:
            token = str(text or '').strip()
            return token.title() if token else token

        if node_type == 'terminal':
            if raw_name:
                return _title(raw_name)
            if city_name:
                return f"{_title(city_name)} Terminal"
            if station_code:
                return f"{station_code.upper()} Terminal"
            return f"Terminal {meta.get('node_id', node_id)}"

        if raw_name:
            return _title(raw_name)
        return f"Node {meta.get('node_id', node_id)}"
    
    def get_neighbors(self, node_id: int, mode: Optional[str] = None) -> List[int]:
        """Get neighboring nodes, optionally filtered by transport mode"""
        neighbors = []
        
        for neighbor in self.graph.neighbors(node_id):
            edge_data = self.graph.get_edge_data(node_id, neighbor)
            
            # Handle multi-edges
            if edge_data:
                for edge_key, edge_attrs in edge_data.items():
                    if mode is None or edge_attrs.get('mode') == mode:
                        neighbors.append(neighbor)
                        break
        
        return neighbors
    
    def get_edge_attributes(self, start_node: int, end_node: int) -> Dict:
        """Get all attributes for edges between two nodes"""
        edge_data = self.graph.get_edge_data(start_node, end_node)
        if edge_data:
            return list(edge_data.values())
        return []
    
    def calculate_path_metrics(self, path: List[int]) -> Dict[str, float]:
        """Calculate total metrics for a given path"""
        if len(path) < 2:
            return {'time': 0, 'cost': 0, 'co2': 0, 'distance': 0, 'transfers': 0}
        
        total_time = 0
        total_cost = 0
        total_co2 = 0
        total_distance = 0
        transfers = 0
        current_mode = None
        
        for i in range(len(path) - 1):
            start_node = path[i]
            end_node = path[i + 1]
            
            edge_attrs = self.get_edge_attributes(start_node, end_node)
            if edge_attrs:
                edge = edge_attrs[0]  # Take first edge
                
                total_time += edge.get('travel_time_h', 0)
                total_cost += edge.get('cost', 0)
                total_co2 += edge.get('co2_emissions', 0)
                total_distance += edge.get('distance_km', 0)
                
                # Count transfers
                edge_mode = edge.get('mode')
                if edge_mode == 'transfer':
                    transfers += 1
                elif current_mode and current_mode != edge_mode:
                    transfers += 1
                current_mode = edge_mode
        
        return {
            'time': total_time,
            'cost': total_cost,
            'co2': total_co2,
            'distance': total_distance,
            'transfers': transfers
        }
    
    def get_subgraph(self, node_ids: List[int]) -> nx.MultiDiGraph:
        """Extract subgraph containing specified nodes"""
        return self.graph.subgraph(node_ids).copy()
    
    def get_graph_stats(self) -> Dict:
        """Get graph statistics"""
        road_edges = sum(1 for _, _, data in self.graph.edges(data=True) 
                        if data.get('mode') == 'road')
        rail_edges = sum(1 for _, _, data in self.graph.edges(data=True) 
                        if data.get('mode') == 'rail')
        transfer_edges = sum(1 for _, _, data in self.graph.edges(data=True) 
                           if data.get('mode') == 'transfer' or bool(data.get('transfer', False)))
        
        nodes_with_road = sum(1 for _, data in self.graph.nodes(data=True) 
                            if 'road' in data.get('modes', set()))
        nodes_with_rail = sum(1 for _, data in self.graph.nodes(data=True) 
                            if 'rail' in data.get('modes', set()))
        
        return {
            'total_nodes': self.graph.number_of_nodes(),
            'total_edges': self.graph.number_of_edges(),
            'road_edges': road_edges,
            'rail_edges': rail_edges,
            'transfer_edges': transfer_edges,
            'nodes_with_road': nodes_with_road,
            'nodes_with_rail': nodes_with_rail,
            'nodes_with_both': len([n for n, d in self.graph.nodes(data=True) 
                                  if len(d.get('modes', set())) > 1])
        }


def main():
    """Test the graph builder"""
    # Create a simple test graph
    graph = MultiModalGraph()
    
    # Add some test nodes
    node1 = graph.add_node(1, 19.0760, 72.8777, "Mumbai")
    node2 = graph.add_node(2, 18.5204, 73.8567, "Pune")
    node3 = graph.add_node(3, 23.0225, 72.5714, "Ahmedabad")
    
    # Add road edges
    graph.add_edge(node1, node2, 'road', 150, 60, 1200, 18)
    graph.add_edge(node2, node3, 'road', 500, 60, 4000, 60)
    
    # Add rail edges
    graph.add_edge(node1, node3, 'rail', 480, 80, 1440, 19.2)
    
    # Add transfer edges
    graph.add_transfer_edge(node1, 'road', 'rail')
    graph.add_transfer_edge(node3, 'rail', 'road')
    
    # Print stats
    stats = graph.get_graph_stats()
    print("Graph Statistics:")
    for key, value in stats.items():
        print(f"  {key}: {value}")
    
    # Test path calculation
    path = [node1, node3]
    metrics = graph.calculate_path_metrics(path)
    print(f"\nPath metrics for {path}:")
    for key, value in metrics.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
