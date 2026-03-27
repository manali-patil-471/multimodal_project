"""
OSM Data Parser for Multi-Modal Transportation Network

Extracts road and rail network data from OpenStreetMap PBF files
and converts them into a unified multi-modal graph structure.
"""

import osmium
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Set
import logging
from pathlib import Path
from collections import defaultdict

try:
    from scipy.spatial import cKDTree
except Exception:  # pragma: no cover
    cKDTree = None

logger = logging.getLogger(__name__)

class OSMWayHandler(osmium.SimpleHandler):
    """First-pass handler to collect selected transport ways and required node IDs."""

    def __init__(self):
        super().__init__()
        self.roads = []
        self.rails = []
        self.needed_node_ids = set()
        self.major_road_edges_loaded = 0
        self.minor_road_edges_skipped = 0

        # Major road whitelist for freight corridor graph.
        self.allowed_highways = {
            "motorway",
            "motorway_link",
            "trunk",
            "trunk_link",
            "primary",
            "primary_link",
            "secondary",
            "secondary_link",
        }
        # Explicit minor/local classes to exclude from the route graph.
        self.excluded_highways = {
            "residential",
            "service",
            "track",
            "footway",
            "path",
            "cycleway",
            "living_street",
            "pedestrian",
            "unclassified",
        }
        
        # Rail types to include
        self.rail_types = {
            'rail', 'light_rail', 'subway', 'tram'
        }

    def way(self, w):
        """Process OSM ways (roads and rails)"""
        if not w.is_closed() and len(w.nodes) >= 2:
            tags = dict(w.tags)
            
            # Extract road data (major corridors only)
            if 'highway' in tags:
                highway_tag = str(tags.get('highway', '')).strip().lower()
                if highway_tag in self.excluded_highways or highway_tag not in self.allowed_highways:
                    # Skip minor roads and any non-whitelisted highway class.
                    directed_segments = self._estimate_directed_segments(tags, w)
                    self.minor_road_edges_skipped += directed_segments
                else:
                    oneway_value = str(tags.get('oneway', 'no')).strip().lower()
                    road_data = {
                        'id': w.id,
                        'type': 'road',
                        'highway_type': highway_tag,
                        'name': tags.get('name', ''),
                        'nodes': [n.ref for n in w.nodes],
                        'oneway': oneway_value in {'yes', '1', 'true'},
                        'reverse_oneway': oneway_value in {'-1', 'reverse'},
                        'lanes': self._parse_lanes(tags.get('lanes', '2')),
                        'maxspeed': self._parse_maxspeed(tags.get('maxspeed', '50'))
                    }
                    self.roads.append(road_data)
                    self.needed_node_ids.update(road_data['nodes'])
                    self.major_road_edges_loaded += self._estimate_directed_segments(tags, w)
            
            # Extract rail data
            if 'railway' in tags and tags['railway'] in self.rail_types:
                rail_data = {
                    'id': w.id,
                    'type': 'rail',
                    'railway_type': tags['railway'],
                    'name': tags.get('name', ''),
                    'nodes': [n.ref for n in w.nodes],
                    'electrified': tags.get('electrified', 'no') == 'yes',
                    'usage': tags.get('usage', 'main')
                }
                self.rails.append(rail_data)
                self.needed_node_ids.update(rail_data['nodes'])

    def _estimate_directed_segments(self, tags: Dict, way_obj) -> int:
        """Estimate directed edge count contributed by a way for logging purposes."""
        try:
            segment_count = max(0, len(getattr(way_obj, 'nodes', [])) - 1)
            oneway_value = str(tags.get('oneway', 'no')).strip().lower()
            if oneway_value in {'yes', '1', 'true', '-1', 'reverse'}:
                return int(segment_count)
            return int(segment_count * 2)
        except Exception:
            return 0

    def _parse_lanes(self, lanes_str: str) -> int:
        """Parse lanes value to int with fallback."""
        try:
            if isinstance(lanes_str, str):
                # Handle values like "2;3" and "2.0"
                lane_token = lanes_str.split(';')[0].strip()
                return max(1, int(float(lane_token)))
            return max(1, int(lanes_str))
        except Exception:
            return 2

    def _parse_maxspeed(self, maxspeed_str: str) -> float:
        """Parse maxspeed string to km/h"""
        try:
            if isinstance(maxspeed_str, str):
                # Remove units and convert
                speed = maxspeed_str.replace('km/h', '').replace('mph', '').strip()
                if 'mph' in maxspeed_str:
                    return float(speed) * 1.60934  # Convert mph to km/h
                return float(speed)
            return float(maxspeed_str) if maxspeed_str else 50.0
        except:
            return 50.0  # Default speed

class OSMNodeHandler(osmium.SimpleHandler):
    """Second-pass handler to collect only coordinates for required node IDs."""

    def __init__(self, needed_node_ids: Set[int]):
        super().__init__()
        self.needed_node_ids = needed_node_ids
        self.nodes = {}

    def node(self, n):
        if n.id in self.needed_node_ids and n.location.valid():
            self.nodes[n.id] = {
                'id': n.id,
                'lat': n.location.lat,
                'lon': n.location.lon
            }

class OSMParser:
    """Main OSM parser class for multi-modal transportation network"""
    
    def __init__(self, config: Dict):
        self.config = config
        self.way_handler = OSMWayHandler()
        self._rail_node_ids: Set[int] = set()
        self._city_mapped_node_ids: Set[int] = set()
        self._terminal_node_ids: Set[int] = set()
        
    def parse_osm_file(self, osm_file_path: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Parse OSM PBF file and extract transportation data
        
        Returns:
            Tuple of (nodes_df, roads_df, rails_df)
        """
        logger.info(f"Parsing OSM file: {osm_file_path}")

        # Pass 1: ways only (low memory, no location index)
        self.way_handler = OSMWayHandler()
        self.way_handler.apply_file(osm_file_path, locations=False)

        # Pass 2: only required nodes for collected ways
        node_handler = OSMNodeHandler(self.way_handler.needed_node_ids)
        node_handler.apply_file(osm_file_path, locations=False)

        # Convert to DataFrames
        nodes_df = pd.DataFrame(list(node_handler.nodes.values()))
        roads_df = pd.DataFrame(self.way_handler.roads)
        rails_df = pd.DataFrame(self.way_handler.rails)
        self._update_protected_node_sets(nodes_df)

        logger.info(f"Extracted {len(nodes_df)} nodes, {len(roads_df)} roads, {len(rails_df)} rails")
        logger.info("Loaded %s major road edges", int(self.way_handler.major_road_edges_loaded))
        logger.info("Skipped %s minor road edges", int(self.way_handler.minor_road_edges_skipped))
        
        return nodes_df, roads_df, rails_df
    
    def filter_by_bbox(self, df: pd.DataFrame, bbox: List[float]) -> pd.DataFrame:
        """Filter data by bounding box [min_lon, min_lat, max_lon, max_lat]"""
        if df.empty or 'lat' not in df.columns:
            return df
            
        min_lon, min_lat, max_lon, max_lat = bbox
        
        mask = (
            (df['lon'] >= min_lon) & (df['lon'] <= max_lon) &
            (df['lat'] >= min_lat) & (df['lat'] <= max_lat)
        )
        
        return df[mask].copy()

    def _project_root(self) -> Path:
        """Resolve project root path from this module."""
        return Path(__file__).resolve().parents[2]

    def _resolve_data_path(self, configured_path: str) -> Path:
        """Resolve configured relative/absolute path to absolute Path."""
        path = Path(configured_path)
        if path.is_absolute():
            return path
        return self._project_root() / path

    def _resolve_city_dataset_path(self) -> Optional[Path]:
        """Resolve city dataset path for city-node protection."""
        data_cfg = self.config.get('data', {}) if isinstance(self.config, dict) else {}
        generate_dir = data_cfg.get('generate_data_dir', 'data/generate_data')
        base_dir = self._resolve_data_path(str(generate_dir))
        candidates = [
            base_dir / 'cities_with_coordinates.csv',
            base_dir / 'cities_with_lat_lon.csv',
        ]
        for candidate in candidates:
            if candidate.exists():
                return candidate
        return None

    def _candidate_terminal_files(self) -> List[Path]:
        """Potential terminal reference files used to protect transfer nodes from collapsing."""
        paths: List[Path] = []
        data_cfg = self.config.get('data', {}) if isinstance(self.config, dict) else {}
        refresh_cfg = self.config.get('data_refresh', {}) if isinstance(self.config, dict) else {}
        fallback_cfg = self.config.get('fallback', {}) if isinstance(self.config, dict) else {}

        processed_dir = self._resolve_data_path(str(refresh_cfg.get('processed_dir', data_cfg.get('processed_data_dir', 'data/processed1'))))
        paths.append(processed_dir / 'intermodal_terminals.csv')

        manual_dir = fallback_cfg.get('manual_reference_dir', 'data/raw/manual_western')
        paths.append(self._resolve_data_path(str(manual_dir)) / 'intermodal_terminals.csv')

        fallback_dir = fallback_cfg.get('fallback_dir', 'data/raw/fallback')
        paths.append(self._resolve_data_path(str(fallback_dir)) / 'intermodal_terminals.csv')

        unique: List[Path] = []
        seen = set()
        for path in paths:
            key = str(path)
            if key in seen:
                continue
            seen.add(key)
            unique.append(path)
        return unique

    def _nearest_node_ids_for_coords(
        self,
        coords: List[Tuple[float, float]],
        nodes_df: pd.DataFrame,
    ) -> List[Optional[int]]:
        """Batch nearest-node mapping from coordinate pairs to node ids."""
        if not coords or nodes_df.empty:
            return [None] * len(coords)

        required_cols = {'id', 'lat', 'lon'}
        if not required_cols.issubset(set(nodes_df.columns)):
            return [None] * len(coords)

        try:
            node_ids = nodes_df['id'].astype('int64').to_numpy()
            node_points = nodes_df[['lat', 'lon']].astype('float64').to_numpy()
        except Exception:
            return [None] * len(coords)

        if node_points.size == 0:
            return [None] * len(coords)

        # Drop non-finite node coordinates before nearest search.
        finite_node_mask = np.isfinite(node_points).all(axis=1)
        if not np.any(finite_node_mask):
            return [None] * len(coords)
        node_points = node_points[finite_node_mask]
        node_ids = node_ids[finite_node_mask]

        # Keep only finite query coordinates and map results back to original order.
        valid_query_indices: List[int] = []
        valid_query_points: List[Tuple[float, float]] = []
        for idx, (lat, lon) in enumerate(coords):
            try:
                lat_f = float(lat)
                lon_f = float(lon)
            except Exception:
                continue
            if not np.isfinite(lat_f) or not np.isfinite(lon_f):
                continue
            valid_query_indices.append(idx)
            valid_query_points.append((lat_f, lon_f))

        if not valid_query_points:
            return [None] * len(coords)

        query = np.asarray(valid_query_points, dtype=np.float64)
        result: List[Optional[int]] = [None] * len(coords)
        if cKDTree is not None:
            tree = cKDTree(node_points)
            _, idxs = tree.query(query, k=1)
            idxs = np.atleast_1d(idxs)
            for local_i, idx in enumerate(idxs):
                try:
                    original_i = valid_query_indices[local_i]
                    result[original_i] = int(node_ids[int(idx)])
                except Exception:
                    continue
            return result

        # Numpy fallback.
        for local_i, (lat, lon) in enumerate(valid_query_points):
            try:
                diffs = node_points - np.asarray([lat, lon], dtype=np.float64)
                sq_dist = np.einsum('ij,ij->i', diffs, diffs)
                best_idx = int(np.argmin(sq_dist))
                original_i = valid_query_indices[local_i]
                result[original_i] = int(node_ids[best_idx])
            except Exception:
                continue
        return result

    def _load_city_mapped_nodes(self, nodes_df: pd.DataFrame) -> Set[int]:
        """Map city CSV coordinates to nearest OSM node ids."""
        city_path = self._resolve_city_dataset_path()
        if city_path is None or not city_path.exists():
            return set()
        try:
            cities_df = pd.read_csv(city_path)
        except Exception as exc:
            logger.warning("Failed reading city dataset %s: %s", city_path, exc)
            return set()

        city_col = 'city' if 'city' in cities_df.columns else None
        lat_col = 'latitude' if 'latitude' in cities_df.columns else ('lat' if 'lat' in cities_df.columns else None)
        lon_col = 'longitude' if 'longitude' in cities_df.columns else ('lon' if 'lon' in cities_df.columns else None)
        if not city_col or not lat_col or not lon_col:
            return set()

        coords: List[Tuple[float, float]] = []
        for row in cities_df.itertuples(index=False):
            try:
                city_name = str(getattr(row, city_col, '')).strip()
                lat = float(getattr(row, lat_col))
                lon = float(getattr(row, lon_col))
                if not city_name:
                    continue
                if not np.isfinite(lat) or not np.isfinite(lon):
                    continue
                coords.append((lat, lon))
            except Exception:
                continue

        mapped = self._nearest_node_ids_for_coords(coords, nodes_df)
        return {int(node_id) for node_id in mapped if node_id is not None}

    def _load_terminal_mapped_nodes(self, nodes_df: pd.DataFrame) -> Set[int]:
        """Map terminal references (node_id or lat/lon) to OSM node ids."""
        terminal_nodes: Set[int] = set()
        terminal_coords: List[Tuple[float, float]] = []

        for path in self._candidate_terminal_files():
            if not path.exists():
                continue
            try:
                terminals_df = pd.read_csv(path)
            except Exception:
                continue
            if terminals_df.empty:
                continue

            if 'node_id' in terminals_df.columns:
                for value in terminals_df['node_id']:
                    try:
                        if pd.isna(value):
                            continue
                        terminal_nodes.add(int(value))
                    except Exception:
                        continue

            lat_col = 'lat' if 'lat' in terminals_df.columns else ('latitude' if 'latitude' in terminals_df.columns else None)
            lon_col = 'lon' if 'lon' in terminals_df.columns else ('longitude' if 'longitude' in terminals_df.columns else None)
            if lat_col and lon_col:
                for row in terminals_df.itertuples(index=False):
                    try:
                        lat = float(getattr(row, lat_col))
                        lon = float(getattr(row, lon_col))
                        if not np.isfinite(lat) or not np.isfinite(lon):
                            continue
                        terminal_coords.append((lat, lon))
                    except Exception:
                        continue

        if terminal_coords:
            mapped = self._nearest_node_ids_for_coords(terminal_coords, nodes_df)
            terminal_nodes.update(int(node_id) for node_id in mapped if node_id is not None)

        return terminal_nodes

    def _update_protected_node_sets(self, nodes_df: pd.DataFrame):
        """Refresh cached protected-node sets used by road simplification."""
        self._rail_node_ids = set()
        for rail_way in self.way_handler.rails:
            for node_id in rail_way.get('nodes', []):
                try:
                    self._rail_node_ids.add(int(node_id))
                except Exception:
                    continue

        self._city_mapped_node_ids = self._load_city_mapped_nodes(nodes_df)
        self._terminal_node_ids = self._load_terminal_mapped_nodes(nodes_df)

        logger.info(
            "Protected nodes prepared: city=%s terminal=%s rail_crossing=%s",
            len(self._city_mapped_node_ids),
            len(self._terminal_node_ids),
            len(self._rail_node_ids),
        )

    def _simplify_road_edges(self, road_edges_df: pd.DataFrame) -> pd.DataFrame:
        """
        Collapse geometry-only road nodes (degree-2 chains) into longer corridor edges.
        Keeps intersections/endpoints and protected nodes (city/terminal/rail-crossings).
        """
        if road_edges_df.empty:
            return road_edges_df

        edges: List[Dict] = [dict(row) for row in road_edges_df.to_dict('records')]
        if not edges:
            return road_edges_df

        outgoing: Dict[int, List[Dict]] = defaultdict(list)
        undirected_neighbors: Dict[int, Set[int]] = defaultdict(set)
        original_nodes: Set[int] = set()
        for edge in edges:
            try:
                u = int(edge.get('start_node'))
                v = int(edge.get('end_node'))
            except Exception:
                continue
            outgoing[u].append(edge)
            undirected_neighbors[u].add(v)
            undirected_neighbors[v].add(u)
            original_nodes.add(u)
            original_nodes.add(v)

        protected_nodes: Set[int] = set(self._terminal_node_ids) | set(self._city_mapped_node_ids) | set(self._rail_node_ids)
        intermediate_nodes: Set[int] = set()
        for node_id in original_nodes:
            if node_id in protected_nodes:
                continue
            if len(undirected_neighbors.get(node_id, set())) == 2:
                intermediate_nodes.add(node_id)

        def _pick_next_edge(curr_node: int, prev_node: int) -> Optional[Dict]:
            candidates = outgoing.get(curr_node, [])
            forward = [e for e in candidates if int(e.get('end_node', -1)) != int(prev_node)]
            if len(forward) == 1:
                return forward[0]
            if len(forward) > 1:
                return None
            if len(candidates) == 1:
                return candidates[0]
            return None

        simplified: List[Dict] = []
        for start_node, start_edges in outgoing.items():
            start_is_intermediate = int(start_node) in intermediate_nodes
            if start_is_intermediate:
                # Chains are emitted from non-intermediate anchors.
                continue

            for base_edge in start_edges:
                try:
                    chain_start = int(base_edge.get('start_node'))
                    chain_end = int(base_edge.get('end_node'))
                except Exception:
                    continue

                total_distance = float(base_edge.get('distance_km', 0.0) or 0.0)
                total_time = float(base_edge.get('travel_time_h', 0.0) or 0.0)
                total_cost = float(base_edge.get('cost', 0.0) or 0.0)
                total_co2 = float(base_edge.get('co2_emissions', 0.0) or 0.0)
                start_lat = float(base_edge.get('start_lat', 0.0) or 0.0)
                start_lon = float(base_edge.get('start_lon', 0.0) or 0.0)
                end_lat = float(base_edge.get('end_lat', 0.0) or 0.0)
                end_lon = float(base_edge.get('end_lon', 0.0) or 0.0)
                chain_way_ids = [str(base_edge.get('way_id', '') or '')]

                prev = chain_start
                curr = chain_end
                seen = {(chain_start, chain_end)}
                segment_count = 1

                while curr in intermediate_nodes:
                    next_edge = _pick_next_edge(curr, prev)
                    if not next_edge:
                        break
                    try:
                        nxt = int(next_edge.get('end_node'))
                    except Exception:
                        break
                    if (curr, nxt) in seen:
                        break
                    seen.add((curr, nxt))

                    total_distance += float(next_edge.get('distance_km', 0.0) or 0.0)
                    total_time += float(next_edge.get('travel_time_h', 0.0) or 0.0)
                    total_cost += float(next_edge.get('cost', 0.0) or 0.0)
                    total_co2 += float(next_edge.get('co2_emissions', 0.0) or 0.0)
                    end_lat = float(next_edge.get('end_lat', end_lat) or end_lat)
                    end_lon = float(next_edge.get('end_lon', end_lon) or end_lon)
                    chain_way_ids.append(str(next_edge.get('way_id', '') or ''))
                    segment_count += 1

                    prev = curr
                    curr = nxt

                if total_time > 0:
                    speed = total_distance / total_time
                else:
                    speed = float(self.config.get('road', {}).get('avg_speed_kmh', 40.0))
                if speed <= 0:
                    speed = float(self.config.get('road', {}).get('avg_speed_kmh', 40.0))

                simplified.append({
                    'start_node': int(chain_start),
                    'end_node': int(curr),
                    'way_id': chain_way_ids[0] if len(chain_way_ids) == 1 else f"collapsed:{chain_way_ids[0]}",
                    'type': 'road',
                    'distance_km': float(total_distance),
                    'speed_kmh': float(speed),
                    'travel_time_h': float(total_time),
                    'cost': float(total_cost),
                    'co2_emissions': float(total_co2),
                    'start_lat': float(start_lat),
                    'start_lon': float(start_lon),
                    'end_lat': float(end_lat),
                    'end_lon': float(end_lon),
                    'collapsed_segments': int(segment_count),
                })

        if not simplified:
            return road_edges_df

        simplified_df = pd.DataFrame(simplified)
        original_edge_count = int(len(road_edges_df))
        simplified_edge_count = int(len(simplified_df))
        simplified_nodes: Set[int] = set(simplified_df['start_node'].astype(int).tolist()) | set(simplified_df['end_node'].astype(int).tolist())

        logger.info(
            "Road simplification stats: Original nodes=%s Simplified nodes=%s Original edges=%s Simplified edges=%s",
            len(original_nodes),
            len(simplified_nodes),
            original_edge_count,
            simplified_edge_count,
        )
        return simplified_df
    
    def calculate_edge_properties(self, ways_df: pd.DataFrame, nodes_df: pd.DataFrame) -> pd.DataFrame:
        """Calculate edge properties like length, travel time, cost, CO2"""
        if ways_df.empty:
            return pd.DataFrame()
            
        edges = []
        node_lookup = {}

        if not nodes_df.empty:
            for row in nodes_df.itertuples(index=False):
                node_lookup[int(row.id)] = (float(row.lat), float(row.lon))
        
        for way in ways_df.itertuples(index=False):
            way_nodes = getattr(way, 'nodes', [])
            way_type = getattr(way, 'type')
            
            # Create edges between consecutive nodes
            for start_node, end_node in zip(way_nodes, way_nodes[1:]):
                start_coords = node_lookup.get(int(start_node))
                end_coords = node_lookup.get(int(end_node))
                if start_coords and end_coords:
                    start_lat, start_lon = start_coords
                    end_lat, end_lon = end_coords
                    
                    # Calculate distance (simplified Euclidean)
                    distance = self._haversine_distance(start_lat, start_lon, end_lat, end_lon)
                    
                    # Calculate transport-specific properties
                    if way_type == 'road':
                        avg_road_speed = float(self.config['road']['avg_speed_kmh'])
                        freight_cap = float(self.config['road'].get('max_freight_speed_kmh', avg_road_speed))
                        try:
                            parsed_speed = float(getattr(way, 'maxspeed', avg_road_speed))
                        except Exception:
                            parsed_speed = avg_road_speed
                        if parsed_speed <= 0:
                            parsed_speed = avg_road_speed
                        speed = min(parsed_speed, freight_cap)
                        cost_per_km = self.config['road']['cost_per_km']
                        co2_per_km = self.config['road']['co2_per_km']
                    else:  # rail
                        speed = self.config['rail']['avg_speed_kmh']
                        cost_per_km = self.config['rail']['cost_per_km']
                        co2_per_km = self.config['rail']['co2_per_km']

                    if speed <= 0:
                        speed = self.config['road']['avg_speed_kmh'] if way_type == 'road' else self.config['rail']['avg_speed_kmh']
                    
                    def add_edge_row(s_node, e_node, s_lat, s_lon, e_lat, e_lon):
                        edges.append({
                            'start_node': s_node,
                            'end_node': e_node,
                            'way_id': getattr(way, 'id'),
                            'type': way_type,
                            'distance_km': distance,
                            'speed_kmh': speed,
                            'travel_time_h': distance / speed,
                            'cost': distance * cost_per_km,
                            'co2_emissions': distance * co2_per_km,
                            'start_lat': s_lat,
                            'start_lon': s_lon,
                            'end_lat': e_lat,
                            'end_lon': e_lon
                        })

                    if way_type == 'road':
                        # For roads, respect oneway semantics.
                        is_oneway = bool(getattr(way, 'oneway', False))
                        is_reverse_oneway = bool(getattr(way, 'reverse_oneway', False))

                        if is_reverse_oneway:
                            add_edge_row(end_node, start_node, end_lat, end_lon, start_lat, start_lon)
                        else:
                            add_edge_row(start_node, end_node, start_lat, start_lon, end_lat, end_lon)
                            if not is_oneway:
                                add_edge_row(end_node, start_node, end_lat, end_lon, start_lat, start_lon)
                    else:
                        # Railways are modeled bidirectionally for route-search connectivity.
                        add_edge_row(start_node, end_node, start_lat, start_lon, end_lat, end_lon)
                        add_edge_row(end_node, start_node, end_lat, end_lon, start_lat, start_lon)
        
        edges_df = pd.DataFrame(edges)
        if edges_df.empty:
            return edges_df

        way_types = set(str(v).strip().lower() for v in ways_df.get('type', pd.Series(dtype=str)).dropna().unique().tolist())
        if way_types == {'road'}:
            return self._simplify_road_edges(edges_df)
        return edges_df
    
    def _haversine_distance(self, lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        """Calculate Haversine distance between two points in kilometers"""
        from math import radians, sin, cos, sqrt, atan2
        
        R = 6371.0  # Earth radius in kilometers
        
        lat1_rad = radians(lat1)
        lon1_rad = radians(lon1)
        lat2_rad = radians(lat2)
        lon2_rad = radians(lon2)
        
        dlat = lat2_rad - lat1_rad
        dlon = lon2_rad - lon1_rad
        
        a = sin(dlat/2)**2 + cos(lat1_rad) * cos(lat2_rad) * sin(dlon/2)**2
        c = 2 * atan2(sqrt(a), sqrt(1-a))
        
        return R * c
    
    def save_processed_data(self, nodes_df: pd.DataFrame, roads_df: pd.DataFrame, 
                          rails_df: pd.DataFrame, output_dir: str):
        """Save processed data to files"""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Persist only nodes actually referenced by final (possibly simplified) edges.
        nodes_to_keep: Set[int] = set()
        for edge_df in (roads_df, rails_df):
            if edge_df is None or edge_df.empty:
                continue
            if {'start_node', 'end_node'}.issubset(set(edge_df.columns)):
                try:
                    nodes_to_keep.update(edge_df['start_node'].astype('int64').tolist())
                    nodes_to_keep.update(edge_df['end_node'].astype('int64').tolist())
                except Exception:
                    pass
            else:
                if 'from' in edge_df.columns and 'to' in edge_df.columns:
                    try:
                        nodes_to_keep.update(edge_df['from'].astype('int64').tolist())
                        nodes_to_keep.update(edge_df['to'].astype('int64').tolist())
                    except Exception:
                        pass

        original_node_count = int(len(nodes_df)) if nodes_df is not None else 0
        if nodes_df is None or nodes_df.empty or not nodes_to_keep:
            nodes_filtered_df = nodes_df.copy() if nodes_df is not None else pd.DataFrame()
        else:
            nodes_filtered_df = nodes_df[nodes_df['id'].astype('int64').isin(nodes_to_keep)].copy()

        logger.info(
            "Node pruning for processed output: original_nodes=%s kept_nodes=%s",
            original_node_count,
            int(len(nodes_filtered_df)),
        )

        nodes_filtered_df.to_csv(output_path / 'nodes.csv', index=False)
        roads_df.to_csv(output_path / 'roads.csv', index=False)
        rails_df.to_csv(output_path / 'rails.csv', index=False)
        
        logger.info(f"Saved processed data to {output_path}")

def main():
    """Test the OSM parser"""
    import yaml
    
    # Load config
    with open('config/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Initialize parser
    parser = OSMParser(config)
    
    # Parse OSM file
    osm_file = config['data']['osm_file']
    nodes_df, roads_df, rails_df = parser.parse_osm_file(osm_file)
    
    # Filter by bounding box
    bbox = config['graph']['bbox']
    nodes_df = parser.filter_by_bbox(nodes_df, bbox)
    
    # Calculate edge properties
    road_edges = parser.calculate_edge_properties(roads_df, nodes_df)
    rail_edges = parser.calculate_edge_properties(rails_df, nodes_df)
    
    # Save processed data
    parser.save_processed_data(nodes_df, road_edges, rail_edges, 'data/processed')
    
    print(f"Processed {len(nodes_df)} nodes, {len(road_edges)} road edges, {len(rail_edges)} rail edges")

if __name__ == "__main__":
    main()
