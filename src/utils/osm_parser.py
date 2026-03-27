"""
OSM Data Parser for Multi-Modal Transportation Network

Extracts road and rail network data from OpenStreetMap PBF files
and converts them into a unified multi-modal graph structure.
"""

import osmium
import pandas as pd
import geopandas as gpd
from typing import Dict, List, Tuple, Optional
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class OSMTransportHandler(osmium.SimpleHandler):
    """OSM handler to extract road and rail network data"""
    
    def __init__(self):
        super().__init__()
        self.roads = []
        self.rails = []
        self.nodes = {}
        
        # Road types to include (major roads only)
        self.road_types = {
            'motorway', 'trunk', 'primary', 'secondary',
            'motorway_link', 'trunk_link', 'primary_link', 'secondary_link'
        }
        
        # Rail types to include
        self.rail_types = {
            'rail', 'light_rail', 'subway', 'tram'
        }
    
    def node(self, n):
        """Process OSM nodes"""
        if n.location.valid():
            self.nodes[n.id] = {
                'lat': n.location.lat,
                'lon': n.location.lon,
                'id': n.id
            }
    
    def way(self, w):
        """Process OSM ways (roads and rails)"""
        if not w.is_closed() and len(w.nodes) >= 2:
            tags = dict(w.tags)
            
            # Extract road data
            if 'highway' in tags and tags['highway'] in self.road_types:
                road_data = {
                    'id': w.id,
                    'type': 'road',
                    'highway_type': tags['highway'],
                    'name': tags.get('name', ''),
                    'nodes': [n.ref for n in w.nodes],
                    'oneway': tags.get('oneway', 'no') == 'yes',
                    'lanes': int(tags.get('lanes', 2)),
                    'maxspeed': self._parse_maxspeed(tags.get('maxspeed', '50'))
                }
                self.roads.append(road_data)
            
            # Extract rail data
            elif 'railway' in tags and tags['railway'] in self.rail_types:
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


class OSMParser:
    """Main OSM parser class for multi-modal transportation network"""
    
    def __init__(self, config: Dict):
        self.config = config
        self.handler = OSMTransportHandler()
        
    def parse_osm_file(self, osm_file_path: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Parse OSM PBF file and extract transportation data
        
        Returns:
            Tuple of (nodes_df, roads_df, rails_df)
        """
        logger.info(f"Parsing OSM file: {osm_file_path}")
        
        # Process OSM file
        self.handler.apply_file(osm_file_path)
        
        # Convert to DataFrames
        nodes_df = pd.DataFrame.from_dict(self.handler.nodes, orient='index')
        nodes_df.reset_index(drop=True, inplace=True)
        
        roads_df = pd.DataFrame(self.handler.roads)
        rails_df = pd.DataFrame(self.handler.rails)
        
        logger.info(f"Extracted {len(nodes_df)} nodes, {len(roads_df)} roads, {len(rails_df)} rails")
        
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
    
    def calculate_edge_properties(self, ways_df: pd.DataFrame, nodes_df: pd.DataFrame) -> pd.DataFrame:
        """Calculate edge properties like length, travel time, cost, CO2"""
        if ways_df.empty:
            return ways_df
            
        edges = []
        
        for _, way in ways_df.iterrows():
            way_nodes = way['nodes']
            
            # Create edges between consecutive nodes
            for i in range(len(way_nodes) - 1):
                start_node = way_nodes[i]
                end_node = way_nodes[i + 1]
                
                # Get node coordinates
                start_coords = nodes_df[nodes_df['id'] == start_node]
                end_coords = nodes_df[nodes_df['id'] == end_node]
                
                if not start_coords.empty and not end_coords.empty:
                    start_lat, start_lon = start_coords.iloc[0]['lat'], start_coords.iloc[0]['lon']
                    end_lat, end_lon = end_coords.iloc[0]['lat'], end_coords.iloc[0]['lon']
                    
                    # Calculate distance (simplified Euclidean)
                    distance = self._haversine_distance(start_lat, start_lon, end_lat, end_lon)
                    
                    # Calculate transport-specific properties
                    if way['type'] == 'road':
                        speed = way.get('maxspeed', self.config['road']['avg_speed_kmh'])
                        cost_per_km = self.config['road']['cost_per_km']
                        co2_per_km = self.config['road']['co2_per_km']
                    else:  # rail
                        speed = self.config['rail']['avg_speed_kmh']
                        cost_per_km = self.config['rail']['cost_per_km']
                        co2_per_km = self.config['rail']['co2_per_km']
                    
                    edge = {
                        'start_node': start_node,
                        'end_node': end_node,
                        'way_id': way['id'],
                        'type': way['type'],
                        'distance_km': distance,
                        'speed_kmh': speed,
                        'travel_time_h': distance / speed,
                        'cost': distance * cost_per_km,
                        'co2_emissions': distance * co2_per_km,
                        'start_lat': start_lat,
                        'start_lon': start_lon,
                        'end_lat': end_lat,
                        'end_lon': end_lon
                    }
                    
                    edges.append(edge)
        
        return pd.DataFrame(edges)
    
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
        
        nodes_df.to_csv(output_path / 'nodes.csv', index=False)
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
