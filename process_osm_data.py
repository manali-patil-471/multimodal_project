#!/usr/bin/env python3
"""
OSM Data Processor for Multi-Modal Transportation Network
Extracts roads and railways from OSM data and creates structured CSV files
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging
import json
from typing import Dict, List, Tuple
import xml.etree.ElementTree as ET

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class OSMProcessor:
    """Process OSM data to extract transportation network"""
    
    def __init__(self, osm_file_path: str):
        self.osm_file_path = osm_file_path
        self.nodes = {}
        self.ways = {}
        self.relations = {}
        
    def parse_osm_file(self):
        """Parse OSM XML file"""
        logger.info(f"Parsing OSM file: {self.osm_file_path}")
        
        try:
            # For large OSM files, we'll use a streaming approach
            # But for now, let's try to parse the XML structure
            tree = ET.parse(self.osm_file_path)
            root = tree.getroot()
            
            # Extract nodes
            for node in root.findall('node'):
                node_id = int(node.get('id'))
                lat = float(node.get('lat'))
                lon = float(node.get('lon'))
                
                # Extract tags
                tags = {}
                for tag in node.findall('tag'):
                    k = tag.get('k')
                    v = tag.get('v')
                    tags[k] = v
                
                self.nodes[node_id] = {
                    'id': node_id,
                    'lat': lat,
                    'lon': lon,
                    'name': tags.get('name', ''),
                    'place': tags.get('place', ''),
                    'highway': tags.get('highway', ''),
                    'railway': tags.get('railway', ''),
                    'public_transport': tags.get('public_transport', ''),
                    'amenity': tags.get('amenity', '')
                }
            
            # Extract ways (roads and railways)
            for way in root.findall('way'):
                way_id = int(way.get('id'))
                
                # Extract nodes in this way
                way_nodes = []
                for nd in way.findall('nd'):
                    way_nodes.append(int(nd.get('ref')))
                
                # Extract tags
                tags = {}
                for tag in way.findall('tag'):
                    k = tag.get('k')
                    v = tag.get('v')
                    tags[k] = v
                
                self.ways[way_id] = {
                    'id': way_id,
                    'nodes': way_nodes,
                    'highway': tags.get('highway', ''),
                    'railway': tags.get('railway', ''),
                    'name': tags.get('name', ''),
                    'maxspeed': tags.get('maxspeed', ''),
                    'oneway': tags.get('oneway', ''),
                    'lanes': tags.get('lanes', ''),
                    'surface': tags.get('surface', '')
                }
            
            logger.info(f"Parsed {len(self.nodes)} nodes and {len(self.ways)} ways")
            
        except Exception as e:
            logger.error(f"Error parsing OSM file: {str(e)}")
            raise
    
    def extract_transportation_network(self):
        """Extract road and rail network from parsed OSM data"""
        logger.info("Extracting transportation network...")
        
        # Filter for transportation nodes
        transport_nodes = {}
        for node_id, node_data in self.nodes.items():
            # Include nodes that are cities, towns, or have transport-related tags
            if (node_data['place'] in ['city', 'town', 'village'] or 
                node_data['highway'] or 
                node_data['railway'] or
                node_data['public_transport'] or
                node_data['amenity'] in ['bus_station', 'train_station']):
                transport_nodes[node_id] = node_data
        
        # Filter for transportation ways
        road_ways = {}
        rail_ways = {}
        
        for way_id, way_data in self.ways.items():
            # Filter for roads
            if way_data['highway'] in [
                'motorway', 'trunk', 'primary', 'secondary', 'tertiary',
                'motorway_link', 'trunk_link', 'primary_link', 'secondary_link', 'tertiary_link',
                'residential', 'service', 'unclassified'
            ]:
                road_ways[way_id] = way_data
            
            # Filter for railways
            if way_data['railway'] in [
                'rail', 'tram', 'light_rail', 'subway', 'metro',
                'narrow_gauge', 'preserved', 'monorail'
            ]:
                rail_ways[way_id] = way_data
        
        logger.info(f"Found {len(transport_nodes)} transport nodes")
        logger.info(f"Found {len(road_ways)} road ways")
        logger.info(f"Found {len(rail_ways)} rail ways")
        
        return transport_nodes, road_ways, rail_ways
    
    def calculate_distance(self, lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        """Calculate distance between two coordinates using Haversine formula"""
        from math import radians, cos, sin, asin, sqrt
        
        # Convert to radians
        lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
        
        # Haversine formula
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
        c = 2 * asin(sqrt(a))
        
        # Earth's radius in kilometers
        r = 6371
        return c * r
    
    def estimate_travel_time(self, distance_km: float, transport_mode: str, way_data: Dict) -> float:
        """Estimate travel time based on distance and transport mode"""
        
        # Default speeds (km/h)
        speeds = {
            'motorway': 80,
            'trunk': 70,
            'primary': 60,
            'secondary': 50,
            'tertiary': 40,
            'residential': 30,
            'service': 25,
            'rail': 60,
            'tram': 25,
            'light_rail': 40
        }
        
        # Get speed based on transport mode
        if transport_mode == 'road':
            highway_type = way_data.get('highway', 'unclassified')
            speed = speeds.get(highway_type, 40)
            
            # Adjust for maxspeed if available
            maxspeed = way_data.get('maxspeed', '')
            if maxspeed:
                try:
                    # Extract numeric speed from string like "50 km/h"
                    speed_val = float(maxspeed.split()[0])
                    speed = speed_val
                except:
                    pass
            
            # Adjust for surface
            surface = way_data.get('surface', '')
            if surface in ['unpaved', 'dirt', 'gravel']:
                speed *= 0.7  # Reduce speed on poor surfaces
            
        elif transport_mode == 'rail':
            speed = speeds.get('rail', 60)
            
            # Adjust for railway type
            railway_type = way_data.get('railway', '')
            if railway_type == 'tram':
                speed = speeds.get('tram', 25)
            elif railway_type == 'light_rail':
                speed = speeds.get('light_rail', 40)
        
        # Calculate time
        time_hours = distance_km / speed
        return time_hours
    
    def estimate_cost(self, distance_km: float, transport_mode: str, time_hours: float) -> float:
        """Estimate transportation cost"""
        
        if transport_mode == 'road':
            # Road transport cost: ₹50-100 per km (industry research)
            base_cost_per_km = 75  # Average
            total_cost = distance_km * base_cost_per_km
            
            # Adjust for time (longer routes might be more expensive)
            if time_hours > 8:
                total_cost *= 1.2  # 20% premium for long routes
            
        elif transport_mode == 'rail':
            # Rail transport: 60-70% of road cost
            base_cost_per_km = 50  # Average
            total_cost = distance_km * base_cost_per_km
            
            # Rail is generally cheaper per km
            total_cost *= 0.65
        
        return total_cost
    
    def estimate_co2_emissions(self, distance_km: float, transport_mode: str) -> float:
        """Estimate CO2 emissions"""
        
        if transport_mode == 'road':
            # Road transport: ~120g CO2 per km
            co2_per_km = 0.12
        elif transport_mode == 'rail':
            # Rail transport: ~40g CO2 per km
            co2_per_km = 0.04
        else:
            co2_per_km = 0.1  # Default
        
        return distance_km * co2_per_km
    
    def create_transportation_edges(self, transport_nodes: Dict, road_ways: Dict, rail_ways: Dict):
        """Create transportation edges with cost, time, and CO2 estimates"""
        
        logger.info("Creating transportation edges...")
        
        edges = []
        
        # Process road ways
        for way_id, way_data in road_ways.items():
            way_nodes = way_data['nodes']
            
            # Create edges between consecutive nodes
            for i in range(len(way_nodes) - 1):
                from_node = way_nodes[i]
                to_node = way_nodes[i + 1]
                
                # Check if both nodes exist in our transport nodes
                if from_node in transport_nodes and to_node in transport_nodes:
                    from_data = transport_nodes[from_node]
                    to_data = transport_nodes[to_node]
                    
                    # Calculate distance
                    distance = self.calculate_distance(
                        from_data['lat'], from_data['lon'],
                        to_data['lat'], to_data['lon']
                    )
                    
                    # Skip very short edges (likely duplicates)
                    if distance < 0.1:  # Less than 100 meters
                        continue
                    
                    # Estimate time, cost, and CO2
                    time = self.estimate_travel_time(distance, 'road', way_data)
                    cost = self.estimate_cost(distance, 'road', time)
                    co2 = self.estimate_co2_emissions(distance, 'road')
                    
                    edges.append({
                        'from': from_node,
                        'to': to_node,
                        'distance': distance,
                        'time': time,
                        'cost': cost,
                        'co2': co2,
                        'mode': 'road',
                        'highway_type': way_data.get('highway', ''),
                        'way_name': way_data.get('name', ''),
                        'way_id': way_id
                    })
        
        # Process rail ways
        for way_id, way_data in rail_ways.items():
            way_nodes = way_data['nodes']
            
            # Create edges between consecutive nodes
            for i in range(len(way_nodes) - 1):
                from_node = way_nodes[i]
                to_node = way_nodes[i + 1]
                
                # Check if both nodes exist in our transport nodes
                if from_node in transport_nodes and to_node in transport_nodes:
                    from_data = transport_nodes[from_node]
                    to_data = transport_nodes[to_node]
                    
                    # Calculate distance
                    distance = self.calculate_distance(
                        from_data['lat'], from_data['lon'],
                        to_data['lat'], to_data['lon']
                    )
                    
                    # Skip very short edges
                    if distance < 0.1:
                        continue
                    
                    # Estimate time, cost, and CO2
                    time = self.estimate_travel_time(distance, 'rail', way_data)
                    cost = self.estimate_cost(distance, 'rail', time)
                    co2 = self.estimate_co2_emissions(distance, 'rail')
                    
                    edges.append({
                        'from': from_node,
                        'to': to_node,
                        'distance': distance,
                        'time': time,
                        'cost': cost,
                        'co2': co2,
                        'mode': 'rail',
                        'railway_type': way_data.get('railway', ''),
                        'way_name': way_data.get('name', ''),
                        'way_id': way_id
                    })
        
        logger.info(f"Created {len(edges)} transportation edges")
        return edges
    
    def save_to_csv(self, transport_nodes: Dict, edges: List[Dict], output_dir: str = 'data/processed'):
        """Save processed data to CSV files"""
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save nodes
        nodes_data = []
        for node_id, node_data in transport_nodes.items():
            nodes_data.append({
                'id': node_id,
                'name': node_data['name'] or f"Node_{node_id}",
                'lat': node_data['lat'],
                'lon': node_data['lon'],
                'place': node_data['place'],
                'highway': node_data['highway'],
                'railway': node_data['railway'],
                'amenity': node_data['amenity']
            })
        
        nodes_df = pd.DataFrame(nodes_data)
        nodes_file = output_path / 'nodes.csv'
        nodes_df.to_csv(nodes_file, index=False)
        logger.info(f"Saved {len(nodes_df)} nodes to {nodes_file}")
        
        # Save edges
        edges_df = pd.DataFrame(edges)
        edges_file = output_path / 'edges.csv'
        edges_df.to_csv(edges_file, index=False)
        logger.info(f"Saved {len(edges_df)} edges to {edges_file}")
        
        # Separate edges by transport mode
        road_edges = [e for e in edges if e['mode'] == 'road']
        rail_edges = [e for e in edges if e['mode'] == 'rail']
        
        # Save road edges
        if road_edges:
            road_df = pd.DataFrame(road_edges)
            road_file = output_path / 'roads.csv'
            road_df.to_csv(road_file, index=False)
            logger.info(f"Saved {len(road_df)} road edges to {road_file}")
        
        # Save rail edges
        if rail_edges:
            rail_df = pd.DataFrame(rail_edges)
            rail_file = output_path / 'rails.csv'
            rail_df.to_csv(rail_file, index=False)
            logger.info(f"Saved {len(rail_df)} rail edges to {rail_file}")
        
        return nodes_file, edges_file, road_file, rail_file

def main():
    """Main processing function"""
    
    # Configuration
    osm_file = "data/western-zone-260205.osm.pbf"
    output_dir = "data/processed"
    
    print("🗺️  OSM Data Processor for Multi-Modal Transportation")
    print("=" * 55)
    
    # Check if OSM file exists
    if not Path(osm_file).exists():
        print(f"❌ OSM file not found: {osm_file}")
        print("Please ensure the OSM file is in the data directory")
        return
    
    # Create processor
    processor = OSMProcessor(osm_file)
    
    try:
        # Parse OSM file
        processor.parse_osm_file()
        
        # Extract transportation network
        transport_nodes, road_ways, rail_ways = processor.extract_transportation_network()
        
        # Create edges
        edges = processor.create_transportation_edges(transport_nodes, road_ways, rail_ways)
        
        # Save to CSV
        nodes_file, edges_file, road_file, rail_file = processor.save_to_csv(
            transport_nodes, edges, output_dir
        )
        
        print(f"\n✅ Processing completed successfully!")
        print(f"📁 Output files saved to: {output_dir}")
        print(f"   📋 Nodes: {nodes_file}")
        print(f"   📋 Edges: {edges_file}")
        print(f"   📋 Roads: {road_file}")
        print(f"   📋 Rails: {rail_file}")
        
        # Display summary
        print(f"\n📊 Summary:")
        print(f"   🏙️ Transport Nodes: {len(transport_nodes)}")
        print(f"   🛣️ Road Ways: {len(road_ways)}")
        print(f"   🚂 Rail Ways: {len(rail_ways)}")
        print(f"   🔗 Total Edges: {len(edges)}")
        
        # Show sample data
        print(f"\n🔍 Sample Cities:")
        city_nodes = [n for n in transport_nodes.values() if n['place'] in ['city', 'town']]
        for i, node in enumerate(city_nodes[:10]):
            print(f"   {i+1}. {node['name']} (ID: {node['id']})")
        
        print(f"\n🚀 Next Steps:")
        print(f"   1. Run ACO optimization: python aco_dashboard.py")
        print(f"   2. Select 'OSM Processed Data' as data source")
        print(f"   3. Test with Mumbai → Pune route")
        
    except Exception as e:
        print(f"❌ Error during processing: {str(e)}")
        logger.error(f"Processing error: {str(e)}")

if __name__ == "__main__":
    main()
