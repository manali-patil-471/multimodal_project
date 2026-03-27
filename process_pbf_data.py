#!/usr/bin/env python3
"""
PBF Data Processor for Multi-Modal Transportation Network.

This script parses a real OSM PBF file and writes canonical processed datasets
used by the optimization pipeline.
"""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd
import yaml

# Ensure imports work when invoked from project root.
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def load_config(config_path: Path) -> dict:
    """Load YAML config."""
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_osm_file(cli_value: str, config: dict) -> Path:
    """Resolve OSM file path using CLI override, config, and common defaults."""
    candidates = []
    if cli_value:
        candidates.append(Path(cli_value))

    config_path = config.get("data", {}).get("osm_file")
    if config_path:
        candidates.append(Path(config_path))

    candidates.extend([
        Path("data/raw/western-zone-260205.osm.pbf"),
        Path("western-zone-latest.osm.pbf"),
    ])

    for candidate in candidates:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        "No OSM PBF file found. Checked CLI path, config.data.osm_file, "
        "data/raw/western-zone-260205.osm.pbf, and western-zone-latest.osm.pbf."
    )


def build_legacy_edges(roads_df: pd.DataFrame, rails_df: pd.DataFrame) -> pd.DataFrame:
    """
    Build legacy combined edge view for compatibility with helper dashboards.
    Canonical files remain roads.csv/rails.csv with start_node/end_node schema.
    """
    road_view = roads_df.rename(
        columns={
            "start_node": "from",
            "end_node": "to",
            "distance_km": "distance",
            "travel_time_h": "time",
            "co2_emissions": "co2",
        }
    ).copy()
    rail_view = rails_df.rename(
        columns={
            "start_node": "from",
            "end_node": "to",
            "distance_km": "distance",
            "travel_time_h": "time",
            "co2_emissions": "co2",
        }
    ).copy()

    road_view["mode"] = "road"
    rail_view["mode"] = "rail"

    edge_cols = [
        "from",
        "to",
        "distance",
        "time",
        "cost",
        "co2",
        "mode",
        "way_id",
        "highway_type",
        "railway_type",
        "start_lat",
        "start_lon",
        "end_lat",
        "end_lon",
    ]

    combined = pd.concat([road_view, rail_view], ignore_index=True, sort=False)
    for col in edge_cols:
        if col not in combined.columns:
            combined[col] = ""
    return combined[edge_cols]


def run_processing(osm_file: Path, output_dir: Path, config: dict, skip_bbox: bool):
    """Parse PBF and write processed datasets."""
    logger.info("Parsing OSM PBF: %s", osm_file)
    logger.info("Using output directory: %s", output_dir.resolve())
    try:
        from src.utils.osm_parser import OSMParser
    except Exception as exc:
        raise RuntimeError(
            "OSM parsing dependency is unavailable. Install `osmium` in your active environment "
            "and rerun process_pbf_data.py."
        ) from exc

    parser = OSMParser(config)
    nodes_df, roads_df, rails_df = parser.parse_osm_file(str(osm_file))

    if not skip_bbox:
        bbox = config.get("graph", {}).get("bbox")
        if bbox:
            nodes_df = parser.filter_by_bbox(nodes_df, bbox)

    logger.info("Building edge properties from parsed ways")
    road_edges = parser.calculate_edge_properties(roads_df, nodes_df)
    rail_edges = parser.calculate_edge_properties(rails_df, nodes_df)

    # Keep only nodes that are part of at least one edge.
    if not road_edges.empty or not rail_edges.empty:
        used_nodes = set()
        if not road_edges.empty:
            used_nodes.update(road_edges["start_node"].astype(int).tolist())
            used_nodes.update(road_edges["end_node"].astype(int).tolist())
        if not rail_edges.empty:
            used_nodes.update(rail_edges["start_node"].astype(int).tolist())
            used_nodes.update(rail_edges["end_node"].astype(int).tolist())
        nodes_df = nodes_df[nodes_df["id"].isin(used_nodes)].copy()

    output_dir.mkdir(parents=True, exist_ok=True)
    parser.save_processed_data(nodes_df, road_edges, rail_edges, str(output_dir))

    legacy_edges = build_legacy_edges(road_edges, rail_edges)
    legacy_edges.to_csv(output_dir / "edges.csv", index=False)

    logger.info("Processing complete")
    logger.info("Nodes: %s", len(nodes_df))
    logger.info("Road edges: %s", len(road_edges))
    logger.info("Rail edges: %s", len(rail_edges))
    logger.info("Legacy combined edges: %s", len(legacy_edges))


def main():
    parser = argparse.ArgumentParser(
        description="Process real OSM PBF into canonical multimodal CSV datasets."
    )
    parser.add_argument("--osm-file", default="", help="Path to .osm.pbf file.")
    parser.add_argument("--output-dir", default="data/processed", help="Output directory.")
    parser.add_argument("--config", default="config/config.yaml", help="Path to YAML config.")
    parser.add_argument(
        "--skip-bbox",
        action="store_true",
        help="Skip config bounding-box filtering.",
    )
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    config = load_config(config_path)
    osm_file = resolve_osm_file(args.osm_file, config)
    output_dir = Path(args.output_dir)
    run_processing(osm_file, output_dir, config, args.skip_bbox)


if __name__ == "__main__":
    main()
