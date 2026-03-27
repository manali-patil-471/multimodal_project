"""
Quality checks for refreshed datasets.
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple
from math import radians, sin, cos, sqrt, atan2

import networkx as nx
import pandas as pd

from ..algorithms.aco_optimizer import ACOConfig, ACOOptimizer
from ..models.graph_builder import MultiModalGraph

logger = logging.getLogger(__name__)


CITY_COORDINATES = {
    "mumbai": (19.0760, 72.8777),
    "pune": (18.5204, 73.8567),
}


@dataclass
class RefreshQAResult:
    passed: bool
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    metrics: Dict[str, float] = field(default_factory=dict)


def _nearest_node(nodes_df: pd.DataFrame, lat: float, lon: float) -> int:
    distances = (pd.to_numeric(nodes_df["lat"], errors="coerce") - lat) ** 2 + (
        pd.to_numeric(nodes_df["lon"], errors="coerce") - lon
    ) ** 2
    idx = distances.idxmin()
    return int(nodes_df.loc[idx, "id"])


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = sin(dlat / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
    c = 2 * atan2(sqrt(a), sqrt(1 - a))
    return 6371.0 * c


def _nearest_node_with_snap_km(nodes_df: pd.DataFrame, lat: float, lon: float) -> Tuple[int, float]:
    lat_series = pd.to_numeric(nodes_df["lat"], errors="coerce")
    lon_series = pd.to_numeric(nodes_df["lon"], errors="coerce")
    distances = (lat_series - lat) ** 2 + (lon_series - lon) ** 2
    idx = distances.idxmin()
    node_id = int(nodes_df.loc[idx, "id"])
    node_lat = float(nodes_df.loc[idx, "lat"])
    node_lon = float(nodes_df.loc[idx, "lon"])
    return node_id, _haversine_km(lat, lon, node_lat, node_lon)


def _read_required(processed_dir: Path) -> Tuple[Dict[str, pd.DataFrame], List[str]]:
    required_files = [
        "nodes.csv",
        "roads.csv",
        "rails.csv",
        "edges.csv",
        "fuel_prices.csv",
        "emission_factors.csv",
        "intermodal_terminals.csv",
    ]
    data = {}
    errors = []
    for file_name in required_files:
        path = processed_dir / file_name
        if not path.exists():
            errors.append("Missing required file: %s" % path)
            continue
        try:
            data[file_name] = pd.read_csv(path)
        except Exception as exc:
            errors.append("Failed to read %s: %s" % (path, exc))
    return data, errors


def run_refresh_qa(processed_dir: Path, config: Dict) -> RefreshQAResult:
    """Run required structural and sanity checks."""
    processed_dir = Path(processed_dir)
    result = RefreshQAResult(passed=False)

    tables, load_errors = _read_required(processed_dir)
    if load_errors:
        result.errors.extend(load_errors)
        return result

    nodes_df = tables["nodes.csv"]
    roads_df = tables["roads.csv"]
    rails_df = tables["rails.csv"]
    terminals_df = tables["intermodal_terminals.csv"]

    min_cfg = (
        config.get("data_refresh", {})
        .get("qa", {})
    )
    min_nodes = int(min_cfg.get("min_nodes", 1000))
    min_roads = int(min_cfg.get("min_road_edges", 1000))
    min_rails = int(min_cfg.get("min_rail_edges", 100))

    if len(nodes_df) < min_nodes:
        result.errors.append("nodes.csv rows %s below threshold %s" % (len(nodes_df), min_nodes))
    if len(roads_df) < min_roads:
        result.errors.append("roads.csv rows %s below threshold %s" % (len(roads_df), min_roads))
    if len(rails_df) < min_rails:
        result.errors.append("rails.csv rows %s below threshold %s" % (len(rails_df), min_rails))

    if terminals_df.empty:
        result.errors.append("intermodal_terminals.csv is empty.")
    else:
        qa_cfg = config.get("data_refresh", {}).get("qa", {})
        try:
            max_terminal_snap_km = float(config.get("graph", {}).get("max_terminal_snap_km", 25.0))
        except Exception:
            max_terminal_snap_km = 25.0
        min_terminal_ratio = float(qa_cfg.get("min_terminal_mapping_ratio", 0.5))
        max_terminal_fallback_share = float(qa_cfg.get("max_terminal_coordinate_fallback_share", 0.85))

        node_set = set(pd.to_numeric(nodes_df["id"], errors="coerce").dropna().astype(int).tolist())
        total_rows = int(len(terminals_df))
        explicit_hits = 0
        coord_hits = 0
        coord_rejected_far = 0
        invalid_rows = 0

        for row in terminals_df.itertuples(index=False):
            node_id = None
            if "node_id" in terminals_df.columns:
                try:
                    node_id = int(getattr(row, "node_id"))
                except Exception:
                    node_id = None
            if node_id is not None and node_id in node_set:
                explicit_hits += 1
                continue

            lat = getattr(row, "lat", None)
            lon = getattr(row, "lon", None)
            try:
                lat = float(lat)
                lon = float(lon)
            except Exception:
                invalid_rows += 1
                continue

            _, snap_km = _nearest_node_with_snap_km(nodes_df, lat, lon)
            if snap_km <= max_terminal_snap_km:
                coord_hits += 1
            else:
                coord_rejected_far += 1

        mapped_rows = explicit_hits + coord_hits
        mapping_ratio = (mapped_rows / total_rows) if total_rows > 0 else 0.0
        coordinate_share = (coord_hits / mapped_rows) if mapped_rows > 0 else 0.0

        result.metrics["terminals_total_rows"] = total_rows
        result.metrics["terminals_node_id_mapped"] = int(explicit_hits)
        result.metrics["terminals_coordinate_mapped"] = int(coord_hits)
        result.metrics["terminals_coordinate_rejected_far"] = int(coord_rejected_far)
        result.metrics["terminals_invalid_rows"] = int(invalid_rows)
        result.metrics["terminals_mapping_ratio"] = round(mapping_ratio, 4)
        result.metrics["terminals_coordinate_fallback_share"] = round(coordinate_share, 4)

        if mapping_ratio < min_terminal_ratio:
            result.errors.append(
                "Terminal mapping ratio %.2f below threshold %.2f." % (mapping_ratio, min_terminal_ratio)
            )
        if coordinate_share > max_terminal_fallback_share:
            result.warnings.append(
                "Terminal mapping relies heavily on coordinate fallback (%.1f%%)." % (coordinate_share * 100.0)
            )
        if explicit_hits == 0:
            result.warnings.append(
                "No terminal rows mapped by explicit node_id; runtime will use coordinate fallback."
            )

    # Build graph for connectivity/sanity checks.
    edge_cols_ok = {"start_node", "end_node"}.issubset(set(roads_df.columns)) and {"start_node", "end_node"}.issubset(set(rails_df.columns))
    if not edge_cols_ok:
        result.errors.append("roads/rails missing start_node/end_node columns.")
        return result

    g = nx.DiGraph()
    for df in [roads_df, rails_df]:
        for row in df[["start_node", "end_node"]].itertuples(index=False):
            try:
                g.add_edge(int(row.start_node), int(row.end_node))
            except Exception:
                continue

    if g.number_of_nodes() == 0:
        result.errors.append("Graph has zero nodes after loading edges.")
        return result

    components = list(nx.weakly_connected_components(g))
    largest = max((len(c) for c in components), default=0)
    coverage = float(largest) / float(g.number_of_nodes()) if g.number_of_nodes() > 0 else 0.0
    result.metrics["largest_component_coverage"] = round(coverage, 6)
    if coverage < 0.5:
        result.warnings.append("Largest component coverage is low: %.2f%%" % (coverage * 100.0))

    # Mumbai-Pune sanity check with terminal-constrained fallback routing.
    try:
        if not {"id", "lat", "lon"}.issubset(set(nodes_df.columns)):
            raise ValueError("nodes.csv missing id/lat/lon")

        src = _nearest_node(nodes_df, CITY_COORDINATES["mumbai"][0], CITY_COORDINATES["mumbai"][1])
        dst = _nearest_node(nodes_df, CITY_COORDINATES["pune"][0], CITY_COORDINATES["pune"][1])

        aco_cfg = config.get("aco", {})
        optimizer_config = ACOConfig(
            enforce_terminal_transfers=bool(aco_cfg.get("enforce_terminal_transfers", True)),
            max_transfers=int(aco_cfg.get("max_transfers", 2)),
            fitness_scaling=str(aco_cfg.get("fitness_scaling", "p95")),
            destination_heuristic_weight=float(aco_cfg.get("destination_heuristic_weight", 0.35)),
            max_pareto_solutions=int(aco_cfg.get("max_pareto_solutions", 50)),
            max_detour_ratio=float(aco_cfg.get("max_detour_ratio", 1.5)),
            short_haul_km_threshold=float(aco_cfg.get("short_haul_km_threshold", 300.0)),
            short_haul_max_transfers=int(aco_cfg.get("short_haul_max_transfers", 1)),
            allow_gateway_fallback=bool(aco_cfg.get("allow_gateway_fallback", False)),
            time_weight=float(aco_cfg.get("time_weight", 0.4)),
            cost_weight=float(aco_cfg.get("cost_weight", 0.4)),
            co2_weight=float(aco_cfg.get("co2_weight", 0.2)),
        )

        graph_cfg = dict(config or {})
        if "transfer_penalties" not in graph_cfg:
            graph_cfg["transfer_penalties"] = {
                "road_to_rail": {"time_hours": 8.0, "cost_rupees": 4000.0},
                "rail_to_road": {"time_hours": 8.0, "cost_rupees": 4000.0},
            }
        if "road" not in graph_cfg:
            graph_cfg["road"] = {
                "avg_speed_kmh": 40.0,
                "max_freight_speed_kmh": 45.0,
                "cost_per_km": 8.0,
                "co2_per_km": 0.12,
            }
        if "rail" not in graph_cfg:
            graph_cfg["rail"] = {"avg_speed_kmh": 50.0, "cost_per_km": 3.0, "co2_per_km": 0.04}

        graph = MultiModalGraph(graph_cfg)
        graph.load_from_dataframes(nodes_df, roads_df, rails_df, terminals_df=terminals_df)
        optimizer = ACOOptimizer(graph, optimizer_config)
        route = optimizer._build_shortest_path_solution(src, dst)
        if not route:
            raise nx.NetworkXNoPath("No constrained fallback route found")
        route_path = route.get("path") or []
        if not route_path or int(route_path[-1]) != int(dst):
            raise nx.NetworkXNoPath("Constrained route did not reach Pune destination node")

        total_distance = float(route.get("distance", 0.0))
        total_time = float(route.get("time", 0.0))
        transfers = int(route.get("transfers", 0))

        result.metrics["mumbai_pune_distance_km"] = round(total_distance, 3)
        result.metrics["mumbai_pune_time_h"] = round(total_time, 3)
        result.metrics["mumbai_pune_transfers"] = transfers
        if route.get("detour_ratio") is not None:
            result.metrics["mumbai_pune_detour_ratio"] = round(float(route.get("detour_ratio")), 4)

        if total_distance < 80 or total_distance > 400:
            result.errors.append(
                "Mumbai-Pune distance sanity check failed: %.2f km (expected 80-400)." % total_distance
            )
        if total_time < 1.5 or total_time > 12.0:
            result.errors.append(
                "Mumbai-Pune time sanity check failed: %.2f h (expected 1.5-12)." % total_time
            )
        max_transfers = int(aco_cfg.get("max_transfers", 2))
        if transfers > max_transfers:
            result.errors.append(
                "Mumbai-Pune transfer sanity check failed: %s transfers exceeds max %s."
                % (transfers, max_transfers)
            )
        max_detour_ratio = float(aco_cfg.get("max_detour_ratio", 1.5))
        detour_ratio = route.get("detour_ratio")
        if detour_ratio is not None and float(detour_ratio) > max_detour_ratio:
            result.errors.append(
                "Mumbai-Pune detour sanity check failed: detour ratio %.2f exceeds %.2f."
                % (float(detour_ratio), max_detour_ratio)
            )
    except nx.NetworkXNoPath:
        result.errors.append("No route found in sanity corridor check (Mumbai-Pune).")
    except Exception as exc:
        result.errors.append("Sanity corridor check failed: %s" % exc)

    result.passed = len(result.errors) == 0
    return result
