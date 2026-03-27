"""
Generate manual Western reference CSVs aligned with dashboard dropdown cities.

Outputs:
  - data/raw/manual_western/fuel_prices.csv
  - data/raw/manual_western/intermodal_terminals.csv
"""

import csv
import math
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.visualization.dashboard import CITY_COORDINATES, _load_dynamic_city_coordinates

try:
    from scipy.spatial import cKDTree
except Exception:  # pragma: no cover
    cKDTree = None

PROCESSED_NODES = ROOT / "data/processed1/nodes.csv"
MANUAL_DIR = ROOT / "data/raw/manual_western"
FUEL_OUT = MANUAL_DIR / "fuel_prices.csv"
TERMINAL_OUT = MANUAL_DIR / "intermodal_terminals.csv"
MAX_TERMINAL_SNAP_KM = 25.0


ANCHOR_FUEL = {
    "mumbai": {"state": "maharashtra", "petrol": 103.20, "diesel": 89.90, "lat": 19.0760, "lon": 72.8777},
    "pune": {"state": "maharashtra", "petrol": 103.80, "diesel": 90.20, "lat": 18.5204, "lon": 73.8567},
    "nashik": {"state": "maharashtra", "petrol": 103.10, "diesel": 89.70, "lat": 19.9975, "lon": 73.7898},
    "aurangabad": {"state": "maharashtra", "petrol": 104.10, "diesel": 90.40, "lat": 19.8762, "lon": 75.3433},
    "ahmedabad": {"state": "gujarat", "petrol": 96.90, "diesel": 92.70, "lat": 23.0225, "lon": 72.5714},
    "surat": {"state": "gujarat", "petrol": 97.10, "diesel": 92.90, "lat": 21.1702, "lon": 72.8311},
    "vadodara": {"state": "gujarat", "petrol": 96.80, "diesel": 92.60, "lat": 22.3072, "lon": 73.1812},
    "rajkot": {"state": "gujarat", "petrol": 97.20, "diesel": 93.00, "lat": 22.3039, "lon": 70.8022},
}


MAJOR_TERMINAL_CITIES = {
    "mumbai",
    "pune",
    "nashik",
    "ahmedabad",
    "surat",
    "vadodara",
    "rajkot",
    "kandla",
    "mundra",
}


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return 6371.0 * c


def _graph_bounds(nodes_csv: Path) -> Tuple[float, float, float, float]:
    min_lat = float("inf")
    max_lat = float("-inf")
    min_lon = float("inf")
    max_lon = float("-inf")

    with nodes_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                lat = float(row.get("lat", ""))
                lon = float(row.get("lon", ""))
            except Exception:
                continue
            min_lat = min(min_lat, lat)
            max_lat = max(max_lat, lat)
            min_lon = min(min_lon, lon)
            max_lon = max(max_lon, lon)

    if min_lat == float("inf"):
        raise RuntimeError("Could not compute graph bounds from nodes.csv")
    return min_lat, max_lat, min_lon, max_lon


def _dropdown_cities() -> Dict[str, Tuple[float, float]]:
    lookup = dict(CITY_COORDINATES)
    dynamic = _load_dynamic_city_coordinates()
    for city, coords in dynamic.items():
        if city not in lookup:
            lookup[city] = coords
    return lookup


def _filter_by_bounds(cities: Dict[str, Tuple[float, float]], bounds: Tuple[float, float, float, float], margin: float = 0.75) -> Dict[str, Tuple[float, float]]:
    min_lat, max_lat, min_lon, max_lon = bounds
    filtered: Dict[str, Tuple[float, float]] = {}
    for city, (lat, lon) in cities.items():
        if (min_lat - margin) <= float(lat) <= (max_lat + margin) and (min_lon - margin) <= float(lon) <= (max_lon + margin):
            filtered[city] = (float(lat), float(lon))
    return filtered


def _nearest_anchor(lat: float, lon: float) -> Dict[str, float]:
    best = None
    best_dist = float("inf")
    for data in ANCHOR_FUEL.values():
        d = _haversine_km(lat, lon, float(data["lat"]), float(data["lon"]))
        if d < best_dist:
            best_dist = d
            best = data
    return best if best else ANCHOR_FUEL["mumbai"]


def _slug(text: str) -> str:
    token = re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")
    return token or "unknown"


def _build_node_index(nodes_csv: Path):
    usecols = ["id", "lat", "lon"]
    nodes = pd.read_csv(nodes_csv, usecols=usecols)
    nodes["id"] = pd.to_numeric(nodes["id"], errors="coerce")
    nodes["lat"] = pd.to_numeric(nodes["lat"], errors="coerce")
    nodes["lon"] = pd.to_numeric(nodes["lon"], errors="coerce")
    nodes = nodes.dropna(subset=["id", "lat", "lon"])
    node_ids = nodes["id"].astype("int64").to_numpy()
    node_points = nodes[["lat", "lon"]].to_numpy(dtype=np.float64)
    tree = cKDTree(node_points) if cKDTree is not None else None
    return node_ids, node_points, tree


def _nearest_node_id(
    lat: float,
    lon: float,
    node_ids: np.ndarray,
    node_points: np.ndarray,
    tree,
) -> Tuple[str, float]:
    if len(node_ids) == 0:
        return "", float("inf")

    if tree is not None:
        _, idx = tree.query(np.asarray([[lat, lon]], dtype=np.float64), k=1)
        idx = int(np.atleast_1d(idx)[0])
    else:
        d2 = (node_points[:, 0] - lat) ** 2 + (node_points[:, 1] - lon) ** 2
        idx = int(np.argmin(d2))

    nearest_id = int(node_ids[idx])
    nlat = float(node_points[idx, 0])
    nlon = float(node_points[idx, 1])
    snap_km = _haversine_km(lat, lon, nlat, nlon)
    if snap_km > MAX_TERMINAL_SNAP_KM:
        return "", snap_km
    return str(nearest_id), snap_km


def build_manual_refs() -> Tuple[int, int, int]:
    if not PROCESSED_NODES.exists():
        raise FileNotFoundError(f"Missing nodes file: {PROCESSED_NODES}")

    bounds = _graph_bounds(PROCESSED_NODES)
    node_ids, node_points, tree = _build_node_index(PROCESSED_NODES)
    city_lookup = _dropdown_cities()
    filtered = _filter_by_bounds(city_lookup, bounds)
    cities = sorted(filtered.keys())

    MANUAL_DIR.mkdir(parents=True, exist_ok=True)

    fuel_rows: List[Dict[str, object]] = []
    terminal_rows: List[Dict[str, object]] = []
    mapped_node_ids = 0

    for city in cities:
        lat, lon = filtered[city]
        anchor = _nearest_anchor(lat, lon)
        state = str(anchor["state"])
        city_slug = _slug(city)
        nearest_node_id, _ = _nearest_node_id(float(lat), float(lon), node_ids, node_points, tree)

        fuel_rows.append(
            {
                "date": "2026-03-05",
                "city": city_slug,
                "state": state,
                "petrol_inr_per_l": round(float(anchor["petrol"]), 2),
                "diesel_inr_per_l": round(float(anchor["diesel"]), 2),
                "source": "manual_dropdown_seed",
            }
        )

        major_city = city_slug in MAJOR_TERMINAL_CITIES
        terminal_rows.append(
            {
                "terminal_id": f"{city_slug}_terminal",
                "node_id": nearest_node_id,
                "city": city_slug,
                "state": state,
                "lat": round(float(lat), 6),
                "lon": round(float(lon), 6),
                "modes_supported": "road,rail",
                "handling_time_hr": 4.0,
                "handling_cost_inr": 2000.0,
                "operating_hours": "00:00-23:59",
                "status": "active",
                "capacity_acres": 120.0 if major_city else "",
                "investment_inr_cr": 1500.0 if major_city else "",
                "source": "manual_dropdown_seed",
                "source_attribution": "Generated from dashboard city dropdown (OSM places + static city list)",
                "confidence": 0.75 if major_city else 0.55,
            }
        )
        if nearest_node_id:
            mapped_node_ids += 1

    pd.DataFrame(fuel_rows).to_csv(FUEL_OUT, index=False)
    pd.DataFrame(terminal_rows).to_csv(TERMINAL_OUT, index=False)
    return len(fuel_rows), len(terminal_rows), mapped_node_ids


if __name__ == "__main__":
    fuel_count, terminal_count, mapped_count = build_manual_refs()
    print(f"Generated fuel rows: {fuel_count}")
    print(f"Generated terminal rows: {terminal_count}")
    print(f"Mapped terminal node_id rows: {mapped_count}")
