"""
Reference-data refresh utilities.
"""

import io
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import requests

logger = logging.getLogger(__name__)


@dataclass
class ReferenceRefreshResult:
    """Result summary for reference data refresh."""
    files_written: List[str] = field(default_factory=list)
    row_counts: Dict[str, int] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    fallback_flags: Dict[str, bool] = field(default_factory=dict)
    sources_used: Dict[str, str] = field(default_factory=dict)


def _safe_fetch_dataframe(url: str, timeout_seconds: int = 30) -> Optional[pd.DataFrame]:
    if not url:
        return None

    try:
        response = requests.get(url, timeout=timeout_seconds)
        response.raise_for_status()
        content_type = response.headers.get("Content-Type", "").lower()
        text = response.text

        if "application/json" in content_type or url.lower().endswith(".json"):
            payload = response.json()
            if isinstance(payload, dict):
                for key in ["data", "records", "items", "results"]:
                    if key in payload and isinstance(payload[key], list):
                        return pd.DataFrame(payload[key])
                return pd.DataFrame([payload])
            if isinstance(payload, list):
                return pd.DataFrame(payload)
            return None

        # Default CSV-like interpretation.
        return pd.read_csv(io.StringIO(text))
    except Exception as exc:
        logger.warning("Failed to fetch reference table from %s: %s", url, exc)
        return None


def _read_csv_if_exists(path: Path) -> Optional[pd.DataFrame]:
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def _build_fallback_fuel_prices(config: Dict) -> pd.DataFrame:
    defaults = config.get("apis", {}).get("fuel_price", {}).get("default_prices", {})
    default_diesel = float(defaults.get("diesel", 89.5))
    city_petrol = {
        "mumbai": float(defaults.get("mumbai_petrol", 102.5)),
        "pune": float(defaults.get("pune_petrol", 104.2)),
        "ahmedabad": float(defaults.get("ahmedabad_petrol", 96.8)),
        "surat": float(defaults.get("ahmedabad_petrol", 96.8)),
        "vadodara": float(defaults.get("ahmedabad_petrol", 96.8)),
        "nashik": float(defaults.get("pune_petrol", 104.2)),
    }
    today = datetime.utcnow().date().isoformat()
    rows = []
    for city, petrol in city_petrol.items():
        rows.append(
            {
                "date": today,
                "city": city,
                "state": "western_region",
                "petrol_inr_per_l": round(float(petrol), 2),
                "diesel_inr_per_l": round(float(default_diesel), 2),
                "source": "fallback_config",
            }
        )
    return pd.DataFrame(rows)


def _normalize_fuel_prices(df: pd.DataFrame, config: Dict) -> pd.DataFrame:
    if df is None or df.empty:
        return _build_fallback_fuel_prices(config)

    lower_map = {c.lower().strip(): c for c in df.columns}
    city_col = lower_map.get("city") or lower_map.get("location")
    petrol_col = lower_map.get("petrol_inr_per_l") or lower_map.get("petrol") or lower_map.get("petrol_price")
    diesel_col = lower_map.get("diesel_inr_per_l") or lower_map.get("diesel") or lower_map.get("diesel_price")

    if not city_col or not petrol_col:
        return _build_fallback_fuel_prices(config)

    out = pd.DataFrame(
        {
            "date": datetime.utcnow().date().isoformat(),
            "city": df[city_col].astype(str).str.strip().str.lower(),
            "state": "western_region",
            "petrol_inr_per_l": pd.to_numeric(df[petrol_col], errors="coerce"),
            "diesel_inr_per_l": pd.to_numeric(df[diesel_col], errors="coerce")
            if diesel_col
            else float(config.get("apis", {}).get("fuel_price", {}).get("default_prices", {}).get("diesel", 89.5)),
            "source": "remote_reference",
        }
    )
    out = out.dropna(subset=["city", "petrol_inr_per_l"])
    if out.empty:
        return _build_fallback_fuel_prices(config)
    return out


def _build_fallback_terminals(nodes_csv: Path) -> pd.DataFrame:
    columns = [
        "terminal_id",
        "node_id",
        "city",
        "state",
        "lat",
        "lon",
        "modes_supported",
        "handling_time_hr",
        "handling_cost_inr",
        "operating_hours",
        "status",
        "capacity_acres",
        "investment_inr_cr",
        "source",
    ]
    if not nodes_csv.exists():
        return pd.DataFrame(columns=columns)

    nodes_df = pd.read_csv(nodes_csv)
    if "id" not in nodes_df.columns or "lat" not in nodes_df.columns or "lon" not in nodes_df.columns:
        return pd.DataFrame(columns=columns)

    anchor_cities = [
        ("mumbai", 19.0760, 72.8777),
        ("pune", 18.5204, 73.8567),
        ("ahmedabad", 23.0225, 72.5714),
        ("surat", 21.1702, 72.8311),
        ("vadodara", 22.3072, 73.1812),
    ]
    rows = []
    lat_series = pd.to_numeric(nodes_df["lat"], errors="coerce")
    lon_series = pd.to_numeric(nodes_df["lon"], errors="coerce")
    for idx, (city, lat, lon) in enumerate(anchor_cities, start=1):
        distances = (lat_series - lat) ** 2 + (lon_series - lon) ** 2
        nearest_idx = distances.idxmin()
        node_id = int(nodes_df.loc[nearest_idx, "id"])
        node_lat = float(nodes_df.loc[nearest_idx, "lat"])
        node_lon = float(nodes_df.loc[nearest_idx, "lon"])
        rows.append(
            {
                "terminal_id": "term_%s_%s" % (city, idx),
                "node_id": node_id,
                "city": city,
                "state": "western_region",
                "lat": node_lat,
                "lon": node_lon,
                "modes_supported": "road,rail",
                "handling_time_hr": 8.0,
                "handling_cost_inr": 4000.0,
                "operating_hours": "00:00-23:59",
                "status": "active",
                "capacity_acres": "",
                "investment_inr_cr": "",
                "source": "fallback_curated",
            }
        )
    return pd.DataFrame(rows, columns=columns)


def _normalize_terminals(df: Optional[pd.DataFrame], nodes_csv: Path) -> pd.DataFrame:
    if df is None or df.empty:
        return _build_fallback_terminals(nodes_csv)

    lower_map = {c.lower().strip(): c for c in df.columns}
    city_col = lower_map.get("city") or lower_map.get("location")
    state_col = lower_map.get("state")
    terminal_id_col = lower_map.get("terminal_id")
    node_id_col = lower_map.get("node_id")
    lat_col = lower_map.get("lat") or lower_map.get("latitude")
    lon_col = lower_map.get("lon") or lower_map.get("longitude")
    source_col = lower_map.get("source")
    handling_time_col = lower_map.get("handling_time_hr")
    handling_cost_col = lower_map.get("handling_cost_inr")

    if not city_col:
        return _build_fallback_terminals(nodes_csv)

    out = pd.DataFrame()
    out["city"] = df[city_col].astype(str).str.strip().str.lower()
    out["state"] = (
        df[state_col].astype(str).str.strip().str.lower()
        if state_col
        else "western_region"
    )
    out["lat"] = pd.to_numeric(df[lat_col], errors="coerce") if lat_col else ""
    out["lon"] = pd.to_numeric(df[lon_col], errors="coerce") if lon_col else ""
    out["modes_supported"] = "road,rail"
    out["handling_time_hr"] = (
        pd.to_numeric(df[handling_time_col], errors="coerce").fillna(8.0)
        if handling_time_col
        else 8.0
    )
    out["handling_cost_inr"] = (
        pd.to_numeric(df[handling_cost_col], errors="coerce").fillna(4000.0)
        if handling_cost_col
        else 4000.0
    )
    out["operating_hours"] = "00:00-23:59"
    out["status"] = "active"
    out["capacity_acres"] = ""
    out["investment_inr_cr"] = ""
    out["source"] = df[source_col].astype(str) if source_col else "remote_reference"
    if "source_attribution" in lower_map:
        out["source_attribution"] = df[lower_map["source_attribution"]].astype(str)
    if "confidence" in lower_map:
        out["confidence"] = pd.to_numeric(df[lower_map["confidence"]], errors="coerce").fillna(0.7)
    if terminal_id_col:
        terminal_ids = df[terminal_id_col].astype(str).str.strip()
        out["terminal_id"] = terminal_ids
        missing_terminal = out["terminal_id"].isin(["", "nan", "none", "null"])
        if missing_terminal.any():
            out.loc[missing_terminal, "terminal_id"] = [
                "term_%s_%s" % (c, i + 1)
                for i, c in enumerate(out.loc[missing_terminal, "city"].tolist())
            ]
    else:
        out["terminal_id"] = ["term_%s_%s" % (c, i + 1) for i, c in enumerate(out["city"].tolist())]

    if node_id_col:
        node_series = pd.to_numeric(df[node_id_col], errors="coerce")
        out["node_id"] = node_series.apply(lambda v: int(v) if pd.notna(v) else "")
    else:
        out["node_id"] = ""

    if out.empty:
        return _build_fallback_terminals(nodes_csv)
    return out


def _build_fallback_emissions(config: Dict) -> pd.DataFrame:
    road_factor = float(config.get("road", {}).get("co2_per_km", 0.12))
    rail_factor = float(config.get("rail", {}).get("co2_per_km", 0.04))
    return pd.DataFrame(
        [
            {
                "mode": "road",
                "vehicle_type": "truck_mixed",
                "fuel_type": "diesel",
                "load_factor_min": 0.3,
                "load_factor_max": 1.0,
                "co2_kg_per_tkm": road_factor,
                "source": "fallback_config",
            },
            {
                "mode": "rail",
                "vehicle_type": "freight_rail",
                "fuel_type": "electric_diesel_mixed",
                "load_factor_min": 0.3,
                "load_factor_max": 1.0,
                "co2_kg_per_tkm": rail_factor,
                "source": "fallback_config",
            },
        ]
    )


def _normalize_emissions(df: Optional[pd.DataFrame], config: Dict) -> pd.DataFrame:
    if df is None or df.empty:
        return _build_fallback_emissions(config)

    lower_map = {c.lower().strip(): c for c in df.columns}
    mode_col = lower_map.get("mode")
    value_col = lower_map.get("co2_kg_per_tkm") or lower_map.get("co2") or lower_map.get("emission_factor")
    if not mode_col or not value_col:
        return _build_fallback_emissions(config)

    out = pd.DataFrame(
        {
            "mode": df[mode_col].astype(str).str.strip().str.lower(),
            "vehicle_type": "mixed",
            "fuel_type": "mixed",
            "load_factor_min": 0.3,
            "load_factor_max": 1.0,
            "co2_kg_per_tkm": pd.to_numeric(df[value_col], errors="coerce"),
            "source": "remote_reference",
        }
    )
    out = out.dropna(subset=["co2_kg_per_tkm"])
    if out.empty:
        return _build_fallback_emissions(config)
    return out


def _build_fallback_rail_freight(config: Dict) -> pd.DataFrame:
    road_speed = float(config.get("road", {}).get("avg_speed_kmh", 40.0))
    rail_speed = float(config.get("rail", {}).get("avg_speed_kmh", 50.0))
    road_co2 = float(config.get("road", {}).get("co2_per_km", 0.12))
    rail_co2 = float(config.get("rail", {}).get("co2_per_km", 0.04))
    today = datetime.utcnow().date().isoformat()
    return pd.DataFrame(
        [
            {
                "corridor": "mumbai_pune",
                "mode": "rail",
                "avg_speed_kmh": rail_speed,
                "cost_inr_per_tkm": 3.0,
                "co2_kg_per_tkm": rail_co2,
                "reliability_score": 0.85,
                "source": "fallback_curated",
                "last_updated": today,
            },
            {
                "corridor": "mumbai_pune",
                "mode": "road",
                "avg_speed_kmh": road_speed,
                "cost_inr_per_tkm": 8.0,
                "co2_kg_per_tkm": road_co2,
                "reliability_score": 0.70,
                "source": "fallback_curated",
                "last_updated": today,
            },
        ]
    )


def _normalize_rail_freight(df: Optional[pd.DataFrame], config: Dict) -> pd.DataFrame:
    if df is None or df.empty:
        return _build_fallback_rail_freight(config)

    lower_map = {c.lower().strip(): c for c in df.columns}
    mode_col = lower_map.get("mode")
    speed_col = lower_map.get("avg_speed_kmh") or lower_map.get("speed_kmh")
    cost_col = lower_map.get("cost_inr_per_tkm") or lower_map.get("cost")
    co2_col = lower_map.get("co2_kg_per_tkm") or lower_map.get("co2")
    corridor_col = lower_map.get("corridor")

    if not mode_col or not speed_col or not cost_col or not co2_col:
        return _build_fallback_rail_freight(config)

    out = pd.DataFrame(
        {
            "corridor": df[corridor_col].astype(str).str.strip().str.lower()
            if corridor_col
            else "western_default",
            "mode": df[mode_col].astype(str).str.strip().str.lower(),
            "avg_speed_kmh": pd.to_numeric(df[speed_col], errors="coerce"),
            "cost_inr_per_tkm": pd.to_numeric(df[cost_col], errors="coerce"),
            "co2_kg_per_tkm": pd.to_numeric(df[co2_col], errors="coerce"),
            "reliability_score": 0.8,
            "source": "remote_reference",
            "last_updated": datetime.utcnow().date().isoformat(),
        }
    )
    out = out.dropna(subset=["avg_speed_kmh", "cost_inr_per_tkm", "co2_kg_per_tkm"])
    if out.empty:
        return _build_fallback_rail_freight(config)
    return out


def refresh_reference_data(config: Dict, output_dir: Path) -> ReferenceRefreshResult:
    """Refresh reference tables with fallback behavior."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    result = ReferenceRefreshResult()

    source_cfg = config.get("sources", {}).get("reference", {})
    fallback_cfg = config.get("fallback", {})
    fallback_dir = Path(fallback_cfg.get("fallback_dir", "data/raw/fallback"))
    manual_dir = Path(
        fallback_cfg.get("manual_reference_dir", "data/raw/manual_western")
    )
    allow_fallback = bool(fallback_cfg.get("allow_reference_fallback", True))

    nodes_csv = output_dir / "nodes.csv"

    tasks = [
        ("fuel_prices.csv", source_cfg.get("fuel_price_url", ""), _normalize_fuel_prices),
        ("intermodal_terminals.csv", source_cfg.get("terminals_url", ""), _normalize_terminals),
        ("emission_factors.csv", source_cfg.get("emissions_url", ""), _normalize_emissions),
        ("rail_freight_reference.csv", source_cfg.get("rail_freight_url", ""), _normalize_rail_freight),
    ]

    for file_name, url, normalizer in tasks:
        remote_df = _safe_fetch_dataframe(url)
        source_tag = "remote" if remote_df is not None else "fallback"

        if remote_df is None and allow_fallback:
            remote_df = _read_csv_if_exists(manual_dir / file_name)
            if remote_df is not None:
                source_tag = "manual_file"
            else:
                remote_df = _read_csv_if_exists(fallback_dir / file_name)
                if remote_df is not None:
                    source_tag = "fallback_file"

        if file_name == "intermodal_terminals.csv":
            normalized_df = normalizer(remote_df, nodes_csv)
        else:
            normalized_df = normalizer(remote_df, config)

        output_path = output_dir / file_name
        normalized_df.to_csv(output_path, index=False)

        result.files_written.append(str(output_path))
        result.row_counts[file_name] = int(len(normalized_df))
        result.fallback_flags[file_name] = source_tag in {"fallback", "fallback_file"}
        result.sources_used[file_name] = url if url else source_tag

        if source_tag in {"fallback", "fallback_file"}:
            result.warnings.append(
                "Reference source missing/unavailable for %s; used %s." % (file_name, source_tag)
            )

    return result
