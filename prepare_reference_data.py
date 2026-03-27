#!/usr/bin/env python3
"""
Prepare structured reference datasets from raw fuel/terminal/emission inputs.
"""

import argparse
import csv
import re
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml


def load_config(config_path: Path) -> dict:
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_raw_fuel_table(raw_fuel_csv: Path):
    """Parse date and retail price from semi-structured PPAC-style CSV export."""
    if not raw_fuel_csv.exists():
        return None, None

    as_of_date = None
    retail_price = None

    with raw_fuel_csv.open("r", encoding="utf-8", errors="ignore") as f:
        reader = csv.reader(f)
        rows = list(reader)

    date_regex = re.compile(r"\d{1,2}-[A-Za-z]{3}-\d{2}")
    price_regex = re.compile(r"^-?\d+(?:\.\d+)?$")

    for row in rows:
        joined = " ".join(c.strip() for c in row if c.strip())
        if as_of_date is None:
            m = date_regex.search(joined)
            if m:
                try:
                    as_of_date = datetime.strptime(m.group(0), "%d-%b-%y").date().isoformat()
                except Exception:
                    pass

        if retail_price is None and "Retail Selling Price" in joined:
            numeric = [c.strip() for c in row if price_regex.match(c.strip())]
            if numeric:
                try:
                    retail_price = float(numeric[-1])
                except Exception:
                    pass

    return as_of_date, retail_price


def build_fuel_prices(config: dict, raw_fuel_csv: Path) -> pd.DataFrame:
    """Build structured city-level fuel table for Western corridor defaults."""
    as_of_date, delhi_diesel = parse_raw_fuel_table(raw_fuel_csv)
    if not as_of_date:
        as_of_date = datetime.now().date().isoformat()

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

    records = []
    for city, petrol in city_petrol.items():
        records.append(
            {
                "date": as_of_date,
                "city": city,
                "state": "western_region",
                "petrol_inr_per_l": round(petrol, 2),
                "diesel_inr_per_l": round(default_diesel, 2),
                "source": "config_default",
            }
        )

    if delhi_diesel is not None:
        records.append(
            {
                "date": as_of_date,
                "city": "delhi",
                "state": "nct",
                "petrol_inr_per_l": None,
                "diesel_inr_per_l": round(delhi_diesel, 2),
                "source": raw_fuel_csv.name,
            }
        )

    return pd.DataFrame(records)


def build_terminal_table(raw_terminals_csv: Path, nodes_csv: Path) -> pd.DataFrame:
    """Convert raw terminal list into normalized intermodal terminal table."""
    if not raw_terminals_csv.exists():
        return pd.DataFrame(
            columns=[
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
        )

    raw_df = pd.read_csv(raw_terminals_csv)
    raw_df.columns = [c.strip() for c in raw_df.columns]

    nodes_lookup = {}
    if nodes_csv.exists():
        nodes_df = pd.read_csv(nodes_csv)
        if "name" in nodes_df.columns:
            for _, row in nodes_df.iterrows():
                name = str(row.get("name", "")).strip().lower()
                if name:
                    nodes_lookup[name] = {
                        "node_id": int(row["id"]),
                        "lat": float(row["lat"]),
                        "lon": float(row["lon"]),
                    }

    western_cities = {
        "mumbai", "pune", "nashik", "ahmedabad", "surat",
        "vadodara", "indore", "nagpur", "aurangabad", "vapi",
        "jaipur", "udaipur", "kota", "ajmer", "bhopal",
    }

    records = []
    for _, row in raw_df.iterrows():
        city = str(row.get("Location", "")).strip()
        city_key = city.lower()
        if city_key not in western_cities:
            continue

        node_info = nodes_lookup.get(city_key, {})
        terminal_id = f"term_{city_key}_{int(row.get('S.No.', len(records) + 1))}"
        records.append(
            {
                "terminal_id": terminal_id,
                "node_id": node_info.get("node_id", ""),
                "city": city_key,
                "state": "western_region",
                "lat": node_info.get("lat", ""),
                "lon": node_info.get("lon", ""),
                "modes_supported": "road,rail",
                "handling_time_hr": 6.0,
                "handling_cost_inr": 2000.0,
                "operating_hours": "00:00-23:59",
                "status": row.get("Status", ""),
                "capacity_acres": row.get("Proposed Capacity (Area in Acres)", ""),
                "investment_inr_cr": row.get("Investment INR Cr.", ""),
                "source": raw_terminals_csv.name,
            }
        )

    return pd.DataFrame(records)


def build_emission_factor_table(config: dict, emissions_dir: Path) -> pd.DataFrame:
    """Create structured emission factors from configuration baselines."""
    road_factor = float(config.get("road", {}).get("co2_per_km", 0.12))
    rail_factor = float(config.get("rail", {}).get("co2_per_km", 0.04))

    sources = ", ".join(sorted([p.name for p in emissions_dir.glob("*.pdf")])) or "config_default"

    return pd.DataFrame(
        [
            {
                "mode": "road",
                "vehicle_type": "truck_mixed",
                "fuel_type": "diesel",
                "load_factor_min": 0.3,
                "load_factor_max": 1.0,
                "co2_kg_per_tkm": road_factor,
                "source": sources,
            },
            {
                "mode": "rail",
                "vehicle_type": "freight_rail",
                "fuel_type": "electric_diesel_mixed",
                "load_factor_min": 0.3,
                "load_factor_max": 1.0,
                "co2_kg_per_tkm": rail_factor,
                "source": sources,
            },
        ]
    )


def main():
    parser = argparse.ArgumentParser(description="Prepare reference CSVs from raw inputs.")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--processed-dir", default="data/processed")
    args = parser.parse_args()

    config_path = Path(args.config)
    raw_dir = Path(args.raw_dir)
    processed_dir = Path(args.processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    config = load_config(config_path)

    fuel_df = build_fuel_prices(config, raw_dir / "fuel" / "fuel_prices.csv")
    fuel_df.to_csv(processed_dir / "fuel_prices.csv", index=False)

    terminals_df = build_terminal_table(
        raw_dir / "terminals" / "intermodal_terminals.csv",
        processed_dir / "nodes.csv",
    )
    terminals_df.to_csv(processed_dir / "intermodal_terminals.csv", index=False)

    emissions_df = build_emission_factor_table(config, raw_dir / "emissions")
    emissions_df.to_csv(processed_dir / "emission_factors.csv", index=False)

    print("Prepared reference data:")
    print(f"  fuel_prices.csv: {len(fuel_df)} rows")
    print(f"  intermodal_terminals.csv: {len(terminals_df)} rows")
    print(f"  emission_factors.csv: {len(emissions_df)} rows")


if __name__ == "__main__":
    main()
