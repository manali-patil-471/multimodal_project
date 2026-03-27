# Manual Dataset Workflow (Western India)

This project can run without live reference URLs by using manual CSVs.

## 1) Edit manual CSVs

Files are under:

- `data/raw/manual_western/fuel_prices.csv`
- `data/raw/manual_western/intermodal_terminals.csv`
- `data/raw/manual_western/emission_factors.csv`
- `data/raw/manual_western/rail_freight_reference.csv`

## 2) Refresh reference tables

```powershell
python main.py --sync-reference-only
python main.py --refresh-status
```

If URLs are empty/unavailable, refresh now prefers `manual_reference_dir` first,
then falls back to `fallback_dir`.

## 3) Verify in manifest

Open:

- `data/processed1/manifest.json`

Check warnings:

- `used manual_file` means your manual CSV was used.
- `used fallback_file` means it fell back to generic fallback CSV.

## 4) Practical data collection checklist

For each Western city corridor, collect:

1. Fuel prices (`petrol`, `diesel`) with date and source.
2. Intermodal terminals (lat/lon, handling time/cost, confidence).
3. Road/rail emissions (`co2_kg_per_tkm`) with source notes.
4. Corridor-level rail and road calibration (`avg_speed_kmh`, `cost_inr_per_tkm`, `reliability_score`).

Keep values conservative and cite public references in `source_attribution`.
