"""
Refresh manifest helpers.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Dict


def _count_rows(csv_path: Path) -> int:
    if not csv_path.exists():
        return 0
    count = 0
    with csv_path.open("r", encoding="utf-8", errors="ignore") as f:
        for _ in f:
            count += 1
    return max(0, count - 1)


def write_refresh_manifest(
    processed_dir: Path,
    payload: Dict,
) -> Path:
    """Write manifest.json in processed directory."""
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = processed_dir / "manifest.json"

    tracked_files = [
        "nodes.csv",
        "roads.csv",
        "rails.csv",
        "edges.csv",
        "fuel_prices.csv",
        "emission_factors.csv",
        "intermodal_terminals.csv",
        "rail_freight_reference.csv",
    ]
    file_stats = {}
    for name in tracked_files:
        file_path = processed_dir / name
        if file_path.exists():
            file_stats[name] = {
                "rows": _count_rows(file_path),
                "size_bytes": int(file_path.stat().st_size),
                "modified_at": datetime.utcfromtimestamp(file_path.stat().st_mtime).isoformat() + "Z",
            }
        else:
            file_stats[name] = {"rows": 0, "size_bytes": 0, "modified_at": ""}

    doc = dict(payload or {})
    doc["generated_at"] = datetime.utcnow().isoformat() + "Z"
    doc["files"] = file_stats

    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2, sort_keys=True)

    return manifest_path


def load_refresh_manifest(processed_dir: Path) -> Dict:
    """Load manifest.json if present."""
    processed_dir = Path(processed_dir)
    manifest_path = processed_dir / "manifest.json"
    if not manifest_path.exists():
        return {}
    try:
        with manifest_path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def summarize_refresh_manifest(manifest: Dict) -> str:
    """Human-readable status summary for CLI."""
    if not manifest:
        return "No refresh manifest found."

    lines = []
    lines.append("Status: %s" % manifest.get("status", "unknown"))
    lines.append("Generated: %s" % manifest.get("generated_at", ""))
    lines.append("Refresh started: %s" % manifest.get("started_at", ""))
    lines.append("Refresh finished: %s" % manifest.get("finished_at", ""))
    qa = manifest.get("qa", {})
    lines.append("QA passed: %s" % qa.get("passed", False))
    warnings = manifest.get("warnings", [])
    lines.append("Warnings: %s" % len(warnings))
    fallback = manifest.get("fallback_flags", {})
    if fallback:
        fallback_active = [k for k, v in fallback.items() if v]
        lines.append("Fallback active: %s" % (", ".join(fallback_active) if fallback_active else "none"))
    return "\n".join(lines)

