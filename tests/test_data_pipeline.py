"""
Tests for data refresh pipeline modules.
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src.data_pipeline.downloader import download_if_newer
from src.data_pipeline.manifest import load_refresh_manifest, summarize_refresh_manifest, write_refresh_manifest
from src.data_pipeline.qa import run_refresh_qa
from src.data_pipeline.reference_refresh import _normalize_terminals, refresh_reference_data
from src.data_pipeline.refresh import run_data_refresh


class _MockResponse(object):
    def __init__(self, status_code=200, headers=None, chunks=None, text="", json_payload=None):
        self.status_code = status_code
        self.headers = headers or {}
        self._chunks = chunks or []
        self.text = text
        self._json_payload = json_payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError("http error")

    def iter_content(self, chunk_size=1024):
        for chunk in self._chunks:
            yield chunk

    def json(self):
        return self._json_payload if self._json_payload is not None else {}


class TestDataPipeline(unittest.TestCase):
    def test_downloader_handles_200_then_304(self):
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "file.bin"
            with patch("src.data_pipeline.downloader.requests.get") as mock_get:
                mock_get.side_effect = [
                    _MockResponse(
                        status_code=200,
                        headers={"ETag": "abc", "Last-Modified": "Mon, 01 Jan 2024 00:00:00 GMT"},
                        chunks=[b"hello"],
                    ),
                    _MockResponse(status_code=304, headers={}),
                ]
                r1 = download_if_newer("https://example.com/file.bin", dest, timeout_seconds=5, retries=1)
                r2 = download_if_newer("https://example.com/file.bin", dest, timeout_seconds=5, retries=1)

                self.assertTrue(r1.downloaded)
                self.assertEqual(r1.status_code, 200)
                self.assertTrue(dest.exists())
                self.assertFalse(r2.downloaded)
                self.assertTrue(r2.reused_cached)
                self.assertEqual(r2.status_code, 304)

    def test_manifest_write_load_summary(self):
        with tempfile.TemporaryDirectory() as td:
            processed = Path(td)
            (processed / "nodes.csv").write_text("id,lat,lon\n1,1,1\n", encoding="utf-8")
            write_refresh_manifest(
                processed,
                {
                    "status": "ok",
                    "started_at": "2026-01-01T00:00:00Z",
                    "finished_at": "2026-01-01T00:10:00Z",
                    "qa": {"passed": True},
                    "warnings": [],
                },
            )
            manifest = load_refresh_manifest(processed)
            summary = summarize_refresh_manifest(manifest)
            self.assertEqual(manifest.get("status"), "ok")
            self.assertIn("QA passed: True", summary)

    def test_qa_fails_when_required_files_missing(self):
        with tempfile.TemporaryDirectory() as td:
            result = run_refresh_qa(Path(td), config={})
            self.assertFalse(result.passed)
            self.assertGreater(len(result.errors), 0)

    def test_qa_passes_with_terminal_constrained_corridor(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            pd.DataFrame(
                [
                    {"id": 1, "lat": 19.0760, "lon": 72.8777},
                    {"id": 2, "lat": 18.5204, "lon": 73.8567},
                ]
            ).to_csv(out / "nodes.csv", index=False)
            pd.DataFrame(
                [
                    {
                        "start_node": 1,
                        "end_node": 2,
                        "distance_km": 150.0,
                        "travel_time_h": 3.75,
                        "speed_kmh": 40.0,
                        "cost": 1200.0,
                        "co2_emissions": 18.0,
                    }
                ]
            ).to_csv(out / "roads.csv", index=False)
            pd.DataFrame(
                [
                    {
                        "start_node": 1,
                        "end_node": 2,
                        "distance_km": 170.0,
                        "travel_time_h": 4.86,
                        "speed_kmh": 35.0,
                        "cost": 510.0,
                        "co2_emissions": 6.8,
                    }
                ]
            ).to_csv(out / "rails.csv", index=False)
            pd.DataFrame(
                [{"start_node": 1, "end_node": 2}]
            ).to_csv(out / "edges.csv", index=False)
            pd.DataFrame(
                [{"city": "mumbai", "petrol_inr_per_l": 102.5, "diesel_inr_per_l": 89.5}]
            ).to_csv(out / "fuel_prices.csv", index=False)
            pd.DataFrame(
                [{"mode": "road", "co2_kg_per_tkm": 0.12}, {"mode": "rail", "co2_kg_per_tkm": 0.04}]
            ).to_csv(out / "emission_factors.csv", index=False)
            pd.DataFrame(
                [{"terminal_id": "t1", "node_id": 1, "city": "mumbai", "lat": 19.0760, "lon": 72.8777}]
            ).to_csv(out / "intermodal_terminals.csv", index=False)

            cfg = {
                "data_refresh": {"qa": {"min_nodes": 1, "min_road_edges": 1, "min_rail_edges": 1}},
                "aco": {"enforce_terminal_transfers": True, "max_transfers": 2, "fitness_scaling": "p95"},
                "transfer_penalties": {
                    "road_to_rail": {"time_hours": 4.0, "cost_rupees": 1200.0},
                    "rail_to_road": {"time_hours": 4.0, "cost_rupees": 1200.0},
                },
                "road": {"avg_speed_kmh": 40.0, "cost_per_km": 8.0, "co2_per_km": 0.12},
                "rail": {"avg_speed_kmh": 35.0, "cost_per_km": 3.0, "co2_per_km": 0.04},
            }
            result = run_refresh_qa(out, config=cfg)
            self.assertTrue(result.passed, msg="; ".join(result.errors))
            self.assertLessEqual(int(result.metrics.get("mumbai_pune_transfers", 0)), 2)

    def test_reference_refresh_writes_fallback_tables(self):
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            # Minimal nodes for terminal fallback.
            pd.DataFrame(
                [
                    {"id": 1, "lat": 19.07, "lon": 72.87},
                    {"id": 2, "lat": 18.52, "lon": 73.85},
                ]
            ).to_csv(out_dir / "nodes.csv", index=False)

            config = {
                "sources": {"reference": {}},
                "fallback": {"allow_reference_fallback": True, "fallback_dir": str(out_dir / "missing")},
                "apis": {"fuel_price": {"default_prices": {"diesel": 89.5}}},
                "road": {"co2_per_km": 0.12},
                "rail": {"co2_per_km": 0.04},
            }
            result = refresh_reference_data(config=config, output_dir=out_dir)
            self.assertIn("fuel_prices.csv", result.row_counts)
            self.assertTrue((out_dir / "fuel_prices.csv").exists())
            self.assertTrue((out_dir / "intermodal_terminals.csv").exists())
            self.assertTrue((out_dir / "emission_factors.csv").exists())
            self.assertTrue((out_dir / "rail_freight_reference.csv").exists())

    def test_reference_refresh_prefers_manual_reference_dir(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            out_dir = base / "processed"
            out_dir.mkdir(parents=True, exist_ok=True)
            manual_dir = base / "manual"
            fallback_dir = base / "fallback"
            manual_dir.mkdir(parents=True, exist_ok=True)
            fallback_dir.mkdir(parents=True, exist_ok=True)

            pd.DataFrame(
                [
                    {"id": 1, "lat": 19.07, "lon": 72.87},
                    {"id": 2, "lat": 18.52, "lon": 73.85},
                ]
            ).to_csv(out_dir / "nodes.csv", index=False)

            pd.DataFrame(
                [
                    {
                        "date": "2026-03-05",
                        "city": "manual_city",
                        "state": "western_region",
                        "petrol_inr_per_l": 100.0,
                        "diesel_inr_per_l": 90.0,
                        "source": "manual",
                    }
                ]
            ).to_csv(manual_dir / "fuel_prices.csv", index=False)

            pd.DataFrame(
                [
                    {
                        "date": "2026-03-05",
                        "city": "fallback_city",
                        "state": "western_region",
                        "petrol_inr_per_l": 110.0,
                        "diesel_inr_per_l": 95.0,
                        "source": "fallback",
                    }
                ]
            ).to_csv(fallback_dir / "fuel_prices.csv", index=False)

            config = {
                "sources": {"reference": {}},
                "fallback": {
                    "allow_reference_fallback": True,
                    "manual_reference_dir": str(manual_dir),
                    "fallback_dir": str(fallback_dir),
                },
                "apis": {"fuel_price": {"default_prices": {"diesel": 89.5}}},
                "road": {"co2_per_km": 0.12},
                "rail": {"co2_per_km": 0.04},
            }

            result = refresh_reference_data(config=config, output_dir=out_dir)
            fuel_df = pd.read_csv(out_dir / "fuel_prices.csv")
            self.assertIn("manual_city", fuel_df["city"].tolist())
            self.assertNotIn("fallback_city", fuel_df["city"].tolist())
            self.assertEqual(result.sources_used.get("fuel_prices.csv"), "manual_file")

    def test_normalize_terminals_preserves_explicit_node_id(self):
        with tempfile.TemporaryDirectory() as td:
            nodes_csv = Path(td) / "nodes.csv"
            pd.DataFrame(
                [{"id": 101, "lat": 19.0760, "lon": 72.8777}]
            ).to_csv(nodes_csv, index=False)

            src = pd.DataFrame(
                [
                    {
                        "terminal_id": "mumbai_terminal",
                        "node_id": 101,
                        "city": "Mumbai",
                        "state": "Maharashtra",
                        "lat": 19.0760,
                        "lon": 72.8777,
                        "source": "manual",
                    }
                ]
            )

            out = _normalize_terminals(src, nodes_csv)
            self.assertEqual(str(out.iloc[0]["terminal_id"]), "mumbai_terminal")
            self.assertEqual(str(out.iloc[0]["node_id"]), "101")
            self.assertEqual(str(out.iloc[0]["city"]), "mumbai")

    def test_refresh_respects_lock_file(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            lock = base / "refresh.lock"
            lock.write_text("locked", encoding="utf-8")

            cfg = {
                "data_refresh": {
                    "lock_file": str(lock),
                    "processed_dir": str(base / "processed"),
                    "staging_dir": str(base / "staging"),
                    "raw_download_dir": str(base / "raw"),
                }
            }
            result = run_data_refresh(cfg, sync_network=False, sync_reference=True)
            self.assertFalse(result.get("success"))
            self.assertIn("lock", " ".join(result.get("errors", [])).lower())


if __name__ == "__main__":
    unittest.main()
