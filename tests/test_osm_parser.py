"""
Unit tests for OSM parser edge-calibration behavior.
"""

import sys
import unittest
from pathlib import Path

import pandas as pd

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

try:
    from src.utils.osm_parser import OSMParser
    OSMIUM_AVAILABLE = True
except Exception:
    OSMIUM_AVAILABLE = False


class TestOSMParser(unittest.TestCase):
    @unittest.skipUnless(OSMIUM_AVAILABLE, "osmium dependency is not installed in this environment")
    def test_road_speed_is_capped_by_freight_limit(self):
        config = {
            "road": {
                "avg_speed_kmh": 40.0,
                "max_freight_speed_kmh": 45.0,
                "cost_per_km": 8.0,
                "co2_per_km": 0.12,
            },
            "rail": {"avg_speed_kmh": 50.0, "cost_per_km": 3.0, "co2_per_km": 0.04},
        }
        parser = OSMParser(config)
        nodes_df = pd.DataFrame(
            [
                {"id": 1, "lat": 19.0, "lon": 72.0},
                {"id": 2, "lat": 19.1, "lon": 72.1},
            ]
        )
        ways_df = pd.DataFrame(
            [
                {
                    "id": 1001,
                    "type": "road",
                    "nodes": [1, 2],
                    "maxspeed": 120.0,
                    "oneway": False,
                    "reverse_oneway": False,
                }
            ]
        )

        edges = parser.calculate_edge_properties(ways_df, nodes_df)
        self.assertFalse(edges.empty)
        self.assertLessEqual(float(edges.iloc[0]["speed_kmh"]), 45.0)
        self.assertAlmostEqual(float(edges.iloc[0]["speed_kmh"]), 45.0, places=6)


if __name__ == "__main__":
    unittest.main()
