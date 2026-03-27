#!/usr/bin/env python3
"""
Compatibility wrapper for legacy OSM processing entry point.

Historically this script attempted to parse `.osm.pbf` with an XML parser,
which is not valid. It now delegates to `process_pbf_data.py`.
"""

from process_pbf_data import main


if __name__ == "__main__":
    main()
