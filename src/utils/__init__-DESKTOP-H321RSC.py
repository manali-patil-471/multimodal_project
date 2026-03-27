"""
Utility functions for data processing and analysis
"""

try:
    from .osm_parser import OSMParser, OSMTransportHandler
except Exception:  # pragma: no cover - optional dependency (osmium)
    OSMParser = None
    OSMTransportHandler = None

__all__ = ['OSMParser', 'OSMTransportHandler']
