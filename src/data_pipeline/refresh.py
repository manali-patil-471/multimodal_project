"""
End-to-end data refresh orchestration.
"""

import json
import logging
import os
import shutil
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

from process_pbf_data import run_processing

from .downloader import download_if_newer
from .manifest import load_refresh_manifest, write_refresh_manifest
from .qa import run_refresh_qa
from .reference_refresh import ReferenceRefreshResult, refresh_reference_data

logger = logging.getLogger(__name__)


DEFAULT_REFRESH_CFG = {
    "enabled": True,
    "processed_dir": "data/processed1",
    "staging_dir": "data/processed1_staging",
    "raw_download_dir": "data/raw/downloads",
    "lock_file": "data/.refresh.lock",
    "retain_snapshots": 3,
    "auto_fetch_on_manual_sync": True,
    "refresh_interval_hours": 24,
}


class RefreshLock(object):
    """File lock for preventing concurrent refresh runs."""

    def __init__(self, lock_path: Path):
        self.lock_path = Path(lock_path)
        self.fd = None

    def acquire(self):
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
        self.fd = os.open(str(self.lock_path), flags)
        payload = {
            "pid": os.getpid(),
            "started_at": datetime.utcnow().isoformat() + "Z",
        }
        os.write(self.fd, json.dumps(payload).encode("utf-8"))

    def release(self):
        if self.fd is not None:
            try:
                os.close(self.fd)
            except Exception:
                pass
            self.fd = None
        if self.lock_path.exists():
            try:
                self.lock_path.unlink()
            except Exception:
                pass

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()


def _refresh_cfg(config: Dict) -> Dict:
    cfg = dict(DEFAULT_REFRESH_CFG)
    cfg.update(config.get("data_refresh", {}))
    return cfg


def _prepare_staging(staging_dir: Path, processed_dir: Path):
    if staging_dir.exists():
        shutil.rmtree(str(staging_dir), ignore_errors=True)
    if processed_dir.exists():
        shutil.copytree(str(processed_dir), str(staging_dir))
    else:
        staging_dir.mkdir(parents=True, exist_ok=True)


def _prune_snapshots(snapshots_root: Path, base_name: str, retain: int):
    snapshots = sorted(
        [p for p in snapshots_root.glob(base_name + "_*") if p.is_dir()],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for extra in snapshots[max(0, retain):]:
        shutil.rmtree(str(extra), ignore_errors=True)


def _promote_staging(staging_dir: Path, processed_dir: Path, retain_snapshots: int):
    snapshots_root = processed_dir.parent / "snapshots"
    snapshots_root.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    snapshot_path = None
    if processed_dir.exists():
        snapshot_path = snapshots_root / ("%s_%s" % (processed_dir.name, timestamp))
        shutil.move(str(processed_dir), str(snapshot_path))

    try:
        shutil.move(str(staging_dir), str(processed_dir))
    except Exception:
        if snapshot_path and snapshot_path.exists() and not processed_dir.exists():
            shutil.move(str(snapshot_path), str(processed_dir))
        raise

    _prune_snapshots(snapshots_root, processed_dir.name, max(1, int(retain_snapshots)))


def _download_osm_if_needed(config: Dict, refresh_cfg: Dict, warnings: list) -> Dict:
    osm_cfg = config.get("sources", {}).get("osm", {})
    raw_dir = Path(refresh_cfg["raw_download_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)

    local_filename = osm_cfg.get("local_filename", "western-zone-latest.osm.pbf")
    destination = raw_dir / local_filename

    url = osm_cfg.get("url", "")
    auto_fetch = bool(refresh_cfg.get("auto_fetch_on_manual_sync", True))
    download_info = {
        "url": url,
        "destination": str(destination),
        "downloaded": False,
        "reused_cached": False,
        "status_code": 0,
    }

    if auto_fetch and url:
        try:
            result = download_if_newer(
                url=url,
                destination=destination,
                timeout_seconds=int(osm_cfg.get("timeout_seconds", 120)),
                retries=int(osm_cfg.get("retries", 3)),
            )
            download_info.update(
                {
                    "downloaded": result.downloaded,
                    "reused_cached": result.reused_cached,
                    "status_code": result.status_code,
                    "etag": result.etag,
                    "last_modified": result.last_modified,
                    "bytes_written": result.bytes_written,
                    "checked_at": result.checked_at,
                }
            )
        except Exception as exc:
            if destination.exists():
                warnings.append(
                    "OSM download failed (%s); using existing cached file %s." % (exc, destination)
                )
                download_info["reused_cached"] = True
            else:
                raise
    else:
        # Manual/no-url mode: reuse configured file.
        configured = Path(config.get("data", {}).get("osm_file", ""))
        if configured.exists():
            destination = configured
            download_info["destination"] = str(destination)
            download_info["reused_cached"] = True
        elif destination.exists():
            download_info["reused_cached"] = True
        else:
            raise FileNotFoundError("No OSM source available for refresh.")

    return {"path": str(destination), "download": download_info}


def run_data_refresh(
    config: Dict,
    sync_network: bool = True,
    sync_reference: bool = True,
) -> Dict:
    """
    Run full/partial refresh with staging + QA + promotion.
    """
    started_at = datetime.utcnow().isoformat() + "Z"
    refresh_cfg = _refresh_cfg(config)
    processed_dir = Path(refresh_cfg["processed_dir"])
    staging_dir = Path(refresh_cfg["staging_dir"])
    lock_path = Path(refresh_cfg["lock_file"])

    warnings = []
    errors = []
    source_info = {}
    reference_result = ReferenceRefreshResult()
    qa_result = None

    if not sync_network and not sync_reference:
        return {
            "success": False,
            "errors": ["Nothing to refresh: both sync_network and sync_reference are false."],
        }

    if lock_path.exists():
        return {
            "success": False,
            "errors": ["Refresh lock exists; another run may be in progress: %s" % lock_path],
        }

    try:
        with RefreshLock(lock_path):
            _prepare_staging(staging_dir, processed_dir)

            if sync_network:
                osm_info = _download_osm_if_needed(config, refresh_cfg, warnings)
                source_info["osm"] = osm_info
                run_cfg = deepcopy(config)
                run_cfg.setdefault("data", {})
                run_cfg["data"]["osm_file"] = osm_info["path"]
                run_processing(Path(osm_info["path"]), staging_dir, run_cfg, skip_bbox=False)

            if sync_reference:
                reference_result = refresh_reference_data(config=config, output_dir=staging_dir)
                warnings.extend(reference_result.warnings)
                source_info["reference"] = {
                    "sources_used": reference_result.sources_used,
                    "fallback_flags": reference_result.fallback_flags,
                    "row_counts": reference_result.row_counts,
                }

            qa_result = run_refresh_qa(staging_dir, config)
            if not qa_result.passed:
                errors.extend(qa_result.errors)
                warnings.extend(qa_result.warnings)
                manifest_path = write_refresh_manifest(
                    staging_dir,
                    {
                        "status": "failed_qa",
                        "started_at": started_at,
                        "finished_at": datetime.utcnow().isoformat() + "Z",
                        "warnings": warnings,
                        "errors": errors,
                        "sources": source_info,
                        "fallback_flags": reference_result.fallback_flags,
                        "qa": {
                            "passed": qa_result.passed,
                            "warnings": qa_result.warnings,
                            "errors": qa_result.errors,
                            "metrics": qa_result.metrics,
                        },
                    },
                )
                return {
                    "success": False,
                    "warnings": warnings,
                    "errors": errors,
                    "manifest_path": str(manifest_path),
                    "status": "failed_qa",
                }

            _promote_staging(
                staging_dir=staging_dir,
                processed_dir=processed_dir,
                retain_snapshots=int(refresh_cfg.get("retain_snapshots", 3)),
            )

            manifest_path = write_refresh_manifest(
                processed_dir,
                {
                    "status": "ok",
                    "started_at": started_at,
                    "finished_at": datetime.utcnow().isoformat() + "Z",
                    "warnings": warnings + qa_result.warnings,
                    "errors": errors,
                    "sources": source_info,
                    "fallback_flags": reference_result.fallback_flags,
                    "qa": {
                        "passed": qa_result.passed,
                        "warnings": qa_result.warnings,
                        "errors": qa_result.errors,
                        "metrics": qa_result.metrics,
                    },
                },
            )

            return {
                "success": True,
                "warnings": warnings + qa_result.warnings,
                "errors": errors,
                "manifest_path": str(manifest_path),
                "status": "ok",
            }

    except Exception as exc:
        error_msg = "Refresh failed: %s" % exc
        logger.exception(error_msg)
        errors.append(error_msg)

        # Keep prior manifest untouched on fatal errors.
        return {
            "success": False,
            "warnings": warnings,
            "errors": errors,
            "status": "failed",
        }


def read_refresh_status(config: Dict) -> Dict:
    cfg = _refresh_cfg(config)
    processed_dir = Path(cfg["processed_dir"])
    return load_refresh_manifest(processed_dir)

