"""
Download helpers with HTTP cache validators (ETag/Last-Modified).
"""

import json
import logging
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

import requests

logger = logging.getLogger(__name__)


@dataclass
class DownloadResult:
    """Result of an HTTP download attempt."""
    url: str
    destination: str
    downloaded: bool
    reused_cached: bool
    status_code: int
    etag: str = ""
    last_modified: str = ""
    bytes_written: int = 0
    checked_at: str = ""


def _metadata_path(destination: Path) -> Path:
    return destination.with_suffix(destination.suffix + ".meta.json")


def _load_metadata(path: Path) -> Dict[str, str]:
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _save_metadata(path: Path, payload: Dict[str, str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)


def download_if_newer(
    url: str,
    destination: Path,
    timeout_seconds: int = 120,
    retries: int = 3,
    user_agent: str = "ACO-MORO/1.0",
) -> DownloadResult:
    """
    Download a file with conditional HTTP headers.
    Returns cached status if server replies 304.
    """
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    metadata_file = _metadata_path(destination)
    metadata = _load_metadata(metadata_file)

    headers = {"User-Agent": user_agent}
    if metadata.get("etag"):
        headers["If-None-Match"] = metadata["etag"]
    if metadata.get("last_modified"):
        headers["If-Modified-Since"] = metadata["last_modified"]

    attempts = max(1, int(retries))
    last_error = None

    for attempt in range(1, attempts + 1):
        try:
            response = requests.get(url, headers=headers, stream=True, timeout=timeout_seconds)
            status_code = int(response.status_code)

            if status_code == 304:
                return DownloadResult(
                    url=url,
                    destination=str(destination),
                    downloaded=False,
                    reused_cached=destination.exists(),
                    status_code=status_code,
                    etag=metadata.get("etag", ""),
                    last_modified=metadata.get("last_modified", ""),
                    bytes_written=int(destination.stat().st_size) if destination.exists() else 0,
                    checked_at=datetime.utcnow().isoformat() + "Z",
                )

            response.raise_for_status()

            temp_path = destination.with_suffix(destination.suffix + ".tmp")
            bytes_written = 0
            with temp_path.open("wb") as fout:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if not chunk:
                        continue
                    fout.write(chunk)
                    bytes_written += len(chunk)

            temp_path.replace(destination)

            etag = response.headers.get("ETag", "")
            last_modified = response.headers.get("Last-Modified", "")
            _save_metadata(
                metadata_file,
                {
                    "url": url,
                    "etag": etag,
                    "last_modified": last_modified,
                    "downloaded_at": datetime.utcnow().isoformat() + "Z",
                    "status_code": status_code,
                    "content_length": str(bytes_written),
                },
            )

            return DownloadResult(
                url=url,
                destination=str(destination),
                downloaded=True,
                reused_cached=False,
                status_code=status_code,
                etag=etag,
                last_modified=last_modified,
                bytes_written=bytes_written,
                checked_at=datetime.utcnow().isoformat() + "Z",
            )

        except Exception as exc:
            last_error = exc
            logger.warning(
                "Download attempt %s/%s failed for %s: %s",
                attempt,
                attempts,
                url,
                exc,
            )
            if attempt < attempts:
                time.sleep(min(2 ** attempt, 8))

    raise RuntimeError("Failed to download %s after %s attempts: %s" % (url, attempts, last_error))

