"""Programmatic downloader for public FFF datasets via Mendeley Data and Zenodo REST APIs."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Any

import httpx

USER_AGENT = "OpenFFF-GraphRAG/0.1.0 (https://github.com/JoseAntonio9/OpenFFF-GraphRAG)"

MENDELEY_DATASETS: dict[str, dict[str, Any]] = {
    "aktepe": {
        "dataset_id": "zd6td6svd6",
        "version": 2,
        "doi": "10.17632/zd6td6svd6.2",
        "extensions": (".xlsx", ".csv", ".pdf"),
    },
    "desouky": {
        "dataset_id": "zvt28hz3kf",
        "version": 1,
        "doi": "10.17632/zvt28hz3kf.1",
        "extensions": (".xlsx", ".csv", ".txt"),
    },
}

ZENODO_RECORDS: dict[str, dict[str, Any]] = {
    "avro_thermal": {
        "record_id": 20401167,
        "doi": "10.5281/zenodo.20401167",
    },
}


def parse_mendeley_files(payload: Any) -> list[dict[str, str]]:
    """Extract (filename, download_url) pairs from a Mendeley public-api JSON response."""
    items = payload.get("files", []) if isinstance(payload, dict) else payload
    results: list[dict[str, str]] = []
    for item in items:
        filename = item.get("filename")
        details = item.get("content_details") or {}
        url = details.get("download_url")
        if filename and url:
            results.append({"filename": str(filename), "download_url": str(url)})
    return results


def parse_zenodo_files(payload: dict[str, Any]) -> list[dict[str, str]]:
    """Extract (filename, download_url, md5) metadata from a Zenodo record JSON response."""
    results: list[dict[str, str]] = []
    for item in payload.get("files", []):
        key = item.get("key")
        links = item.get("links") or {}
        url = links.get("self")
        checksum = str(item.get("checksum", "")).replace("md5:", "")
        if key and url:
            results.append({"filename": str(key), "download_url": str(url), "md5": checksum})
    return results


def _download_stream(
    client: httpx.Client,
    url: str,
    dest: Path,
    expected_md5: str = "",
) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    hasher = hashlib.md5()
    with client.stream("GET", url, follow_redirects=True) as resp:
        resp.raise_for_status()
        with dest.open("wb") as fh:
            for chunk in resp.iter_bytes(chunk_size=65536):
                fh.write(chunk)
                if expected_md5:
                    hasher.update(chunk)
    if expected_md5 and hasher.hexdigest() != expected_md5:
        dest.unlink(missing_ok=True)
        raise ValueError(f"Checksum mismatch for {dest.name}: expected {expected_md5}")
    return dest


def fetch_mendeley_dataset(
    name: str,
    raw_root: Path,
    force: bool = False,
) -> list[Path]:
    """Download tabular/metadata files for a configured Mendeley Data deposit."""
    cfg = MENDELEY_DATASETS[name]
    dataset_id = cfg["dataset_id"]
    extensions: tuple[str, ...] = cfg["extensions"]
    out_dir = raw_root / name

    headers = {"User-Agent": USER_AGENT}
    with httpx.Client(headers=headers, timeout=120.0) as client:
        api_url = f"https://data.mendeley.com/public-api/datasets/{dataset_id}/files"
        resp = client.get(api_url, params={"version": cfg["version"]})
        if resp.status_code >= 400:
            resp = client.get(f"https://data.mendeley.com/public-api/datasets/{dataset_id}")
        resp.raise_for_status()
        files = parse_mendeley_files(resp.json())

        saved: list[Path] = []
        for entry in files:
            fname = entry["filename"]
            if not fname.lower().endswith(extensions):
                continue
            dest = out_dir / Path(fname).name
            if dest.exists() and not force:
                saved.append(dest)
                continue
            _download_stream(client, entry["download_url"], dest)
            saved.append(dest)
        return saved


def fetch_zenodo_record(
    name: str,
    raw_root: Path,
    force: bool = False,
) -> list[Path]:
    """Download files for a configured Zenodo record with MD5 verification."""
    cfg = ZENODO_RECORDS[name]
    record_id = cfg["record_id"]
    out_dir = raw_root / name

    headers = {"User-Agent": USER_AGENT}
    with httpx.Client(headers=headers, timeout=300.0) as client:
        resp = client.get(f"https://zenodo.org/api/records/{record_id}")
        resp.raise_for_status()
        files = parse_zenodo_files(resp.json())

        saved: list[Path] = []
        for entry in files:
            dest = out_dir / Path(entry["filename"]).name
            if dest.exists() and not force:
                saved.append(dest)
                continue
            _download_stream(client, entry["download_url"], dest, expected_md5=entry["md5"])
            saved.append(dest)
        return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Download public FFF datasets for OpenFFF.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--include-thermal", action="store_true", help="Also fetch 621MB Zenodo.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing files.")
    args = parser.parse_args()

    for key in MENDELEY_DATASETS:
        paths = fetch_mendeley_dataset(key, args.raw_dir, force=args.force)
        print(f"[mendeley:{key}] synced {len(paths)} files -> {args.raw_dir / key}")

    if args.include_thermal:
        for key in ZENODO_RECORDS:
            paths = fetch_zenodo_record(key, args.raw_dir, force=args.force)
            print(f"[zenodo:{key}] synced {len(paths)} files -> {args.raw_dir / key}")


if __name__ == "__main__":
    main()
