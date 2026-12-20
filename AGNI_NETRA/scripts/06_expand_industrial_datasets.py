#!/usr/bin/env python3
"""
Phase 2 & 5 Expansion: Download targeted industrial fire, battery thermal runaway,
and transient storage combustion datasets (with paired sensor CSVs/XLSXs).
- CAM13: NIST FCD Thermal Runaway of Lithium-Polymer-Cell Batteries (6 MP4 + 6 paired CSVs)
- CAM14: NIST FCD Transient Combustion Calorimetry (storage boxes/rags/cables, 6 MP4 + 6 paired CSVs)
- CAM15: Mendeley z95cb7f9mr Li-ion Battery Thermal Propagation (2 MP4s + 8 JPGs + 4 XLSXs)
"""

import hashlib
import json
import re
from pathlib import Path
from urllib.parse import unquote
import requests

CAM_DIR = Path("/home/kundhan/Documents/data_FirePrediction/camera")
RAW_DIR = CAM_DIR / "raw"
MANIFEST_PATH = RAW_DIR / "expansion_download_manifest.json"

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "Suraksha-Camera-Expansion/1.0"})


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path, timeout: int = 300) -> dict:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return {
            "url": url, "path": str(dest.relative_to(CAM_DIR)),
            "size_bytes": dest.stat().st_size, "sha256": sha256_file(dest), "status": "already_exists",
        }
    r = SESSION.get(url, stream=True, timeout=timeout, allow_redirects=True)
    r.raise_for_status()
    tmp = dest.with_suffix(dest.suffix + ".part")
    with open(tmp, "wb") as f:
        for chunk in r.iter_content(chunk_size=1024 * 512):
            if chunk:
                f.write(chunk)
    tmp.replace(dest)
    return {
        "url": url, "final_url": r.url, "path": str(dest.relative_to(CAM_DIR)),
        "size_bytes": dest.stat().st_size, "sha256": sha256_file(dest), "status": "downloaded",
    }


def fetch_nist_project(cam_id: str, project_path: str, max_tests: int = 6) -> dict:
    html = SESSION.get("https://www.nist.gov" + project_path, timeout=30).text
    subpages = sorted(set(re.findall(project_path + r"/[a-z0-9_-]+", html)))
    files_info = []
    # Pick evenly spaced tests across subpages
    picks = [subpages[i] for i in range(0, len(subpages), max(1, len(subpages) // max_tests))][:max_tests]
    for sp in picks:
        ph = SESSION.get("https://www.nist.gov" + sp, timeout=30).text
        mp4s = sorted(set(re.findall(r"https://nist-el-nfrlhrr\.s3\.amazonaws\.com/[^\s\"\'\<\>]+\.mp4", ph, re.I)))
        csvs = sorted(set(re.findall(r"/fcd-s3\?path=([^\"\'\s\<\>]+\.csv)", ph, re.I)))
        if mp4s:
            u_m = mp4s[0]
            info_m = download_file(u_m, RAW_DIR / cam_id / "videos" / Path(unquote(u_m)).name)
            info_m["experiment_page"] = "https://www.nist.gov" + sp
            info_m["paired_sensor_csv"] = Path(unquote(csvs[0])).name if csvs else None
            files_info.append(info_m)
        if csvs:
            p_c = csvs[0]
            u_c = f"https://www.nist.gov/fcd-s3?path={p_c}"
            info_c = download_file(u_c, RAW_DIR / cam_id / "paired_sensors" / Path(unquote(p_c)).name)
            info_c["experiment_page"] = "https://www.nist.gov" + sp
            files_info.append(info_c)
    return {
        "cam_id": cam_id,
        "source": f"NIST Fire Calorimetry Database ({project_path})",
        "license": "NIST Public Domain / Open License",
        "total_available_experiments": len(subpages),
        "downloaded_experiments": len(picks),
        "files": files_info,
    }


def fetch_mendeley_liion(cam_id: str) -> dict:
    meta = SESSION.get("https://data.mendeley.com/public-api/datasets/z95cb7f9mr", timeout=30).json()
    # Download all JPGs, XLSXs, and Video 2.mp4 + Video 4.mp4 (skipping 488MB/796MB Video 1/3 to keep storage nimble)
    files_info = []
    for f in meta.get("files", []):
        fn = f["filename"]
        if fn in {"Video 1.mp4", "Video 3.mp4"}:
            continue
        sub = "videos" if fn.endswith(".mp4") else ("paired_sensors" if fn.endswith(".xlsx") else "images")
        dest = RAW_DIR / cam_id / sub / fn
        files_info.append(download_file(f["content_details"]["download_url"], dest, timeout=600))
    return {
        "cam_id": cam_id,
        "source": "Mendeley Data (10.17632/z95cb7f9mr)",
        "title": meta.get("name"),
        "license": (meta.get("data_licence") or {}).get("short_name", "CC BY 4.0"),
        "files": files_info,
    }


def main():
    manifest = {"datasets": []}
    print("1. Fetching CAM13 NIST Battery Thermal Runaway (6 paired MP4 + CSV)...")
    manifest["datasets"].append(fetch_nist_project("CAM13_nist_battery_thermal_runaway", "/el/fcd/thermal-runaway-lithium-polymer-cell-batteries", max_tests=6))

    print("2. Fetching CAM14 NIST Transient Combustion Calorimetry (6 paired MP4 + CSV)...")
    manifest["datasets"].append(fetch_nist_project("CAM14_nist_transient_combustion_tcc", "/el/fcd/transient-combustion-calorimetry-tcc", max_tests=6))

    print("3. Fetching CAM15 Mendeley Li-ion Thermal Propagation (2 MP4 + 8 JPG + 4 XLSX)...")
    manifest["datasets"].append(fetch_mendeley_liion("CAM15_mendeley_liion_thermal_prop"))

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2))
    print("Expansion manifest written to", MANIFEST_PATH)


if __name__ == "__main__":
    main()
