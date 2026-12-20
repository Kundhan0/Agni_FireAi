#!/usr/bin/env python3
"""Download original open-access datasets for Suraksha Fire Prediction AI into raw/."""

import hashlib
import json
import os
import re
import zipfile
from pathlib import Path
from urllib.parse import unquote

import requests

BASE_DIR = Path("/home/kundhan/Documents/data_FirePrediction")
RAW_DIR = BASE_DIR / "raw"
MANIFEST_PATH = RAW_DIR / "download_manifest.json"

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "Suraksha-FirePrediction-DataCollector/1.0"})


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path, timeout: int = 120) -> dict:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return {
            "url": url,
            "path": str(dest.relative_to(BASE_DIR)),
            "size_bytes": dest.stat().st_size,
            "sha256": sha256_file(dest),
            "status": "already_exists",
        }
    r = SESSION.get(url, stream=True, timeout=timeout, allow_redirects=True)
    r.raise_for_status()
    tmp = dest.with_suffix(dest.suffix + ".part")
    with open(tmp, "wb") as f:
        for chunk in r.iter_content(chunk_size=1024 * 256):
            if chunk:
                f.write(chunk)
    tmp.replace(dest)
    return {
        "url": url,
        "final_url": r.url,
        "path": str(dest.relative_to(BASE_DIR)),
        "size_bytes": dest.stat().st_size,
        "sha256": sha256_file(dest),
        "status": "downloaded",
    }


def fetch_mendeley(dataset_id: str, mendeley_id: str, fmt_dir: str) -> dict:
    api_url = f"https://data.mendeley.com/public-api/datasets/{mendeley_id}"
    meta = SESSION.get(api_url, timeout=30).json()
    files_info = []
    for f in meta.get("files", []):
        fname = f["filename"]
        dl_url = f["content_details"]["download_url"]
        dest = RAW_DIR / fmt_dir / dataset_id / fname
        info = download_file(dl_url, dest)
        files_info.append(info)
    return {
        "dataset_id": dataset_id,
        "source": "Mendeley Data",
        "title": meta.get("name"),
        "doi": meta.get("doi", {}).get("id"),
        "license": (meta.get("data_licence") or {}).get("short_name", "CC BY 4.0"),
        "files": files_info,
    }


def fetch_zenodo(dataset_id: str, record_id: str) -> dict:
    api_url = f"https://zenodo.org/api/records/{record_id}"
    meta = SESSION.get(api_url, timeout=30).json()
    files_info = []
    for f in meta.get("files", []):
        fname = f["key"]
        ext = Path(fname).suffix.lower()
        if ext == ".csv":
            fmt_dir = "csv"
        elif ext in {".xlsx", ".xls"}:
            fmt_dir = "excel"
        elif ext == ".json":
            fmt_dir = "json"
        elif ext == ".parquet":
            fmt_dir = "parquet"
        else:
            fmt_dir = "other_formats"
        dl_url = f["links"]["self"]
        dest = RAW_DIR / fmt_dir / dataset_id / fname
        info = download_file(dl_url, dest)
        files_info.append(info)
    return {
        "dataset_id": dataset_id,
        "source": "Zenodo",
        "title": meta.get("metadata", {}).get("title"),
        "doi": meta.get("doi"),
        "license": meta.get("metadata", {}).get("license", {}).get("id"),
        "files": files_info,
    }


def fetch_nist_fcd_nrc(dataset_id: str, max_tests: int = 30) -> dict:
    base_url = "https://www.nist.gov/el/fcd/nrc-electrical-cabinet-experiments"
    html = SESSION.get(base_url, timeout=30).text
    subpages = sorted(set(re.findall(r"/el/fcd/nrc-electrical-cabinet-experiments/[a-z0-9_-]+", html)))
    files_info = []
    for sp in subpages[:max_tests]:
        page_html = SESSION.get("https://www.nist.gov" + sp, timeout=30).text
        csv_paths = re.findall(r"/fcd-s3\?path=([^\"\'\s\<\>]+\.csv)", page_html, re.I)
        for p in csv_paths:
            fname = Path(unquote(p)).name
            dl_url = f"https://www.nist.gov/fcd-s3?path={p}"
            dest = RAW_DIR / "csv" / dataset_id / fname
            try:
                info = download_file(dl_url, dest, timeout=60)
                info["experiment_page"] = "https://www.nist.gov" + sp
                files_info.append(info)
            except Exception as e:
                files_info.append({"url": dl_url, "error": str(e)})
    return {
        "dataset_id": dataset_id,
        "source": "NIST Fire Calorimetry Database (FCD)",
        "title": "NIST FCD - NRC Electrical Cabinet Fire Experiments",
        "doi": "10.18434/mds2-2314",
        "license": "NIST Public Domain / Open License",
        "total_subpages_found": len(subpages),
        "downloaded_subpages_limit": max_tests,
        "files": files_info,
    }


def main():
    manifest = {"datasets": []}

    # 1. Mendeley datasets
    mendeley_jobs = [
        ("DS01_industrial_hall_fire", "yghykzm4km", "csv"),
        ("DS02_en54_distributed_fire", "npk2zcm85h", "csv"),
        ("DS03_small_scale_fire", "m85f9h6g9j", "csv"),
        ("DS04_indoor_lab_fire", "f3mjnbm9b3", "csv"),
        ("DS10_iot_indoor_air_quality", "5c2fwppsvs", "excel"),
    ]
    for ds_id, mid, fmt in mendeley_jobs:
        print(f"Fetching {ds_id} (Mendeley {mid})...")
        try:
            manifest["datasets"].append(fetch_mendeley(ds_id, mid, fmt))
        except Exception as e:
            print(f"  ERROR {ds_id}: {e}")
            manifest["datasets"].append({"dataset_id": ds_id, "error": str(e)})

    # Fix DS10 non-excel files moved to other_formats if needed (keep original as-is)

    # 2. Zenodo datasets
    zenodo_jobs = [
        ("DS05_en5420_chemical_fire_nuisance", "5707399"),
        ("DS09_sb112_fire_smoke_gas", "6616632"),
        ("DS15_pmsm_inverter_fault", "13974503"),
        ("DS16_ball_bearing_vibration", "16842422"),
        ("DS19_lora_gas_leakage", "5946849"),
        ("DS20_resisto_fire_sensors", "14169469"),
    ]
    for ds_id, zid in zenodo_jobs:
        print(f"Fetching {ds_id} (Zenodo {zid})...")
        try:
            manifest["datasets"].append(fetch_zenodo(ds_id, zid))
        except Exception as e:
            print(f"  ERROR {ds_id}: {e}")
            manifest["datasets"].append({"dataset_id": ds_id, "error": str(e)})

    # 3. NIST TN 1947 Smoke Alarm Performance
    print("Fetching DS06_nist_tn1947_smoke_alarm...")
    ds06_files = []
    for url, fmt, fname in [
        ("https://www.nist.gov/document/smokeboxdatazip", "other_formats", "smokeboxdata.zip"),
        ("https://www.nist.gov/document/roomdatazip", "other_formats", "roomdata.zip"),
        ("https://www.nist.gov/document/summarynistsmokeboxroomresultsxlsx", "excel", "summary_nistsmokebox_roomresults.xlsx"),
    ]:
        ds06_files.append(download_file(url, RAW_DIR / fmt / "DS06_nist_tn1947_smoke_alarm" / fname))
    manifest["datasets"].append({
        "dataset_id": "DS06_nist_tn1947_smoke_alarm",
        "source": "NIST Public Data Repository",
        "title": "Data on Smoke Alarm Performance: A Compilation to NIST TN 1947",
        "doi": "10.18434/mds2-1515",
        "license": "NIST Public Domain / Open License",
        "files": ds06_files,
    })

    # 4. NIST FCD NRC Electrical Cabinet Fire Experiments (first 30 tests)
    print("Fetching DS07_nist_fcd_nrc_cabinets...")
    try:
        manifest["datasets"].append(fetch_nist_fcd_nrc("DS07_nist_fcd_nrc_cabinets", max_tests=30))
    except Exception as e:
        print(f"  ERROR DS07: {e}")

    # 5. Direct CSV / ZIP from GitHub & UCI
    direct_jobs = [
        {
            "dataset_id": "DS08_iot_smoke_detection",
            "source": "GitHub mirror (ekrrems/IoT_Smoke_Detection_Pipeline; orig. Kaggle deepcontractor)",
            "title": "IoT Smoke Detection Dataset",
            "license": "CC0 / Public Domain (mirrored)",
            "items": [
                ("https://raw.githubusercontent.com/ekrrems/IoT_Smoke_Detection_Pipeline/main/smoke_detection_iot.csv", "csv", "smoke_detection_iot.csv"),
            ],
        },
        {
            "dataset_id": "DS11_uci_air_quality",
            "source": "UCI Machine Learning Repository (ID 360)",
            "title": "Air Quality Dataset",
            "license": "CC BY 4.0",
            "items": [
                ("https://archive.ics.uci.edu/static/public/360/air+quality.zip", "other_formats", "air_quality.zip"),
            ],
        },
        {
            "dataset_id": "DS12_uci_appliances_energy",
            "source": "UCI Machine Learning Repository (ID 374)",
            "title": "Appliances Energy Prediction Dataset",
            "license": "CC BY 4.0",
            "items": [
                ("https://archive.ics.uci.edu/static/public/374/appliances+energy+prediction.zip", "other_formats", "appliances_energy_prediction.zip"),
            ],
        },
        {
            "dataset_id": "DS13_uci_gas_sensor_drift_conc",
            "source": "UCI Machine Learning Repository (ID 270)",
            "title": "Gas Sensor Array Drift Dataset at Different Concentrations",
            "license": "CC BY 4.0",
            "items": [
                ("https://archive.ics.uci.edu/static/public/270/gas+sensor+array+drift+dataset+at+different+concentrations.zip", "other_formats", "gas_sensor_drift_conc.zip"),
            ],
        },
        {
            "dataset_id": "DS14_skab_industrial_anomaly",
            "source": "GitHub (waico/SKAB - Skoltech Anomaly Benchmark)",
            "title": "Skoltech Anomaly Benchmark (SKAB)",
            "license": "GPL-3.0",
            "items": [
                ("https://github.com/waico/SKAB/archive/refs/heads/master.zip", "other_formats", "SKAB-master.zip"),
            ],
        },
        {
            "dataset_id": "DS17_uci_ai4i_2020_maintenance",
            "source": "UCI Machine Learning Repository (ID 601)",
            "title": "AI4I 2020 Predictive Maintenance Dataset (Simulated)",
            "license": "CC BY 4.0",
            "items": [
                ("https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip", "other_formats", "ai4i_2020.zip"),
            ],
        },
        {
            "dataset_id": "DS18_electrical_grid_faults",
            "source": "GitHub (Marvellous-Udoye/power-grid-fault-detection-and-classification)",
            "title": "Electrical Power Grid Fault Detection and Classification (Simulated)",
            "license": "Open GitHub Repository (Unspecified License)",
            "items": [
                ("https://raw.githubusercontent.com/Marvellous-Udoye/power-grid-fault-detection-and-classification/main/classData.csv", "csv", "classData.csv"),
                ("https://raw.githubusercontent.com/Marvellous-Udoye/power-grid-fault-detection-and-classification/main/detect_dataset.csv", "csv", "detect_dataset.csv"),
            ],
        },
    ]

    for job in direct_jobs:
        print(f"Fetching {job['dataset_id']}...")
        f_list = []
        for url, fmt, fname in job["items"]:
            try:
                f_list.append(download_file(url, RAW_DIR / fmt / job["dataset_id"] / fname))
            except Exception as e:
                print(f"  ERROR {fname}: {e}")
                f_list.append({"url": url, "error": str(e)})
        manifest["datasets"].append({
            "dataset_id": job["dataset_id"],
            "source": job["source"],
            "title": job["title"],
            "license": job["license"],
            "files": f_list,
        })

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2))
    print("Manifest written to", MANIFEST_PATH)


if __name__ == "__main__":
    main()
