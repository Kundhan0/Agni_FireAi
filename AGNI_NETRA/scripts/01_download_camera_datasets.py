#!/usr/bin/env python3
"""Download open-access camera (RGB + Thermal) datasets for Suraksha into camera/raw/ and camera/thermal/raw/."""

import hashlib
import json
import re
from pathlib import Path
from urllib.parse import unquote
import requests

CAM_DIR = Path("/home/kundhan/Documents/data_FirePrediction/camera")
RAW_DIR = CAM_DIR / "raw"
THERM_RAW_DIR = CAM_DIR / "thermal" / "raw"
MANIFEST_PATH = RAW_DIR / "camera_download_manifest.json"

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "Suraksha-Camera-DataCollector/1.0"})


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
            "url": url,
            "path": str(dest.relative_to(CAM_DIR)),
            "size_bytes": dest.stat().st_size,
            "sha256": sha256_file(dest),
            "status": "already_exists",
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
        "url": url,
        "final_url": r.url,
        "path": str(dest.relative_to(CAM_DIR)),
        "size_bytes": dest.stat().st_size,
        "sha256": sha256_file(dest),
        "status": "downloaded",
    }


def fetch_zenodo(cam_id: str, record_id: str, target_root: Path) -> dict:
    meta = SESSION.get(f"https://zenodo.org/api/records/{record_id}", timeout=30).json()
    files_info = []
    for f in meta.get("files", []):
        dest = target_root / cam_id / f["key"]
        files_info.append(download_file(f["links"]["self"], dest, timeout=600))
    return {
        "cam_id": cam_id,
        "source": f"Zenodo ({record_id})",
        "title": meta.get("metadata", {}).get("title"),
        "license": meta.get("metadata", {}).get("license", {}).get("id"),
        "files": files_info,
    }


def fetch_mendeley(cam_id: str, mendeley_id: str, target_root: Path) -> dict:
    meta = SESSION.get(f"https://data.mendeley.com/public-api/datasets/{mendeley_id}", timeout=30).json()
    files_info = []
    for f in meta.get("files", []):
        dest = target_root / cam_id / f["filename"]
        files_info.append(download_file(f["content_details"]["download_url"], dest, timeout=300))
    return {
        "cam_id": cam_id,
        "source": f"Mendeley Data ({mendeley_id})",
        "title": meta.get("name"),
        "license": (meta.get("data_licence") or {}).get("short_name", "CC BY 4.0"),
        "files": files_info,
    }


def fetch_nist_fcd_videos(cam_id: str, max_videos: int = 6) -> dict:
    base_url = "https://www.nist.gov/el/fcd/nrc-electrical-cabinet-experiments"
    html = SESSION.get(base_url, timeout=30).text
    subpages = sorted(set(re.findall(r"/el/fcd/nrc-electrical-cabinet-experiments/[a-z0-9_-]+", html)))
    # Pick diverse cabinet tests (skip calibration-only lineburnercal)
    test_pages = [sp for sp in subpages if "test" in sp or "ngqc" in sp][:max_videos]
    files_info = []
    for sp in test_pages:
        page_html = SESSION.get("https://www.nist.gov" + sp, timeout=30).text
        mp4s = sorted(set(re.findall(r"https://nist-el-nfrlhrr\.s3\.amazonaws\.com/[^\s\"\'\<\>]+\.mp4", page_html, re.I)))
        csvs = sorted(set(re.findall(r"/fcd-s3\?path=([^\"\'\s\<\>]+\.csv)", page_html, re.I)))
        for u in mp4s[:1]:
            fname = Path(unquote(u)).name
            info = download_file(u, RAW_DIR / cam_id / fname, timeout=300)
            info["experiment_page"] = "https://www.nist.gov" + sp
            info["paired_sensor_csv"] = Path(unquote(csvs[0])).name if csvs else None
            files_info.append(info)
    return {
        "cam_id": cam_id,
        "source": "NIST Fire Calorimetry Database (mds2-2314)",
        "title": "NIST FCD NRC Electrical Cabinet Fire Videos (Paired with DS07 Sensors)",
        "license": "NIST Public Domain / Open License",
        "files": files_info,
    }


def fetch_hf_files(cam_id: str, hf_repo: str, paths: list[str], target_root: Path, lic: str) -> dict:
    files_info = []
    for p in paths:
        url = f"https://huggingface.co/datasets/{hf_repo}/resolve/main/{p}"
        dest = target_root / cam_id / p
        files_info.append(download_file(url, dest, timeout=300))
    return {
        "cam_id": cam_id,
        "source": f"HuggingFace ({hf_repo})",
        "title": hf_repo,
        "license": lic,
        "files": files_info,
    }


def fetch_hf_tree(cam_id: str, hf_repo: str, target_root: Path, lic: str, max_files: int = 500) -> dict:
    tree = SESSION.get(f"https://huggingface.co/api/datasets/{hf_repo}/tree/main", params={"recursive": "true"}, timeout=30).json()
    paths = [x["path"] for x in tree if x.get("type") == "file" and not x["path"].endswith(".DS_Store")][:max_files]
    return fetch_hf_files(cam_id, hf_repo, paths, target_root, lic)


def main():
    manifest = {"datasets": []}

    print("1. Fetching CAM01 FIRESENSE (Zenodo 836749)...")
    manifest["datasets"].append(fetch_zenodo("CAM01_firesense_videos", "836749", RAW_DIR))

    print("2. Fetching CAM02 NIST FCD NRC Electrical Cabinet Fire Videos...")
    manifest["datasets"].append(fetch_nist_fcd_videos("CAM02_nist_nrc_cabinet_videos", max_videos=6))

    print("3. Fetching CAM03 D-Fire (HF badsaarow/d-fire representative shards + README)...")
    manifest["datasets"].append(fetch_hf_files(
        "CAM03_dfire_dataset", "badsaarow/d-fire",
        ["README.md", "data/test-00000-of-00003.parquet", "data/train-00004-of-00009.parquet"],
        RAW_DIR, "MIT / Open Research (gaia-solutions-on-demand/DFireDataset)"
    ))

    print("4. Fetching CAM04 Induction Motor Thermal Images (Mendeley pymtdhfzbj)...")
    manifest["datasets"].append(fetch_mendeley("CAM04_motor_thermal_images", "pymtdhfzbj", THERM_RAW_DIR))

    print("5. Fetching CAM05 Transformer Thermal Images + Masks (Mendeley 8mg8mkc7k5)...")
    manifest["datasets"].append(fetch_mendeley("CAM05_transformer_thermal_images", "8mg8mkc7k5", THERM_RAW_DIR))

    print("6. Fetching CAM06 RGB-Thermal Fusion Fire Dataset (Zenodo 25231488)...")
    manifest["datasets"].append(fetch_zenodo("CAM06_rgbt_fusion_fire", "25231488", THERM_RAW_DIR))

    print("7. Fetching CAM07 PPE Detection (HF Chapian/PPE_detection)...")
    manifest["datasets"].append(fetch_hf_tree("CAM07_ppe_detection", "Chapian/PPE_detection", RAW_DIR, "Open HuggingFace Dataset (CC BY 4.0 / Roboflow)"))

    print("8. Fetching CAM08 Forklift Detection (HF keremberke/forklift-object-detection)...")
    manifest["datasets"].append(fetch_hf_tree("CAM08_forklift_detection", "keremberke/forklift-object-detection", RAW_DIR, "Open HuggingFace Dataset"))

    print("9. Fetching CAM09 Welding & Sparks (HF maytaez/welding)...")
    manifest["datasets"].append(fetch_hf_tree("CAM09_welding_sparks", "maytaez/welding", RAW_DIR, "Open HuggingFace Dataset"))

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2))
    print("Manifest written to", MANIFEST_PATH)


if __name__ == "__main__":
    main()
