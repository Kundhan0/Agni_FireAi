#!/usr/bin/env python3
"""Deep inspection of all 20 downloaded raw datasets without modifying raw/ files."""

import json
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path("/home/kundhan/Documents/data_FirePrediction")
RAW_DIR = BASE_DIR / "raw"
WORK_DIR = BASE_DIR / "processed" / "_work_unpacked"
ANALYSIS_DIR = BASE_DIR / "analysis"
WORK_DIR.mkdir(parents=True, exist_ok=True)
ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)


def unpack_zips():
    for zpath in sorted(RAW_DIR.rglob("*.zip")):
        ds_id = zpath.parent.name
        out_dir = WORK_DIR / ds_id / zpath.stem
        if not out_dir.exists():
            out_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zpath, "r") as zf:
                zf.extractall(out_dir)


def profile_df(df: pd.DataFrame, name: str) -> dict:
    n_rows, n_cols = df.shape
    total_cells = n_rows * n_cols if n_rows * n_cols > 0 else 1
    missing_cells = int(df.isna().sum().sum())
    missing_pct = round(100.0 * missing_cells / total_cells, 4)
    dup_rows = int(df.duplicated().sum())
    col_info = {}
    for c in df.columns:
        s = df[c]
        miss = round(100.0 * float(s.isna().mean()), 2)
        info = {"dtype": str(s.dtype), "missing_pct": miss, "nunique": int(s.nunique(dropna=True))}
        if pd.api.types.is_numeric_dtype(s) and s.notna().any():
            info["min"] = float(s.min())
            info["max"] = float(s.max())
            info["mean"] = round(float(s.mean()), 4)
        elif s.notna().any():
            vals = s.dropna().astype(str).head(3).tolist()
            info["sample"] = vals
        col_info[str(c)] = info
    return {
        "file_or_table": name,
        "rows": int(n_rows),
        "cols": int(n_cols),
        "missing_cells": missing_cells,
        "missing_pct": missing_pct,
        "duplicate_rows": dup_rows,
        "columns": col_info,
    }


def inspect_all():
    unpack_zips()
    summary = {}

    # 1. Inspect CSVs directly in raw/csv/
    for ds_dir in sorted((RAW_DIR / "csv").iterdir()):
        if not ds_dir.is_dir():
            continue
        ds_id = ds_dir.name
        files = sorted(ds_dir.glob("*.csv"))
        profiles = []
        for f in files[:10]:
            try:
                # detect delimiter
                head = f.read_text(errors="replace").splitlines()[:5]
                sep = ";" if head and head[0].count(";") > head[0].count(",") else ","
                df = pd.read_csv(f, sep=sep, low_memory=False)
                profiles.append(profile_df(df, f.name))
            except Exception as e:
                profiles.append({"file_or_table": f.name, "error": str(e)})
        summary[ds_id] = {"total_csv_files": len(files), "profiles": profiles}

    # 2. Inspect Excel files directly in raw/excel/
    for ds_dir in sorted((RAW_DIR / "excel").iterdir()):
        if not ds_dir.is_dir():
            continue
        ds_id = ds_dir.name
        files = sorted(list(ds_dir.glob("*.xlsx")) + list(ds_dir.glob("*.xls")))
        profiles = []
        for f in files:
            try:
                xl = pd.ExcelFile(f)
                for sheet in xl.sheet_names[:5]:
                    df = xl.parse(sheet)
                    profiles.append(profile_df(df, f"{f.name}::{sheet}"))
            except Exception as e:
                profiles.append({"file_or_table": f.name, "error": str(e)})
        summary.setdefault(ds_id, {"profiles": []})
        summary[ds_id]["excel_files"] = len(files)
        summary[ds_id]["profiles"].extend(profiles)

    # 3. Inspect unpacked zips in WORK_DIR
    for ds_dir in sorted(WORK_DIR.iterdir()):
        ds_id = ds_dir.name
        all_files = [p for p in sorted(ds_dir.rglob("*")) if p.is_file() and "__MACOSX" not in str(p)]
        exts = {}
        for p in all_files:
            exts[p.suffix.lower()] = exts.get(p.suffix.lower(), 0) + 1
        profiles = []
        data_files = [p for p in all_files if p.suffix.lower() in {".csv", ".txt", ".dat", ".xlsx", ".xls"}]
        for p in data_files[:8]:
            try:
                if p.suffix.lower() in {".xlsx", ".xls"}:
                    df = pd.read_excel(p)
                else:
                    head = p.read_text(errors="replace").splitlines()[:5]
                    sep = ";" if head and head[0].count(";") > head[0].count(",") else ","
                    if p.suffix.lower() == ".dat" and head and head[0].count(" ") > 3:
                        df = pd.read_csv(p, sep=r"\s+", header=None, low_memory=False)
                    else:
                        df = pd.read_csv(p, sep=sep, low_memory=False)
                profiles.append(profile_df(df, str(p.relative_to(ds_dir))))
            except Exception as e:
                profiles.append({"file_or_table": str(p.relative_to(ds_dir)), "error": str(e)})
        summary.setdefault(ds_id, {"profiles": []})
        summary[ds_id]["unpacked_file_counts_by_ext"] = exts
        summary[ds_id]["sample_unpacked_files"] = [str(p.relative_to(ds_dir)) for p in all_files[:20]]
        summary[ds_id]["profiles"].extend(profiles)

    out_path = ANALYSIS_DIR / "raw_inspection_summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print("Wrote", out_path)
    for ds_id, info in sorted(summary.items()):
        print(f"\n=== {ds_id} ===")
        if "unpacked_file_counts_by_ext" in info:
            print("  unpacked exts:", info["unpacked_file_counts_by_ext"])
        for p in info.get("profiles", [])[:4]:
            if "error" in p:
                print("  ERR:", p["file_or_table"], p["error"])
            else:
                cols = list(p["columns"].keys())
                print(f"  {p['file_or_table']}: {p['rows']}x{p['cols']} | miss={p['missing_pct']}% | dup={p['duplicate_rows']} | cols={cols[:10]}{'...' if len(cols)>10 else ''}")


if __name__ == "__main__":
    inspect_all()
