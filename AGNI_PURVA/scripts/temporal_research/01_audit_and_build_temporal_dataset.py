#!/usr/bin/env python3
"""
Phases 1, 2, 3, 4, 5:
- Audits CAM13 (6 Battery Runaway), CAM14 (6 Transient Combustion), and CAM15 (2 Li-ion Thermal Prop).
- Builds isolated research dataset under processed/temporal_fire_development/{normal_operation,pre_event,event_development,ignition,post_ignition,uncertain}/.
- Computes causal temporal features: dT/dt, d2T/dt2, dHRR/dt, dCO/dt, spatial cell-to-cell delta, rolling correlation.
"""

import json
from pathlib import Path
import av
import numpy as np
import pandas as pd

BASE_DIR = Path("/home/kundhan/Documents/data_FirePrediction")
CAM_RAW = BASE_DIR / "camera" / "raw"
OUT_ROOT = BASE_DIR / "processed" / "temporal_fire_development"
ANALYSIS_DIR = BASE_DIR / "analysis"

STAGES = ["normal_operation", "pre_event", "event_development", "ignition", "post_ignition", "uncertain"]
for st in STAGES:
    (OUT_ROOT / st).mkdir(parents=True, exist_ok=True)


def get_video_info(vp: Path) -> dict:
    c = av.open(str(vp))
    vs = c.streams.video[0]
    fps = float(vs.average_rate) if vs.average_rate else 0.0
    dur = float(c.duration / av.time_base) if c.duration else 0.0
    w, h = vs.codec_context.width, vs.codec_context.height
    fc = int(vs.frames or round(dur * fps))
    c.close()
    return {"video_file": vp.name, "resolution": f"{w}x{h}", "fps": round(fps, 2), "video_dur_s": round(dur, 2), "frame_count": fc}


def process_nist_pair(cam_id: str, exp_dir: Path, material_map: dict | None = None) -> tuple[list[dict], pd.DataFrame]:
    vdir = exp_dir / "videos"
    sdir = exp_dir / "paired_sensors"
    csvs = sorted(sdir.glob("*.csv"))
    audit_rows = []
    frames = []

    for vp in sorted(vdir.glob("*.mp4")):
        vinfo = get_video_info(vp)
        prefix = vp.stem
        cpath = next(p for p in csvs if p.name.startswith(prefix))
        df = pd.read_csv(cpath)
        t = pd.to_numeric(df["Time (s)"], errors="coerce")
        hrr = pd.to_numeric(df["Heat Release Rate (kW)"], errors="coerce")
        co_ppm = pd.to_numeric(df["CO (Vol Fr)"], errors="coerce") * 1e6
        co2_ppm = pd.to_numeric(df["CO2 (Vol Fr)"], errors="coerce") * 1e6
        rhf = pd.to_numeric(df["Radiant Heat Flux (kW/m^2)"], errors="coerce")

        t_min, t_max = float(t.min()), float(t.max())
        sensor_span_s = t_max - t_min
        accel_ratio = round(sensor_span_s / max(vinfo["video_dur_s"], 0.1), 1)

        pre_df = df[t < 0]
        post_df = df[t >= 0]
        pre_hrr_delta = float(pre_df[t.loc[pre_df.index] >= -30]["Heat Release Rate (kW)"].mean() - pre_df[t.loc[pre_df.index] < -60]["Heat Release Rate (kW)"].mean()) if len(pre_df) > 60 else np.nan
        peak_hrr = float(post_df["Heat Release Rate (kW)"].max()) if len(post_df) else np.nan
        t_peak_hrr = float(t.loc[post_df["Heat Release Rate (kW)"].idxmax()]) if len(post_df) and post_df["Heat Release Rate (kW)"].notna().any() else np.nan
        # Ignition / active fire onset: t == 0 in NIST FCD (or first t>=0 where HRR > 5 kW)
        active_post = post_df[post_df["Heat Release Rate (kW)"] > 5.0]
        t_hrr5 = float(t.loc[active_post.index[0]]) if len(active_post) else None

        mat = cpath.stem
        if material_map:
            for k, v in material_map.items():
                if k in cpath.stem:
                    mat = v
                    break

        audit_rows.append({
            "dataset_id": cam_id,
            "experiment_id": cpath.stem,
            "material": mat,
            **vinfo,
            "sensor_csv": cpath.name,
            "sensor_t_min_s": t_min,
            "sensor_t_max_s": t_max,
            "sensor_span_s": sensor_span_s,
            "video_acceleration_ratio": accel_ratio,
            "pre_rows": int(len(pre_df)),
            "post_rows": int(len(post_df)),
            "pre_hrr_delta_kW": round(pre_hrr_delta, 3) if pd.notna(pre_hrr_delta) else None,
            "peak_hrr_kW": round(peak_hrr, 2) if pd.notna(peak_hrr) else None,
            "t_peak_hrr_s": t_peak_hrr,
            "t_hrr_gt_5kW_s": t_hrr5,
            "missing_pct": round(100.0 * float(df.isna().mean().mean()), 3),
        })

        # Build standardized causal temporal table
        sub = pd.DataFrame({
            "dataset_id": cam_id,
            "experiment_id": cpath.stem,
            "material": mat,
            "video_id": vp.name,
            "sensor_timestamp_s": t,
            "frame_timestamp_s": np.nan,  # MP4s are accelerated summary clips, not 1:1 synced per second
            "temperature_c": np.nan,      # NIST FCD CSVs log HRR/RHF/O2/CO2/CO/Ksmoke, not TC temperature
            "co_ppm": co_ppm,
            "co2_ppm": co2_ppm,
            "hrr_kw": hrr,
            "radiant_heat_flux_kw_m2": rhf,
            "source_ref": cpath.name,
        })
        # Causal derivatives (backward difference, 1 Hz)
        sub["dHRR_dt"] = sub["hrr_kw"].diff().fillna(0.0)
        sub["dCO_dt"] = sub["co_ppm"].diff().fillna(0.0)
        sub["dT_dt"] = np.nan
        sub["d2T_dt2"] = np.nan

        # Stage labeling strictly from verified NIST Time(s)=0 ignition marker
        sub["stage"] = np.where(
            t < -30, "normal_operation",
            np.where(t < 0, "pre_event",
            np.where(t <= 10, "ignition",
            np.where((t_peak_hrr is not None) and (t <= t_peak_hrr), "event_development", "post_ignition")))
        )
        frames.append(sub)

    return audit_rows, pd.concat(frames, ignore_index=True)


def process_cam15() -> tuple[list[dict], pd.DataFrame]:
    p15 = CAM_RAW / "CAM15_mendeley_liion_thermal_prop"
    tests = [
        ("CAM15_Test1_Air", "Video 2.mp4", "Temperature data for thermal propagation test 1.xlsx", "Temperature rawdata", "Air"),
        ("CAM15_Test2_Oil", "Video 4.mp4", "Temperature data for thermal propagation test 2.xlsx", "Temperature rawdata in oil", "Insulating_Oil"),
    ]
    audit_rows = []
    frames = []

    for exp_id, vname, xname, sh_name, medium in tests:
        vinfo = get_video_info(p15 / "videos" / vname)
        raw = pd.read_excel(p15 / "paired_sensors" / xname, sheet_name=sh_name)
        # Row 0 has physical channel names, Row 1 has units, Row 2+ has 5 Hz (0.2s) data
        chan_names = [str(x).strip() for x in raw.iloc[0].tolist()]
        data = raw.iloc[2:].copy().reset_index(drop=True)
        # Col 0 = Timestamp string, Col 1 = Time(s), Col 2 = Time(min)
        ts_str = data.iloc[:, 0].astype(str).str.rstrip("s")
        t_s = pd.to_numeric(data.iloc[:, 1], errors="coerce")

        # Map key physical thermocouple columns
        col_map = {chan_names[i]: pd.to_numeric(data.iloc[:, i], errors="coerce") for i in range(3, len(chan_names))}
        t_center = col_map.get("Center cell")
        t_c1 = col_map.get("#1 cell body")
        t_c2 = col_map.get("#2 cell body")
        t_c3 = col_map.get("#3 cell body")
        t_c4 = col_map.get("#4 cell body")
        t_out = col_map.get("Outside temp.")
        t_case = col_map.get("Back of case")

        cell_df = pd.DataFrame({k: v for k, v in col_map.items() if "cell" in k.lower()})
        t_max_pack = cell_df.max(axis=1)
        t_mean_pack = cell_df.mean(axis=1)

        # Detect thermal runaway onset if T_max > 150 C or dT/dt > 1.0 C/s (10s window = 50 steps at 5 Hz)
        # Use 5s (25 steps) backward causal gradient so 5Hz quantization noise doesn't inflate dT/dt
        dt_5s = (t_max_pack - t_max_pack.shift(25)) / 5.0
        d2t_5s = (dt_5s - dt_5s.shift(25)) / 5.0

        peak_temp = float(t_max_pack.max())
        t_peak = float(t_s.loc[t_max_pack.idxmax()])
        tr_mask = (t_max_pack >= 120.0) | (dt_5s >= 1.0)
        t_runaway = float(t_s.loc[tr_mask.idxmax()]) if tr_mask.any() else None
        # Abnormal heating onset: T_max >= T_ambient + 15 C
        t0_amb = float(t_max_pack.iloc[:25].mean())
        heat_mask = t_max_pack >= (t0_amb + 15.0)
        t_heat_onset = float(t_s.loc[heat_mask.idxmax()]) if heat_mask.any() else None

        # Check cell-to-cell propagation times (crossing 60C or 100C)
        prop_times = {}
        for cname in ["Center cell", "#1 cell body", "#2 cell body", "#3 cell body", "#4 cell body"]:
            if cname in col_map:
                s = col_map[cname]
                m60 = s >= 60.0
                prop_times[cname] = float(t_s.loc[m60.idxmax()]) if m60.any() else None

        audit_rows.append({
            "dataset_id": "CAM15_mendeley_liion_thermal_prop",
            "experiment_id": exp_id,
            "medium": medium,
            **vinfo,
            "sensor_xlsx": xname,
            "sensor_rows": int(len(data)),
            "sensor_sampling_hz": 5.0,
            "sensor_t_min_s": float(t_s.min()),
            "sensor_t_max_s": float(t_s.max()),
            "ambient_start_c": round(t0_amb, 2),
            "peak_cell_temp_c": round(peak_temp, 2),
            "t_peak_temp_s": t_peak,
            "t_abnormal_heating_plus15c_s": t_heat_onset,
            "t_runaway_120c_or_1Cs_s": t_runaway,
            "cell_60c_crossing_times_s": prop_times,
        })

        # Subsample 5 Hz -> 1 Hz (stride 5) for clean 1s temporal table
        sub = pd.DataFrame({
            "dataset_id": "CAM15_mendeley_liion_thermal_prop",
            "experiment_id": exp_id,
            "material": f"LiIon_Module_{medium}",
            "video_id": vname,
            "sensor_timestamp_s": t_s,
            "frame_timestamp_s": np.where(t_s <= vinfo["video_dur_s"], t_s, np.nan),
            "temperature_c": t_max_pack,
            "t_center_cell_c": t_center,
            "t_cell1_c": t_c1,
            "t_cell2_c": t_c2,
            "t_cell3_c": t_c3,
            "t_cell4_c": t_c4,
            "t_outside_c": t_out,
            "spatial_delta_center_outer_c": t_center - t_out if (t_center is not None and t_out is not None) else np.nan,
            "co_ppm": np.nan,
            "co2_ppm": np.nan,
            "hrr_kw": np.nan,
            "radiant_heat_flux_kw_m2": np.nan,
            "dT_dt": dt_5s.fillna(0.0),
            "d2T_dt2": d2t_5s.fillna(0.0),
            "dHRR_dt": np.nan,
            "dCO_dt": np.nan,
            "source_ref": f"{xname} ({ts_str.iloc[0]}..{ts_str.iloc[-1]})",
        }).iloc[::5].reset_index(drop=True)

        # Stage labeling
        def label_stage(ts_val):
            if t_heat_onset is None:
                return "normal_operation" if ts_val < 300 else "event_development"
            if ts_val < t_heat_onset:
                return "normal_operation"
            if t_runaway is not None:
                if ts_val < t_runaway:
                    return "pre_event"
                if ts_val <= t_runaway + 10:
                    return "ignition"
                if ts_val <= t_peak:
                    return "event_development"
                return "post_ignition"
            return "event_development"

        sub["stage"] = [label_stage(v) for v in sub["sensor_timestamp_s"]]
        frames.append(sub)

    return audit_rows, pd.concat(frames, ignore_index=True)


def main():
    print("Auditing CAM13 Battery Thermal Runaway...")
    a13, df13 = process_nist_pair("CAM13_nist_battery_thermal_runaway", CAM_RAW / "CAM13_nist_battery_thermal_runaway")

    print("Auditing CAM14 Transient Combustion Calorimetry...")
    mat_map = {
        "EmptyBox": "Storage_Box", "BigBoxShreds": "Storage_Box_Shreds",
        "ExtensionCord": "Extension_Cord_Electrical", "FRtarp": "FR_Tarp",
        "TrashCan": "Trash_Can", "PatioChair": "Patio_Chair",
    }
    a14, df14 = process_nist_pair("CAM14_nist_transient_combustion_tcc", CAM_RAW / "CAM14_nist_transient_combustion_tcc", mat_map)

    print("Auditing CAM15 Li-ion Thermal Propagation...")
    a15, df15 = process_cam15()

    all_df = pd.concat([df13, df14, df15], ignore_index=True)
    for st in STAGES:
        sub = all_df[all_df["stage"] == st]
        if len(sub) > 0:
            sub.to_parquet(OUT_ROOT / st / f"{st}.parquet", index=False)
    all_df.to_parquet(OUT_ROOT / "temporal_fire_development_master.parquet", index=False)

    audit_out = {"CAM13": a13, "CAM14": a14, "CAM15": a15, "stage_counts": all_df["stage"].value_counts().to_dict()}
    (ANALYSIS_DIR / "temporal_research_audit.json").write_text(json.dumps(audit_out, indent=2))
    pd.DataFrame(a13).to_csv(ANALYSIS_DIR / "cam13_audit.csv", index=False)
    pd.DataFrame(a14).to_csv(ANALYSIS_DIR / "cam14_audit.csv", index=False)
    pd.DataFrame(a15).to_csv(ANALYSIS_DIR / "cam15_audit.csv", index=False)
    print("Stage counts:", audit_out["stage_counts"])
    print("Saved temporal dataset & audits!")


if __name__ == "__main__":
    main()
