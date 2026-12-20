#!/usr/bin/env python3
"""
Task 2: Rigorous Pre-Ignition Data Investigation for DS07 (NIST FCD) & DS06 (NIST TN 1947).
- Audits every independent experiment for documented ignition timestamp (t=0s),
  available pre-ignition window, active sensor channels at t<0, and post-ignition contamination.
- Generates pre-ignition time-series plots in visualisations/pre_ignition/.
- Creates horizon-filtered pre-ignition prediction datasets (H = 5s, 15s, 30s before t=0)
  using ONLY measurements strictly prior to the prediction timestamp.
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path("/home/kundhan/Documents/data_FirePrediction")
RAW_DIR = BASE_DIR / "raw"
WORK_DIR = BASE_DIR / "processed" / "_work_unpacked"
OUT_PRE_DIR = BASE_DIR / "processed" / "pre_ignition"
VIS_PRE_DIR = BASE_DIR / "visualisations" / "pre_ignition"
ANALYSIS_DIR = BASE_DIR / "analysis"

OUT_PRE_DIR.mkdir(parents=True, exist_ok=True)
VIS_PRE_DIR.mkdir(parents=True, exist_ok=True)


def audit_ds07():
    rows = []
    pre_frames = []
    for p in sorted((RAW_DIR / "csv/DS07_nist_fcd_nrc_cabinets").glob("*.csv")):
        df = pd.read_csv(p)
        t = pd.to_numeric(df["Time (s)"], errors="coerce")
        pre = df[t < 0]
        post = df[t >= 0]
        # Check early-warning change during pre-ignition (t < 0): compare [-30s, -1s] vs [-175s, -60s]
        early_base = df[(t >= -175) & (t < -60)]
        late_pre = df[(t >= -30) & (t < 0)]
        hrr_delta = float(late_pre["Heat Release Rate (kW)"].mean() - early_base["Heat Release Rate (kW)"].mean()) if len(late_pre) and len(early_base) else np.nan
        co_delta = float((late_pre["CO (Vol Fr)"].mean() - early_base["CO (Vol Fr)"].mean()) * 1e6) if len(late_pre) and len(early_base) else np.nan
        ksmoke_delta = float(late_pre["Ksmoke (1/m)"].mean() - early_base["Ksmoke (1/m)"].mean()) if len(late_pre) and len(early_base) else np.nan
        post_peak_hrr = float(post["Heat Release Rate (kW)"].max()) if len(post) else np.nan

        rows.append({
            "experiment_id": p.stem,
            "ignition_timestamp_s": 0.0,
            "min_time_s": float(t.min()),
            "max_time_s": float(t.max()),
            "pre_ignition_rows": int(len(pre)),
            "post_ignition_rows": int(len(post)),
            "hrr_pre_nonnull_pct": round(100.0 * float(pre["Heat Release Rate (kW)"].notna().mean()), 1) if len(pre) else 0.0,
            "co_pre_nonnull_pct": round(100.0 * float(pre["CO (Vol Fr)"].notna().mean()), 1) if len(pre) else 0.0,
            "ksmoke_pre_nonnull_pct": round(100.0 * float(pre["Ksmoke (1/m)"].notna().mean()), 1) if len(pre) else 0.0,
            "pre_hrr_delta_kW": round(hrr_delta, 3) if pd.notna(hrr_delta) else None,
            "pre_co_delta_ppm": round(co_delta, 3) if pd.notna(co_delta) else None,
            "pre_ksmoke_delta": round(ksmoke_delta, 5) if pd.notna(ksmoke_delta) else None,
            "post_peak_hrr_kW": round(post_peak_hrr, 2) if pd.notna(post_peak_hrr) else None,
        })
        pre_copy = pre.copy()
        pre_copy["experiment_id"] = p.stem
        pre_frames.append(pre_copy)

    df_audit = pd.DataFrame(rows)
    df_audit.to_csv(ANALYSIS_DIR / "ds07_pre_ignition_experiments.csv", index=False)

    # Build strictly pre-ignition horizon datasets (H = 5s, 15s, 30s)
    all_pre = pd.concat(pre_frames, ignore_index=True)
    for h in [5, 15, 30]:
        sub = all_pre[all_pre["Time (s)"] <= -h].copy()
        sub["prediction_horizon_s"] = h
        sub.to_parquet(OUT_PRE_DIR / f"DS07_pre_ignition_horizon_{h}s.parquet", index=False)

    # Plot 4 representative DS07 experiments zooming on [-175s, +120s]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    sample_files = sorted((RAW_DIR / "csv/DS07_nist_fcd_nrc_cabinets").glob("*.csv"))[:4]
    for ax, p in zip(axes.flat, sample_files):
        d = pd.read_csv(p)
        d = d[(d["Time (s)"] >= -175) & (d["Time (s)"] <= 120)]
        ax2 = ax.twinx()
        ax.plot(d["Time (s)"], d["Heat Release Rate (kW)"], color="#d62728", label="HRR (kW)")
        ax2.plot(d["Time (s)"], d["CO (Vol Fr)"] * 1e6, color="#1f77b4", alpha=0.8, label="CO (ppm)")
        ax.axvline(0, color="black", linestyle="--", label="Ignition (t=0s)")
        ax.axvspan(-175, 0, color="#2ca02c", alpha=0.08, label="Pre-ignition")
        ax.set_title(p.stem)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("HRR (kW)", color="#d62728")
        ax2.set_ylabel("CO (ppm)", color="#1f77b4")
        ax.legend(loc="upper left", fontsize=8)
    fig.suptitle("DS07 NIST Electrical Cabinets: Pre-Ignition Baseline (-175s..0s) vs Post-Ignition Growth (0s..+120s)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(VIS_PRE_DIR / "ds07_pre_vs_post_ignition_zoom.png", dpi=150)
    plt.close(fig)
    return df_audit


def audit_ds06():
    rows = []
    pre_frames = []
    fire_prefs = {"FFoamG", "SFoamG"}
    for p in sorted((WORK_DIR / "DS06_nist_tn1947_smoke_alarm/roomdata").rglob("*.tsv")):
        df = pd.read_csv(p, sep="\t")
        df.columns = [c.strip() for c in df.columns]
        t = pd.to_numeric(df["Counter (s)"], errors="coerce")
        pre = df[t < 0]
        post = df[t >= 0]
        pref = "".join(ch for ch in p.stem if ch.isalpha())
        # Note: prefixes end with G before digits (e.g. FFoamG1T1 -> FFoamG)
        for cand in ["FFoamG", "SFoamG", "BHBG", "FryHBG", "SFG", "ToastG"]:
            if p.stem.startswith(cand):
                pref = cand
                break
        is_fire = pref in fire_prefs

        co_pre = round(100.0 * float(pre["CO (ppm vol)"].notna().mean()), 1) if ("CO (ppm vol)" in pre and len(pre)) else 0.0
        t_pre = round(100.0 * float(pre["T probe (deg C)"].notna().mean()), 1) if ("T probe (deg C)" in pre and len(pre)) else 0.0
        mic_pre = round(100.0 * float(pre["MIC (pA)"].notna().mean()), 1) if ("MIC (pA)" in pre and len(pre)) else 0.0
        obsc_col = next((c for c in pre.columns if "Obsc" in c), None)
        obsc_pre = round(100.0 * float(pre[obsc_col].notna().mean()), 1) if (obsc_col and len(pre)) else 0.0

        rows.append({
            "experiment_id": p.stem,
            "scenario": pref,
            "is_fire": is_fire,
            "ignition_or_start_s": 0.0,
            "min_time_s": float(t.min()),
            "max_time_s": float(t.max()),
            "pre_rows": int(len(pre)),
            "post_rows": int(len(post)),
            "co_pre_nonnull_pct": co_pre,
            "tprobe_pre_nonnull_pct": t_pre,
            "mic_pre_nonnull_pct": mic_pre,
            "obsc_pre_nonnull_pct": obsc_pre,
        })
        if len(pre) > 0:
            pc = pre.copy()
            pc["experiment_id"] = p.stem
            pc["scenario"] = pref
            pc["is_fire"] = int(is_fire)
            pre_frames.append(pc)

    df_audit = pd.DataFrame(rows)
    df_audit.to_csv(ANALYSIS_DIR / "ds06_pre_ignition_experiments.csv", index=False)

    all_pre = pd.concat(pre_frames, ignore_index=True)
    for h in [5, 15, 30]:
        sub = all_pre[pd.to_numeric(all_pre["Counter (s)"], errors="coerce") <= -h].copy()
        sub["prediction_horizon_s"] = h
        sub.to_parquet(OUT_PRE_DIR / f"DS06_pre_ignition_horizon_{h}s.parquet", index=False)

    # Plot DS06 pre-ignition (-60s..+120s) for Fire vs Nuisance
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    picks = [
        ("FFoamG1T1", "Flaming Foam Fire"),
        ("SFoamG1T1", "Smoldering Foam Fire"),
        ("BHBG1T1", "Nuisance: Broiling Hamburger"),
        ("ToastG1T1", "Nuisance: Toasting Bread"),
    ]
    all_tsvs = {p.stem: p for p in (WORK_DIR / "DS06_nist_tn1947_smoke_alarm/roomdata").rglob("*.tsv")}
    for ax, (stem, title) in zip(axes.flat, picks):
        d = pd.read_csv(all_tsvs[stem], sep="\t")
        d.columns = [c.strip() for c in d.columns]
        d = d[(d["Counter (s)"] >= -60) & (d["Counter (s)"] <= 180)]
        ax2 = ax.twinx()
        obsc_c = next((c for c in d.columns if "Obsc" in c), None)
        if obsc_c:
            ax.plot(d["Counter (s)"], d[obsc_c], color="#ff7f0e", label="Obscuration (%/ft)")
        ax2.plot(d["Counter (s)"], d["MIC (pA)"], color="#1f77b4", label="MIC (pA)")
        ax.axvline(0, color="black", linestyle="--", label="Start/Ignition (t=0s)")
        ax.axvspan(-60, 0, color="#2ca02c", alpha=0.08, label="Pre-ignition (-60s..0s)")
        ax.set_title(f"{stem}: {title}")
        ax.set_xlabel("Counter (s)")
        ax.set_ylabel("Obscuration (%/ft)", color="#ff7f0e")
        ax2.set_ylabel("MIC Current (pA)", color="#1f77b4")
        ax.legend(loc="upper left", fontsize=8)
    fig.suptitle("DS06 NIST TN 1947 Room Tests: Pre-Ignition (-60s..0s) & Post-Start Smoke/MIC Response", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(VIS_PRE_DIR / "ds06_pre_vs_post_ignition_zoom.png", dpi=150)
    plt.close(fig)
    return df_audit


def main():
    print("Auditing DS07 pre-ignition...")
    a7 = audit_ds07()
    print(f"  DS07: {len(a7)} experiments | pre_rows min={a7['pre_ignition_rows'].min()}, max={a7['pre_ignition_rows'].max()}")
    print(f"  DS07 mean pre-ignition delta: HRR={a7['pre_hrr_delta_kW'].mean():.3f} kW, CO={a7['pre_co_delta_ppm'].mean():.3f} ppm")

    print("Auditing DS06 pre-ignition...")
    a6 = audit_ds06()
    print(f"  DS06: {len(a6)} experiments | CO pre nonnull={a6['co_pre_nonnull_pct'].mean():.1f}%, MIC pre nonnull={a6['mic_pre_nonnull_pct'].mean():.1f}%, Obsc pre nonnull={a6['obsc_pre_nonnull_pct'].mean():.1f}%")


if __name__ == "__main__":
    main()
