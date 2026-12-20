#!/usr/bin/env python3
"""
Phases 6, 7, 8:
- Phase 6: Research baselines (XGBoost, Random Forest, GRU, LSTM, Temporal 1D-CNN)
  across horizons H in {5s, 15s, 30s, 60s} on CAM13 (experiment-disjoint) and CAM15.
- Phase 7: Multimodal late-fusion on genuinely synchronized CAM15 (Fluke video overlay
  visual hotspot features + 5Hz->1Hz thermocouple features, aligned by wall-clock offset).
- Phase 8: Temporal visualisations in visualisations/temporal_research/.
"""

import json
from pathlib import Path
import av
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

BASE_DIR = Path("/home/kundhan/Documents/data_FirePrediction")
MASTER_PQ = BASE_DIR / "processed" / "temporal_fire_development" / "temporal_fire_development_master.parquet"
CAM_RAW = BASE_DIR / "camera" / "raw"
VIS_DIR = BASE_DIR / "visualisations" / "temporal_research"
ANALYSIS_DIR = BASE_DIR / "analysis"
VIS_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")
master = pd.read_parquet(MASTER_PQ)


def eval_bin(y_true, y_prob, thr=0.5):
    y_pred = (y_prob >= thr).astype(int)
    pr = average_precision_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else np.nan
    return {
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "pr_auc": round(float(pr), 4) if pd.notna(pr) else None,
        "pos_rate": round(float(np.mean(y_true)), 4),
    }


def extract_cam15_video_features(vpath: Path, exp_id: str, offset_s: float, max_sec: int = 1200) -> pd.DataFrame:
    """
    Extract 1 Hz visual thermal-overlay features from CAM15 Fluke MP4s
    (hotspot pixel fraction in Ironbow/Rainbow palette, mean luminance, temporal diff).
    Wall-clock alignment: sensor_t = video_t - offset_s.
    """
    c = av.open(str(vpath))
    vs = c.streams.video[0]
    fps = float(vs.average_rate) if vs.average_rate else 30.0
    step = max(1, int(round(fps)))  # 1 Hz
    rows = []
    prev_gray = None
    idx = 0
    for frame in c.decode(video=0):
        if idx % step == 0:
            sec = int(round(idx / fps))
            if sec > max_sec:
                break
            arr = np.asarray(frame.to_image().resize((320, 180)), dtype=np.float32)
            # Crop central thermal viewport (exclude Fluke top/bottom black OSD bars)
            roi = arr[25:155, 60:260, :]
            gray = roi.mean(axis=2)
            # Hot Ironbow/Rainbow pixels: high red + high green (yellow/white) or bright red > 180
            hot_mask = (roi[:, :, 0] > 180) & (roi[:, :, 1] > 100)
            very_hot_mask = (roi[:, :, 0] > 220) & (roi[:, :, 1] > 200) & (roi[:, :, 2] > 150)
            diff_mean = float(np.mean(np.abs(gray - prev_gray))) if prev_gray is not None else 0.0
            prev_gray = gray
            rows.append({
                "experiment_id": exp_id,
                "video_t_s": float(sec),
                "sensor_timestamp_s": float(sec) - offset_s,
                "vis_hot_frac": float(hot_mask.mean()),
                "vis_very_hot_frac": float(very_hot_mask.mean()),
                "vis_red_mean": float(roi[:, :, 0].mean()),
                "vis_motion_diff": diff_mean,
            })
        idx += 1
    c.close()
    return pd.DataFrame(rows)


def run_cam13_horizon_baselines():
    """
    Evaluate 5s, 15s, 30s, 60s prediction horizons on CAM13 Battery Thermal Runaway:
    Target: will HRR exceed 5 kW within next H seconds? (Evaluated strictly on causal history).
    Train experiments: e01, e05, e09, e13 | Test experiments: e17, e21 (experiment-disjoint!).
    """
    c13 = master[master["dataset_id"] == "CAM13_nist_battery_thermal_runaway"].copy()
    feats = ["hrr_kw", "co_ppm", "co2_ppm", "radiant_heat_flux_kw_m2", "dHRR_dt", "dCO_dt"]
    train_exps = {
        "1738699223_e01_LiPoly_6_OF_FC", "1739903748_e05_LiPoly_6_OF_FC",
        "1740073860_e09_LiPoly_6_OF_DC", "1740515088_e13_LiPoly_3_PU_FC",
    }
    test_exps = {"1740595899_e17_LiPoly_3_PU_DC", "1740766324_e21_LiPoly_6_OH_FC"}

    # Build event onset t_event = first time HRR > 5.0 kW per experiment
    onset_map = {}
    for eid, g in c13.groupby("experiment_id"):
        m = g["hrr_kw"] > 5.0
        onset_map[eid] = float(g.loc[m.idxmax(), "sensor_timestamp_s"]) if m.any() else 9999.0

    results = []
    for H in [5, 15, 30, 60]:
        # Target y_H(t) = 1 if (t_onset - H) <= t < t_onset (pre-onset warning window) or active event
        # Strictly evaluate on t <= t_onset (pre-event + onset) so post-fire plateau doesn't inflate metrics!
        sub = c13[c13.apply(lambda r: r["sensor_timestamp_s"] <= onset_map[r["experiment_id"]], axis=1)].copy()
        sub["y_H"] = sub.apply(lambda r: 1 if r["sensor_timestamp_s"] >= (onset_map[r["experiment_id"]] - H) else 0, axis=1)

        tr = sub[sub["experiment_id"].isin(train_exps)]
        te = sub[sub["experiment_id"].isin(test_exps)]

        imp = SimpleImputer(strategy="median")
        sc = StandardScaler()
        X_tr = sc.fit_transform(imp.fit_transform(tr[feats]))
        y_tr = tr["y_H"].to_numpy()
        X_te = sc.transform(imp.transform(te[feats]))
        y_te = te["y_H"].to_numpy()

        spw = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))

        # 1. Random Forest
        rf = RandomForestClassifier(n_estimators=100, max_depth=8, class_weight="balanced", random_state=42, n_jobs=-1)
        rf.fit(X_tr, y_tr)
        results.append({"horizon_s": H, "model": "RandomForest", "scope": "all_test_exps", **eval_bin(y_te, rf.predict_proba(X_te)[:, 1])})

        # 2. XGBoost
        xgb_c = xgb.XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.08, scale_pos_weight=spw, random_state=42, n_jobs=-1, eval_metric="logloss")
        xgb_c.fit(X_tr, y_tr)
        xgb_p = xgb_c.predict_proba(X_te)[:, 1]
        results.append({"horizon_s": H, "model": "XGBoost", "scope": "all_test_exps", **eval_bin(y_te, xgb_p)})
        for eid in sorted(test_exps):
            m_e = te["experiment_id"] == eid
            results.append({"horizon_s": H, "model": "XGBoost", "scope": eid, **eval_bin(y_te[m_e], xgb_p[m_e])})

        # 3. Sequence Models (GRU, LSTM, Temporal 1D-CNN) on 10s causal windows
        def make_seq(df_s, seq_len=10):
            Xs, ys = [], []
            for _, g in df_s.groupby("experiment_id", sort=False):
                arr = sc.transform(imp.transform(g[feats]))
                lbl = g["y_H"].to_numpy()
                for i in range(seq_len - 1, len(arr)):
                    Xs.append(arr[i - seq_len + 1:i + 1])
                    ys.append(lbl[i])
            return np.array(Xs, dtype=np.float32), np.array(ys, dtype=np.int64)

        X_sq_tr, y_sq_tr = make_seq(tr, 10)
        X_sq_te, y_sq_te = make_seq(te, 10)

        class SeqNet(nn.Module):
            def __init__(self, kind="GRU"):
                super().__init__()
                self.kind = kind
                if kind == "GRU":
                    self.rnn = nn.GRU(len(feats), 24, batch_first=True)
                elif kind == "LSTM":
                    self.rnn = nn.LSTM(len(feats), 24, batch_first=True)
                else:
                    self.conv = nn.Sequential(nn.Conv1d(len(feats), 24, kernel_size=3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool1d(1))
                self.fc = nn.Linear(24, 1)
            def forward(self, x):
                if self.kind in {"GRU", "LSTM"}:
                    _, h = self.rnn(x)
                    h = h[0] if self.kind == "LSTM" else h
                    return self.fc(h[-1]).squeeze(-1)
                z = self.conv(x.transpose(1, 2)).squeeze(-1)
                return self.fc(z).squeeze(-1)

        for kind in ["GRU", "LSTM", "Temporal_1DCNN"]:
            torch.manual_seed(42)
            net = SeqNet(kind)
            opt = torch.optim.Adam(net.parameters(), lr=1e-3)
            loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([spw]))
            dl = DataLoader(TensorDataset(torch.from_numpy(X_sq_tr), torch.from_numpy(y_sq_tr.astype(np.float32))), batch_size=128, shuffle=True)
            net.train()
            for _ in range(8):
                for bx, by in dl:
                    opt.zero_grad()
                    loss_fn(net(bx), by).backward()
                    opt.step()
            net.eval()
            with torch.no_grad():
                p_sq = torch.sigmoid(net(torch.from_numpy(X_sq_te))).numpy()
            results.append({"horizon_s": H, "model": kind, "scope": "all_test_exps", **eval_bin(y_sq_te, p_sq)})

    df_res = pd.DataFrame(results)
    df_res.to_csv(ANALYSIS_DIR / "phase6_cam13_horizon_baselines.csv", index=False)
    return df_res


def run_cam15_multimodal_fusion():
    """
    Phase 7: Genuine wall-clock synchronized Multimodal Late-Fusion on CAM15.
    Train on CAM15_Test1_Air (first 1200s) -> Evaluate on CAM15_Test2_Oil (first 1200s).
    Target: Elevated thermal risk (temperature_c >= 40 C or dT_dt >= 0.3 C/s).
    """
    p15 = CAM_RAW / "CAM15_mendeley_liion_thermal_prop/videos"
    print("Extracting 1 Hz Fluke thermal-overlay features from CAM15 Video 2 & Video 4...")
    v2 = extract_cam15_video_features(p15 / "Video 2.mp4", "CAM15_Test1_Air", offset_s=188.9, max_sec=1200)
    v4 = extract_cam15_video_features(p15 / "Video 4.mp4", "CAM15_Test2_Oil", offset_s=53.6, max_sec=1200)
    vis_df = pd.concat([v2, v4], ignore_index=True)

    c15 = master[master["dataset_id"] == "CAM15_mendeley_liion_thermal_prop"].copy()
    c15["sensor_t_round"] = c15["sensor_timestamp_s"].round().astype(int)
    vis_df["sensor_t_round"] = vis_df["sensor_timestamp_s"].round().astype(int)
    merged = pd.merge(c15, vis_df.drop(columns=["sensor_timestamp_s"]), on=["experiment_id", "sensor_t_round"], how="inner")
    merged["y_risk"] = ((merged["temperature_c"] >= 40.0) | (merged["dT_dt"] >= 0.3)).astype(int)

    tr = merged[merged["experiment_id"] == "CAM15_Test1_Air"].copy()
    te = merged[merged["experiment_id"] == "CAM15_Test2_Oil"].copy()

    vis_feats = ["vis_hot_frac", "vis_very_hot_frac", "vis_red_mean", "vis_motion_diff"]
    sen_feats = ["temperature_c", "dT_dt", "d2T_dt2", "spatial_delta_center_outer_c"]

    def fit_prob(f_list):
        imp = SimpleImputer(strategy="median")
        X_tr = imp.fit_transform(tr[f_list])
        X_te = imp.transform(te[f_list])
        clf = xgb.XGBClassifier(n_estimators=80, max_depth=4, learning_rate=0.1, random_state=42, eval_metric="logloss")
        clf.fit(X_tr, tr["y_risk"].to_numpy())
        return clf.predict_proba(X_te)[:, 1]

    p_vis = fit_prob(vis_feats)
    p_sen = fit_prob(sen_feats)
    p_late = 0.4 * p_vis + 0.6 * p_sen
    y_te = te["y_risk"].to_numpy()

    fusion_rows = [
        {"modality": "Thermal_Overlay_Video_Only", **eval_bin(y_te, p_vis)},
        {"modality": "Thermocouple_Sensor_Only", **eval_bin(y_te, p_sen)},
        {"modality": "Late_Fusion_Overlay_plus_Sensor", **eval_bin(y_te, p_late)},
    ]
    pd.DataFrame(fusion_rows).to_csv(ANALYSIS_DIR / "phase7_cam15_multimodal_fusion.csv", index=False)
    merged_te = te.copy()
    merged_te["p_vis"] = p_vis
    merged_te["p_sen"] = p_sen
    merged_te["p_late"] = p_late
    return pd.DataFrame(fusion_rows), merged_te, vis_df


def make_plots(df_res: pd.DataFrame, merged_te: pd.DataFrame):
    # 1. CAM13 Battery Profiles
    c13 = master[master["dataset_id"] == "CAM13_nist_battery_thermal_runaway"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for eid, g in c13.groupby("experiment_id"):
        g_s = g[g["sensor_timestamp_s"] <= 1200]
        axes[0].plot(g_s["sensor_timestamp_s"], g_s["hrr_kw"], label=eid.split("_", 1)[1])
        axes[1].plot(g_s["sensor_timestamp_s"], g_s["co_ppm"], label=eid.split("_", 1)[1])
    for ax, yl, t in [(axes[0], "HRR (kW)", "CAM13 Battery Heat Release Rate"), (axes[1], "CO (ppm)", "CAM13 Battery CO Yield")]:
        ax.axvline(0, color="black", linestyle="--", label="t=0 Trigger")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel(yl)
        ax.set_title(t)
        ax.legend(fontsize=8)
    fig.suptitle("CAM13 NIST Battery Thermal Runaway: Temporal Profiles (6 Experiments)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(VIS_DIR / "01_cam13_battery_temporal_profiles.png", dpi=150)
    plt.close(fig)

    # 2. CAM14 Combustion Profiles
    c14 = master[master["dataset_id"] == "CAM14_nist_transient_combustion_tcc"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for eid, g in c14.groupby("experiment_id"):
        g_s = g[g["sensor_timestamp_s"] <= 1500]
        axes[0].plot(g_s["sensor_timestamp_s"], g_s["hrr_kw"], label=g_s["material"].iloc[0])
        axes[1].plot(g_s["sensor_timestamp_s"], g_s["co_ppm"], label=g_s["material"].iloc[0])
    for ax, yl, t in [(axes[0], "HRR (kW)", "CAM14 Combustibles HRR"), (axes[1], "CO (ppm)", "CAM14 Combustibles CO")]:
        ax.axvline(0, color="black", linestyle="--", label="t=0 Ignition")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel(yl)
        ax.set_title(t)
        ax.legend(fontsize=8)
    fig.suptitle("CAM14 NIST Transient Combustion: Material-Specific Fire Development", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(VIS_DIR / "02_cam14_combustion_temporal_profiles.png", dpi=150)
    plt.close(fig)

    # 3. CAM15 Cell Propagation & dT/dt
    c15 = master[master["dataset_id"] == "CAM15_mendeley_liion_thermal_prop"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for col_idx, eid in enumerate(["CAM15_Test1_Air", "CAM15_Test2_Oil"]):
        g = c15[(c15["experiment_id"] == eid) & (c15["sensor_timestamp_s"] <= 600)]
        for c, lbl in [("t_cell2_c", "Cell #2"), ("t_cell3_c", "Cell #3"), ("t_cell4_c", "Cell #4"), ("t_center_cell_c", "Center Cell")]:
            axes[0, col_idx].plot(g["sensor_timestamp_s"], g[c], label=lbl)
        axes[0, col_idx].set_title(f"{eid}: Cell-to-Cell Propagation (0-600s)")
        axes[0, col_idx].set_ylabel("Temperature (C)")
        axes[0, col_idx].legend(fontsize=8)
        axes[1, col_idx].plot(g["sensor_timestamp_s"], g["dT_dt"], color="#d62728", label="dT/dt (C/s)")
        axes[1, col_idx].set_title(f"{eid}: Causal Heating Rate dT/dt")
        axes[1, col_idx].set_xlabel("Time (s)")
        axes[1, col_idx].set_ylabel("dT/dt (C/s)")
    fig.suptitle("CAM15 Li-ion Thermal Propagation: Air vs Insulating Oil", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(VIS_DIR / "03_cam15_thermal_propagation_and_dTdt.png", dpi=150)
    plt.close(fig)

    # 4. CAM15 Multimodal Sync & Prediction Timeline
    fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
    ax2 = axes[0].twinx()
    axes[0].plot(merged_te["sensor_timestamp_s"], merged_te["temperature_c"], color="#d62728", label="Thermocouple Max T (C)")
    ax2.plot(merged_te["sensor_timestamp_s"], merged_te["vis_hot_frac"], color="#1f77b4", alpha=0.75, label="Fluke Video Hot Pixel Frac")
    axes[0].set_title("CAM15 Test2 (Oil): Wall-Clock Synchronized Thermocouple vs Fluke Video Overlay")
    axes[0].set_ylabel("Temp (C)", color="#d62728")
    ax2.set_ylabel("Hot Pixel Fraction", color="#1f77b4")
    axes[1].plot(merged_te["sensor_timestamp_s"], merged_te["y_risk"], color="black", linestyle="--", label="True Thermal Risk (>=40C)")
    axes[1].plot(merged_te["sensor_timestamp_s"], merged_te["p_vis"], alpha=0.6, label="Video-Only Prob")
    axes[1].plot(merged_te["sensor_timestamp_s"], merged_te["p_sen"], alpha=0.6, label="Sensor-Only Prob")
    axes[1].plot(merged_te["sensor_timestamp_s"], merged_te["p_late"], color="#2ca02c", linewidth=1.8, label="Late-Fusion Prob")
    axes[1].set_xlabel("Synchronized Sensor Time (s)")
    axes[1].set_ylabel("Predicted Risk Prob")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "04_cam15_multimodal_sync_and_fusion.png", dpi=150)
    plt.close(fig)

    # 5. Horizon Evaluation Summary
    sub_r = df_res[df_res["scope"] == "all_test_exps"]
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=sub_r, x="horizon_s", y="pr_auc", hue="model", ax=ax)
    ax.set_title("CAM13 Pre-5kW Onset Prediction Across Horizons (5s, 15s, 30s, 60s)")
    ax.set_xlabel("Prediction Horizon Before HRR > 5 kW (s)")
    ax.set_ylabel("PR-AUC (Unseen Test Experiments)")
    fig.tight_layout()
    fig.savefig(VIS_DIR / "05_horizon_evaluation_summary.png", dpi=150)
    plt.close(fig)


def main():
    print("Running Phase 6 CAM13 horizon baselines...")
    df_res = run_cam13_horizon_baselines()
    print("Running Phase 7 CAM15 multimodal fusion...")
    fus_df, merged_te, _ = run_cam15_multimodal_fusion()
    print("Fusion results:\n", fus_df.to_string(index=False))
    print("Generating Phase 8 temporal visualisations...")
    make_plots(df_res, merged_te)
    print("All Phase 6, 7, 8 experiments and plots complete!")


if __name__ == "__main__":
    main()
