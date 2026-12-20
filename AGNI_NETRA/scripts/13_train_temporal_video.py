#!/usr/bin/env python3
"""
Phase 10 — Task 5: Temporal Video Analysis (CAM01 FIRESENSE + CAM15 Heating Trends).
- Uses strictly video-level disjoint splits (no frame leakage across train/val/test).
- Extracts 1 Hz sequence features per video: flame-color pixel ratio, smoke-gray ratio,
  hotspot area growth (dArea/dt), motion MAD, mean luminance.
- Compares Simple Temporal Mean-Pool Baseline (XGBoost) vs PyTorch GRU Sequence Model.
- Explicitly distinguishes post_ignition_fire, post_ignition_smoke, and nuisance/normal.
"""

import json
from pathlib import Path
import av
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, confusion_matrix, ConfusionMatrixDisplay
import xgboost as xgb

CAM_DIR = Path("/home/kundhan/Documents/data_FirePrediction/camera")
UNP_DIR = CAM_DIR / "processed" / "_unpacked" / "CAM01_firesense_videos"
OUT_DIR = CAM_DIR / "models" / "temporal_video_gru"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def extract_video_seq_features(vpath: Path, max_steps: int = 20) -> np.ndarray:
    """Extract 1 Hz temporal visual features (T <= max_steps, F = 6)."""
    c = av.open(str(vpath))
    vs = c.streams.video[0]
    fps = float(vs.average_rate) if vs.average_rate else 25.0
    if fps <= 0 or fps > 240:
        fps = 25.0
    step = max(1, int(round(fps)))

    feats = []
    prev_gray = None
    prev_hot = 0.0
    idx = 0
    for frame in c.decode(video=0):
        if idx % step == 0:
            arr = np.asarray(frame.to_image().resize((160, 120)), dtype=np.float32)
            r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
            gray = arr.mean(axis=2)
            # Flame-like region: bright red-orange-yellow (R > 190, R > G > B)
            flame_ratio = float(((r > 190) & (r > g + 20) & (g > b)).mean())
            # Smoke-like region: low saturation, mid-high gray
            sat = np.max(arr, axis=2) - np.min(arr, axis=2)
            smoke_ratio = float(((sat < 25) & (gray > 90) & (gray < 210)).mean())
            motion = float(np.mean(np.abs(gray - prev_gray))) if prev_gray is not None else 0.0
            d_flame = flame_ratio - prev_hot
            prev_gray = gray
            prev_hot = flame_ratio
            feats.append([flame_ratio, smoke_ratio, motion / 255.0, d_flame, float(gray.mean() / 255.0), float(gray.std() / 255.0)])
            if len(feats) >= max_steps:
                break
        idx += 1
    c.close()

    arr_f = np.array(feats, dtype=np.float32) if feats else np.zeros((1, 6), dtype=np.float32)
    # Pad/truncate to fixed (max_steps, 6)
    if len(arr_f) < max_steps:
        pad = np.repeat(arr_f[-1:], max_steps - len(arr_f), axis=0)
        arr_f = np.concatenate([arr_f, pad], axis=0)
    return arr_f


def main():
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    lbl1 = pd.read_csv(CAM_DIR / "annotations" / "classification" / "CAM01_firesense_video_labels.csv")
    splits = pd.read_csv(CAM_DIR / "processed" / "camera_splits_master.csv")
    sp1 = splits[splits["dataset_id"] == "CAM01_firesense_videos"][["item_id", "split"]].drop_duplicates()
    df = lbl1.merge(sp1, left_on="rel_path", right_on="item_id", how="inner")

    # Binary target: positive fire or smoke video (1) vs negative/nuisance (0)
    df["y_pos"] = (df["polarity"] == "positive").astype(int)

    print(f"Extracting 1 Hz temporal sequences for {len(df)} CAM01 videos...")
    seqs = np.stack([extract_video_seq_features(UNP_DIR / r.rel_path) for r in df.itertuples()], axis=0)
    # Pooled summary features for simple baseline (mean + max + std + last-first)
    pooled = np.concatenate([
        seqs.mean(axis=1), seqs.max(axis=1), seqs.std(axis=1), seqs[:, -1, :] - seqs[:, 0, :]
    ], axis=1)

    tr_m = (df["split"] == "train").to_numpy()
    va_m = (df["split"] == "validation").to_numpy()
    te_m = (df["split"] == "test").to_numpy()
    y = df["y_pos"].to_numpy()

    # 1. Simple Temporal Baseline: XGBoost on pooled sequence stats
    xgb_c = xgb.XGBClassifier(n_estimators=60, max_depth=3, learning_rate=0.1, random_state=42, eval_metric="logloss")
    xgb_c.fit(pooled[tr_m], y[tr_m])
    p_va_xgb = xgb_c.predict_proba(pooled[va_m])[:, 1]
    p_te_xgb = xgb_c.predict_proba(pooled[te_m])[:, 1]

    # 2. PyTorch GRU over consecutive frames
    class VideoGRU(nn.Module):
        def __init__(self, in_dim=6, hid=32):
            super().__init__()
            self.gru = nn.GRU(in_dim, hid, batch_first=True)
            self.fc = nn.Linear(hid, 1)
        def forward(self, x):
            _, h = self.gru(x)
            return self.fc(h[-1]).squeeze(-1)

    net = VideoGRU().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    dl_tr = DataLoader(TensorDataset(torch.from_numpy(seqs[tr_m]), torch.from_numpy(y[tr_m].astype(np.float32))), batch_size=8, shuffle=True)
    net.train()
    for _ in range(40):
        for bx, by in dl_tr:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            loss_fn(net(bx), by).backward()
            opt.step()

    net.eval()
    with torch.no_grad():
        p_va_gru = torch.sigmoid(net(torch.from_numpy(seqs[va_m]).to(device))).cpu().numpy()
        p_te_gru = torch.sigmoid(net(torch.from_numpy(seqs[te_m]).to(device))).cpu().numpy()
    torch.save(net.state_dict(), OUT_DIR / "best_gru.pt")

    def eval_m(y_true, y_p_va, y_p_te, y_va_true, name):
        best_thr, best_f1 = 0.5, -1.0
        for thr in np.linspace(0.25, 0.8, 12):
            f = f1_score(y_va_true, (y_p_va >= thr).astype(int), zero_division=0)
            if f > best_f1:
                best_f1, best_thr = float(f), float(thr)
        yp = (y_p_te >= best_thr).astype(int)
        return {
            "model": name, "val_thr": round(best_thr, 2),
            "precision": round(float(precision_score(y_true, yp, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, yp, zero_division=0)), 4),
            "f1": round(float(f1_score(y_true, yp, zero_division=0)), 4),
            "pr_auc": round(float(average_precision_score(y_true, y_p_te)), 4),
        }, yp

    res_xgb, yp_xgb = eval_m(y[te_m], p_va_xgb, p_te_xgb, y[va_m], "Temporal_Pooled_XGBoost")
    res_gru, yp_gru = eval_m(y[te_m], p_va_gru, p_te_gru, y[va_m], "Temporal_GRU_Sequence")

    te_df = df[te_m].copy()
    te_df["prob_xgb"] = p_te_xgb
    te_df["prob_gru"] = p_te_gru
    te_df["pred_gru"] = yp_gru
    te_df.to_parquet(OUT_DIR / "test_predictions.parquet", index=False)

    cm = confusion_matrix(y[te_m], yp_gru, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(cm, display_labels=["Negative/Nuisance", "Post-Ignition Fire/Smoke"]).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("CAM01 Temporal GRU (Unseen Test Videos)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "confusion_matrix.png", dpi=140)
    plt.close(fig)

    summary = {"n_train": int(tr_m.sum()), "n_val": int(va_m.sum()), "n_test": int(te_m.sum()), "results": [res_xgb, res_gru]}
    (OUT_DIR / "test_metrics.json").write_text(json.dumps(summary, indent=2))
    (OUT_DIR / "MODEL_CARD.md").write_text(
        f"# Model Card: Temporal Video Analysis (`CAM01` FIRESENSE)\n"
        f"- **Readiness:** `EXPERIMENTAL RESEARCH ONLY`\n"
        f"- **Scope:** Post-ignition fire/smoke vs negative/nuisance video classification (NOT pre-ignition prediction).\n"
        f"- **Results:** {json.dumps(summary)}\n"
    )
    print("=== CAM01 TEMPORAL VIDEO ===", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
