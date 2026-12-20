#!/usr/bin/env python3
"""
Phase 10 — Task 4: Thermal Anomaly Detection Research Model (CAM04 FLIR Motor Thermal).
- Uses strictly separated thermal data (camera/thermal/) and contiguous condition splits.
- Trains ResNet18 binary thermal anomaly classifier (normal vs thermal_fault_bearing).
- Explicitly documents that CAM04 uses colorized FLIR JPEGs (no calibrated radiometric regression).
"""

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from sklearn.metrics import (
    average_precision_score, confusion_matrix, ConfusionMatrixDisplay,
    f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score
)

CAM_DIR = Path("/home/kundhan/Documents/data_FirePrediction/camera")
OUT_DIR = CAM_DIR / "models" / "thermal_anomaly_resnet18"
OUT_DIR.mkdir(parents=True, exist_ok=True)


class ThermalDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tfm):
        self.df = df.reset_index(drop=True)
        self.tfm = tfm

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        r = self.df.iloc[idx]
        img = Image.open(CAM_DIR / r["rel_path"]).convert("RGB")
        y = 1.0 if r["suraksha_thermal_class"] == "thermal_fault_bearing" else 0.0
        return self.tfm(img), torch.tensor(y, dtype=torch.float32)


def main():
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    lbls = pd.read_csv(CAM_DIR / "thermal" / "annotations" / "CAM04_motor_thermal_labels.csv")
    splits = pd.read_csv(CAM_DIR / "processed" / "camera_splits_master.csv")
    s4 = splits[splits["dataset_id"] == "CAM04_motor_thermal_images"][["item_id", "split"]].rename(columns={"item_id": "filename"})
    df = lbls.merge(s4, on="filename", how="inner")

    tfm_tr = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    tfm_ev = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    tr_df = df[df["split"] == "train"]
    va_df = df[df["split"] == "validation"]
    te_df = df[df["split"] == "test"]

    dl_tr = DataLoader(ThermalDataset(tr_df, tfm_tr), batch_size=32, shuffle=True)
    dl_va = DataLoader(ThermalDataset(va_df, tfm_ev), batch_size=32, shuffle=False)
    dl_te = DataLoader(ThermalDataset(te_df, tfm_ev), batch_size=32, shuffle=False)

    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 1)
    model = model.to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()

    best_va_loss = 999.0
    for epoch in range(8):
        model.train()
        for bx, by in dl_tr:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            loss = loss_fn(model(bx).squeeze(-1), by)
            loss.backward()
            opt.step()

        model.eval()
        va_loss = 0.0
        with torch.no_grad():
            for bx, by in dl_va:
                bx, by = bx.to(device), by.to(device)
                va_loss += float(loss_fn(model(bx).squeeze(-1), by)) * len(by)
        va_loss /= max(len(va_df), 1)
        if va_loss < best_va_loss:
            best_va_loss = va_loss
            torch.save(model.state_dict(), OUT_DIR / "best_model.pt")

    model.load_state_dict(torch.load(OUT_DIR / "best_model.pt", map_location=device))
    model.eval()

    def predict_dl(dl):
        ys, ps = [], []
        with torch.no_grad():
            for bx, by in dl:
                p = torch.sigmoid(model(bx.to(device)).squeeze(-1)).cpu().numpy()
                ps.extend(p.tolist())
                ys.extend(by.numpy().tolist())
        return np.array(ys, dtype=int), np.array(ps, dtype=float)

    y_va, p_va = predict_dl(dl_va)
    y_te, p_te = predict_dl(dl_te)

    # Tune threshold on validation
    best_thr, best_f1 = 0.5, -1.0
    for thr in np.linspace(0.2, 0.85, 27):
        f = f1_score(y_va, (p_va >= thr).astype(int), zero_division=0)
        if f > best_f1:
            best_f1, best_thr = float(f), float(thr)

    y_pred = (p_te >= best_thr).astype(int)
    pr_auc = float(average_precision_score(y_te, p_te))
    roc_auc = float(roc_auc_score(y_te, p_te))

    pd.DataFrame({
        "filename": te_df["filename"].values,
        "condition_code": te_df["condition_code"].values,
        "y_true": y_te, "y_prob": p_te, "y_pred": y_pred,
    }).to_parquet(OUT_DIR / "test_predictions.parquet", index=False)

    cm = confusion_matrix(y_te, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(cm, display_labels=["Normal", "Thermal Fault"]).plot(ax=ax, cmap="Oranges", colorbar=False)
    ax.set_title("CAM04 Thermal Anomaly Confusion Matrix")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "confusion_matrix.png", dpi=140)
    plt.close(fig)

    prec_c, rec_c, _ = precision_recall_curve(y_te, p_te)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(rec_c, prec_c, label=f"PR-AUC = {pr_auc:.4f}", color="#d62728")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("CAM04 Thermal Anomaly PR Curve"); ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "pr_curve.png", dpi=140)
    plt.close(fig)

    metrics = {
        "model_name": "thermal_anomaly_resnet18",
        "dataset": "CAM04_motor_thermal_images",
        "n_train": len(tr_df), "n_val": len(va_df), "n_test": len(te_df),
        "val_tuned_threshold": round(best_thr, 3),
        "test_precision": round(float(precision_score(y_te, y_pred, zero_division=0)), 4),
        "test_recall": round(float(recall_score(y_te, y_pred, zero_division=0)), 4),
        "test_f1": round(float(f1_score(y_te, y_pred, zero_division=0)), 4),
        "test_pr_auc": round(pr_auc, 4),
        "test_roc_auc": round(roc_auc, 4),
    }
    (OUT_DIR / "test_metrics.json").write_text(json.dumps(metrics, indent=2))
    (OUT_DIR / "MODEL_CARD.md").write_text(
        f"# Model Card: Thermal Anomaly ResNet18 (`CAM04`)\n- **Readiness:** `EXPERIMENTAL RESEARCH PROTOTYPE`\n"
        f"- **Calibration Note:** Trained on colorized FLIR C5 JPEGs; does NOT perform calibrated radiometric °C regression.\n"
        f"- **Test Metrics:** {json.dumps(metrics)}\n"
    )
    print("=== CAM04 THERMAL TEST ===", json.dumps(metrics))


if __name__ == "__main__":
    main()
