#!/usr/bin/env python3
"""
Task 7: Pre-Training Baseline Experiments (Preliminary Readiness Verification Only).
Models tested:
- Isolation Forest (unsupervised anomaly detection)
- Random Forest (tabular classification)
- XGBoost (tabular risk/fire classification)
- PyTorch GRU (time-series sequence baseline)

All splits are strictly experiment/session-disjoint (no random row shuffling).
Metrics: Precision, Recall, F1, PR-AUC, FPR, and False Alarms/Hour (where measurable).
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import precision_score, recall_score, f1_score, average_precision_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

BASE_DIR = Path("/home/kundhan/Documents/data_FirePrediction")
SPLIT_DIR = BASE_DIR / "processed" / "train_test_splits"
CLEAN_DIR = BASE_DIR / "processed" / "cleaned"
ANALYSIS_DIR = BASE_DIR / "analysis"

RESULTS = []


def eval_metrics(y_true, y_pred, y_prob, model_name: str, task_name: str, eval_scope: str, hours_duration: float | None = None):
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    pr_auc = average_precision_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else np.nan
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fa_per_hr = (fp / hours_duration) if (hours_duration and hours_duration > 0) else None
    row = {
        "task": task_name,
        "model": model_name,
        "eval_scope": eval_scope,
        "n_samples": int(len(y_true)),
        "pos_samples": int(np.sum(y_true == 1)),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1": round(float(f1), 4),
        "pr_auc": round(float(pr_auc), 4) if pd.notna(pr_auc) else None,
        "fpr": round(float(fpr), 4),
        "false_positives": int(fp),
        "false_alarms_per_hour": round(float(fa_per_hr), 2) if fa_per_hr is not None else None,
    }
    RESULTS.append(row)
    print(f"  [{model_name}] {task_name} ({eval_scope}): P={row['precision']} R={row['recall']} F1={row['f1']} PR-AUC={row['pr_auc']} FPR={row['fpr']} FA/hr={row['false_alarms_per_hour']}")


def run_if_skab():
    df = pd.read_parquet(SPLIT_DIR / "DS14_skab_industrial_anomaly_splits.parquet")
    feats = ["temperature", "current", "voltage", "power", "vibration", "pressure"]
    tr = df[(df["ml_split"] == "train") & (df["anomaly_label"] == 0)]
    te = df[df["ml_split"] == "test"]
    imp = SimpleImputer(strategy="median")
    sc = StandardScaler()
    X_tr = sc.fit_transform(imp.fit_transform(tr[feats]))
    X_te = sc.transform(imp.transform(te[feats]))
    y_te = te["anomaly_label"].astype(int).to_numpy()

    clf = IsolationForest(n_estimators=100, contamination=0.05, random_state=42, n_jobs=-1)
    clf.fit(X_tr)
    pred = (clf.predict(X_te) == -1).astype(int)
    score = -clf.decision_function(X_te)
    # 1 Hz sampling -> hours = len(te)/3600
    eval_metrics(y_te, pred, score, "IsolationForest", "DS14_SKAB_Equipment_Anomaly", "unseen_test_exps", hours_duration=len(te) / 3600.0)


def run_ds01_and_cross_ds02():
    df1 = pd.read_parquet(SPLIT_DIR / "DS01_industrial_hall_fire_splits.parquet")
    df2 = pd.read_parquet(CLEAN_DIR / "DS02_en54_distributed_fire.parquet")
    feats = ["temperature", "humidity", "co", "co2", "hydrogen", "voc", "pm1", "pm25", "pm10"]

    tr = df1[df1["ml_split"] == "train"]
    te = df1[df1["ml_split"] == "test"]
    imp = SimpleImputer(strategy="median")
    X_tr = imp.fit_transform(tr[feats])
    y_tr = tr["fire_label"].astype(int).to_numpy()
    X_te = imp.transform(te[feats])
    y_te = te["fire_label"].astype(int).to_numpy()
    X_d2 = imp.transform(df2[feats])
    y_d2 = df2["fire_label"].astype(int).to_numpy()

    # Isolation Forest on DS01 normal background -> evaluate on unseen DS02
    tr_norm = tr[tr["event_type"] == "normal"]
    sc = StandardScaler()
    X_tr_norm = sc.fit_transform(imp.transform(tr_norm[feats]))
    clf_if = IsolationForest(n_estimators=100, contamination=0.02, random_state=42, n_jobs=-1)
    clf_if.fit(X_tr_norm)
    pred_if = (clf_if.predict(sc.transform(X_d2)) == -1).astype(int)
    score_if = -clf_if.decision_function(sc.transform(X_d2))
    y_d2_anom = df2["anomaly_label"].astype(int).to_numpy()
    eval_metrics(y_d2_anom, pred_if, score_if, "IsolationForest", "DS01->DS02_CrossFacility_Anomaly", "unseen_facility_DS02")

    # Random Forest
    rf = RandomForestClassifier(n_estimators=100, max_depth=12, class_weight="balanced", random_state=42, n_jobs=-1)
    rf.fit(X_tr, y_tr)
    eval_metrics(y_te, rf.predict(X_te), rf.predict_proba(X_te)[:, 1], "RandomForest", "DS01_Fire_vs_Nuisance", "unseen_test_exps")
    eval_metrics(y_d2, rf.predict(X_d2), rf.predict_proba(X_d2)[:, 1], "RandomForest", "DS01->DS02_Fire_Transfer", "unseen_facility_DS02")

    # XGBoost
    spw = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
    xgb_clf = xgb.XGBClassifier(n_estimators=120, max_depth=6, learning_rate=0.1, scale_pos_weight=spw, random_state=42, n_jobs=-1, eval_metric="logloss")
    xgb_clf.fit(X_tr, y_tr)
    eval_metrics(y_te, xgb_clf.predict(X_te), xgb_clf.predict_proba(X_te)[:, 1], "XGBoost", "DS01_Fire_vs_Nuisance", "unseen_test_exps")
    eval_metrics(y_d2, xgb_clf.predict(X_d2), xgb_clf.predict_proba(X_d2)[:, 1], "XGBoost", "DS01->DS02_Fire_Transfer", "unseen_facility_DS02")


def run_ds05_tab_and_gru():
    df5 = pd.read_parquet(SPLIT_DIR / "DS05_en5420_chemical_fire_nuisance_splits.parquet")
    feats = ["co", "co2", "voc"]
    # Subsample stride 5 for fast baseline while preserving chronological order per experiment
    tr = df5[df5["ml_split"] == "train"].iloc[::5]
    te = df5[df5["ml_split"] == "test"].iloc[::5]

    imp = SimpleImputer(strategy="median")
    sc = StandardScaler()
    X_tr = sc.fit_transform(imp.fit_transform(tr[feats]))
    y_tr = tr["fire_label"].astype(int).to_numpy()
    X_te = sc.transform(imp.transform(te[feats]))
    y_te = te["fire_label"].astype(int).to_numpy()

    # XGBoost
    xgb_clf = xgb.XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42, n_jobs=-1, eval_metric="logloss")
    xgb_clf.fit(X_tr, y_tr)
    eval_metrics(y_te, xgb_clf.predict(X_te), xgb_clf.predict_proba(X_te)[:, 1], "XGBoost", "DS05_Chemical_Fire_vs_Nuisance", "unseen_test_exps", hours_duration=len(te) * 5 / 3600.0)

    # PyTorch GRU on 10-step windows per experiment
    def build_windows(sub_df, seq_len=10):
        Xs, ys = [], []
        for _, g in sub_df.groupby("experiment_id", sort=False):
            arr = sc.transform(imp.transform(g[feats]))
            lbl = g["fire_label"].astype(int).to_numpy()
            for i in range(0, len(arr) - seq_len, seq_len):
                Xs.append(arr[i:i + seq_len])
                ys.append(lbl[i + seq_len - 1])
        return np.array(Xs, dtype=np.float32), np.array(ys, dtype=np.int64)

    X_seq_tr, y_seq_tr = build_windows(tr, 10)
    X_seq_te, y_seq_te = build_windows(te, 10)

    class SimpleGRU(nn.Module):
        def __init__(self, in_dim=3, hid=32):
            super().__init__()
            self.gru = nn.GRU(in_dim, hid, batch_first=True)
            self.fc = nn.Linear(hid, 1)
        def forward(self, x):
            _, h = self.gru(x)
            return self.fc(h[-1]).squeeze(-1)

    torch.manual_seed(42)
    model = SimpleGRU()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    dl = DataLoader(TensorDataset(torch.from_numpy(X_seq_tr), torch.from_numpy(y_seq_tr.astype(np.float32))), batch_size=256, shuffle=True)
    model.train()
    for _ in range(5):
        for bx, by in dl:
            opt.zero_grad()
            loss = loss_fn(model(bx), by)
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(torch.from_numpy(X_seq_te))).numpy()
    preds = (probs >= 0.5).astype(int)
    eval_metrics(y_seq_te, preds, probs, "PyTorch_GRU", "DS05_Chemical_Fire_vs_Nuisance_Seq", "unseen_test_windows", hours_duration=len(y_seq_te) * 50 / 3600.0)


def run_ds15_electrical_faults():
    df15 = pd.read_parquet(SPLIT_DIR / "DS15_pmsm_inverter_fault_splits.parquet")
    feats = ["temperature", "current", "voltage", "power"]
    tr = df15[df15["ml_split"] == "train"]
    te = df15[df15["ml_split"] == "test"]
    imp = SimpleImputer(strategy="median")
    X_tr = imp.fit_transform(tr[feats])
    y_tr = tr["equipment_fault_label"].astype(int).to_numpy()
    X_te = imp.transform(te[feats])
    y_te = te["equipment_fault_label"].astype(int).to_numpy()

    rf = RandomForestClassifier(n_estimators=100, max_depth=10, class_weight="balanced", random_state=42, n_jobs=-1)
    rf.fit(X_tr, y_tr)
    eval_metrics(y_te, rf.predict(X_te), rf.predict_proba(X_te)[:, 1], "RandomForest", "DS15_PMSM_Electrical_Fault", "unseen_test_faults", hours_duration=len(te) / 36000.0)


def main():
    print("Running Task 7 Baseline Experiments...")
    run_if_skab()
    run_ds01_and_cross_ds02()
    run_ds05_tab_and_gru()
    run_ds15_electrical_faults()
    out = ANALYSIS_DIR / "task7_baseline_results.csv"
    pd.DataFrame(RESULTS).to_csv(out, index=False)
    print("Saved baseline results to", out)


if __name__ == "__main__":
    main()
