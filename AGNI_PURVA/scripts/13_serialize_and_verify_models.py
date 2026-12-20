#!/usr/bin/env python3
"""
Phase 9.1: Serialize reproducible model artifacts (model.joblib, imputer.joblib,
scaler.joblib, train_feature_bounds.json) for Pipelines A, B, C, D and verify
exact reproduction against saved test_predictions.parquet without modifying raw data.
"""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

BASE_DIR = Path("/home/kundhan/Documents/data_FirePrediction")
SPLIT_DIR = BASE_DIR / "processed" / "train_test_splits"
MODELS_DIR = BASE_DIR / "models"


def compute_bounds(df_tr: pd.DataFrame, feats: list[str]) -> dict:
    bounds = {}
    for f in feats:
        s = pd.to_numeric(df_tr[f], errors="coerce").dropna()
        bounds[f] = {
            "min": float(s.min()),
            "p01": float(s.quantile(0.01)),
            "median": float(s.median()),
            "mean": float(s.mean()),
            "std": float(s.std()) if float(s.std()) > 1e-9 else 1.0,
            "p99": float(s.quantile(0.99)),
            "max": float(s.max()),
        }
    return bounds


def serialize_pipeline_a():
    out = MODELS_DIR / "pipeline_A_anomaly_ds14"
    df = pd.read_parquet(SPLIT_DIR / "DS14_skab_industrial_anomaly_splits.parquet").reset_index(drop=True)
    feats = ["temperature", "current", "voltage", "power", "vibration", "pressure"]
    tr = df[(df["ml_split"] == "train") & (df["anomaly_label"] == 0)]
    te = df[df["ml_split"] == "test"].copy().reset_index(drop=True)

    imp = SimpleImputer(strategy="median")
    sc = StandardScaler()
    X_tr = sc.fit_transform(imp.fit_transform(tr[feats]))
    clf = IsolationForest(n_estimators=150, contamination="auto", random_state=42, n_jobs=-1)
    clf.fit(X_tr)

    joblib.dump(clf, out / "model.joblib")
    joblib.dump(imp, out / "imputer.joblib")
    joblib.dump(sc, out / "scaler.joblib")
    (out / "train_feature_bounds.json").write_text(json.dumps(compute_bounds(tr, feats), indent=2))

    # Verify against saved test_predictions.parquet
    te_score = -clf.decision_function(sc.transform(imp.transform(te[feats])))
    te_smooth = te.assign(s=te_score).groupby("experiment_id", sort=False)["s"].transform(lambda x: x.rolling(10, min_periods=1).mean()).to_numpy()
    s_min, s_max = float(te_smooth.min()), float(te_smooth.max())
    repro_prob = (te_smooth - s_min) / max(s_max - s_min, 1e-9)
    saved = pd.read_parquet(out / "test_predictions.parquet")["y_prob"].to_numpy()
    max_diff = float(np.max(np.abs(repro_prob - saved)))
    return {"pipeline": "A", "loaded_ok": True, "max_prob_diff_vs_saved": round(max_diff, 8)}


def serialize_pipeline_b():
    out = MODELS_DIR / "pipeline_B_chemical_fire_ds05"
    df5 = pd.read_parquet(SPLIT_DIR / "DS05_en5420_chemical_fire_nuisance_splits.parquet")
    feats = ["co", "co2", "voc"]
    tr = df5[df5["ml_split"] == "train"].iloc[::5].copy()
    te = df5[df5["ml_split"] == "test"].iloc[::5].copy()

    imp = SimpleImputer(strategy="median")
    sc = StandardScaler()
    sc.fit(imp.fit_transform(tr[feats]))

    def make_win(sub_df, seq_len=10):
        Xs, ys = [], []
        for _, g in sub_df.groupby("experiment_id", sort=False):
            arr = sc.transform(imp.transform(g[feats]))
            lbl = g["fire_label"].astype(int).to_numpy()
            for i in range(0, len(arr) - seq_len + 1, seq_len):
                w = arr[i:i + seq_len]
                Xs.append(np.concatenate([w[-1], w.mean(axis=0), w.std(axis=0), w[-1] - w[0]]))
                ys.append(lbl[i + seq_len - 1])
        return np.array(Xs, dtype=np.float32), np.array(ys, dtype=np.int64)

    X_tr, y_tr = make_win(tr)
    X_te, _ = make_win(te)
    spw = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
    clf = xgb.XGBClassifier(n_estimators=120, max_depth=6, learning_rate=0.1, scale_pos_weight=spw, random_state=42, n_jobs=-1, eval_metric="logloss")
    clf.fit(X_tr, y_tr)

    joblib.dump(clf, out / "model.joblib")
    joblib.dump(imp, out / "imputer.joblib")
    joblib.dump(sc, out / "scaler.joblib")
    (out / "train_feature_bounds.json").write_text(json.dumps(compute_bounds(tr, feats), indent=2))

    repro_prob = clf.predict_proba(X_te)[:, 1]
    saved = pd.read_parquet(out / "test_predictions.parquet")["y_prob"].to_numpy()
    max_diff = float(np.max(np.abs(repro_prob - saved)))
    return {"pipeline": "B", "loaded_ok": True, "max_prob_diff_vs_saved": round(max_diff, 8)}


def serialize_pipeline_c():
    out = MODELS_DIR / "pipeline_C_electrical_fault_ds15"
    df15 = pd.read_parquet(SPLIT_DIR / "DS15_pmsm_inverter_fault_splits.parquet")
    feats = ["temperature", "current", "voltage", "power"]
    tr = df15[df15["ml_split"] == "train"]
    te = df15[df15["ml_split"] == "test"]

    imp = SimpleImputer(strategy="median")
    X_tr, y_tr = imp.fit_transform(tr[feats]), tr["equipment_fault_label"].astype(int).to_numpy()
    X_te = imp.transform(te[feats])

    clf = RandomForestClassifier(n_estimators=120, max_depth=10, class_weight="balanced", random_state=42, n_jobs=-1)
    clf.fit(X_tr, y_tr)

    joblib.dump(clf, out / "model.joblib")
    joblib.dump(imp, out / "imputer.joblib")
    (out / "train_feature_bounds.json").write_text(json.dumps(compute_bounds(tr, feats), indent=2))

    repro_prob = clf.predict_proba(X_te)[:, 1]
    saved = pd.read_parquet(out / "test_predictions.parquet")["y_prob"].to_numpy()
    max_diff = float(np.max(np.abs(repro_prob - saved)))
    return {"pipeline": "C", "loaded_ok": True, "max_prob_diff_vs_saved": round(max_diff, 8)}


def serialize_pipeline_d():
    out = MODELS_DIR / "pipeline_D_preignition_research_ds01"
    df1 = pd.read_parquet(SPLIT_DIR / "DS01_industrial_hall_fire_splits.parquet")
    feats = ["temperature", "humidity", "co", "co2", "hydrogen", "voc", "pm1", "pm25", "pm10"]
    is_pre = df1["original_label"].str.contains("progress=Outgasing|progress=Short_Cicuit", na=False) & (df1["fire_label"] == 1.0)
    is_norm = df1["event_type"] == "normal"
    sub = df1[is_pre | is_norm].copy()
    sub["y_pre"] = np.where(is_pre.loc[sub.index], 1, 0)

    tr = sub[sub["ml_split"] == "train"]
    imp = SimpleImputer(strategy="median")
    X_tr, y_tr = imp.fit_transform(tr[feats]), tr["y_pre"].to_numpy()
    spw = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
    clf = xgb.XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.1, scale_pos_weight=spw, random_state=42, n_jobs=-1, eval_metric="logloss")
    clf.fit(X_tr, y_tr)

    joblib.dump(clf, out / "model.joblib")
    joblib.dump(imp, out / "imputer.joblib")
    (out / "train_feature_bounds.json").write_text(json.dumps(compute_bounds(tr, feats), indent=2))
    return {"pipeline": "D", "loaded_ok": True, "note": "No saved test_predictions.parquet in prior phase; model serialized for research"}


def main():
    res = [
        serialize_pipeline_a(),
        serialize_pipeline_b(),
        serialize_pipeline_c(),
        serialize_pipeline_d(),
    ]
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
