#!/usr/bin/env python3
"""
Phases 1, 2, 3, 4: Scientific Verification of Baselines, False-Alarm Mitigation,
DS05 XGBoost vs GRU Fair Ablation, and DS15 Electrical Fault Investigation.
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
from sklearn.metrics import (
    precision_score, recall_score, f1_score, average_precision_score,
    confusion_matrix, roc_auc_score, brier_score_loss
)
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

BASE_DIR = Path("/home/kundhan/Documents/data_FirePrediction")
SPLIT_DIR = BASE_DIR / "processed" / "train_test_splits"
CLEAN_DIR = BASE_DIR / "processed" / "cleaned"
ANALYSIS_DIR = BASE_DIR / "analysis"
ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)


def bootstrap_ci(y_true, y_prob, y_pred, n_boot=300, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    f1s, prs = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        f1s.append(f1_score(yt, y_pred[idx], zero_division=0))
        prs.append(average_precision_score(yt, y_prob[idx]))
    return {
        "f1_ci95": [round(float(np.percentile(f1s, 2.5)), 4), round(float(np.percentile(f1s, 97.5)), 4)] if f1s else [None, None],
        "pr_auc_ci95": [round(float(np.percentile(prs, 2.5)), 4), round(float(np.percentile(prs, 97.5)), 4)] if prs else [None, None],
    }


def compute_metrics(y_true, y_pred, y_prob, hours_duration=None):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    pr_auc = average_precision_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else np.nan
    ci = bootstrap_ci(y_true, y_prob, y_pred, n_boot=200)
    return {
        "n": int(len(y_true)),
        "pos": int(np.sum(y_true == 1)),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "pr_auc": round(float(pr_auc), 4) if pd.notna(pr_auc) else None,
        "fpr": round(float(fpr), 4),
        "fa_per_hr": round(float(fp / hours_duration), 2) if (hours_duration and hours_duration > 0) else None,
        "f1_ci95": ci["f1_ci95"],
        "pr_auc_ci95": ci["pr_auc_ci95"],
    }


def apply_alarm_logic(df_seq: pd.DataFrame, score_col: str, thr: float, smooth_k: int = 1, consec_n: int = 1, cooldown_steps: int = 0, hyst_low: float | None = None):
    """
    Apply temporal smoothing, hysteresis, consecutive-window confirmation, and cooldown
    strictly within each experiment_id (preserving chronological order).
    Returns sample-level alarm_active array and event-level stats (missed events, delay, FA/hr).
    """
    alarms = np.zeros(len(df_seq), dtype=int)
    event_stats = {"total_pos_events": 0, "detected_events": 0, "missed_events": 0, "delays_steps": [], "false_alarm_episodes": 0}

    for exp_id, grp in df_seq.groupby("experiment_id", sort=False):
        idx = grp.index.to_numpy()
        scores = grp[score_col].to_numpy()
        y_true = grp["y_true"].to_numpy()

        if smooth_k > 1:
            scores = pd.Series(scores).rolling(smooth_k, min_periods=1).mean().to_numpy()

        raw_trig = np.zeros(len(scores), dtype=int)
        active = False
        low_t = hyst_low if hyst_low is not None else thr
        consec_cnt = 0
        cool = 0

        for i, s in enumerate(scores):
            if cool > 0:
                cool -= 1
                raw_trig[i] = 0
                continue
            if not active:
                if s >= thr:
                    consec_cnt += 1
                    if consec_cnt >= consec_n:
                        active = True
                        raw_trig[i] = 1
                else:
                    consec_cnt = 0
            else:
                if s < low_t:
                    active = False
                    consec_cnt = 0
                    if cooldown_steps > 0:
                        cool = cooldown_steps
                else:
                    raw_trig[i] = 1

        alarms[idx] = raw_trig

        # Event-level evaluation for this experiment
        has_pos = (y_true == 1).any()
        if has_pos:
            event_stats["total_pos_events"] += 1
            first_pos = int(np.where(y_true == 1)[0][0])
            det_indices = np.where((raw_trig == 1) & (np.arange(len(raw_trig)) >= first_pos))[0]
            if len(det_indices) > 0:
                event_stats["detected_events"] += 1
                event_stats["delays_steps"].append(int(det_indices[0] - first_pos))
            else:
                event_stats["missed_events"] += 1
        else:
            # Count distinct false-alarm episodes in negative experiments
            ep = 0
            in_ep = False
            for a in raw_trig:
                if a == 1 and not in_ep:
                    ep += 1
                    in_ep = True
                elif a == 0:
                    in_ep = False
            event_stats["false_alarm_episodes"] += ep

    return alarms, event_stats


def phase1_manifest_and_ds01_check():
    ds01 = pd.read_parquet(CLEAN_DIR / "DS01_industrial_hall_fire.parquet", columns=["original_label"])
    null_orig = int(ds01["original_label"].isna().sum())
    print(f"Phase 1 check - DS01 original_label nulls: {null_orig}")

    # Check exact experiment distribution in train/val/test for DS14, DS05, DS15
    summary = {}
    for ds_id in ["DS01_industrial_hall_fire", "DS05_en5420_chemical_fire_nuisance", "DS14_skab_industrial_anomaly", "DS15_pmsm_inverter_fault"]:
        df = pd.read_parquet(SPLIT_DIR / f"{ds_id}_splits.parquet", columns=["experiment_id", "ml_split", "fire_label", "anomaly_label", "equipment_fault_label", "original_label"])
        sp_exps = {sp: sorted(df.loc[df["ml_split"] == sp, "experiment_id"].unique().tolist()) for sp in ["train", "val", "test"]}
        summary[ds_id] = {
            "split_experiments": sp_exps,
            "train_val_overlap": sorted(set(sp_exps["train"]) & set(sp_exps["val"])),
            "train_test_overlap": sorted(set(sp_exps["train"]) & set(sp_exps["test"])),
        }
    return summary


def phase2_ds14_false_alarm_ablation():
    df = pd.read_parquet(SPLIT_DIR / "DS14_skab_industrial_anomaly_splits.parquet").reset_index(drop=True)
    feats = ["temperature", "current", "voltage", "power", "vibration", "pressure"]
    tr_norm = df[(df["ml_split"] == "train") & (df["anomaly_label"] == 0)]
    va = df[df["ml_split"] == "val"].copy().reset_index(drop=True)
    te = df[df["ml_split"] == "test"].copy().reset_index(drop=True)

    imp = SimpleImputer(strategy="median")
    sc = StandardScaler()
    X_tr = sc.fit_transform(imp.fit_transform(tr_norm[feats]))
    clf = IsolationForest(n_estimators=100, contamination="auto", random_state=42, n_jobs=-1)
    clf.fit(X_tr)

    va["score"] = -clf.decision_function(sc.transform(imp.transform(va[feats])))
    va["y_true"] = va["anomaly_label"].astype(int)
    te["score"] = -clf.decision_function(sc.transform(imp.transform(te[feats])))
    te["y_true"] = te["anomaly_label"].astype(int)

    # Select threshold on VALIDATION maximizing F1
    cands = np.quantile(va["score"], np.linspace(0.50, 0.99, 50))
    best_thr, best_f1 = float(cands[0]), -1.0
    for c in cands:
        f = f1_score(va["y_true"], (va["score"] >= c).astype(int), zero_division=0)
        if f > best_f1:
            best_f1, best_thr = float(f), float(c)

    hrs_te = len(te) / 3600.0  # 1 Hz
    ablation_rows = []
    configs = [
        ("Raw_Pointwise_Default(0.0)", 0.0, 1, 1, 0, None),
        ("Val_Tuned_Pointwise", best_thr, 1, 1, 0, None),
        ("Val_Tuned+Smooth5s+Consec3", best_thr, 5, 3, 0, None),
        ("Val_Tuned+Smooth10s+Consec5+Hyst+Cool30s", best_thr, 10, 5, 30, best_thr * 0.85),
    ]
    for name, thr, sk, cn, cd, hl in configs:
        preds, ev = apply_alarm_logic(te, "score", thr, smooth_k=sk, consec_n=cn, cooldown_steps=cd, hyst_low=hl)
        m = compute_metrics(te["y_true"].to_numpy(), preds, te["score"].to_numpy(), hours_duration=hrs_te)
        ablation_rows.append({
            "dataset": "DS14_SKAB", "config": name, **m,
            "total_pos_events": ev["total_pos_events"],
            "missed_events": ev["missed_events"],
            "median_delay_s": float(np.median(ev["delays_steps"])) if ev["delays_steps"] else None,
        })
    return ablation_rows


def phase3_ds05_fair_xgb_vs_gru():
    """
    Compare XGBoost and PyTorch GRU under IDENTICAL conditions:
    - Same train/val/test splits
    - Same features (co, co2, voc)
    - Same 10-step window evaluation unit (predicting fire_label at end of 10-step window)
    - Exact duration computed per experiment (1 Hz Large Scale vs 10 Hz Small Scale)
    - Threshold tuned strictly on VALIDATION set
    """
    df5 = pd.read_parquet(SPLIT_DIR / "DS05_en5420_chemical_fire_nuisance_splits.parquet")
    feats = ["co", "co2", "voc"]
    # Identify sampling rate from original_file ("Small Scale" = 10 Hz, else 1 Hz)
    df5["hz"] = np.where(df5["original_file"].str.contains("Small Scale", na=False), 10.0, 1.0)

    tr = df5[df5["ml_split"] == "train"].iloc[::5].copy()
    va = df5[df5["ml_split"] == "val"].iloc[::5].copy()
    te = df5[df5["ml_split"] == "test"].iloc[::5].copy()

    imp = SimpleImputer(strategy="median")
    sc = StandardScaler()
    sc.fit(imp.fit_transform(tr[feats]))

    def build_windows(sub_df, seq_len=10):
        Xs, Xflat, ys, exps, durs_s = [], [], [], [], []
        for exp_id, g in sub_df.groupby("experiment_id", sort=False):
            arr = sc.transform(imp.transform(g[feats]))
            lbl = g["fire_label"].astype(int).to_numpy()
            hz = float(g["hz"].iloc[0])
            step_s = 5.0 / hz  # because of stride 5
            for i in range(0, len(arr) - seq_len + 1, seq_len):
                win = arr[i:i + seq_len]
                Xs.append(win)
                # For fair tabular baseline: last step + window mean + std + delta
                Xflat.append(np.concatenate([win[-1], win.mean(axis=0), win.std(axis=0), win[-1] - win[0]]))
                ys.append(lbl[i + seq_len - 1])
                exps.append(exp_id)
                durs_s.append(seq_len * step_s)
        return (
            np.array(Xs, dtype=np.float32),
            np.array(Xflat, dtype=np.float32),
            np.array(ys, dtype=np.int64),
            pd.DataFrame({"experiment_id": exps, "y_true": ys, "win_dur_s": durs_s}),
        )

    X_seq_tr, X_tab_tr, y_tr, _ = build_windows(tr, 10)
    X_seq_va, X_tab_va, y_va, meta_va = build_windows(va, 10)
    X_seq_te, X_tab_te, y_te, meta_te = build_windows(te, 10)
    te_hours = float(meta_te["win_dur_s"].sum() / 3600.0)

    # 1. XGBoost (instantaneous last-step only, 3 features)
    spw = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
    xgb_inst = xgb.XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, scale_pos_weight=spw, random_state=42, n_jobs=-1, eval_metric="logloss")
    xgb_inst.fit(X_tab_tr[:, :3], y_tr)

    # 2. XGBoost (window-summary features: last + mean + std + delta = 12 features)
    xgb_win = xgb.XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, scale_pos_weight=spw, random_state=42, n_jobs=-1, eval_metric="logloss")
    xgb_win.fit(X_tab_tr, y_tr)

    # 3. PyTorch GRU (10-step sequence)
    class SimpleGRU(nn.Module):
        def __init__(self, in_dim=3, hid=32):
            super().__init__()
            self.gru = nn.GRU(in_dim, hid, batch_first=True)
            self.fc = nn.Linear(hid, 1)
        def forward(self, x):
            _, h = self.gru(x)
            return self.fc(h[-1]).squeeze(-1)

    torch.manual_seed(42)
    gru = SimpleGRU()
    pos_w = torch.tensor([spw], dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt = torch.optim.Adam(gru.parameters(), lr=1e-3)
    dl = DataLoader(TensorDataset(torch.from_numpy(X_seq_tr), torch.from_numpy(y_tr.astype(np.float32))), batch_size=256, shuffle=True)
    gru.train()
    for _ in range(8):
        for bx, by in dl:
            opt.zero_grad()
            loss = loss_fn(gru(bx), by)
            loss.backward()
            opt.step()
    gru.eval()

    with torch.no_grad():
        gru_va_p = torch.sigmoid(gru(torch.from_numpy(X_seq_va))).numpy()
        gru_te_p = torch.sigmoid(gru(torch.from_numpy(X_seq_te))).numpy()

    models = [
        ("XGBoost_Instant_3f", xgb_inst.predict_proba(X_tab_va[:, :3])[:, 1], xgb_inst.predict_proba(X_tab_te[:, :3])[:, 1]),
        ("XGBoost_WindowStats_12f", xgb_win.predict_proba(X_tab_va)[:, 1], xgb_win.predict_proba(X_tab_te)[:, 1]),
        ("PyTorch_GRU_Seq10", gru_va_p, gru_te_p),
    ]

    out_rows = []
    for mname, va_p, te_p in models:
        # Tune threshold on validation
        best_thr, best_f1 = 0.5, -1.0
        for thr in np.linspace(0.2, 0.85, 27):
            f = f1_score(y_va, (va_p >= thr).astype(int), zero_division=0)
            if f > best_f1:
                best_f1, best_thr = float(f), float(thr)

        # Raw window-level
        m_raw = compute_metrics(y_te, (te_p >= best_thr).astype(int), te_p, hours_duration=te_hours)
        # With 2-window consecutive confirmation + cooldown 3
        df_tmp = meta_te.copy()
        df_tmp["score"] = te_p
        preds_al, ev = apply_alarm_logic(df_tmp, "score", best_thr, smooth_k=1, consec_n=2, cooldown_steps=3)
        m_al = compute_metrics(y_te, preds_al, te_p, hours_duration=te_hours)

        out_rows.append({"model": mname, "mode": "Val_Tuned_Window", "thr": round(best_thr, 3), **m_raw, "missed_events": None, "false_alarm_episodes": None})
        out_rows.append({"model": mname, "mode": "Val_Tuned+Consec2+Cool3", "thr": round(best_thr, 3), **m_al, "missed_events": ev["missed_events"], "false_alarm_episodes": ev["false_alarm_episodes"]})
    return out_rows


def phase4_ds15_investigation():
    df15 = pd.read_parquet(SPLIT_DIR / "DS15_pmsm_inverter_fault_splits.parquet")
    feats = ["temperature", "current", "voltage", "power"]
    tr = df15[df15["ml_split"] == "train"]
    va = df15[df15["ml_split"] == "val"]
    te = df15[df15["ml_split"] == "test"]

    split_dist = df15.groupby(["ml_split", "original_label"]).size().unstack(fill_value=0).to_dict()

    imp = SimpleImputer(strategy="median")
    X_tr = imp.fit_transform(tr[feats])
    y_tr = tr["equipment_fault_label"].astype(int).to_numpy()
    X_te = imp.transform(te[feats])
    y_te = te["equipment_fault_label"].astype(int).to_numpy()

    rf = RandomForestClassifier(n_estimators=100, max_depth=10, class_weight="balanced", random_state=42, n_jobs=-1)
    rf.fit(X_tr, y_tr)
    y_pred = rf.predict(X_te)
    y_prob = rf.predict_proba(X_te)[:, 1]

    feat_imp = {f: round(float(v), 4) for f, v in zip(feats, rf.feature_importances_)}
    per_cond = {}
    for cond, g in te.groupby("original_label"):
        idx = g.index
        # local slice
        p_c = rf.predict(imp.transform(g[feats]))
        yt_c = g["equipment_fault_label"].astype(int).to_numpy()
        acc = float((p_c == yt_c).mean())
        per_cond[cond] = {"rows": int(len(g)), "true_label": int(yt_c[0]), "accuracy": round(acc, 4)}

    return {
        "split_class_distribution": split_dist,
        "feature_importance": feat_imp,
        "test_metrics": compute_metrics(y_te, y_pred, y_prob, hours_duration=len(te) / 36000.0),
        "per_condition_test": per_cond,
    }


def main():
    print("Running Phase 1 audit...")
    p1 = phase1_manifest_and_ds01_check()
    print("Running Phase 2 DS14 false-alarm ablation...")
    p2 = phase2_ds14_false_alarm_ablation()
    print("Running Phase 3 DS05 fair XGBoost vs GRU comparison...")
    p3 = phase3_ds05_fair_xgb_vs_gru()
    print("Running Phase 4 DS15 electrical fault deep dive...")
    p4 = phase4_ds15_investigation()

    out = {"phase1": p1, "phase2_ds14": p2, "phase3_ds05": p3, "phase4_ds15": p4}
    (ANALYSIS_DIR / "phase1_to_4_scientific_audit.json").write_text(json.dumps(out, indent=2))
    pd.DataFrame(p2).to_csv(ANALYSIS_DIR / "phase2_ds14_ablation.csv", index=False)
    pd.DataFrame(p3).to_csv(ANALYSIS_DIR / "phase3_ds05_fair_comparison.csv", index=False)
    print("Saved scientific audit results to analysis/")


if __name__ == "__main__":
    main()
