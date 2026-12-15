# -*- coding: utf-8 -*-
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score

import LSTM_single_train as lstm
from recall_priority_utils import search_best_threshold_by_recall_priority


ROOT = Path(__file__).resolve().parent
EXPECTED_CSV = ROOT / "results" / "quarterly_best6_metrics.csv"
OUT_CSV = ROOT / "outputs" / "paper_quarterly_verified_lstm.csv"
OUT_JSON = ROOT / "outputs" / "paper_quarterly_verification_lstm.json"
PROC = ROOT.parents[1] / "data" / "quarterly" / "processed"
CKPT = PROC / "lstm_lstm_attn_freq_recallprio_best.pt"
MODEL_NAME = "LSTM"
RULE = {"min_precision": 0.31, "max_alert_rate": 0.22, "beta": 2.0}


def select_threshold(y_val, p_val):
    return search_best_threshold_by_recall_priority(
        y_val,
        p_val,
        min_precision=RULE["min_precision"],
        max_alert_rate=RULE["max_alert_rate"],
        beta=RULE["beta"],
    )["thr"]


def metric_row(model, y_true, y_prob, threshold):
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    y_pred = (y_prob >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    return {
        "model": model,
        "PR-AUC": float(average_precision_score(y_true, y_prob)),
        "AUC": float(roc_auc_score(y_true, y_prob)),
        "Precision": float(precision),
        "Recall": float(recall),
        "F1": float(f1),
        "threshold": float(threshold),
        "AlertRate": float(y_pred.mean()),
    }


def run_model():
    data = np.load(lstm.NPZ_PATH, allow_pickle=True)
    meta = pd.read_csv(lstm.META_PATH, encoding="utf-8-sig", low_memory=False)
    y = data["y"].astype(int)
    X = data["Xl"].astype(np.float32)
    tr, va, te = lstm.split_by_anchor(meta)

    mu, sd = lstm.compute_standardizer(X[tr])
    xva = lstm.apply_standardizer(X[va], mu, sd)
    xte = lstm.apply_standardizer(X[te], mu, sd)
    val_loader = lstm.DataLoader(lstm.SeqDataset(xva, y[va]), batch_size=lstm.BATCH_SIZE, shuffle=False)
    test_loader = lstm.DataLoader(lstm.SeqDataset(xte, y[te]), batch_size=lstm.BATCH_SIZE, shuffle=False)

    model = lstm.Step5BNBiLSTMAttn(
        input_dim=X.shape[-1],
        proj_dim=lstm.PROJ_DIM,
        hidden_dim=lstm.HIDDEN_SIZE,
        num_layers=lstm.NUM_LAYERS,
        dropout=lstm.DROPOUT,
        bidirectional=lstm.BIDIRECTIONAL,
    ).to(lstm.DEVICE)
    state = torch.load(str(CKPT), map_location=lstm.DEVICE)
    model.load_state_dict(state)
    pv, yv, _ = lstm.predict_probs_and_attn(model, val_loader)
    pt, yt, _ = lstm.predict_probs_and_attn(model, test_loader)
    return metric_row(MODEL_NAME, yt, pt, select_threshold(yv.astype(int), pv))


def compare_to_paper(row):
    expected = pd.read_csv(EXPECTED_CSV)
    exp = expected[expected["model"].eq(MODEL_NAME)].iloc[0]
    keys = ["PR-AUC", "AUC", "Precision", "Recall", "F1", "threshold", "AlertRate"]
    check = {"model": MODEL_NAME, "ok": True}
    for key in keys:
        diff = abs(float(row[key]) - float(exp[key]))
        check[f"{key}_diff"] = diff
        if diff > 5e-4:
            check["ok"] = False
    return check


def main():
    row = run_model()
    check = compare_to_paper(row)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    pd.DataFrame([check]).to_json(OUT_JSON, orient="records", force_ascii=False, indent=2)
    print(pd.DataFrame([row]).to_string(index=False))
    print(f"\nSaved: {OUT_CSV}")
    print(f"Saved: {OUT_JSON}")
    if not check["ok"]:
        raise SystemExit("LSTM verification differs from paper metrics.")
    print("\nLSTM verification OK: metrics match paper table within 5e-4.")


if __name__ == "__main__":
    main()
