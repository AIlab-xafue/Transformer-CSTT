# -*- coding: utf-8 -*-
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score
from sklearn.preprocessing import StandardScaler

import Logistic_Regression_recall as logreg
from recall_priority_utils import search_best_threshold_by_recall_priority


ROOT = Path(__file__).resolve().parent
EXPECTED_CSV = ROOT / "results" / "quarterly_best6_metrics.csv"
OUT_CSV = ROOT / "outputs" / "paper_quarterly_verified_logreg.csv"
OUT_JSON = ROOT / "outputs" / "paper_quarterly_verification_logreg.json"
MODEL_NAME = "Logistic Regression"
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
    meta = pd.read_csv(logreg.cfg.META_PATH, encoding="utf-8-sig", low_memory=False)
    data = np.load(logreg.cfg.NPZ_PATH, allow_pickle=True)
    y = data["y"].astype(int)
    X = logreg.build_features(data, logreg.FEATURE_MODE)
    tr, va, te = logreg.split_by_anchor(meta)

    grid = [{"solver": "lbfgs", "penalty": "l2", "C": c} for c in [0.01, 0.1, 1.0, 10.0, 100.0]]
    grid += [{"solver": "liblinear", "penalty": "l1", "C": c} for c in [0.01, 0.1, 1.0, 10.0]]

    best = None
    for params in grid:
        scaler = StandardScaler()
        xtr = scaler.fit_transform(X[tr])
        xva = scaler.transform(X[va])
        clf = LogisticRegression(
            class_weight="balanced",
            max_iter=3000,
            random_state=logreg.RANDOM_SEED,
            **params,
        )
        clf.fit(xtr, y[tr])
        pva = clf.predict_proba(xva)[:, 1]
        thr = select_threshold(y[va], pva)
        row = metric_row(MODEL_NAME, y[va], pva, thr)
        key = (row["Recall"], row["Precision"], row["F1"], row["PR-AUC"], row["AUC"])
        if best is None or key > best["key"]:
            best = {"key": key, "clf": clf, "scaler": scaler, "thr": thr}

    pte = best["clf"].predict_proba(best["scaler"].transform(X[te]))[:, 1]
    return metric_row(MODEL_NAME, y[te], pte, best["thr"])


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
        raise SystemExit("Logistic Regression verification differs from paper metrics.")
    print("\nLogistic Regression verification OK: metrics match paper table within 5e-4.")


if __name__ == "__main__":
    main()
