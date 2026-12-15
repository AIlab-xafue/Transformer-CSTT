# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd

from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score

import exp_config as cfg
from recall_priority_utils import format_selection, search_best_threshold_by_recall_priority


RANDOM_SEED = 42
VAL_MIN_PRECISION = 0.31
VAL_MAX_ALERT_RATE = 0.22
VAL_RECALL_BETA = 2.0


def flatten(X: np.ndarray) -> np.ndarray:
    return X.reshape(X.shape[0], -1)


def split_by_anchor(meta: pd.DataFrame):
    year = meta["anchor_year"].astype(int).to_numpy()
    tr = np.where(year <= cfg.TRAIN_MAX_YEAR)[0]
    va = np.where(year == cfg.VAL_YEAR)[0]
    te = np.where(year >= cfg.TEST_MIN_YEAR)[0]
    return tr, va, te


def report_metrics(name: str, y_true: np.ndarray, y_prob: np.ndarray, thr: float):
    y_pred = (y_prob >= thr).astype(int)
    auc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else float("nan")
    pr_auc = average_precision_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else float("nan")
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    print(f"\n--- {name} ---")
    print(f"Threshold = {thr:.2f}")
    print(f"AUC       = {auc:.4f}")
    print(f"PR-AUC    = {pr_auc:.4f}")
    print(f"Precision = {p:.4f} | Recall = {r:.4f} | F1 = {f1:.4f}")
    print("Confusion Matrix [[TN, FP],[FN, TP]]:")
    print(cm)


def main():
    from xgboost import XGBClassifier

    meta = pd.read_csv(cfg.META_PATH, encoding="utf-8-sig", low_memory=False)
    data = np.load(cfg.NPZ_PATH, allow_pickle=True)
    y = data["y"].astype(int)
    X = flatten(data["Xl"])

    tr, va, te = split_by_anchor(meta)
    X_tr, y_tr = X[tr], y[tr]
    X_va, y_va = X[va], y[va]
    X_te, y_te = X[te], y[te]

    pos = max(1, int(y_tr.sum()))
    neg = int((y_tr == 0).sum())
    spw = neg / pos

    clf = XGBClassifier(
        n_estimators=600,
        learning_rate=0.03,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        objective="binary:logistic",
        eval_metric="aucpr",
        random_state=RANDOM_SEED,
        scale_pos_weight=spw,
        n_jobs=4,
    )
    clf.fit(X_tr, y_tr)

    va_prob = clf.predict_proba(X_va)[:, 1]
    va_auc = roc_auc_score(y_va, va_prob) if len(np.unique(y_va)) > 1 else float("nan")
    va_pr = average_precision_score(y_va, va_prob) if len(np.unique(y_va)) > 1 else float("nan")
    sel = search_best_threshold_by_recall_priority(
        y_va,
        va_prob,
        min_precision=VAL_MIN_PRECISION,
        max_alert_rate=VAL_MAX_ALERT_RATE,
        beta=VAL_RECALL_BETA,
    )
    print(f"VAL AUC={va_auc:.4f} | VAL PR-AUC={va_pr:.4f} | {format_selection(sel)}")

    te_prob = clf.predict_proba(X_te)[:, 1]
    report_metrics("XGBoost-RecallPriority (TEST)", y_te, te_prob, sel["thr"])


if __name__ == "__main__":
    main()
