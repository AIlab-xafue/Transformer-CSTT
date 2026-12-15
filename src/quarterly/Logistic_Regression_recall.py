# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score
from sklearn.preprocessing import StandardScaler

import exp_config as cfg
from recall_priority_utils import format_selection, make_selection_key, search_best_threshold_by_recall_priority


RANDOM_SEED = 42
FEATURE_MODE = "l5_only"

VAL_MIN_PRECISION = 0.31
VAL_MAX_ALERT_RATE = 0.22
VAL_RECALL_BETA = 2.0


def flatten(X: np.ndarray) -> np.ndarray:
    return X.reshape(X.shape[0], -1)


def build_features(data: dict, mode: str = "l5_only") -> np.ndarray:
    Xs, Xm, Xl = data["Xs"], data["Xm"], data["Xl"]
    if mode == "l5_only":
        return flatten(Xl)
    if mode == "concat_all":
        return np.concatenate([flatten(Xs), flatten(Xm), flatten(Xl)], axis=1)
    raise ValueError(mode)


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
    meta = pd.read_csv(cfg.META_PATH, encoding="utf-8-sig", low_memory=False)
    data = np.load(cfg.NPZ_PATH, allow_pickle=True)
    y = data["y"].astype(int)
    X = build_features(data, FEATURE_MODE)

    tr, va, te = split_by_anchor(meta)
    X_tr, y_tr = X[tr], y[tr]
    X_va, y_va = X[va], y[va]
    X_te, y_te = X[te], y[te]

    print("Split sizes:", len(tr), len(va), len(te))
    print("PosRate:", y_tr.mean(), y_va.mean(), y_te.mean())

    grid = []
    for c in [0.01, 0.1, 1.0, 10.0, 100.0]:
        grid.append({"solver": "lbfgs", "penalty": "l2", "C": c})
    for c in [0.01, 0.1, 1.0, 10.0]:
        grid.append({"solver": "liblinear", "penalty": "l1", "C": c})

    best = None
    for params in grid:
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_va_s = scaler.transform(X_va)

        clf = LogisticRegression(class_weight="balanced", max_iter=3000, random_state=RANDOM_SEED, **params)
        clf.fit(X_tr_s, y_tr)
        prob = clf.predict_proba(X_va_s)[:, 1]
        auc = roc_auc_score(y_va, prob) if len(np.unique(y_va)) > 1 else float("nan")
        pr = average_precision_score(y_va, prob) if len(np.unique(y_va)) > 1 else float("nan")
        sel = search_best_threshold_by_recall_priority(
            y_va,
            prob,
            min_precision=VAL_MIN_PRECISION,
            max_alert_rate=VAL_MAX_ALERT_RATE,
            beta=VAL_RECALL_BETA,
        )
        key = make_selection_key(sel, pr, auc)
        print(f"params={params} | val_auc={auc:.4f} val_prauc={pr:.4f} | {format_selection(sel)}")
        if best is None or key > best["key"]:
            best = {"key": key, "clf": clf, "scaler": scaler, "sel": sel, "params": params}

    print("\nBest params:", best["params"])
    print("Best val selection:", format_selection(best["sel"]))

    X_te_s = best["scaler"].transform(X_te)
    te_prob = best["clf"].predict_proba(X_te_s)[:, 1]
    report_metrics("LogReg-RecallPriority (TEST)", y_te, te_prob, best["sel"]["thr"])


if __name__ == "__main__":
    main()
