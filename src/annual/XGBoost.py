import os
import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    precision_recall_fscore_support, confusion_matrix
)

# ---------------------------
# Configuration.
# ---------------------------
PROCESSED_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data", "annual", "processed"))
NPZ_PATH = os.path.join(PROCESSED_DIR, "dataset_windows.npz")
META_PATH = os.path.join(PROCESSED_DIR, "meta.csv")

TRAIN_YEARS = [2016, 2017, 2018, 2019, 2020]
VAL_YEARS   = [2021]
TEST_YEARS  = [2022, 2023]

RANDOM_SEED = 42


# ---------------------------
# Utility functions.
# ---------------------------
def flatten(X: np.ndarray) -> np.ndarray:
    # (N, T, F) -> (N, T*F)
    return X.reshape(X.shape[0], -1)

def build_l5_only_features(data: dict) -> np.ndarray:
    # Flatten the five-year window Xl from (N, 5, F) to (N, 5 * F).
    Xl = data["Xl"]
    return flatten(Xl)

def split_by_anchor(meta: pd.DataFrame):
    anchor = meta["anchor_year"].astype(int)
    train_idx = anchor.isin(TRAIN_YEARS).to_numpy()
    val_idx   = anchor.isin(VAL_YEARS).to_numpy()
    test_idx  = anchor.isin(TEST_YEARS).to_numpy()
    return train_idx, val_idx, test_idx

def search_best_threshold(y_true: np.ndarray, y_prob: np.ndarray):
    """Select the threshold that maximizes validation F1."""
    thresholds = np.linspace(0.01, 0.99, 99)
    best = {"thr": 0.5, "f1": -1, "precision": None, "recall": None}
    for thr in thresholds:
        y_pred = (y_prob >= thr).astype(int)
        p, r, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="binary", zero_division=0
        )
        if f1 > best["f1"]:
            best.update(
                {"thr": float(thr), "f1": float(f1), "precision": float(p), "recall": float(r)}
            )
    return best

def report_metrics(name: str, y_true: np.ndarray, y_prob: np.ndarray, thr: float):
    y_pred = (y_prob >= thr).astype(int)
    auc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else float("nan")
    pr_auc = average_precision_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else float("nan")
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred)

    print(f"\n--- {name} ---")
    print(f"Threshold = {thr:.2f}")
    print(f"AUC       = {auc:.4f}")
    print(f"PR-AUC    = {pr_auc:.4f}")
    print(f"Precision = {p:.4f} | Recall = {r:.4f} | F1 = {f1:.4f}")
    print("Confusion Matrix [[TN, FP],[FN, TP]]:")
    print(cm)


# ---------------------------
# XGBoost (l5_only)
# ---------------------------
def run_xgboost_l5_only(X_train, y_train, X_val, y_val, X_test, y_test):
    try:
        from xgboost import XGBClassifier
    except Exception as e:
        raise ImportError(
            "Install xgboost with pip and confirm that it can be imported."
        ) from e

    # scale_pos_weight ≈ neg/pos
    pos = max(1, int(y_train.sum()))
    neg = int((y_train == 0).sum())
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
        n_jobs=4
    )
    clf.fit(X_train, y_train)

    val_prob = clf.predict_proba(X_val)[:, 1]

    best = search_best_threshold(y_val, val_prob)
    print("\n[XGBoost] Best threshold on VAL by F1:", best)

    test_prob = clf.predict_proba(X_test)[:, 1]
    report_metrics("XGBoost (l5_only, TEST)", y_test, test_prob, best["thr"])



# ---------------------------
# Run XGBoost on the five-year window.
# ---------------------------
def main():
    if not (os.path.exists(NPZ_PATH) and os.path.exists(META_PATH)):
        raise FileNotFoundError("Missing dataset_windows.npz or meta.csv. Check the processed data path.")

    meta = pd.read_csv(META_PATH, encoding="utf-8-sig", low_memory=False)
    data = np.load(NPZ_PATH, allow_pickle=True)
    y = data["y"].astype(int)

    train_idx, val_idx, test_idx = split_by_anchor(meta)

    print("Split sizes:")
    print("  Train:", int(train_idx.sum()), "Val:", int(val_idx.sum()), "Test:", int(test_idx.sum()))
    print("  PosRate Train/Val/Test:",
          y[train_idx].mean(), y[val_idx].mean(), y[test_idx].mean())

    print("\n" + "="*80)
    print("FEATURE MODE = l5_only (Xl only)")
    print("="*80)

    X = build_l5_only_features(data)
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val     = X[val_idx], y[val_idx]
    X_test, y_test   = X[test_idx], y[test_idx]

    run_xgboost_l5_only(X_train, y_train, X_val, y_val, X_test, y_test)


if __name__ == "__main__":
    main()