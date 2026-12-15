import os
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    precision_recall_fscore_support, confusion_matrix
)

# ===========================
# Path configuration for the processed data.
# ===========================
PROCESSED_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data", "annual", "processed"))
NPZ_PATH = os.path.join(PROCESSED_DIR, "dataset_windows.npz")
META_PATH = os.path.join(PROCESSED_DIR, "meta.csv")

# Chronological split for out-of-time evaluation.
TRAIN_YEARS = [2016, 2017, 2018, 2019, 2020]
VAL_YEARS   = [2021]
TEST_YEARS  = [2022, 2023]

RANDOM_SEED = 42

# Feature modes: l5_only and concat_all.
FEATURE_MODE = "l5_only"


# ---------------------------
# Utility functions.
# ---------------------------
def flatten(X: np.ndarray) -> np.ndarray:
    return X.reshape(X.shape[0], -1)


def build_features(data: dict, mode: str = "l5_only") -> np.ndarray:
    """
    mode:
      - "l5_only": Use the five-year window Xl only -> (N, 5*F)
      - "concat_all": Concatenate the one-, three-, and five-year windows -> (N, (1+3+5)*F)
    """
    Xs = data["Xs"]  # (N,1,F)
    Xm = data["Xm"]  # (N,3,F)
    Xl = data["Xl"]  # (N,5,F)

    if mode == "l5_only":
        return flatten(Xl)
    if mode == "concat_all":
        return np.concatenate([flatten(Xs), flatten(Xm), flatten(Xl)], axis=1)
    raise ValueError(f"Unknown mode: {mode}")


def split_by_anchor(meta: pd.DataFrame):
    anchor = meta["anchor_year"].astype(int)
    train_idx = anchor.isin(TRAIN_YEARS).to_numpy()
    val_idx   = anchor.isin(VAL_YEARS).to_numpy()
    test_idx  = anchor.isin(TEST_YEARS).to_numpy()
    return train_idx, val_idx, test_idx


def search_best_threshold_by_f1(y_true: np.ndarray, y_prob: np.ndarray):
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


def fit_eval_logreg(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    params: dict
):
    """
    Fit and return the model, scaler, validation probabilities, AUC, and PR-AUC.
    """
    # Standardize features before fitting logistic regression.
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s   = scaler.transform(X_val)

    # Use lbfgs with L2 or liblinear with L1.
    clf = LogisticRegression(
        class_weight="balanced",
        max_iter=3000,      # Iteration budget for both solvers.
        random_state=RANDOM_SEED,
        **params
    )
    clf.fit(X_train_s, y_train)

    val_prob = clf.predict_proba(X_val_s)[:, 1]
    val_auc = roc_auc_score(y_val, val_prob) if len(np.unique(y_val)) > 1 else float("nan")
    val_prauc = average_precision_score(y_val, val_prob) if len(np.unique(y_val)) > 1 else float("nan")
    return clf, scaler, val_prob, val_auc, val_prauc


def main():
    if not (os.path.exists(NPZ_PATH) and os.path.exists(META_PATH)):
        raise FileNotFoundError("Missing dataset_windows.npz or meta.csv. Check PROCESSED_DIR.")

    meta = pd.read_csv(META_PATH, encoding="utf-8-sig", low_memory=False)
    data = np.load(NPZ_PATH, allow_pickle=True)
    y = data["y"].astype(int)

    train_idx, val_idx, test_idx = split_by_anchor(meta)

    print("Split sizes:")
    print("  Train:", int(train_idx.sum()), "Val:", int(val_idx.sum()), "Test:", int(test_idx.sum()))
    print("  PosRate Train/Val/Test:", y[train_idx].mean(), y[val_idx].mean(), y[test_idx].mean())

    print("\n" + "=" * 80)
    print(f"FEATURE MODE = {FEATURE_MODE}")
    print("=" * 80)

    X = build_features(data, mode=FEATURE_MODE)
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val     = X[val_idx], y[val_idx]
    X_test, y_test   = X[test_idx], y[test_idx]

    # ---------------------------
    # Small grid with L2 (lbfgs) and L1 (liblinear).
    # ---------------------------
    grid = []

    # L2 regularization.
    for C in [0.01, 0.1, 1.0, 10.0, 100.0]:
        grid.append({"solver": "lbfgs", "penalty": "l2", "C": C})

    # L1 regularization encourages sparse coefficients.
    for C in [0.01, 0.1, 1.0, 10.0]:
        grid.append({"solver": "liblinear", "penalty": "l1", "C": C})

    best = {
        "val_prauc": -1,
        "val_auc": None,
        "params": None,
        "clf": None,
        "scaler": None,
        "val_prob": None
    }

    print("\n[TUNE] Searching best Logistic Regression by VAL PR-AUC ...")
    for i, params in enumerate(grid, 1):
        clf, scaler, val_prob, val_auc, val_prauc = fit_eval_logreg(
            X_train, y_train, X_val, y_val, params
        )
        print(f"  ({i:02d}/{len(grid)}) params={params} | val_auc={val_auc:.4f} val_prauc={val_prauc:.4f}")

        if val_prauc > best["val_prauc"]:
            best.update({
                "val_prauc": float(val_prauc),
                "val_auc": float(val_auc),
                "params": params,
                "clf": clf,
                "scaler": scaler,
                "val_prob": val_prob
            })

    print("\n[OK] Best LogReg by VAL PR-AUC:")
    print("  params:", best["params"])
    print(f"  val_auc={best['val_auc']:.4f}  val_prauc={best['val_prauc']:.4f}")

    # Select the threshold maximizing validation F1 for the best model.
    best_thr = search_best_threshold_by_f1(y_val, best["val_prob"])
    print("\n[VAL] Best threshold by F1:", best_thr)

    # TEST
    X_test_s = best["scaler"].transform(X_test)
    test_prob = best["clf"].predict_proba(X_test_s)[:, 1]
    report_metrics("LogReg-Tuned (TEST)", y_test, test_prob, best_thr["thr"])


if __name__ == "__main__":
    main()
