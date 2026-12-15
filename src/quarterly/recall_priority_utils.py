# -*- coding: utf-8 -*-
import numpy as np
from sklearn.metrics import precision_recall_fscore_support


THRESHOLDS_99 = np.linspace(0.01, 0.99, 99)


def _safe_prf(y_true, y_prob, thr):
    y_pred = (y_prob >= thr).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    return y_pred, float(p), float(r), float(f1)


def fbeta_from_pr(precision: float, recall: float, beta: float = 2.0) -> float:
    beta2 = beta * beta
    denom = beta2 * precision + recall
    if denom <= 0:
        return 0.0
    return float((1.0 + beta2) * precision * recall / denom)


def search_best_threshold_by_recall_priority(
    y_true,
    y_prob,
    thresholds=None,
    min_precision: float = 0.20,
    max_alert_rate: float = 0.25,
    beta: float = 2.0,
):
    """
    Threshold selection:
    1) Keep thresholds meeting the precision floor and alert-rate ceiling.
    2) Maximize recall among feasible thresholds.
    3) Break ties by F-beta, precision, lower alert rate, and lower threshold.
    4) If none are feasible, maximize F-beta.
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    if thresholds is None:
        thresholds = THRESHOLDS_99

    rows = []
    for thr in thresholds:
        y_pred, p, r, f1 = _safe_prf(y_true, y_prob, float(thr))
        alert_rate = float(y_pred.mean())
        f2 = fbeta_from_pr(p, r, beta=beta)
        feasible = (p >= min_precision) and (alert_rate <= max_alert_rate) and (y_pred.sum() > 0)

        rows.append({
            "thr": float(thr),
            "precision": p,
            "recall": r,
            "f1": f1,
            "f2": f2,
            "alert_rate": alert_rate,
            "feasible": bool(feasible),
            "pred_pos": int(y_pred.sum()),
        })

    feasible_rows = [r for r in rows if r["feasible"]]
    if feasible_rows:
        best = sorted(
            feasible_rows,
            key=lambda r: (
                r["recall"],
                r["f2"],
                r["precision"],
                -r["alert_rate"],
                -r["thr"],
            ),
            reverse=True,
        )[0].copy()
    else:
        best = sorted(
            rows,
            key=lambda r: (
                r["f2"],
                r["recall"],
                r["precision"],
                -r["alert_rate"],
                -r["thr"],
            ),
            reverse=True,
        )[0].copy()

    best["min_precision"] = float(min_precision)
    best["max_alert_rate"] = float(max_alert_rate)
    best["beta"] = float(beta)
    return best


def make_selection_key(sel: dict, val_prauc: float, val_auc: float):
    pr = -1.0 if val_prauc is None or not np.isfinite(val_prauc) else float(val_prauc)
    auc = -1.0 if val_auc is None or not np.isfinite(val_auc) else float(val_auc)
    return (
        int(bool(sel.get("feasible", False))),
        float(sel.get("recall", 0.0)),
        pr,
        auc,
        float(sel.get("f2", 0.0)),
        float(sel.get("precision", 0.0)),
        -float(sel.get("alert_rate", 1.0)),
        -float(sel.get("thr", 0.5)),
    )


def make_selection_score(sel: dict, val_prauc: float, val_auc: float) -> float:
    feasible_bonus = 10.0 if bool(sel.get("feasible", False)) else 0.0
    pr = 0.0 if val_prauc is None or not np.isfinite(val_prauc) else float(val_prauc)
    auc = 0.0 if val_auc is None or not np.isfinite(val_auc) else float(val_auc)
    return (
        feasible_bonus
        + float(sel.get("recall", 0.0))
        + 0.10 * pr
        + 0.03 * auc
        + 0.05 * float(sel.get("f2", 0.0))
        + 0.02 * float(sel.get("precision", 0.0))
        - 0.02 * float(sel.get("alert_rate", 0.0))
    )


def format_selection(sel: dict) -> str:
    return (
        "thr={thr:.2f}, recall={recall:.4f}, precision={precision:.4f}, "
        "F1={f1:.4f}, F2={f2:.4f}, alert_rate={alert_rate:.4f}, feasible={feasible}"
    ).format(**sel)