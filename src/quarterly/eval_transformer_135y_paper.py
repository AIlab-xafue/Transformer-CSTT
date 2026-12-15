# -*- coding: utf-8 -*-
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score

import Transformer_135y_single_train as base
from recall_priority_utils import search_best_threshold_by_recall_priority


ROOT = Path(__file__).resolve().parent
EXPECTED_CSV = ROOT / "results" / "quarterly_best6_metrics.csv"
OUT_CSV = ROOT / "outputs" / "paper_quarterly_verified_transformer_135y.csv"
OUT_JSON = ROOT / "outputs" / "paper_quarterly_verification_transformer_135y.json"
PROC = ROOT.parents[1] / "data" / "quarterly" / "processed"
CKPT = ROOT / "final_freeze" / "cstt_semdecomp_coral05_val2021_nomask_v1_recallprio_q_jump2_gate01_best.pt"
MODEL_NAME = "Transformer-135y (best_q)"
RULE = {"min_precision": 0.31, "max_alert_rate": 0.22, "beta": 2.0}


def normalize_state_dict(state_dict):
    first_key = next(iter(state_dict.keys()))
    if first_key.startswith("core."):
        return {key[5:]: value for key, value in state_dict.items() if key.startswith("core.")}
    return state_dict


def load_split():
    base.PROCESSED_DIR = str(PROC)
    base.NPZ_PATH = str(PROC / "dataset_windows.npz")
    base.META_CSV = str(PROC / "meta.csv")

    npz = np.load(base.NPZ_PATH, allow_pickle=True)
    meta = pd.read_csv(base.META_CSV)
    Xs, Xm, Xl, y = npz["Xs"], npz["Xm"], npz["Xl"], npz["y"]
    years = meta["anchor_year"].values.astype(int)
    anchor = meta["anchor_year"].to_numpy()

    tr = np.where(anchor <= base.TRAIN_MAX_YEAR)[0]
    va = np.where(anchor == base.VAL_YEAR)[0]
    te = np.where(anchor >= base.TEST_MIN_YEAR)[0]

    Xs_tr, Xs_va, Xs_te = Xs[tr], Xs[va], Xs[te]
    Xm_tr, Xm_va, Xm_te = Xm[tr], Xm[va], Xm[te]
    Xl_tr, Xl_va, Xl_te = Xl[tr], Xl[va], Xl[te]
    y_va, y_te = y[va], y[te]
    yr_va, yr_te = years[va], years[te]

    Xs_tr, Xs_va, Xs_te = base.standardize_train_only(Xs_tr, Xs_va, Xs_te)
    Xm_tr, Xm_va, Xm_te = base.standardize_train_only(Xm_tr, Xm_va, Xm_te)
    Xl_tr, Xl_va, Xl_te = base.standardize_train_only(Xl_tr, Xl_va, Xl_te)
    return Xs_va, Xm_va, Xl_va, y_va, yr_va, Xs_te, Xm_te, Xl_te, y_te, yr_te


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


def load_paper_model():
    base.DEVICE = "cpu"
    base.D_MODEL = 160
    base.N_HEAD_TIME = 8
    base.N_HEAD_SCALE = 8
    if "USE_SEMANTIC_DECOMP" in base.__dict__:
        base.USE_SEMANTIC_DECOMP = False

    checkpoint = torch.load(str(CKPT), map_location=base.DEVICE, weights_only=True)
    state = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    model = base.CSTT_5ySampleGate(in_dim=base.IN_DIM, d_model=base.D_MODEL).to(base.DEVICE)
    model.load_state_dict(normalize_state_dict(state), strict=True)
    return model.eval()


def run_model():
    model = load_paper_model()
    Xs_va, Xm_va, Xl_va, y_va, yr_va, Xs_te, Xm_te, Xl_te, y_te, yr_te = load_split()
    val_loader = base.DataLoader(
        base.MultiWinDataset(Xs_va, Xm_va, Xl_va, yr_va, y_va),
        batch_size=base.BATCH_SIZE,
        shuffle=False,
    )
    test_loader = base.DataLoader(
        base.MultiWinDataset(Xs_te, Xm_te, Xl_te, yr_te, y_te),
        batch_size=base.BATCH_SIZE,
        shuffle=False,
    )

    _, _, yv, pv, _ = base.eval_epoch(model, val_loader)
    _, _, yt, pt, _ = base.eval_epoch(model, test_loader)
    return metric_row(MODEL_NAME, yt, pt, select_threshold(yv, pv))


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
        raise SystemExit("Transformer-135y verification differs from paper metrics.")
    print("\nTransformer-135y verification OK: metrics match paper table within 5e-4.")


if __name__ == "__main__":
    main()
