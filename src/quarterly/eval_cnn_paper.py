# -*- coding: utf-8 -*-
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score

import CNN_single_train as cnn
from recall_priority_utils import search_best_threshold_by_recall_priority


ROOT = Path(__file__).resolve().parent
EXPECTED_CSV = ROOT / "results" / "quarterly_best6_metrics.csv"
OUT_CSV = ROOT / "outputs" / "paper_quarterly_verified_cnn.csv"
OUT_JSON = ROOT / "outputs" / "paper_quarterly_verification_cnn.json"
PROC = ROOT.parents[1] / "data" / "quarterly" / "processed"
CKPT = PROC / "cnn_freq_resnet18q_recallprio_best.pt"
MODEL_NAME = "CNN"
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
    data = np.load(cnn.NPZ_PATH, allow_pickle=True)
    meta = pd.read_csv(cnn.META_PATH)
    X = data["Xl"].astype(np.float32)
    y = data["y"].astype(int)
    tr, va, te = cnn.split_by_anchor(meta)

    mean, std = X[tr].mean(axis=0), X[tr].std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)

    def prep(idx):
        z = cnn.zscore_float_map(X[idx], mean, std, cnn.CLIP_Z)
        img = cnn.tabular_to_grid_5ch(z, list(range(z.shape[-1])), cnn.GRID)
        t = torch.tensor(img, dtype=torch.float32)
        return cnn.F.interpolate(t, size=(cnn.UPSAMP, cnn.UPSAMP), mode="bilinear", align_corners=False).numpy()

    iva, ite = prep(va), prep(te)
    val_loader = cnn.DataLoader(cnn.ImgDataset(iva, y[va]), batch_size=cnn.BATCH_SIZE, shuffle=False)
    test_loader = cnn.DataLoader(cnn.ImgDataset(ite, y[te]), batch_size=cnn.BATCH_SIZE, shuffle=False)
    model = cnn.ResNet18Quarter5ch(in_channels=iva.shape[1]).to(cnn.DEVICE)
    state = torch.load(str(CKPT), map_location=cnn.DEVICE)
    model.load_state_dict(state)
    yv, pv = cnn.predict_probs(model, val_loader)
    yt, pt = cnn.predict_probs(model, test_loader)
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
        raise SystemExit("CNN verification differs from paper metrics.")
    print("\nCNN verification OK: metrics match paper table within 5e-4.")


if __name__ == "__main__":
    main()
