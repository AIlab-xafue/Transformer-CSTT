# -*- coding: utf-8 -*-
import argparse
from functools import partial
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score
from sklearn.preprocessing import StandardScaler

import CNN_single_train as cnn
import Logistic_Regression_recall as logreg
import Transformer_135y_single_train as cstt_base
import Transformer_5y_single_train as t5y
import XGBoost_recall as xgb
import LSTM_single_train as lstm
from recall_priority_utils import search_best_threshold_by_recall_priority
from verify_main_checkpoints import eval_ckpt, load_split


ROOT = Path(__file__).resolve().parent
EXPECTED_CSV = ROOT / "results" / "quarterly_best6_metrics.csv"
OUT_CSV = ROOT / "outputs" / "paper_quarterly_verified_metrics.csv"
OUT_JSON = ROOT / "outputs" / "paper_quarterly_verification.json"
PROC = ROOT.parents[1] / "data" / "quarterly" / "processed"

RULE = {"min_precision": 0.31, "max_alert_rate": 0.22, "beta": 2.0}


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


def select_threshold(y_val, p_val):
    return search_best_threshold_by_recall_priority(
        y_val,
        p_val,
        min_precision=RULE["min_precision"],
        max_alert_rate=RULE["max_alert_rate"],
        beta=RULE["beta"],
    )["thr"]


def verify_logreg():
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
        clf = LogisticRegression(class_weight="balanced", max_iter=3000, random_state=logreg.RANDOM_SEED, **params)
        clf.fit(xtr, y[tr])
        pva = clf.predict_proba(xva)[:, 1]
        thr = select_threshold(y[va], pva)
        row = metric_row("Logistic Regression", y[va], pva, thr)
        key = (row["Recall"], row["Precision"], row["F1"], row["PR-AUC"], row["AUC"])
        if best is None or key > best["key"]:
            best = {"key": key, "clf": clf, "scaler": scaler, "thr": thr}

    pte = best["clf"].predict_proba(best["scaler"].transform(X[te]))[:, 1]
    return metric_row("Logistic Regression", y[te], pte, best["thr"])


def verify_xgboost(retrain=False):
    from xgboost import XGBClassifier

    meta = pd.read_csv(xgb.cfg.META_PATH, encoding="utf-8-sig", low_memory=False)
    data = np.load(xgb.cfg.NPZ_PATH, allow_pickle=True)
    y = data["y"].astype(int)
    X = xgb.flatten(data["Xl"])
    tr, va, te = xgb.split_by_anchor(meta)
    if retrain:
        pos = max(1, int(y[tr].sum()))
        neg = int((y[tr] == 0).sum())
        clf = XGBClassifier(
            n_estimators=600,
            learning_rate=0.03,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            objective="binary:logistic",
            eval_metric="aucpr",
            random_state=xgb.RANDOM_SEED,
            scale_pos_weight=neg / pos,
            n_jobs=4,
        )
        clf.fit(X[tr], y[tr])
    else:
        clf = XGBClassifier(n_jobs=4)
        clf.load_model(ROOT / "results" / "xgboost_verified_model.ubj")
    pva = clf.predict_proba(X[va])[:, 1]
    thr = select_threshold(y[va], pva)
    pte = clf.predict_proba(X[te])[:, 1]
    return metric_row("XGBoost", y[te], pte, thr)


def verify_cnn():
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
    state = torch.load(str(PROC / "cnn_freq_resnet18q_recallprio_best.pt"), map_location=cnn.DEVICE)
    model.load_state_dict(state)
    yv, pv = cnn.predict_probs(model, val_loader)
    yt, pt = cnn.predict_probs(model, test_loader)
    return metric_row("CNN", yt, pt, select_threshold(yv, pv))


def verify_lstm():
    data = np.load(lstm.NPZ_PATH, allow_pickle=True)
    meta = pd.read_csv(lstm.META_PATH, encoding="utf-8-sig", low_memory=False)
    y = data["y"].astype(int)
    X = data["Xl"].astype(np.float32)
    tr, va, te = lstm.split_by_anchor(meta)
    mu, sd = lstm.compute_standardizer(X[tr])
    xva, xte = lstm.apply_standardizer(X[va], mu, sd), lstm.apply_standardizer(X[te], mu, sd)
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
    state = torch.load(str(PROC / "lstm_lstm_attn_freq_recallprio_best.pt"), map_location=lstm.DEVICE)
    model.load_state_dict(state)
    pv, yv, _ = lstm.predict_probs_and_attn(model, val_loader)
    pt, yt, _ = lstm.predict_probs_and_attn(model, test_loader)
    return metric_row("LSTM", yt, pt, select_threshold(yv.astype(int), pv))


def verify_transformer_5y():
    data = np.load(t5y.NPZ_PATH, allow_pickle=True)
    meta = pd.read_csv(t5y.META_PATH)
    y = data["y"].astype(int)
    X = data["Xl"].astype(np.float32)
    tr, va, te = t5y.split_by_anchor(meta)
    _, xva, xte = t5y.standardize_train_only(X[tr], X[va], X[te])
    val_loader = t5y.DataLoader(t5y.XlDataset(xva, y[va]), batch_size=t5y.BATCH_SIZE, shuffle=False)
    test_loader = t5y.DataLoader(t5y.XlDataset(xte, y[te]), batch_size=t5y.BATCH_SIZE, shuffle=False)
    model = t5y.SingleWindowTransformer(in_dim=X.shape[-1]).to(t5y.DEVICE)
    ckpt = torch.load(str(PROC / "ts_transformer_xl_freq_recallprio_best.pt"), map_location=t5y.DEVICE)
    model.load_state_dict(ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt)
    pv, yv, _ = t5y.predict_all(model, val_loader)
    pt, yt, _ = t5y.predict_all(model, test_loader)
    return metric_row("Transformer-5y", yt, pt, select_threshold(yv, pv))


def verify_cstt():
    cstt_base.DEVICE = "cpu"
    result = eval_ckpt(
        ROOT / "final_freeze" / "cstt_semdecomp_coral05_val2021_nomask_v1_recallprio_q_jump2_gate01_best.pt",
        load_split(),
        min_p=RULE["min_precision"],
        max_a=RULE["max_alert_rate"],
        beta=RULE["beta"],
    )
    return {
        "model": "Transformer-135y (best_q)",
        "PR-AUC": result["PR-AUC"],
        "AUC": result["AUC"],
        "Precision": result["Precision"],
        "Recall": result["Recall"],
        "F1": result["F1"],
        "threshold": result["Threshold"],
        "AlertRate": result["AlertRate"],
    }


MODEL_RUNNERS = [
    ("logreg", "Logistic Regression", verify_logreg),
    ("xgboost", "XGBoost", verify_xgboost),
    ("cnn", "CNN", verify_cnn),
    ("lstm", "LSTM", verify_lstm),
    ("transformer_5y", "Transformer-5y", verify_transformer_5y),
    ("transformer_135y", "Transformer-135y (best_q)", verify_cstt),
]

MODEL_ALIASES = {
    "all": "all",
    "logreg": "logreg",
    "logistic": "logreg",
    "logistic_regression": "logreg",
    "logistic regression": "logreg",
    "xgb": "xgboost",
    "xgboost": "xgboost",
    "cnn": "cnn",
    "lstm": "lstm",
    "t5": "transformer_5y",
    "5y": "transformer_5y",
    "transformer-5y": "transformer_5y",
    "transformer_5y": "transformer_5y",
    "t135": "transformer_135y",
    "135y": "transformer_135y",
    "transformer-135y": "transformer_135y",
    "transformer_135y": "transformer_135y",
    "transformer_cstt": "transformer_135y",
    "cstt": "transformer_135y",
}


def resolve_models(model_arg):
    raw = [x.strip() for x in str(model_arg).split(",") if x.strip()]
    if not raw or any(MODEL_ALIASES.get(x.lower(), x.lower()) == "all" for x in raw):
        return [key for key, _, _ in MODEL_RUNNERS]
    keys = []
    for item in raw:
        key = MODEL_ALIASES.get(item.lower())
        if key is None:
            choices = ", ".join([key for key, _, _ in MODEL_RUNNERS])
            raise SystemExit(f"Unknown model '{item}'. Choices: all, {choices}")
        if key not in keys:
            keys.append(key)
    return keys


def run_selected(model_keys, retrain_xgboost=False):
    runners = {key: runner for key, _, runner in MODEL_RUNNERS}
    runners["xgboost"] = partial(verify_xgboost, retrain=retrain_xgboost)
    return compare([runners[key]() for key in model_keys])


def save_outputs(actual_df, checks, model_keys):
    if set(model_keys) == {key for key, _, _ in MODEL_RUNNERS}:
        out_csv = OUT_CSV
        out_json = OUT_JSON
    else:
        suffix = "_".join(model_keys)
        out_csv = OUT_CSV.parent / f"paper_quarterly_verified_{suffix}.csv"
        out_json = OUT_JSON.parent / f"paper_quarterly_verification_{suffix}.json"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    actual_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    out_json.write_text(json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_csv, out_json


def print_report(actual_df, checks, out_csv, out_json):
    print(actual_df.to_string(index=False))
    print(f"\nSaved: {out_csv}")
    print(f"Saved: {out_json}")
    if not all(x["ok"] for x in checks):
        raise SystemExit("Quarterly verification differs from paper metrics.")
    print("\nQuarterly verification OK: selected metrics match paper table within 5e-4.")


def run_one_cli(model_name):
    model_keys = resolve_models(model_name)
    actual_df, checks = run_selected(model_keys)
    out_csv, out_json = save_outputs(actual_df, checks, model_keys)
    print_report(actual_df, checks, out_csv, out_json)


def compare(actual):
    expected = pd.read_csv(EXPECTED_CSV)
    actual_df = pd.DataFrame(actual)
    keys = ["PR-AUC", "AUC", "Precision", "Recall", "F1", "threshold", "AlertRate"]
    checks = []
    for _, exp in expected[expected["model"].isin(actual_df["model"])].iterrows():
        act = actual_df[actual_df["model"] == exp["model"]].iloc[0]
        row = {"model": exp["model"], "ok": True}
        for k in keys:
            diff = abs(float(act[k]) - float(exp[k]))
            row[f"{k}_diff"] = diff
            if diff > 5e-4:
                row["ok"] = False
        checks.append(row)
    return actual_df, checks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default="all",
        help="all, logreg, xgboost, cnn, lstm, transformer_5y, transformer_135y; comma-separated is allowed.",
    )
    parser.add_argument("--retrain-xgboost", action="store_true",
                        help="Fit XGBoost instead of loading the verified checkpoint.")
    args = parser.parse_args()
    model_keys = resolve_models(args.model)
    actual_df, checks = run_selected(model_keys, retrain_xgboost=args.retrain_xgboost)
    out_csv, out_json = save_outputs(actual_df, checks, model_keys)
    print_report(actual_df, checks, out_csv, out_json)


if __name__ == "__main__":
    main()
