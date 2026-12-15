# -*- coding: utf-8 -*-
import argparse
from functools import partial
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score


ROOT = Path(__file__).resolve().parent
OUT_DIR = Path(__file__).resolve().parent / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_module(module_name: str, file_name: str):
    path = ROOT / file_name
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def safe_torch_load(torch_module, ckpt_path, device):
    try:
        return torch_module.load(ckpt_path, map_location=device, weights_only=True)
    except TypeError:
        return torch_module.load(ckpt_path, map_location=device)


def calc_metrics(y_true, y_prob, thr):
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    y_pred = (y_prob >= thr).astype(int)

    auc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else np.nan
    pr_auc = average_precision_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else np.nan
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(thr),
        "AUC": float(auc),
        "PR-AUC": float(pr_auc),
        "Precision": float(p),
        "Recall": float(r),
        "F1": float(f1),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "AlertRate": float(y_pred.mean()),
    }


def search_max_recall_under_precision_floor(y_true, y_prob, precision_floor):
    thrs = np.linspace(0.01, 0.99, 99)
    rows = []
    for thr in thrs:
        y_pred = (y_prob >= thr).astype(int)
        p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
        rows.append({"thr": float(thr), "precision": float(p), "recall": float(r), "f1": float(f1)})

    df = pd.DataFrame(rows)
    ok = df[df["precision"] >= precision_floor]
    if ok.empty:
        pick = df.sort_values(by=["precision", "recall", "f1", "thr"], ascending=[False, False, False, True]).iloc[0]
    else:
        pick = ok.sort_values(by=["recall", "precision", "f1", "thr"], ascending=[False, False, False, True]).iloc[0]
    return float(pick["thr"])


def get_probs_logreg():
    mod = load_module("logreg_mod", "Logistic_Regression.py")
    meta = pd.read_csv(mod.META_PATH, encoding="utf-8-sig", low_memory=False)
    data = np.load(mod.NPZ_PATH, allow_pickle=True)
    y = data["y"].astype(int)
    train_idx, val_idx, test_idx = mod.split_by_anchor(meta)
    X = mod.build_features(data, mode=mod.FEATURE_MODE)
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    grid = []
    for c in [0.01, 0.1, 1.0, 10.0, 100.0]:
        grid.append({"solver": "lbfgs", "penalty": "l2", "C": c})
    for c in [0.01, 0.1, 1.0, 10.0]:
        grid.append({"solver": "liblinear", "penalty": "l1", "C": c})

    best = {"val_prauc": -1, "clf": None, "scaler": None, "val_prob": None}
    for params in grid:
        clf, scaler, val_prob, _, val_prauc = mod.fit_eval_logreg(X_train, y_train, X_val, y_val, params)
        if val_prauc > best["val_prauc"]:
            best = {"val_prauc": float(val_prauc), "clf": clf, "scaler": scaler, "val_prob": val_prob}

    test_prob = best["clf"].predict_proba(best["scaler"].transform(X_test))[:, 1]
    return y_val, best["val_prob"], y_test, test_prob


def get_probs_xgboost(retrain=False):
    mod = load_module("xgb_mod", "XGBoost.py")
    from xgboost import XGBClassifier

    meta = pd.read_csv(mod.META_PATH, encoding="utf-8-sig", low_memory=False)
    data = np.load(mod.NPZ_PATH, allow_pickle=True)
    y = data["y"].astype(int)
    train_idx, val_idx, test_idx = mod.split_by_anchor(meta)
    X = mod.build_l5_only_features(data)

    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    if not retrain:
        clf = XGBClassifier(n_jobs=4)
        clf.load_model(ROOT / "results" / "xgboost_verified_model.ubj")
        return y_val, clf.predict_proba(X_val)[:, 1], y_test, clf.predict_proba(X_test)[:, 1]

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
        random_state=getattr(mod, "RANDOM_SEED", 42),
        scale_pos_weight=spw,
        n_jobs=4,
    )
    clf.fit(X_train, y_train)
    return y_val, clf.predict_proba(X_val)[:, 1], y_test, clf.predict_proba(X_test)[:, 1]


def get_probs_cnn():
    mod = load_module("cnn_mod", "CNN.py")
    ckpt_path = Path(mod.PROCESSED_DIR) / f"{mod.MODEL_TAG}_best.pt"
    data = np.load(mod.NPZ_PATH, allow_pickle=True)
    meta = pd.read_csv(mod.META_PATH)

    X = data["Xl"].astype(np.float32)
    y = data["y"].astype(int)
    tr_idx, va_idx, te_idx = mod.split_by_anchor(meta)
    X_tr, y_tr = X[tr_idx], y[tr_idx]
    X_va, y_va = X[va_idx], y[va_idx]
    X_te, y_te = X[te_idx], y[te_idx]

    mean = X_tr.mean(axis=0)
    std = np.where(X_tr.std(axis=0) < 1e-6, 1.0, X_tr.std(axis=0))
    Z_va = mod.zscore_float_map(X_va, mean, std, mod.CLIP_Z)
    Z_te = mod.zscore_float_map(X_te, mean, std, mod.CLIP_Z)

    pos_map = list(range(Z_va.shape[-1]))
    I_va = mod.tabular_to_grid_5ch(Z_va, pos_map, mod.GRID)
    I_te = mod.tabular_to_grid_5ch(Z_te, pos_map, mod.GRID)

    def up(img):
        t = mod.torch.tensor(img, dtype=mod.torch.float32)
        t = mod.F.interpolate(t, size=(mod.UPSAMP, mod.UPSAMP), mode="bilinear", align_corners=False)
        return t.numpy()

    I_va = up(I_va)
    I_te = up(I_te)
    val_loader = mod.DataLoader(mod.ImgDataset(I_va, y_va), batch_size=mod.BATCH_SIZE, shuffle=False)
    test_loader = mod.DataLoader(mod.ImgDataset(I_te, y_te), batch_size=mod.BATCH_SIZE, shuffle=False)
    model = mod.ResNet18Quarter5ch().to(mod.DEVICE)
    model.load_state_dict(safe_torch_load(mod.torch, str(ckpt_path), mod.DEVICE))
    val_y, val_prob = mod.predict_probs(model, val_loader)
    test_y, test_prob = mod.predict_probs(model, test_loader)
    return val_y.astype(int), val_prob, test_y.astype(int), test_prob


def get_probs_lstm():
    mod = load_module("lstm_mod", "lstm_finally.py")
    ckpt_path = Path(mod.PROCESSED_DIR) / f"lstm_{mod.MODEL_TAG}_best.pt"
    meta = pd.read_csv(mod.META_PATH, encoding="utf-8-sig", low_memory=False)
    data = np.load(mod.NPZ_PATH, allow_pickle=True)
    X = data["Xl"].astype(np.float32)
    y = data["y"].astype(int)
    train_idx, val_idx, test_idx = mod.split_by_anchor(meta)
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    X_test, y_test = X[test_idx], y[test_idx]
    mu, std = mod.compute_standardizer(X_train)
    X_val = mod.apply_standardizer(X_val, mu, std).astype(np.float32)
    X_test = mod.apply_standardizer(X_test, mu, std).astype(np.float32)
    val_loader = mod.DataLoader(mod.SeqDataset(X_val, y_val), batch_size=mod.BATCH_SIZE, shuffle=False)
    test_loader = mod.DataLoader(mod.SeqDataset(X_test, y_test), batch_size=mod.BATCH_SIZE, shuffle=False)
    model = mod.Step5BNBiLSTMAttn(
        input_dim=X_train.shape[-1],
        proj_dim=mod.PROJ_DIM,
        hidden_dim=mod.HIDDEN_SIZE,
        num_layers=mod.NUM_LAYERS,
        dropout=mod.DROPOUT,
        bidirectional=mod.BIDIRECTIONAL,
    ).to(mod.DEVICE)
    state = safe_torch_load(mod.torch, str(ckpt_path), mod.DEVICE)
    if isinstance(state, dict) and "model_state_dict" in state:
        model.load_state_dict(state["model_state_dict"])
    else:
        model.load_state_dict(state)
    val_prob, val_y, _ = mod.predict_probs_and_attn(model, val_loader)
    test_prob, test_y, _ = mod.predict_probs_and_attn(model, test_loader)
    return val_y.astype(int), val_prob, test_y.astype(int), test_prob


def get_probs_transformer_5y():
    mod = load_module("t5_mod", "transformer_5y.py")
    ckpt_path = Path(mod.PROCESSED_DIR) / f"{mod.MODEL_TAG}_best.pt"
    data = np.load(mod.NPZ_PATH, allow_pickle=True)
    meta = pd.read_csv(mod.META_PATH)
    X = data["Xl"].astype(np.float32)
    y = data["y"].astype(int)
    tr_idx, va_idx, te_idx = mod.split_by_anchor(meta)
    X_tr, X_va, X_te = X[tr_idx], X[va_idx], X[te_idx]
    y_va, y_te = y[va_idx], y[te_idx]
    _, X_va, X_te = mod.standardize_train_only(X_tr, X_va, X_te)
    val_loader = mod.DataLoader(mod.XlDataset(X_va, y_va), batch_size=mod.BATCH_SIZE, shuffle=False)
    test_loader = mod.DataLoader(mod.XlDataset(X_te, y_te), batch_size=mod.BATCH_SIZE, shuffle=False)
    model = mod.SingleWindowTransformer(in_dim=X.shape[-1]).to(mod.DEVICE)
    ckpt = safe_torch_load(mod.torch, str(ckpt_path), mod.DEVICE)
    if isinstance(ckpt, dict) and "model" in ckpt:
        model.load_state_dict(ckpt["model"])
    else:
        model.load_state_dict(ckpt)
    val_prob, val_y, _ = mod.predict_all(model, val_loader)
    test_prob, test_y, _ = mod.predict_all(model, test_loader)
    return val_y.astype(int), val_prob, test_y.astype(int), test_prob


def get_probs_full_ours():
    mod = load_module("full_mod", "Transformer_135y.py")
    # Paper Table 1 uses the final annual CSTT checkpoint selected in the
    # auto_h05/search_s04 round, not the earlier default MODEL_TAG checkpoint.
    ckpt_path = Path(mod.PROCESSED_DIR) / "cstt_semdecomp_coral05_auto_h05_best.pt"
    data = np.load(mod.NPZ_PATH, allow_pickle=True)
    meta = pd.read_csv(mod.META_CSV)
    Xs, Xm, Xl, y = data["Xs"], data["Xm"], data["Xl"], data["y"]
    years = meta["anchor_year"].values.astype(int)
    anchor_year = meta["anchor_year"].to_numpy()
    train_idx = np.where(anchor_year <= mod.TRAIN_MAX_YEAR)[0]
    val_idx = np.where(anchor_year == mod.VAL_YEAR)[0]
    test_idx = np.where(anchor_year >= mod.TEST_MIN_YEAR)[0]

    Xs_tr, Xs_va, Xs_te = Xs[train_idx], Xs[val_idx], Xs[test_idx]
    Xm_tr, Xm_va, Xm_te = Xm[train_idx], Xm[val_idx], Xm[test_idx]
    Xl_tr, Xl_va, Xl_te = Xl[train_idx], Xl[val_idx], Xl[test_idx]
    y_va, y_te = y[val_idx], y[test_idx]
    yr_va, yr_te = years[val_idx], years[test_idx]
    Xs_tr, Xs_va, Xs_te = mod.standardize_train_only(Xs_tr, Xs_va, Xs_te)
    Xm_tr, Xm_va, Xm_te = mod.standardize_train_only(Xm_tr, Xm_va, Xm_te)
    Xl_tr, Xl_va, Xl_te = mod.standardize_train_only(Xl_tr, Xl_va, Xl_te)

    val_loader = mod.DataLoader(mod.MultiWinDataset(Xs_va, Xm_va, Xl_va, yr_va, y_va), batch_size=mod.BATCH_SIZE, shuffle=False)
    test_loader = mod.DataLoader(mod.MultiWinDataset(Xs_te, Xm_te, Xl_te, yr_te, y_te), batch_size=mod.BATCH_SIZE, shuffle=False)

    model = mod.CSTT_5ySampleGate(in_dim=mod.IN_DIM, d_model=mod.D_MODEL).to(mod.DEVICE)
    ckpt = safe_torch_load(mod.torch, str(ckpt_path), mod.DEVICE)
    model.load_state_dict(ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt)
    _, _, yv, pv, _ = mod.eval_epoch(model, val_loader)
    _, _, yt, pt, _ = mod.eval_epoch(model, test_loader)
    return yv.astype(int), pv, yt.astype(int), pt


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--precision-floors", type=str, default="0.31")
    parser.add_argument("--retrain-xgboost", action="store_true",
                        help="Fit XGBoost instead of loading the verified checkpoint.")
    return parser.parse_args()


def main():
    args = parse_args()
    floors = [float(x.strip()) for x in args.precision_floors.split(",") if x.strip()]

    model_getters = [
        ("Logistic Regression", get_probs_logreg),
        ("XGBoost", partial(get_probs_xgboost, retrain=args.retrain_xgboost)),
        ("CNN", get_probs_cnn),
        ("LSTM", get_probs_lstm),
        ("Transformer-5y", get_probs_transformer_5y),
        ("Transformer-135y", get_probs_full_ours),
    ]

    cache = {}
    for name, fn in model_getters:
        yv, pv, yt, pt = fn()
        cache[name] = (yv, pv, yt, pt)

    rows = []
    for floor in floors:
        for name, _ in model_getters:
            yv, pv, yt, pt = cache[name]
            thr = search_max_recall_under_precision_floor(yv, pv, precision_floor=floor)
            metr = calc_metrics(yt, pt, thr)
            metr["model"] = name
            metr["precision_floor"] = floor
            rows.append(metr)

    df = pd.DataFrame(rows)
    out_csv = OUT_DIR / "main_models_unified_eval.csv"
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    for floor in floors:
        d = df[df["precision_floor"] == floor].sort_values(by=["Recall", "PR-AUC", "AUC"], ascending=[False, False, False])
        print("\n" + "=" * 90)
        print(f"precision_floor={floor:.2f}")
        print("=" * 90)
        print(d[["model", "PR-AUC", "Precision", "Recall", "F1", "threshold"]].to_string(index=False))

    summary = []
    for floor in floors:
        d = df[df["precision_floor"] == floor]
        top_pr = d.sort_values(by=["PR-AUC", "Recall"], ascending=[False, False]).iloc[0]
        top_recall = d.sort_values(by=["Recall", "PR-AUC"], ascending=[False, False]).iloc[0]
        ours = d[d["model"] == "Transformer-135y"].iloc[0]
        summary.append(
            {
                "precision_floor": floor,
                "top_PR-AUC_model": top_pr["model"],
                "top_PR-AUC": float(top_pr["PR-AUC"]),
                "top_Recall_model": top_recall["model"],
                "top_Recall": float(top_recall["Recall"]),
                "ours_PR-AUC": float(ours["PR-AUC"]),
                "ours_Recall": float(ours["Recall"]),
                "ours_Precision": float(ours["Precision"]),
                "ours_threshold": float(ours["threshold"]),
            }
        )
    out_json = OUT_DIR / "main_models_unified_summary.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved: {out_csv}")
    print(f"Saved: {out_json}")


if __name__ == "__main__":
    main()
