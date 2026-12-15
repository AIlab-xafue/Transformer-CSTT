# -*- coding: utf-8 -*-
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import precision_recall_fscore_support

import Transformer_135y_single_train as base
from recall_priority_utils import search_best_threshold_by_recall_priority


ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "outputs"
PROC_DIR = ROOT.parents[1] / "data" / "quarterly" / "processed"


def load_split():
    base.PROCESSED_DIR = str(PROC_DIR)
    base.NPZ_PATH = str(PROC_DIR / "dataset_windows.npz")
    base.META_CSV = str(PROC_DIR / "meta.csv")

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


def normalize_sd(sd):
    k0 = next(iter(sd.keys()))
    if k0.startswith("core."):
        return {k[5:]: v for k, v in sd.items() if k.startswith("core.")}
    return sd


def infer_templates(name):
    n = name.lower()
    t = []
    if "jump2" in n:
        t.append({"d_model": 160, "n_head_time": 8, "n_head_scale": 8, "sem": False})
    if "optv2_b0" in n:
        t.append({"d_model": 128, "n_head_time": 4, "n_head_scale": 4, "sem": True})
    t.extend(
        [
            {"d_model": 128, "n_head_time": 4, "n_head_scale": 4, "sem": False},
            {"d_model": 128, "n_head_time": 4, "n_head_scale": 4, "sem": True},
            {"d_model": 160, "n_head_time": 8, "n_head_scale": 8, "sem": False},
        ]
    )
    out = []
    seen = set()
    for x in t:
        k = (x["d_model"], x["n_head_time"], x["n_head_scale"], x["sem"])
        if k not in seen:
            seen.add(k)
            out.append(x)
    return out


def eval_ckpt(ckpt_path, split, min_p=0.31, max_a=0.22, beta=2.0):
    Xs_va, Xm_va, Xl_va, y_va, yr_va, Xs_te, Xm_te, Xl_te, y_te, yr_te = split
    ck = torch.load(str(ckpt_path), map_location=base.DEVICE)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    sd = normalize_sd(sd)

    last_err = None
    for t in infer_templates(ckpt_path.name):
        try:
            base.D_MODEL = int(t["d_model"])
            base.N_HEAD_TIME = int(t["n_head_time"])
            base.N_HEAD_SCALE = int(t["n_head_scale"])
            if "USE_SEMANTIC_DECOMP" in base.__dict__:
                base.USE_SEMANTIC_DECOMP = bool(t["sem"])

            model = base.CSTT_5ySampleGate(in_dim=base.IN_DIM, d_model=base.D_MODEL).to(base.DEVICE)
            model.load_state_dict(sd, strict=True)

            val_loader = base.DataLoader(
                base.MultiWinDataset(Xs_va, Xm_va, Xl_va, yr_va, y_va), batch_size=base.BATCH_SIZE, shuffle=False
            )
            test_loader = base.DataLoader(
                base.MultiWinDataset(Xs_te, Xm_te, Xl_te, yr_te, y_te), batch_size=base.BATCH_SIZE, shuffle=False
            )
            te_auc, te_pr, yt, pt, _ = base.eval_epoch(model, test_loader)
            _, _, yv, pv, _ = base.eval_epoch(model, val_loader)
            sel = search_best_threshold_by_recall_priority(yv, pv, min_precision=min_p, max_alert_rate=max_a, beta=beta)
            yp = (pt >= sel["thr"]).astype(int)
            p, r, f1, _ = precision_recall_fscore_support(yt, yp, average="binary", zero_division=0)
            return {
                "ok": True,
                "checkpoint": ckpt_path.name,
                "template": t,
                "AUC": float(te_auc),
                "PR-AUC": float(te_pr),
                "Precision": float(p),
                "Recall": float(r),
                "F1": float(f1),
                "Threshold": float(sel["thr"]),
                "AlertRate": float(yp.mean()),
                "TP": int(((yp == 1) & (yt == 1)).sum()),
                "FP": int(((yp == 1) & (yt == 0)).sum()),
                "rule_min_precision": float(min_p),
                "rule_max_alert_rate": float(max_a),
                "rule_beta": float(beta),
            }
        except Exception as e:
            last_err = e
            continue
    return {"ok": False, "checkpoint": ckpt_path.name, "error": str(last_err)}


def main():
    split = load_split()
    ckpts = sorted(OUT_DIR.glob("cstt_semdecomp_coral05_val2021_nomask_v1_recallprio_q_*_best.pt"))
    rows = []
    for p in ckpts:
        r = eval_ckpt(p, split, min_p=0.31, max_a=0.22, beta=2.0)
        if r["ok"]:
            rows.append(r)
            print(f"[OK] {r['checkpoint']} | PR-AUC={r['PR-AUC']:.4f} | AUC={r['AUC']:.4f}")
        else:
            print(f"[SKIP] {r['checkpoint']} | {r['error']}")

    rows.sort(key=lambda x: x["PR-AUC"], reverse=True)
    out_csv = OUT_DIR / "quarterly_single_checkpoint_verify.csv"
    out_json = OUT_DIR / "quarterly_single_checkpoint_verify_best.json"
    pd.DataFrame(rows).to_csv(out_csv, index=False, encoding="utf-8-sig")
    out_json.write_text(json.dumps(rows[0] if rows else {}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved: {out_csv}")
    print(f"Saved: {out_json}")
    if rows:
        print(f"BEST => {rows[0]['checkpoint']} PR-AUC={rows[0]['PR-AUC']:.4f}")


if __name__ == "__main__":
    main()
