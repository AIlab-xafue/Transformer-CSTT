# -*- coding: utf-8 -*-
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader, WeightedRandomSampler

import Transformer_135y as base


EXP_TAG = "cstt_semdecomp_coral05_auto_h05"

# This is the configuration that produced the archived paper checkpoint.
SAMPLER_POSITIVE_TARGET = 0.14
POS_WEIGHT_SCALE = 0.60
RANK_LOSS_WEIGHT = 0.0
RANK_MARGIN = 0.0
MAX_RANK_PAIRS = 2048

VAL_MIN_PRECISION = 0.32
VAL_MAX_ALERT_RATE = 0.20
VAL_RECALL_BETA = 2.0
PRAUC_TOLERANCE = 0.004
PRAUC_HARD_DROP = 0.010

DEFAULT_EPOCHS = 10
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "outputs" / "auto_h05_train_source"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=base.BATCH_SIZE)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def build_weighted_sampler(y: np.ndarray, positive_target: float) -> WeightedRandomSampler:
    y = np.asarray(y).astype(int)
    pos_mask = y == 1
    neg_mask = ~pos_mask
    n_pos = int(pos_mask.sum())
    n_neg = int(neg_mask.sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Training split must contain both positive and negative samples.")

    pos_per_sample = positive_target / n_pos
    neg_per_sample = (1.0 - positive_target) / n_neg
    weights = np.where(pos_mask, pos_per_sample, neg_per_sample).astype(np.float64)
    return WeightedRandomSampler(
        weights=torch.tensor(weights, dtype=torch.double),
        num_samples=len(y),
        replacement=True,
    )


def pairwise_ranking_loss(logits: torch.Tensor, targets: torch.Tensor, max_pairs: int, margin: float) -> torch.Tensor:
    if RANK_LOSS_WEIGHT <= 0:
        return logits.new_tensor(0.0)

    pos_logits = logits[targets > 0.5]
    neg_logits = logits[targets <= 0.5]
    if pos_logits.numel() == 0 or neg_logits.numel() == 0:
        return logits.new_tensor(0.0)

    max_pos = min(pos_logits.numel(), int(np.sqrt(max_pairs)) or 1)
    max_neg = min(neg_logits.numel(), max(max_pairs // max_pos, 1))
    if pos_logits.numel() > max_pos:
        pos_logits = pos_logits[torch.randperm(pos_logits.numel(), device=logits.device)[:max_pos]]
    if neg_logits.numel() > max_neg:
        neg_logits = neg_logits[torch.randperm(neg_logits.numel(), device=logits.device)[:max_neg]]

    diff = pos_logits[:, None] - neg_logits[None, :]
    return F.softplus(-(diff - margin)).mean()


def search_threshold_by_constraints(y_true: np.ndarray, y_prob: np.ndarray):
    thrs = np.linspace(0.01, 0.99, 99)
    best = None
    fallback = None
    beta2 = VAL_RECALL_BETA * VAL_RECALL_BETA

    for thr in thrs:
        y_pred = (y_prob >= thr).astype(int)
        p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
        denom = beta2 * p + r
        f2 = 0.0 if denom == 0 else (1.0 + beta2) * p * r / denom
        alert_rate = float(y_pred.mean())
        row = {
            "thr": float(thr),
            "precision": float(p),
            "recall": float(r),
            "f1": float(f1),
            "f2": float(f2),
            "alert_rate": alert_rate,
            "feasible": bool(p >= VAL_MIN_PRECISION and alert_rate <= VAL_MAX_ALERT_RATE),
        }

        if fallback is None:
            fallback = row
        else:
            row_key = (row["precision"], row["recall"], row["f2"], -row["thr"])
            fallback_key = (fallback["precision"], fallback["recall"], fallback["f2"], -fallback["thr"])
            if row_key > fallback_key:
                fallback = row

        if not row["feasible"]:
            continue
        if best is None:
            best = row
            continue

        row_key = (row["recall"], row["f2"], row["precision"], -row["alert_rate"], -row["thr"])
        best_key = (best["recall"], best["f2"], best["precision"], -best["alert_rate"], -best["thr"])
        if row_key > best_key:
            best = row

    return best if best is not None else fallback


def should_replace_checkpoint(current_best: dict | None, candidate: dict) -> bool:
    if current_best is None:
        return True

    pr_diff = candidate["val_pr"] - current_best["val_pr"]
    if pr_diff > PRAUC_TOLERANCE:
        return True
    if pr_diff < -PRAUC_HARD_DROP:
        return False
    if pr_diff >= -PRAUC_TOLERANCE:
        cand_key = (
            int(candidate["val_sel"]["feasible"]),
            candidate["val_sel"]["recall"],
            candidate["val_sel"]["f2"],
            candidate["val_sel"]["precision"],
            candidate["val_auc"],
            -candidate["val_sel"]["alert_rate"],
        )
        best_key = (
            int(current_best["val_sel"]["feasible"]),
            current_best["val_sel"]["recall"],
            current_best["val_sel"]["f2"],
            current_best["val_sel"]["precision"],
            current_best["val_auc"],
            -current_best["val_sel"]["alert_rate"],
        )
        return cand_key > best_key

    return False


def summarize_operating_point(y_true: np.ndarray, y_prob: np.ndarray, thr: float):
    y_pred = (y_prob >= thr).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(thr),
        "precision": float(p),
        "recall": float(r),
        "f1": float(f1),
        "alert_rate": float(y_pred.mean()),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def main():
    args = parse_args()
    device = args.device
    epochs = 1 if args.smoke_test else args.epochs
    batch_size = min(args.batch_size, 128) if args.smoke_test else args.batch_size
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    base.DEVICE = device
    base.set_seed(base.SEED)

    print(f"DEVICE = {device}")
    print(f"EXP_TAG = {EXP_TAG}")
    print(f"Output dir = {out_dir}")
    print(
        f"Sampler={SAMPLER_POSITIVE_TARGET:.2f} | pos_weight_scale={POS_WEIGHT_SCALE:.2f} | "
        f"rank_loss_weight={RANK_LOSS_WEIGHT:.2f}"
    )
    print(
        f"VAL rule = maximize recall under precision>={VAL_MIN_PRECISION:.2f} "
        f"and alert_rate<={VAL_MAX_ALERT_RATE:.2f}, with PR-AUC guardrail"
    )

    data = np.load(base.NPZ_PATH, allow_pickle=True)
    meta = pd.read_csv(base.META_CSV)
    Xs, Xm, Xl, y = data["Xs"], data["Xm"], data["Xl"], data["y"]
    years = meta["anchor_year"].values.astype(int)
    anchor_year = meta["anchor_year"].to_numpy()

    train_idx = np.where(anchor_year <= base.TRAIN_MAX_YEAR)[0]
    val_idx = np.where(anchor_year == base.VAL_YEAR)[0]
    test_idx = np.where(anchor_year >= base.TEST_MIN_YEAR)[0]

    Xs_tr, Xs_va, Xs_te = Xs[train_idx], Xs[val_idx], Xs[test_idx]
    Xm_tr, Xm_va, Xm_te = Xm[train_idx], Xm[val_idx], Xm[test_idx]
    Xl_tr, Xl_va, Xl_te = Xl[train_idx], Xl[val_idx], Xl[test_idx]
    y_tr, y_va, y_te = y[train_idx], y[val_idx], y[test_idx]
    yr_tr, yr_va, yr_te = years[train_idx], years[val_idx], years[test_idx]

    Xs_tr, Xs_va, Xs_te = base.standardize_train_only(Xs_tr, Xs_va, Xs_te)
    Xm_tr, Xm_va, Xm_te = base.standardize_train_only(Xm_tr, Xm_va, Xm_te)
    Xl_tr, Xl_va, Xl_te = base.standardize_train_only(Xl_tr, Xl_va, Xl_te)

    neg = int((y_tr == 0).sum())
    pos = max(1, int((y_tr == 1).sum()))
    pos_weight = (neg / pos) * POS_WEIGHT_SCALE

    train_loader = DataLoader(
        base.MultiWinDataset(Xs_tr, Xm_tr, Xl_tr, yr_tr, y_tr),
        batch_size=batch_size,
        sampler=build_weighted_sampler(y_tr, SAMPLER_POSITIVE_TARGET),
        drop_last=False,
    )
    val_loader = DataLoader(base.MultiWinDataset(Xs_va, Xm_va, Xl_va, yr_va, y_va), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(base.MultiWinDataset(Xs_te, Xm_te, Xl_te, yr_te, y_te), batch_size=batch_size, shuffle=False)

    model = base.CSTT_5ySampleGate(in_dim=base.IN_DIM, d_model=base.D_MODEL).to(device)
    loss_fn = base.FocalWithLogitsLoss(
        alpha_pos=base.FOCAL_ALPHA_POS,
        gamma=base.FOCAL_GAMMA,
        pos_weight=pos_weight,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=base.LR, weight_decay=base.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=base.LR_FACTOR,
        patience=base.LR_PLATEAU_PATIENCE,
        min_lr=base.MIN_LR,
    )

    ckpt_path = out_dir / f"{EXP_TAG}_best.pt"
    metrics_path = out_dir / f"{EXP_TAG}_metrics.json"
    history_path = out_dir / f"{EXP_TAG}_history.json"

    print(f"Split sizes: train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}")
    print(f"PosRate Train/Val/Test: {y_tr.mean():.6f} / {y_va.mean():.6f} / {y_te.mean():.6f}")
    print(f"Train class counts: neg={neg}, pos={pos}; pos_weight={pos_weight:.4f}")

    history = []
    best_state = None
    best_epoch = -1
    bad = 0

    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0

        for Xs_b, Xm_b, Xl_b, yr_b, y_b in train_loader:
            Xs_b, Xm_b, Xl_b = Xs_b.to(device), Xm_b.to(device), Xl_b.to(device)
            yr_b, y_b = yr_b.to(device), y_b.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits, _, w, gate, rep = model(Xs_b, Xm_b, Xl_b, return_repr=True)
            loss = loss_fn(logits, y_b)
            loss = loss + RANK_LOSS_WEIGHT * pairwise_ranking_loss(logits, y_b, MAX_RANK_PAIRS, RANK_MARGIN)

            if base.LAMBDA_GATE > 0:
                loss = loss + base.LAMBDA_GATE * (gate.mean() - base.TARGET_GATE).pow(2)
            if base.LAMBDA_W_UNIFORM > 0:
                u = torch.full_like(w, 1.0 / w.size(1))
                kl = (w * (torch.log(w + 1e-8) - torch.log(u + 1e-8))).sum(dim=1).mean()
                loss = loss + base.LAMBDA_W_UNIFORM * kl
            if base.LAMBDA_CORAL > 0:
                loss = loss + base.LAMBDA_CORAL * base.coral_year_loss(rep, yr_b)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), base.GRAD_CLIP)
            optimizer.step()
            total_loss += float(loss.detach().cpu().item()) * Xs_b.size(0)

        train_loss = total_loss / len(train_loader.dataset)
        val_auc, val_pr, yv, pv, ex = base.eval_epoch(model, val_loader)
        val_sel = search_threshold_by_constraints(yv, pv)
        scheduler.step(val_pr)
        lr_now = optimizer.param_groups[0]["lr"]

        row = {
            "epoch": ep,
            "lr": lr_now,
            "train_loss": train_loss,
            "val_auc": float(val_auc),
            "val_pr": float(val_pr),
            "val_sel": val_sel,
            "gate_mean": float(ex["gate_mean"]),
        }
        history.append(row)

        print(
            f"Epoch {ep:03d} | lr={lr_now:.2e} | train_loss={train_loss:.4f} | "
            f"VAL AUC={val_auc:.4f} | VAL PR-AUC={val_pr:.4f} | "
            f"Recall={val_sel['recall']:.4f} | Precision={val_sel['precision']:.4f} | "
            f"AlertRate={val_sel['alert_rate']:.4f} | feasible={val_sel['feasible']} | "
            f"gate_mean={ex['gate_mean']:.3f}"
        )

        candidate = {"epoch": ep, "val_auc": float(val_auc), "val_pr": float(val_pr), "val_sel": dict(val_sel)}
        if should_replace_checkpoint(best_state, candidate):
            best_state = candidate
            best_epoch = ep
            bad = 0
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": ep,
                    "val_auc": float(val_auc),
                    "val_pr": float(val_pr),
                    "val_sel": dict(val_sel),
                },
                ckpt_path,
            )
        else:
            bad += 1
            if not args.smoke_test and bad >= base.EARLY_STOP_PATIENCE:
                print(f"[EARLY STOP] no selected-checkpoint improvement for {base.EARLY_STOP_PATIENCE} epochs. Best epoch={best_epoch}")
                break

    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    print(f"\nLoaded best checkpoint from {ckpt_path} (epoch={ckpt['epoch']}, val_PR-AUC={ckpt['val_pr']:.4f})")
    print(f"[VAL] Selected operating point: {ckpt['val_sel']}")

    _, _, yv, pv, _ = base.eval_epoch(model, val_loader)
    val_op = summarize_operating_point(yv, pv, ckpt["val_sel"]["thr"])
    te_auc, te_pr, yt, pt, ex = base.eval_epoch(model, test_loader)
    test_op = summarize_operating_point(yt, pt, ckpt["val_sel"]["thr"])

    results = {
        "exp_tag": EXP_TAG,
        "device": device,
        "sampler_positive_target": SAMPLER_POSITIVE_TARGET,
        "pos_weight_scale": POS_WEIGHT_SCALE,
        "rank_loss_weight": RANK_LOSS_WEIGHT,
        "rank_margin": RANK_MARGIN,
        "val_constraints": {
            "min_precision": VAL_MIN_PRECISION,
            "max_alert_rate": VAL_MAX_ALERT_RATE,
            "beta": VAL_RECALL_BETA,
            "prauc_tolerance": PRAUC_TOLERANCE,
        },
        "best_checkpoint": ckpt["epoch"],
        "val_auc": float(ckpt["val_auc"]),
        "val_pr": float(ckpt["val_pr"]),
        "val_operating_point": val_op,
        "test_auc": float(te_auc),
        "test_pr": float(te_pr),
        "test_operating_point": test_op,
        "explain": {
            "w_mean": np.asarray(ex["w_mean"]).tolist(),
            "w_std": np.asarray(ex["w_std"]).tolist(),
            "gate_mean": float(ex["gate_mean"]),
            "gate_std": float(ex["gate_std"]),
            "gate_p50": float(ex["gate_p50"]),
            "gate_p90": float(ex["gate_p90"]),
            "gate_p99": float(ex["gate_p99"]),
        },
    }

    history_path.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    metrics_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n--- {EXP_TAG} (TEST) ---")
    print(f"Threshold = {test_op['threshold']:.2f}")
    print(f"AUC       = {te_auc:.6f}")
    print(f"PR-AUC    = {te_pr:.6f}")
    print(f"Precision = {test_op['precision']:.6f} | Recall = {test_op['recall']:.6f} | F1 = {test_op['f1']:.6f}")
    print(f"Saved checkpoint to {ckpt_path}")
    print(f"Saved history to {history_path}")
    print(f"Saved metrics to {metrics_path}")


if __name__ == "__main__":
    main()
