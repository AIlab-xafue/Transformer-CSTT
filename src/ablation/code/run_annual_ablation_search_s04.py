# -*- coding: utf-8 -*-
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader, WeightedRandomSampler


ROOT_DIR = Path(__file__).resolve().parents[3]
CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import Transformer_135y_base as base


EXP_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = EXP_ROOT / "outputs"
FIG_DIR = EXP_ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

SAMPLER_POSITIVE_TARGET = 0.14
POS_WEIGHT_SCALE = 0.60
RANK_LOSS_WEIGHT = 0.00
RANK_MARGIN = 0.0
MAX_RANK_PAIRS = 2048

VAL_MIN_PRECISION = 0.31
VAL_MAX_ALERT_RATE = 0.22
VAL_RECALL_BETA = 2.0
PRAUC_TOLERANCE = 0.004
PRAUC_HARD_DROP = 0.010

ABLATION_ORDER = [
    "full_retrained",
    "no_semantic_decomp",
    "no_cross_scale",
    "gate_zero",
    "no_sample_gate",
    "no_coral",
    "no_residual_tokens",
]

ABLATIONS = {
    "full_retrained": "Historical search_s04 full model retrained under the verified annual protocol",
    "no_semantic_decomp": "Disable semantic level/trend/shock decomposition",
    "no_cross_scale": "Remove the whole cross-scale interaction and keep the 5y base branch only",
    "gate_zero": "Force the sample-wise gate to 0 and use base logits only",
    "no_sample_gate": "Force the sample-wise gate to 1 and always add the delta branch",
    "no_coral": "Disable year-alignment CORAL regularization",
    "no_residual_tokens": "Use absolute scale tokens instead of residual cross-scale tokens",
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ablations", type=str, default=",".join(ABLATION_ORDER))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=base.BATCH_SIZE)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--seed", type=int, default=base.SEED)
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
        p, r, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="binary", zero_division=0
        )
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
            fallback_key = (row["precision"], row["recall"], row["f2"], -row["thr"])
            best_fallback_key = (fallback["precision"], fallback["recall"], fallback["f2"], -fallback["thr"])
            if fallback_key > best_fallback_key:
                fallback = row

        if not row["feasible"]:
            continue

        if best is None:
            best = row
            continue

        key = (row["recall"], row["f2"], row["precision"], -row["alert_rate"], -row["thr"])
        best_key = (best["recall"], best["f2"], best["precision"], -best["alert_rate"], -best["thr"])
        if key > best_key:
            best = row

    return best if best is not None else fallback


def should_replace_checkpoint(current_best: dict, candidate: dict) -> bool:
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
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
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


class AblationCSTT(base.CSTT_5ySampleGate):
    def __init__(self, in_dim: int, d_model: int, ablation: str):
        self.ablation = ablation
        super().__init__(in_dim, d_model)

    def forward(self, Xs, Xm, Xl, return_repr: bool = False):
        z1, attn1 = self.win(Xs)
        z3, attn3 = self.win(Xm)
        z5, attn5 = self.win(Xl)

        logits_base = self.head_base(z5).squeeze(-1)
        B = Xs.size(0)

        if self.ablation == "no_cross_scale":
            w = torch.zeros(B, 3, device=Xs.device, dtype=z5.dtype)
            w[:, 2] = 1.0
            gate = torch.zeros(B, device=Xs.device, dtype=z5.dtype)
            rep = z5
            if return_repr:
                return logits_base, (attn1, attn3, attn5), w, gate, rep
            return logits_base, (attn1, attn3, attn5), w, gate

        if self.ablation == "no_residual_tokens":
            r1, r3, r5 = z1, z3, z5
        else:
            r1, r3, r5 = z1 - z5, z3 - z5, z5

        t1 = r1 + self.scale_emb(torch.zeros(B, device=Xs.device, dtype=torch.long))
        t3 = r3 + self.scale_emb(torch.ones(B, device=Xs.device, dtype=torch.long))
        t5 = r5 + self.scale_emb(torch.full((B,), 2, device=Xs.device, dtype=torch.long))

        toks = torch.stack([t1, t3, t5], dim=1)
        cls = self.cls.expand(B, -1, -1)
        seq = torch.cat([cls, toks], dim=1)

        out = self.scale_tf(seq)
        cls_out = out[:, 0, :]
        tok_out = out[:, 1:, :]

        w = torch.softmax(torch.einsum("bd,bld->bl", cls_out, tok_out), dim=1)
        delta_vec = torch.einsum("bl,bld->bd", w, tok_out)
        logits_delta = self.head_delta(delta_vec).squeeze(-1)

        if self.ablation == "gate_zero":
            gate = torch.zeros(B, device=Xs.device, dtype=logits_delta.dtype)
            logits = logits_base
        elif self.ablation == "no_sample_gate":
            gate = torch.ones_like(logits_delta)
            logits = logits_base + logits_delta
        else:
            gate_in = torch.cat([z1, z3, z5], dim=1)
            gate = torch.sigmoid(self.gate_mlp(gate_in)).squeeze(-1)
            logits = logits_base + gate * logits_delta

        rep = cls_out
        if return_repr:
            return logits, (attn1, attn3, attn5), w, gate, rep
        return logits, (attn1, attn3, attn5), w, gate


def official_full_metrics():
    candidates = [
        ROOT_DIR / "src" / "interpretability" / "results" / "cstt_semdecomp_coral05_search_s04_metrics.json",
        ROOT_DIR / "src" / "annual" / "results" / "cstt_semdecomp_coral05_auto_h05_metrics.json",
        ROOT_DIR / "src" / "ablation" / "outputs" / "annual_ablation_full_retrained_metrics.json",
    ]
    for metrics_path in candidates:
        if metrics_path.exists():
            return json.loads(metrics_path.read_text(encoding="utf-8"))
    tried = "\n".join(str(path) for path in candidates)
    raise FileNotFoundError(f"Official full-model metrics file not found. Tried:\n{tried}")


def run_one_ablation(ablation: str, args):
    base.set_seed(args.seed)
    base.SEED = args.seed
    base.DEVICE = args.device
    base.USE_SEMANTIC_DECOMP = ablation != "no_semantic_decomp"
    lambda_coral = 0.0 if ablation == "no_coral" else base.LAMBDA_CORAL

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
        batch_size=args.batch_size,
        sampler=build_weighted_sampler(y_tr, SAMPLER_POSITIVE_TARGET),
        drop_last=False,
    )
    val_loader = DataLoader(
        base.MultiWinDataset(Xs_va, Xm_va, Xl_va, yr_va, y_va),
        batch_size=args.batch_size,
        shuffle=False,
    )
    test_loader = DataLoader(
        base.MultiWinDataset(Xs_te, Xm_te, Xl_te, yr_te, y_te),
        batch_size=args.batch_size,
        shuffle=False,
    )

    if ablation == "full_retrained":
        model = base.CSTT_5ySampleGate(in_dim=base.IN_DIM, d_model=base.D_MODEL).to(args.device)
    else:
        model = AblationCSTT(in_dim=base.IN_DIM, d_model=base.D_MODEL, ablation=ablation).to(args.device)

    loss_fn = base.FocalWithLogitsLoss(
        alpha_pos=base.FOCAL_ALPHA_POS,
        gamma=base.FOCAL_GAMMA,
        pos_weight=pos_weight,
    ).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=base.LR, weight_decay=base.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=base.LR_FACTOR,
        patience=base.LR_PLATEAU_PATIENCE,
        min_lr=base.MIN_LR,
    )

    exp_tag = f"annual_ablation_{ablation}"
    ckpt_path = OUT_DIR / f"{exp_tag}_best.pt"
    metrics_path = OUT_DIR / f"{exp_tag}_metrics.json"
    history_path = OUT_DIR / f"{exp_tag}_history.json"

    history = []
    best_state = None

    for ep in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0

        for Xs_b, Xm_b, Xl_b, yr_b, y_b in train_loader:
            Xs_b = Xs_b.to(args.device)
            Xm_b = Xm_b.to(args.device)
            Xl_b = Xl_b.to(args.device)
            yr_b = yr_b.to(args.device)
            y_b = y_b.to(args.device)

            optimizer.zero_grad(set_to_none=True)
            logits, _, w, gate, rep = model(Xs_b, Xm_b, Xl_b, return_repr=True)
            loss_main = loss_fn(logits, y_b)
            loss_rank = pairwise_ranking_loss(logits, y_b, MAX_RANK_PAIRS, RANK_MARGIN)
            loss = loss_main + RANK_LOSS_WEIGHT * loss_rank

            if base.LAMBDA_GATE > 0 and ablation not in {"no_cross_scale", "gate_zero", "no_sample_gate"}:
                loss = loss + base.LAMBDA_GATE * (gate.mean() - base.TARGET_GATE).pow(2)
            if base.LAMBDA_W_UNIFORM > 0 and ablation != "no_cross_scale":
                u = torch.full_like(w, 1.0 / w.size(1))
                kl = (w * (torch.log(w + 1e-8) - torch.log(u + 1e-8))).sum(dim=1).mean()
                loss = loss + base.LAMBDA_W_UNIFORM * kl
            if lambda_coral > 0:
                loss = loss + lambda_coral * base.coral_year_loss(rep, yr_b)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), base.GRAD_CLIP)
            optimizer.step()
            total_loss += float(loss.detach().cpu().item()) * Xs_b.size(0)

        train_loss = total_loss / len(train_loader.dataset)
        val_auc, val_pr, yv, pv, ex = base.eval_epoch(model, val_loader)
        val_sel = search_threshold_by_constraints(yv, pv)
        scheduler.step(val_pr)
        lr_now = optimizer.param_groups[0]["lr"]

        history.append({
            "epoch": ep,
            "lr": lr_now,
            "train_loss": train_loss,
            "val_auc": float(val_auc),
            "val_pr": float(val_pr),
            "val_sel": val_sel,
            "gate_mean": float(ex["gate_mean"]),
        })

        print(
            f"Epoch {ep:03d} | {ablation} | lr={lr_now:.2e} | train_loss={train_loss:.4f} | "
            f"VAL AUC={val_auc:.4f} | VAL PR-AUC={val_pr:.4f} | "
            f"Recall={val_sel['recall']:.4f} | Precision={val_sel['precision']:.4f} | "
            f"AlertRate={val_sel['alert_rate']:.4f} | feasible={val_sel['feasible']} | "
            f"gate_mean={ex['gate_mean']:.3f}"
        )

        candidate = {
            "epoch": ep,
            "val_auc": float(val_auc),
            "val_pr": float(val_pr),
            "val_sel": dict(val_sel),
        }
        if should_replace_checkpoint(best_state, candidate):
            best_state = candidate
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

    ckpt = torch.load(ckpt_path, map_location=args.device)
    model.load_state_dict(ckpt["model"])
    _, _, yv, pv, _ = base.eval_epoch(model, val_loader)
    val_op = summarize_operating_point(yv, pv, ckpt["val_sel"]["thr"])
    te_auc, te_pr, yt, pt, ex = base.eval_epoch(model, test_loader)
    test_op = summarize_operating_point(yt, pt, ckpt["val_sel"]["thr"])

    result = {
        "ablation": ablation,
        "description": ABLATIONS[ablation],
        "exp_tag": exp_tag,
        "device": args.device,
        "epochs": args.epochs,
        "sampler_positive_target": SAMPLER_POSITIVE_TARGET,
        "pos_weight_scale": POS_WEIGHT_SCALE,
        "rank_loss_weight": RANK_LOSS_WEIGHT,
        "val_constraints": {
            "min_precision": VAL_MIN_PRECISION,
            "max_alert_rate": VAL_MAX_ALERT_RATE,
            "beta": VAL_RECALL_BETA,
            "prauc_tolerance": PRAUC_TOLERANCE,
        },
        "best_checkpoint": int(ckpt["epoch"]),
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
    metrics_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def save_summary(results):
    full = next(r for r in results if r["ablation"] == "full_retrained")
    rows = []
    for r in results:
        op = r["test_operating_point"]
        rows.append({
            "ablation": r["ablation"],
            "description": r["description"],
            "PR-AUC": r["test_pr"],
            "delta_PR-AUC": float(r["test_pr"]) - float(full["test_pr"]),
            "AUC": r["test_auc"],
            "Precision": op["precision"],
            "Recall": op["recall"],
            "F1": op["f1"],
            "threshold": op["threshold"],
            "AlertRate": op["alert_rate"],
        })
    for summary_path in [OUT_DIR / "annual_ablation_summary.csv", EXP_ROOT / "results" / "annual_ablation_summary.csv"]:
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        with summary_path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    return summary_path


def save_review(results):
    official = official_full_metrics()
    full = next(r for r in results if r["ablation"] == "full_retrained")
    review = {
        "official_search_s04_test_pr": official["test_pr"],
        "official_search_s04_threshold": official["test_operating_point"]["threshold"],
        "retrained_full_test_pr": full["test_pr"],
        "retrained_full_threshold": full["test_operating_point"]["threshold"],
        "delta_pr_auc": float(full["test_pr"]) - float(official["test_pr"]),
    }
    path = OUT_DIR / "annual_ablation_review.json"
    path.write_text(json.dumps(review, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def main():
    args = parse_args()
    selected = [x.strip() for x in args.ablations.split(",") if x.strip()]
    for item in selected:
        if item not in ABLATIONS:
            raise ValueError(f"Unknown ablation: {item}")

    print(f"DEVICE = {args.device}")
    print(f"EPOCHS = {args.epochs}")
    print(f"Ablations = {selected}")
    print(
        f"Rule = precision>={VAL_MIN_PRECISION:.2f}, alert_rate<={VAL_MAX_ALERT_RATE:.2f}, "
        f"beta={VAL_RECALL_BETA:.1f}, sampler={SAMPLER_POSITIVE_TARGET:.2f}, "
        f"pw_scale={POS_WEIGHT_SCALE:.2f}, rank_w={RANK_LOSS_WEIGHT:.2f}"
    )

    results = []
    for ablation in selected:
        results.append(run_one_ablation(ablation, args))

    summary_path = save_summary(results)
    review_path = save_review(results)
    print(f"\nSaved summary to {summary_path}")
    print(f"Saved review to {review_path}")
    for r in results:
        op = r["test_operating_point"]
        print(
            f"{r['ablation']}: PR-AUC={r['test_pr']:.4f} | AUC={r['test_auc']:.4f} | "
            f"P={op['precision']:.4f} | R={op['recall']:.4f} | F1={op['f1']:.4f} | "
            f"thr={op['threshold']:.2f} | AlertRate={op['alert_rate']:.4f}"
        )


if __name__ == "__main__":
    main()
