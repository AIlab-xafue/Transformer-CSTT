# -*- coding: utf-8 -*-
"""
Standalone quarterly training script generated from the verified source files in this folder.
It keeps the original model, training parameters, recall-priority threshold rule, and safe output path,
but removes project-local module imports so this file can be read and run independently.
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score

from pathlib import Path

# Single-file path and split configuration
THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = THIS_DIR.parents[1]
PROCESSED_DIR = str(PROJECT_ROOT / "data" / "quarterly" / "processed")
NPZ_PATH = str(Path(PROCESSED_DIR) / "dataset_windows.npz")
META_PATH = str(Path(PROCESSED_DIR) / "meta.csv")
TRAIN_MAX_YEAR = 2020
VAL_YEAR = 2021
TEST_MIN_YEAR = 2022


SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_TAG = "ts_transformer_xl_freq"

BATCH_SIZE = 256
EPOCHS = 120
LR = 3e-4
WEIGHT_DECAY = 1e-4
CLIP_NORM = 1.0
EARLY_STOP_PATIENCE = 12
LR_PLATEAU_PATIENCE = 2
LR_FACTOR = 0.5
MIN_LR = 1e-5

D_MODEL = 128
N_HEAD = 4
N_LAYERS = 2
FFN_DIM = 256
DROPOUT = 0.3

FOCAL_ALPHA_POS = 0.7
FOCAL_GAMMA = 2.0

def set_seed(seed: int):
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def split_by_anchor(meta: pd.DataFrame):
    years = meta["anchor_year"].astype(int).to_numpy()
    tr = np.where(years <= TRAIN_MAX_YEAR)[0]
    va = np.where(years == VAL_YEAR)[0]
    te = np.where(years >= TEST_MIN_YEAR)[0]
    return tr, va, te


def standardize_train_only(X_train, X_val, X_test):
    mu = X_train.reshape(-1, X_train.shape[-1]).mean(axis=0)
    sd = X_train.reshape(-1, X_train.shape[-1]).std(axis=0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return (X_train - mu) / sd, (X_val - mu) / sd, (X_test - mu) / sd


class XlDataset(Dataset):
    def __init__(self, Xl: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(Xl, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return self.y.numel()

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 128):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, : x.size(1), :]


class TimeAttentionPool(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.scorer = nn.Sequential(nn.Linear(d_model, d_model), nn.Tanh(), nn.Linear(d_model, 1))

    def forward(self, h):
        score = self.scorer(h).squeeze(-1)
        w = torch.softmax(score, dim=1)
        z = torch.sum(h * w.unsqueeze(-1), dim=1)
        return z, w


class SingleWindowTransformer(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.proj = nn.Linear(in_dim, D_MODEL)
        self.bn = nn.BatchNorm1d(D_MODEL)
        self.pos = PositionalEncoding(D_MODEL, max_len=128)
        layer = nn.TransformerEncoderLayer(
            d_model=D_MODEL,
            nhead=N_HEAD,
            dim_feedforward=FFN_DIM,
            dropout=DROPOUT,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=N_LAYERS)
        self.pool = TimeAttentionPool(D_MODEL)
        self.head = nn.Sequential(nn.Linear(D_MODEL, D_MODEL), nn.GELU(), nn.Dropout(DROPOUT), nn.Linear(D_MODEL, 1))

    def forward(self, x):
        h = self.proj(x)
        bt, t, d = h.shape
        h = self.bn(h.reshape(-1, d)).reshape(bt, t, d)
        h = self.enc(self.pos(h))
        z, w = self.pool(h)
        return self.head(z).squeeze(-1), w


class FocalWithLogitsLoss(nn.Module):
    def __init__(self, alpha_pos: float, gamma: float, pos_weight: float):
        super().__init__()
        self.alpha_pos = alpha_pos
        self.gamma = gamma
        self.register_buffer("pos_weight", torch.tensor([pos_weight], dtype=torch.float32))

    def forward(self, logits, targets):
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none", pos_weight=self.pos_weight)
        prob = torch.sigmoid(logits)
        pt = prob * targets + (1 - prob) * (1 - targets)
        alpha_t = self.alpha_pos * targets + (1 - self.alpha_pos) * (1 - targets)
        return (alpha_t * (1 - pt).pow(self.gamma) * bce).mean()


@torch.no_grad()
def predict_all(model, loader):
    model.eval()
    probs, ys, attns = [], [], []
    for xb, yb in loader:
        xb = xb.to(DEVICE)
        yb = yb.to(DEVICE)
        logits, w = model(xb)
        probs.append(torch.sigmoid(logits).cpu().numpy())
        ys.append(yb.cpu().numpy())
        attns.append(w.cpu().numpy())
    return np.concatenate(probs), np.concatenate(ys).astype(int), np.concatenate(attns)


def report_metrics(title, y_true, prob, thr):
    pred = (prob >= thr).astype(int)
    auc = roc_auc_score(y_true, prob) if len(np.unique(y_true)) > 1 else float("nan")
    prauc = average_precision_score(y_true, prob) if len(np.unique(y_true)) > 1 else float("nan")
    p, r, f1, _ = precision_recall_fscore_support(y_true, pred, average="binary", zero_division=0)
    cm = confusion_matrix(y_true, pred)
    print(f"\n--- {title} ---")
    print(f"Threshold = {thr:.2f}")
    print(f"AUC     = {auc:.4f}")
    print(f"PR-AUC  = {prauc:.4f}")
    print(f"Precision = {p:.4f} | Recall = {r:.4f} | F1 = {f1:.4f}")
    print("Confusion Matrix [[TN, FP],[FN, TP]]:")
    print(cm)


def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    total = 0.0
    for xb, yb in loader:
        xb = xb.to(DEVICE)
        yb = yb.to(DEVICE)
        optimizer.zero_grad(set_to_none=True)
        logits, _ = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)
        optimizer.step()
        total += loss.item() * yb.size(0)
    return total / len(loader.dataset)


# =========================
# Recall-priority threshold utilities
# =========================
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

# =========================
# Recall-priority training entry
# =========================
import os


from sklearn.metrics import roc_auc_score, average_precision_score


MODEL_TAG = MODEL_TAG + "_recallprio"

VAL_MIN_PRECISION = 0.31
VAL_MAX_ALERT_RATE = 0.22
VAL_RECALL_BETA = 2.0
EARLY_STOP_PATIENCE_LOCAL = 2


def best_threshold_by_recall(y_true, prob):
    return search_best_threshold_by_recall_priority(
        y_true, prob,
        min_precision=VAL_MIN_PRECISION,
        max_alert_rate=VAL_MAX_ALERT_RATE,
        beta=VAL_RECALL_BETA,
    )


def main():
    set_seed(SEED)

    print(f"DEVICE = {DEVICE}")
    print(f"MODEL_TAG = {MODEL_TAG}")
    print(f"VAL rule: maximize recall with precision>={VAL_MIN_PRECISION:.2f}, alert_rate<={VAL_MAX_ALERT_RATE:.2f}; PR-AUC/AUC as tie-breakers")

    data = np.load(NPZ_PATH, allow_pickle=True)
    meta = pd.read_csv(META_PATH)

    X = data["Xl"].astype(np.float32)
    y = data["y"].astype(int)

    tr_idx, va_idx, te_idx = split_by_anchor(meta)
    X_tr, X_va, X_te = X[tr_idx], X[va_idx], X[te_idx]
    y_tr, y_va, y_te = y[tr_idx], y[va_idx], y[te_idx]

    X_tr, X_va, X_te = standardize_train_only(X_tr, X_va, X_te)

    train_loader = DataLoader(XlDataset(X_tr, y_tr), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(XlDataset(X_va, y_va), batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(XlDataset(X_te, y_te), batch_size=BATCH_SIZE, shuffle=False)

    neg = int((y_tr == 0).sum())
    pos = max(1, int((y_tr == 1).sum()))
    pos_weight = neg / pos

    model = SingleWindowTransformer(in_dim=X.shape[-1]).to(DEVICE)
    criterion = FocalWithLogitsLoss(
        alpha_pos=FOCAL_ALPHA_POS,
        gamma=FOCAL_GAMMA,
        pos_weight=pos_weight,
    ).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max",
        factor=LR_FACTOR,
        patience=LR_PLATEAU_PATIENCE,
        min_lr=MIN_LR
    )

    safe_out_dir = os.getenv("T5Y_CHECKPOINT_DIR", os.path.join(os.path.dirname(__file__), "outputs_train_single"))
    os.makedirs(safe_out_dir, exist_ok=True)
    best_path = os.getenv("T5Y_CHECKPOINT_OUT", os.path.join(safe_out_dir, f"{MODEL_TAG}_best.pt"))

    best_key = None
    best_epoch = -1
    best_meta = None
    bad = 0

    for epoch in range(1, EPOCHS + 1):
        tr_loss = train_one_epoch(model, train_loader, optimizer, criterion)

        val_prob, val_y, _ = predict_all(model, val_loader)
        val_prauc = average_precision_score(val_y, val_prob) if len(np.unique(val_y)) == 2 else float("nan")
        val_auc = roc_auc_score(val_y, val_prob) if len(np.unique(val_y)) == 2 else float("nan")
        val_sel = best_threshold_by_recall(val_y, val_prob)
        val_score = make_selection_score(val_sel, val_prauc, val_auc)
        val_key = make_selection_key(val_sel, val_prauc, val_auc)

        scheduler.step(val_score)
        improved = best_key is None or val_key > best_key

        if improved:
            best_key = val_key
            best_epoch = epoch
            best_meta = {"epoch": epoch, "val_prauc": val_prauc, "val_auc": val_auc, "val_sel": dict(val_sel)}
            torch.save(
                {"model": model.state_dict(), "epoch": epoch, "val_prauc": val_prauc, "val_auc": val_auc, "val_sel": dict(val_sel)},
                best_path
            )
            bad = 0
        else:
            bad += 1

        lr_now = optimizer.param_groups[0]["lr"]
        if epoch == 1 or epoch % 5 == 0 or improved:
            print(f"Epoch {epoch:03d} | train_loss={tr_loss:.4f} | val_AUC={val_auc:.4f} | val_PR-AUC={val_prauc:.4f} | lr={lr_now:.2e} | {format_selection(val_sel)}")

        if bad >= EARLY_STOP_PATIENCE_LOCAL:
            print(f"[EARLY STOP] no improvement for {EARLY_STOP_PATIENCE_LOCAL} epochs. Best epoch={best_epoch} | val_AUC={best_meta['val_auc']:.4f} | val_PR-AUC={best_meta['val_prauc']:.4f} | {format_selection(best_meta['val_sel'])}")
            break

    ckpt = torch.load(best_path, map_location=DEVICE)
    model.load_state_dict(ckpt["model"])
    print(f"\nLoaded best model from {best_path} (epoch={ckpt['epoch']}, val_AUC={ckpt['val_auc']:.4f}, val_PR-AUC={ckpt['val_prauc']:.4f})")
    print("[VAL] Best checkpoint selection:", ckpt["val_sel"])

    val_prob, val_y, _ = predict_all(model, val_loader)
    best_thr = best_threshold_by_recall(val_y, val_prob)
    print("[VAL] Best threshold by recall-priority:", best_thr)

    te_prob, te_y, attn_stats = predict_all(model, test_loader)
    report_metrics(f"{MODEL_TAG} (TEST)", te_y, te_prob, best_thr["thr"])


if __name__ == "__main__":
    main()
