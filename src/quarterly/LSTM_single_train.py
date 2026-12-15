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
MODEL_TAG = "lstm_attn_freq"

BATCH_SIZE = 256
EPOCHS = 120
WEIGHT_DECAY = 1e-4
PROJ_DIM = 128
HIDDEN_SIZE = 256
NUM_LAYERS = 1
DROPOUT = 0.2
BIDIRECTIONAL = True
LR = 3e-4
CLIP_NORM = 1.0
EARLY_STOP_PATIENCE = 12
LR_PLATEAU_PATIENCE = 2
LR_FACTOR = 0.5
MIN_LR = 1e-5
USE_FOCAL = False
FOCAL_GAMMA = 2.0
FOCAL_ALPHA_POS = 0.75


def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def split_by_anchor(meta: pd.DataFrame):
    a = meta["anchor_year"].astype(int).to_numpy()
    tr = np.where(a <= TRAIN_MAX_YEAR)[0]
    va = np.where(a == VAL_YEAR)[0]
    te = np.where(a >= TEST_MIN_YEAR)[0]
    return tr, va, te


def compute_standardizer(X_train: np.ndarray):
    mu = X_train.reshape(-1, X_train.shape[-1]).mean(axis=0)
    std = X_train.reshape(-1, X_train.shape[-1]).std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    return mu, std


def apply_standardizer(X: np.ndarray, mu: np.ndarray, std: np.ndarray):
    return (X - mu[None, None, :]) / std[None, None, :]


def report_metrics(name: str, y_true: np.ndarray, y_prob: np.ndarray, thr: float):
    y_pred = (y_prob >= thr).astype(int)
    auc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else float("nan")
    pr_auc = average_precision_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else float("nan")
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    print(f"\n--- {name} ---")
    print(f"Threshold = {thr:.2f}")
    print(f"AUC     = {auc:.4f}")
    print(f"PR-AUC  = {pr_auc:.4f}")
    print(f"Precision = {p:.4f} | Recall = {r:.4f} | F1 = {f1:.4f}")
    print("Confusion Matrix [[TN, FP],[FN, TP]]:")
    print(cm)


def get_lr(optimizer):
    return float(optimizer.param_groups[0]["lr"])


class SeqDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class FocalWithLogitsLoss(nn.Module):
    def __init__(self, alpha_pos=0.75, gamma=2.0):
        super().__init__()
        self.alpha_pos = float(alpha_pos)
        self.gamma = float(gamma)

    def forward(self, logits, targets):
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p = torch.sigmoid(logits)
        pt = torch.where(targets > 0.5, p, 1 - p)
        alpha_t = torch.where(targets > 0.5, torch.full_like(targets, self.alpha_pos), torch.full_like(targets, 1.0 - self.alpha_pos))
        return (alpha_t * (1 - pt).pow(self.gamma) * bce).mean()


class Step5BNBiLSTMAttn(nn.Module):
    def __init__(self, input_dim, proj_dim=128, hidden_dim=256, num_layers=1, dropout=0.2, bidirectional=True):
        super().__init__()
        self.proj = nn.Linear(input_dim, proj_dim)
        self.bn = nn.BatchNorm1d(proj_dim)
        self.proj_drop = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            input_size=proj_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        out_dim = hidden_dim * (2 if bidirectional else 1)
        self.out_ln = nn.LayerNorm(out_dim)
        self.attn_proj = nn.Linear(out_dim, out_dim)
        self.attn_score = nn.Linear(out_dim, 1, bias=False)
        self.head_drop = nn.Dropout(dropout)
        self.fc = nn.Linear(out_dim, 1)

    def forward(self, x):
        B, T, _ = x.shape
        h = self.proj(x).reshape(B * T, -1)
        h = self.proj_drop(F.relu(self.bn(h))).reshape(B, T, -1)
        out, _ = self.lstm(h)
        out = self.out_ln(out)
        a_h = torch.tanh(self.attn_proj(out))
        s = self.attn_score(a_h).squeeze(-1)
        a = torch.softmax(s, dim=1)
        z = torch.sum(out * a.unsqueeze(-1), dim=1)
        return self.fc(self.head_drop(z)).squeeze(-1), a


@torch.no_grad()
def predict_probs_and_attn(model, loader):
    model.eval()
    probs, ys, attn_all = [], [], []
    for Xb, yb in loader:
        Xb = Xb.to(DEVICE)
        logits, a = model(Xb)
        probs.append(torch.sigmoid(logits).cpu().numpy())
        ys.append(yb.numpy())
        attn_all.append(a.cpu().numpy())
    return np.concatenate(probs), np.concatenate(ys), np.concatenate(attn_all, axis=0)


def train_one_epoch(model, loader, optimizer, loss_fn):
    model.train()
    total = 0.0
    for Xb, yb in loader:
        Xb = Xb.to(DEVICE)
        yb = yb.to(DEVICE)
        optimizer.zero_grad(set_to_none=True)
        logits, _ = model(Xb)
        loss = loss_fn(logits, yb)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=CLIP_NORM)
        optimizer.step()
        total += loss.item() * Xb.size(0)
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
SAFE_OUT_DIR = os.getenv("LSTM_CHECKPOINT_DIR", os.path.join(os.path.dirname(__file__), "outputs_train_single"))
MODEL_SAVE_PATH = os.getenv("LSTM_CHECKPOINT_OUT", os.path.join(SAFE_OUT_DIR, f"lstm_{MODEL_TAG}_best.pt"))

VAL_MIN_PRECISION = 0.31
VAL_MAX_ALERT_RATE = 0.22
VAL_RECALL_BETA = 2.0


def search_best_threshold(y_true: np.ndarray, y_prob: np.ndarray):
    return search_best_threshold_by_recall_priority(
        y_true, y_prob,
        min_precision=VAL_MIN_PRECISION,
        max_alert_rate=VAL_MAX_ALERT_RATE,
        beta=VAL_RECALL_BETA,
    )


def main():
    set_seed(SEED)
    os.makedirs(SAFE_OUT_DIR, exist_ok=True)

    print(f"DEVICE = {DEVICE}")
    print(f"MODEL_TAG = {MODEL_TAG}")
    print(f"VAL rule: maximize recall with precision>={VAL_MIN_PRECISION:.2f}, alert_rate<={VAL_MAX_ALERT_RATE:.2f}; PR-AUC/AUC as tie-breakers")

    meta = pd.read_csv(META_PATH, encoding="utf-8-sig", low_memory=False)
    data = np.load(NPZ_PATH, allow_pickle=True)

    X = data["Xl"].astype(np.float32)
    y = data["y"].astype(int)

    train_idx, val_idx, test_idx = split_by_anchor(meta)
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    mu, std = compute_standardizer(X_train)
    X_train = apply_standardizer(X_train, mu, std).astype(np.float32)
    X_val = apply_standardizer(X_val, mu, std).astype(np.float32)
    X_test = apply_standardizer(X_test, mu, std).astype(np.float32)

    train_loader = DataLoader(SeqDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(SeqDataset(X_val, y_val), batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(SeqDataset(X_test, y_test), batch_size=BATCH_SIZE, shuffle=False)

    model = Step5BNBiLSTMAttn(
        input_dim=X_train.shape[-1],
        proj_dim=PROJ_DIM,
        hidden_dim=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
        bidirectional=BIDIRECTIONAL
    ).to(DEVICE)

    neg = int((y_train == 0).sum())
    pos = max(1, int((y_train == 1).sum()))
    pos_weight = neg / pos

    if USE_FOCAL:
        loss_fn = FocalWithLogitsLoss(alpha_pos=FOCAL_ALPHA_POS, gamma=FOCAL_GAMMA)
    else:
        mild_pos_weight = np.sqrt(pos_weight)
        loss_fn = torch.nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([mild_pos_weight], dtype=torch.float32, device=DEVICE)
        )

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=LR_FACTOR,
        patience=LR_PLATEAU_PATIENCE, min_lr=MIN_LR
    )

    best_val_prauc = -1.0
    best_val_auc = -1.0
    best_state = None
    best_key = None
    best_sel = None
    no_improve = 0

    for epoch in range(1, EPOCHS + 1):
        tr_loss = train_one_epoch(model, train_loader, optimizer, loss_fn)

        val_prob, val_true, _ = predict_probs_and_attn(model, val_loader)
        val_auc = roc_auc_score(val_true, val_prob) if len(np.unique(val_true)) > 1 else float("nan")
        val_prauc = average_precision_score(val_true, val_prob) if len(np.unique(val_true)) > 1 else float("nan")
        val_sel = search_best_threshold(val_true.astype(int), val_prob)
        val_score = make_selection_score(val_sel, val_prauc, val_auc)
        val_key = make_selection_key(val_sel, val_prauc, val_auc)

        scheduler.step(val_score)
        lr_now = get_lr(optimizer)

        print(f"Epoch {epoch:03d} | lr={lr_now:.6f} | train_loss={tr_loss:.4f} | val_auc={val_auc:.4f} | val_prauc={val_prauc:.4f} | {format_selection(val_sel)}")

        if best_key is None or val_key > best_key:
            best_key = val_key
            best_val_prauc = val_prauc
            best_val_auc = val_auc
            best_sel = dict(val_sel)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= EARLY_STOP_PATIENCE:
                print(f"[EarlyStopping] Stop at epoch {epoch}, best checkpoint val_auc={best_val_auc:.4f}, best val PR-AUC={best_val_prauc:.4f}, {format_selection(best_sel)}")
                break

    if best_state is not None:
        torch.save(best_state, MODEL_SAVE_PATH)
        model.load_state_dict(best_state)
        print(f"\n[OK] Best model saved to: {MODEL_SAVE_PATH} (best val AUC={best_val_auc:.4f}, best val PR-AUC={best_val_prauc:.4f})")
        if best_sel is not None:
            print(f"[OK] Best checkpoint selection: {format_selection(best_sel)}")

    val_prob, val_true, _ = predict_probs_and_attn(model, val_loader)
    best_thr = search_best_threshold(val_true.astype(int), val_prob)
    print("\n[VAL] Best threshold by recall-priority:", best_thr)

    test_prob, test_true, test_attn = predict_probs_and_attn(model, test_loader)
    report_metrics(f"{MODEL_TAG} (TEST)", test_true.astype(int), test_prob, best_thr["thr"])


if __name__ == "__main__":
    main()
