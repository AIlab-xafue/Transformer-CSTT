import os
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    precision_recall_fscore_support, confusion_matrix
)

"""
5-year Single-Window Time-Series Transformer (clean version)

- Training:
  * Train-only standardization
  * FocalWithLogitsLoss + pos_weight = (neg/pos)  [raw]
  * Early stopping on VAL PR-AUC
  * ReduceLROnPlateau on VAL PR-AUC
  * Threshold chosen on VAL by best F1, then evaluated on TEST
- Explainability:
  * Prints attention weights (overall + TP/FP/TN/FN + prob quantiles)
"""

# =========================
# Paths & Split (edit these)
# =========================
PROCESSED_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data", "annual", "processed"))
NPZ_PATH = os.path.join(PROCESSED_DIR, "dataset_windows.npz")
META_PATH = os.path.join(PROCESSED_DIR, "meta.csv")

TRAIN_YEARS = [2016, 2017, 2018, 2019, 2020]
VAL_YEARS   = [2021]
TEST_YEARS  = [2022, 2023]

# =========================
# Training Hyperparams
# =========================
SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_TAG = "ts_transformer_xl5_gated_clean"

BATCH_SIZE = 256
EPOCHS = 150
LR = 3e-4
WEIGHT_DECAY = 1e-4
CLIP_NORM = 1.0

EARLY_STOP_PATIENCE = 12
LR_PLATEAU_PATIENCE = 2
LR_FACTOR = 0.5
MIN_LR = 1e-5
MIN_DELTA = 1e-4

# Model
D_MODEL = 128
N_HEAD = 4
N_LAYERS = 2
FFN_DIM = 256
DROPOUT = 0.3

# Focal Loss
FOCAL_ALPHA_POS = 0.7
FOCAL_GAMMA = 2.0

# =========================
# Utils
# =========================
def set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def split_by_anchor(meta: pd.DataFrame):
    if "anchor_year" not in meta.columns:
        raise KeyError("meta.csv lacks anchor_year. Check preprocessing.")

    years = meta["anchor_year"].astype(int).values
    train_idx = np.where(np.isin(years, TRAIN_YEARS))[0]
    val_idx   = np.where(np.isin(years, VAL_YEARS))[0]
    test_idx  = np.where(np.isin(years, TEST_YEARS))[0]
    return train_idx, val_idx, test_idx

def standardize_train_only(X_train, X_val, X_test):
    # X: (N,T,F)
    mu = X_train.reshape(-1, X_train.shape[-1]).mean(axis=0)
    sd = X_train.reshape(-1, X_train.shape[-1]).std(axis=0)
    sd = np.where(sd < 1e-6, 1.0, sd)

    def _z(x):
        return (x - mu) / sd

    return _z(X_train), _z(X_val), _z(X_test)

# =========================
# Dataset
# =========================
class XlDataset(Dataset):
    def __init__(self, Xl: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(Xl, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return self.y.numel()

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# =========================
# Model components
# =========================
class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d)

    def forward(self, x):
        # x: (B,T,D)
        return x + self.pe[:, : x.size(1), :]

class TimeAttentionPool(nn.Module):
    """Learned attention pooling over time. Also returns weights for explainability."""
    def __init__(self, d_model: int, dropout: float = 0.0):
        super().__init__()
        self.scorer = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1)
        )

    def forward(self, h):
        # h: (B,T,D)
        scores = self.scorer(h).squeeze(-1)  # (B,T)
        w = torch.softmax(scores, dim=1)     # (B,T)
        pooled = torch.sum(h * w.unsqueeze(-1), dim=1)  # (B,D)
        return pooled, w

class SingleWindowTransformer(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.proj = nn.Linear(in_dim, D_MODEL)
        self.proj_bn = nn.BatchNorm1d(D_MODEL)

        self.pos = PositionalEncoding(D_MODEL, max_len=16)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=D_MODEL,
            nhead=N_HEAD,
            dim_feedforward=FFN_DIM,
            dropout=DROPOUT,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.enc = nn.TransformerEncoder(encoder_layer, num_layers=N_LAYERS)

        self.pool = TimeAttentionPool(D_MODEL, dropout=0.0)

        self.head = nn.Sequential(
            nn.Linear(D_MODEL, D_MODEL),
            nn.GELU(),
            nn.Dropout(DROPOUT),
            nn.Linear(D_MODEL, 1),
        )

    def forward(self, x):
        # x: (B,T,F)
        h = self.proj(x)  # (B,T,D)
        # BN over (B*T, D)
        bt, t, d = h.shape[0], h.shape[1], h.shape[2]
        h2 = h.reshape(-1, d)
        h2 = self.proj_bn(h2)
        h = h2.reshape(bt, t, d)

        h = self.pos(h)
        h = self.enc(h)  # (B,T,D)
        pooled, w = self.pool(h)
        logits = self.head(pooled).squeeze(-1)
        return logits, w

# =========================
# Loss
# =========================
class FocalWithLogitsLoss(nn.Module):
    def __init__(self, alpha_pos: float, gamma: float, pos_weight: float):
        super().__init__()
        self.alpha_pos = alpha_pos
        self.gamma = gamma
        # pos_weight for BCEWithLogitsLoss expects a tensor
        self.register_buffer("pos_weight", torch.tensor([pos_weight], dtype=torch.float32))

    def forward(self, logits, targets):
        # targets: float 0/1
        bce = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=self.pos_weight, reduction="none")
        prob = torch.sigmoid(logits)
        p_t = prob * targets + (1 - prob) * (1 - targets)
        alpha_t = self.alpha_pos * targets + (1 - self.alpha_pos) * (1 - targets)
        focal = alpha_t * (1 - p_t).pow(self.gamma) * bce
        return focal.mean()

# =========================
# Metrics & evaluation
# =========================
@torch.no_grad()
def predict_all(model, loader):
    model.eval()
    probs, ys, attns = [], [], []
    for xb, yb in loader:
        xb = xb.to(DEVICE)
        yb = yb.to(DEVICE)
        logits, w = model(xb)
        p = torch.sigmoid(logits)
        probs.append(p.detach().cpu().numpy())
        ys.append(yb.detach().cpu().numpy())
        attns.append(w.detach().cpu().numpy())
    return np.concatenate(probs), np.concatenate(ys).astype(int), np.concatenate(attns)

def best_threshold_by_f1(y_true, prob):
    best = {"thr": 0.5, "f1": -1, "precision": 0, "recall": 0}
    for thr in np.linspace(0.05, 0.95, 19):
        pred = (prob >= thr).astype(int)
        p, r, f1, _ = precision_recall_fscore_support(y_true, pred, average="binary", zero_division=0)
        if f1 > best["f1"]:
            best = {"thr": float(thr), "f1": float(f1), "precision": float(p), "recall": float(r)}
    return best

def report_metrics(title, y_true, prob, thr):
    pred = (prob >= thr).astype(int)
    auc = roc_auc_score(y_true, prob) if len(np.unique(y_true)) == 2 else float("nan")
    prauc = average_precision_score(y_true, prob) if len(np.unique(y_true)) == 2 else float("nan")
    p, r, f1, _ = precision_recall_fscore_support(y_true, pred, average="binary", zero_division=0)
    cm = confusion_matrix(y_true, pred)
    print(f"\n--- {title} ---")
    print(f"Threshold = {thr:.2f}")
    print(f"AUC     = {auc:.4f}")
    print(f"PR-AUC  = {prauc:.4f}")
    print(f"Precision = {p:.4f} | Recall = {r:.4f} | F1 = {f1:.4f}")
    print("Confusion Matrix [[TN, FP],[FN, TP]]:")
    print(cm)
    return {"auc": auc, "prauc": prauc, "precision": p, "recall": r, "f1": f1, "cm": cm}

def explain_attention(attn, y_true, prob, thr):
    # attn: (N,T)
    print("\n[Explain] TEST 5-year time-attention mean weights (oldest->latest):")
    print(attn.mean(axis=0))
    print("[Explain] TEST 5-year time-attention std  weights (oldest->latest):")
    print(attn.std(axis=0))

    pred = (prob >= thr).astype(int)
    groups = {
        "TP (y=1,pred=1)": np.where((y_true==1) & (pred==1))[0],
        "FP (y=0,pred=1)": np.where((y_true==0) & (pred==1))[0],
        "TN (y=0,pred=0)": np.where((y_true==0) & (pred==0))[0],
        "FN (y=1,pred=0)": np.where((y_true==1) & (pred==0))[0],
    }
    print("\n[Explain] TEST 5y attention by confusion-matrix groups (oldest->latest):")
    for k, idx in groups.items():
        if len(idx)==0:
            print(f"  - {k}: n=0")
            continue
        a = attn[idx]
        print(f"  - {k}: n={len(idx)} | mean={a.mean(axis=0)} | std={a.std(axis=0)}")

    qs = [0.5, 0.8, 0.95]
    qv = np.quantile(prob, qs)
    buckets = [
        ("Bottom 50%", np.where(prob <= qv[0])[0]),
        ("50-80%", np.where((prob > qv[0]) & (prob <= qv[1]))[0]),
        ("80-95%", np.where((prob > qv[1]) & (prob <= qv[2]))[0]),
        ("Top 5%", np.where(prob > qv[2])[0]),
    ]
    print("[Explain] TEST 5y attention by prob quantiles (oldest->latest):")
    for name, idx in buckets:
        if len(idx)==0:
            print(f"  - {name}: n=0")
            continue
        a = attn[idx]
        print(f"  - {name}: n={len(idx)} | mean={a.mean(axis=0)} | std={a.std(axis=0)}")

# =========================
# Train
# =========================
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
        if CLIP_NORM is not None:
            nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)
        optimizer.step()
        total += loss.item() * yb.size(0)
    return total / len(loader.dataset)

@torch.no_grad()
def eval_pr_auc(model, loader):
    prob, y, _ = predict_all(model, loader)
    prauc = average_precision_score(y, prob) if len(np.unique(y)) == 2 else float("nan")
    auc = roc_auc_score(y, prob) if len(np.unique(y)) == 2 else float("nan")
    return prauc, auc

class EarlyStopping:
    def __init__(self, patience, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.best = -1e9
        self.best_epoch = -1
        self.bad = 0

    def step(self, score, epoch):
        if score > self.best + self.min_delta:
            self.best = score
            self.best_epoch = epoch
            self.bad = 0
            return True
        self.bad += 1
        return False

    def should_stop(self):
        return self.bad >= self.patience

# =========================
# Main
# =========================
def main():
    set_seed(SEED)
    print("DEVICE =", DEVICE)
    print("MODEL_TAG =", MODEL_TAG)

    if not (os.path.exists(NPZ_PATH) and os.path.exists(META_PATH)):
        raise FileNotFoundError("Missing dataset_windows.npz or meta.csv. Check the processed data path.")

    meta = pd.read_csv(META_PATH, encoding="utf-8-sig", low_memory=False)
    data = np.load(NPZ_PATH, allow_pickle=True)

    y = data["y"].astype(int)
    Xl = data["Xl"].astype(np.float32)  # (N,5,F)

    train_idx, val_idx, test_idx = split_by_anchor(meta)

    Xl_train, y_train = Xl[train_idx], y[train_idx]
    Xl_val,   y_val   = Xl[val_idx],   y[val_idx]
    Xl_test,  y_test  = Xl[test_idx],  y[test_idx]

    print("Split sizes:")
    print("  Train:", len(y_train), "Val:", len(y_val), "Test:", len(y_test))
    print("  PosRate Train/Val/Test:", y_train.mean(), y_val.mean(), y_test.mean())

    # Standardize with TRAIN only
    Xl_train, Xl_val, Xl_test = standardize_train_only(Xl_train, Xl_val, Xl_test)

    # Dataloaders
    train_loader = DataLoader(XlDataset(Xl_train, y_train), batch_size=BATCH_SIZE, shuffle=True, drop_last=False)
    val_loader   = DataLoader(XlDataset(Xl_val,   y_val),   batch_size=BATCH_SIZE, shuffle=False)
    test_loader  = DataLoader(XlDataset(Xl_test,  y_test),  batch_size=BATCH_SIZE, shuffle=False)

    # Class weights
    neg = int((y_train == 0).sum())
    pos = int((y_train == 1).sum())
    raw_pos_weight = (neg / max(pos, 1))
    print(f"Train class counts: neg={neg}, pos={pos}")
    print(f"pos_weight(raw neg/pos) = {raw_pos_weight:.4f}")

    # Model
    in_dim = Xl_train.shape[-1]
    model = SingleWindowTransformer(in_dim=in_dim).to(DEVICE)

    criterion = FocalWithLogitsLoss(alpha_pos=FOCAL_ALPHA_POS, gamma=FOCAL_GAMMA, pos_weight=raw_pos_weight).to(DEVICE)
    print(f"Loss = FocalWithLogitsLoss(alpha_pos={FOCAL_ALPHA_POS}, gamma={FOCAL_GAMMA}, pos_weight={raw_pos_weight:.4f})")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=LR_FACTOR, patience=LR_PLATEAU_PATIENCE, min_lr=MIN_LR
    )

    es = EarlyStopping(patience=EARLY_STOP_PATIENCE, min_delta=MIN_DELTA)
    best_path = os.path.join(PROCESSED_DIR, f"{MODEL_TAG}_best.pt")

    best_val = -1
    for epoch in range(1, EPOCHS + 1):
        tr_loss = train_one_epoch(model, train_loader, optimizer, criterion)
        val_prauc, val_auc = eval_pr_auc(model, val_loader)
        scheduler.step(val_prauc)

        improved = es.step(val_prauc, epoch)
        if improved:
            best_val = val_prauc
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_prauc": val_prauc}, best_path)

        lr_now = optimizer.param_groups[0]["lr"]
        if epoch == 1 or epoch % 5 == 0 or improved:
            print(f"Epoch {epoch:03d} | train_loss={tr_loss:.4f} | val_AUC={val_auc:.4f} | val_PR-AUC={val_prauc:.4f} | lr={lr_now:.2e}")

        if es.should_stop():
            print(f"[EARLY STOP] no improvement for {EARLY_STOP_PATIENCE} epochs. Best epoch={es.best_epoch}, best VAL PR-AUC={es.best:.4f}")
            break

    ckpt = torch.load(best_path, map_location=DEVICE)
    model.load_state_dict(ckpt["model"])
    print(f"\nLoaded best model from {best_path} (best VAL PR-AUC={ckpt['val_prauc']:.4f}, epoch={ckpt['epoch']})")

    # VAL threshold
    val_prob, val_y, _ = predict_all(model, val_loader)
    best_thr = best_threshold_by_f1(val_y, val_prob)
    print("[VAL] Best threshold by F1:", best_thr)

    # TEST metrics + explain
    test_prob, test_y, test_attn = predict_all(model, test_loader)
    report_metrics("Transformer-5y (TEST)", test_y, test_prob, best_thr["thr"])
    explain_attention(test_attn, test_y, test_prob, best_thr["thr"])

if __name__ == "__main__":
    main()
