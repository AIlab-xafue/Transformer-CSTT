import os
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from sympy import false
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    precision_recall_fscore_support, confusion_matrix
)

# =========================
# Paths & Split
# =========================
PROCESSED_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data", "annual", "processed"))
NPZ_PATH = os.path.join(PROCESSED_DIR, "dataset_windows.npz")
META_PATH = os.path.join(PROCESSED_DIR, "meta.csv")

TRAIN_YEARS = [2016, 2017, 2018, 2019, 2020]
VAL_YEARS   = [2021]
TEST_YEARS  = [2022, 2023]

# =========================
# Experiment Config (Step5)
# =========================
SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODEL_TAG = "step5_bn_bilstm_attn_mildpos"

BATCH_SIZE = 256
EPOCHS = 120
WEIGHT_DECAY = 1e-4

# Model
PROJ_DIM = 128          # Input projection width (Linear, BN, ReLU, Dropout).
HIDDEN_SIZE = 256       # LSTM hidden
NUM_LAYERS = 1          # Use one recurrent layer by default.
DROPOUT = 0.2
BIDIRECTIONAL = True

# Optim
LR = 3e-4
CLIP_NORM = 1.0

# Early stop + LR schedule
EARLY_STOP_PATIENCE = 12
LR_PLATEAU_PATIENCE = 2
LR_FACTOR = 0.5
MIN_LR = 1e-5
MIN_DELTA = 1e-4

# Loss options
USE_FOCAL = False       # Set to True to enable focal loss.
FOCAL_GAMMA = 2.0
FOCAL_ALPHA_POS = 0.75  # Positive class weight (adjustable from 0.6 to 0.9).

MODEL_SAVE_PATH = os.path.join(PROCESSED_DIR, f"lstm_{MODEL_TAG}_best.pt")


# =========================
# Utils
# =========================
def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def split_by_anchor(meta: pd.DataFrame):
    anchor = meta["anchor_year"].astype(int)
    train_idx = anchor.isin(TRAIN_YEARS).to_numpy()
    val_idx   = anchor.isin(VAL_YEARS).to_numpy()
    test_idx  = anchor.isin(TEST_YEARS).to_numpy()
    return train_idx, val_idx, test_idx

def compute_standardizer(X_train: np.ndarray):
    mu = X_train.reshape(-1, X_train.shape[-1]).mean(axis=0)
    std = X_train.reshape(-1, X_train.shape[-1]).std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    return mu, std

def apply_standardizer(X: np.ndarray, mu: np.ndarray, std: np.ndarray):
    return (X - mu[None, None, :]) / std[None, None, :]

def search_best_threshold(y_true: np.ndarray, y_prob: np.ndarray):
    thresholds = np.linspace(0.01, 0.99, 99)
    best = {"thr": 0.5, "f1": -1, "precision": None, "recall": None}
    for thr in thresholds:
        y_pred = (y_prob >= thr).astype(int)
        p, r, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="binary", zero_division=0
        )
        if f1 > best["f1"]:
            best.update({"thr": float(thr), "f1": float(f1),
                         "precision": float(p), "recall": float(r)})
    return best

def report_metrics(name: str, y_true: np.ndarray, y_prob: np.ndarray, thr: float):
    y_pred = (y_prob >= thr).astype(int)
    auc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else float("nan")
    pr_auc = average_precision_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else float("nan")
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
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


# =========================
# Dataset
# =========================
class SeqDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# =========================
# Loss: Focal (optional)
# =========================
class FocalWithLogitsLoss(nn.Module):
    """
    Binary focal loss for logits.
    """
    def __init__(self, alpha_pos=0.75, gamma=2.0):
        super().__init__()
        self.alpha_pos = float(alpha_pos)
        self.gamma = float(gamma)

    def forward(self, logits, targets):
        # targets: (B,) float {0,1}
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p = torch.sigmoid(logits)
        pt = torch.where(targets > 0.5, p, 1 - p)
        alpha_t = torch.where(targets > 0.5,
                              torch.full_like(targets, self.alpha_pos),
                              torch.full_like(targets, 1.0 - self.alpha_pos))
        loss = alpha_t * (1 - pt).pow(self.gamma) * bce
        return loss.mean()


# =========================
# Model: (Linear->BN->ReLU->Dropout) + BiLSTM + Attn Pool
# =========================
class Step5BNBiLSTMAttn(nn.Module):
    def __init__(self, input_dim, proj_dim=128, hidden_dim=256,
                 num_layers=1, dropout=0.2, bidirectional=True):
        super().__init__()
        self.proj = nn.Linear(input_dim, proj_dim)
        self.bn = nn.BatchNorm1d(proj_dim)   # BN over feature dim (flatten B*T)
        self.proj_drop = nn.Dropout(dropout)

        self.lstm = nn.LSTM(
            input_size=proj_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional
        )

        out_dim = hidden_dim * (2 if bidirectional else 1)
        self.out_ln = nn.LayerNorm(out_dim)

        self.attn_proj = nn.Linear(out_dim, out_dim)
        self.attn_score = nn.Linear(out_dim, 1, bias=False)

        self.head_drop = nn.Dropout(dropout)
        self.fc = nn.Linear(out_dim, 1)

    def forward(self, x):
        # x: (B,T,F)
        B, T, Fdim = x.shape

        # time-step shared projection: apply BN on (B*T, proj_dim)
        h = self.proj(x)                    # (B,T,proj_dim)
        h = h.reshape(B * T, -1)            # (B*T,proj_dim)
        h = self.bn(h)
        h = F.relu(h)
        h = self.proj_drop(h)
        h = h.reshape(B, T, -1)             # (B,T,proj_dim)

        out, _ = self.lstm(h)               # (B,T,out_dim)
        out = self.out_ln(out)

        a_h = torch.tanh(self.attn_proj(out))       # (B,T,out_dim)
        s = self.attn_score(a_h).squeeze(-1)        # (B,T)
        a = torch.softmax(s, dim=1)                 # (B,T)

        z = torch.sum(out * a.unsqueeze(-1), dim=1) # (B,out_dim)
        z = self.head_drop(z)

        logits = self.fc(z).squeeze(-1)             # (B,)
        return logits, a


@torch.no_grad()
def predict_probs_and_attn(model, loader):
    model.eval()
    probs, ys = [], []
    attn_all = []
    for Xb, yb in loader:
        Xb = Xb.to(DEVICE)
        logits, a = model(Xb)
        pb = torch.sigmoid(logits).cpu().numpy()
        probs.append(pb)
        ys.append(yb.numpy())
        attn_all.append(a.cpu().numpy())
    return np.concatenate(probs), np.concatenate(ys), np.concatenate(attn_all, axis=0)


def train_one_epoch(model, loader, optimizer, loss_fn):
    model.train()
    total_loss = 0.0
    for Xb, yb in loader:
        Xb = Xb.to(DEVICE)
        yb = yb.to(DEVICE)

        optimizer.zero_grad(set_to_none=True)
        logits, _ = model(Xb)
        loss = loss_fn(logits, yb)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=CLIP_NORM)
        optimizer.step()

        total_loss += loss.item() * Xb.size(0)
    return total_loss / len(loader.dataset)


# =========================
# Main
# =========================
def main():
    set_seed(SEED)
    print("DEVICE =", DEVICE)
    print("MODEL_TAG =", MODEL_TAG)

    meta = pd.read_csv(META_PATH, encoding="utf-8-sig", low_memory=False)
    data = np.load(NPZ_PATH, allow_pickle=True)

    # Input sequences use five-year windows.
    X = data["Xl"].astype(np.float32)  # (N,5,F)
    y = data["y"].astype(int)

    train_idx, val_idx, test_idx = split_by_anchor(meta)
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val     = X[val_idx], y[val_idx]
    X_test, y_test   = X[test_idx], y[test_idx]

    print("Split sizes:")
    print("  Train:", len(y_train), "Val:", len(y_val), "Test:", len(y_test))
    print("  PosRate Train/Val/Test:", y_train.mean(), y_val.mean(), y_test.mean())

    # Fit the scaler using the training split only.
    mu, std = compute_standardizer(X_train)
    X_train = apply_standardizer(X_train, mu, std)
    X_val   = apply_standardizer(X_val, mu, std)
    X_test  = apply_standardizer(X_test, mu, std)

    train_loader = DataLoader(SeqDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True, drop_last=False)
    val_loader   = DataLoader(SeqDataset(X_val, y_val), batch_size=BATCH_SIZE, shuffle=False, drop_last=False)
    test_loader  = DataLoader(SeqDataset(X_test, y_test), batch_size=BATCH_SIZE, shuffle=False, drop_last=False)

    input_dim = X_train.shape[-1]
    model = Step5BNBiLSTMAttn(
        input_dim=input_dim,
        proj_dim=PROJ_DIM,
        hidden_dim=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
        bidirectional=BIDIRECTIONAL
    ).to(DEVICE)

    # loss: mild pos_weight or focal
    class_counts = np.bincount(y_train.astype(int), minlength=2)
    neg_count, pos_count = int(class_counts[0]), int(class_counts[1])
    raw_pos_weight = (neg_count / max(1, pos_count))
    mild_pos_weight = float(np.sqrt(raw_pos_weight))
    print(f"Train class counts: neg={neg_count}, pos={pos_count}")
    print(f"raw_pos_weight={raw_pos_weight:.4f} -> mild_pos_weight(sqrt)={mild_pos_weight:.4f}")

    if USE_FOCAL:
        loss_fn = FocalWithLogitsLoss(alpha_pos=FOCAL_ALPHA_POS, gamma=FOCAL_GAMMA)
        print(f"Loss = FocalWithLogitsLoss(alpha_pos={FOCAL_ALPHA_POS}, gamma={FOCAL_GAMMA})")
    else:
        pos_w = torch.tensor([mild_pos_weight], dtype=torch.float32, device=DEVICE)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_w)
        print("Loss = BCEWithLogitsLoss(mild pos_weight)")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=LR_FACTOR, patience=LR_PLATEAU_PATIENCE,
        threshold=MIN_DELTA, threshold_mode="abs", min_lr=MIN_LR
    )

    best_val_prauc = -1.0
    best_state = None
    no_improve = 0

    for epoch in range(1, EPOCHS + 1):
        tr_loss = train_one_epoch(model, train_loader, optimizer, loss_fn)

        val_prob, val_true, _ = predict_probs_and_attn(model, val_loader)
        val_auc = roc_auc_score(val_true, val_prob) if len(np.unique(val_true)) > 1 else float("nan")
        val_prauc = average_precision_score(val_true, val_prob) if len(np.unique(val_true)) > 1 else float("nan")

        scheduler.step(val_prauc)
        lr_now = get_lr(optimizer)

        print(f"Epoch {epoch:03d} | lr={lr_now:.6f} | train_loss={tr_loss:.4f} | val_auc={val_auc:.4f} | val_prauc={val_prauc:.4f}")

        if val_prauc > best_val_prauc + MIN_DELTA:
            best_val_prauc = val_prauc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= EARLY_STOP_PATIENCE:
                print(f"[EarlyStopping] Stop at epoch {epoch}, best val PR-AUC={best_val_prauc:.4f}")
                break

    if best_state is not None:
        torch.save(best_state, MODEL_SAVE_PATH)
        model.load_state_dict(best_state)
        print(f"\n[OK] Best model saved to: {MODEL_SAVE_PATH} (best val PR-AUC={best_val_prauc:.4f})")

    # Maximize F1 on validation and apply the threshold to test.
    val_prob, val_true, _ = predict_probs_and_attn(model, val_loader)
    best_thr = search_best_threshold(val_true.astype(int), val_prob)
    print("\n[VAL] Best threshold by F1:", best_thr)

    test_prob, test_true, test_attn = predict_probs_and_attn(model, test_loader)
    report_metrics("LSTM Step5 (TEST)", test_true.astype(int), test_prob, best_thr["thr"])

    mean_attn = test_attn.mean(axis=0)
    std_attn  = test_attn.std(axis=0)
    print("\n[Explain] TEST Attention mean weights over time steps (oldest->latest):")
    print(mean_attn)
    print("[Explain] TEST Attention std  weights over time steps (oldest->latest):")
    print(std_attn)


if __name__ == "__main__":
    main()
