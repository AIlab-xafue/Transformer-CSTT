import argparse
import json
import os
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_fscore_support, confusion_matrix

"""
CSTT: 5y backbone + Δ cross-scale with SAMPLE-WISE gate (RESIDUAL TOKENS, NO MASK, single-year val)

Data:
- dataset_windows.npz: Xs, Xm, Xl, y
- meta.csv: anchor_year

Split:
- train <=2020, val=2021, test>=2022

logits = logits_5y + gate(x) * logits_delta
gate(x) initialized small (~0.10) to stay close to 5y early, but not stuck at 0.
"""

# =========================
# Config
# =========================
PROCESSED_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data", "annual", "processed"))
NPZ_PATH = os.path.join(PROCESSED_DIR, "dataset_windows.npz")
META_CSV = os.path.join(PROCESSED_DIR, "meta.csv")

MODEL_TAG = "cstt_semdecomp_coral05_val2021_nomask_v1"
PAPER_CKPT_NAME = "cstt_semdecomp_coral05_auto_h05_best.pt"
PAPER_PRECISION_FLOOR = 0.31

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42

TRAIN_MAX_YEAR = 2020
VAL_YEAR = 2021
TEST_MIN_YEAR = 2022

EPOCHS = 90
BATCH_SIZE = 512
LR = 2e-4
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 1.0

LR_FACTOR = 0.5
LR_PLATEAU_PATIENCE = 4
MIN_LR = 5e-6
EARLY_STOP_PATIENCE = 12

FOCAL_ALPHA_POS = 0.7
FOCAL_GAMMA = 2.0



# Gate regularization (target mean gate to avoid collapse)
TARGET_GATE = 0.12
LAMBDA_GATE = 0.05   # penalty on (mean(gate)-TARGET_GATE)^2 ; set 0.0 to disable

# Scale-attn regularization (avoid single-token collapse)
LAMBDA_W_UNIFORM = 0.01  # penalty on KL(w || uniform); set 0.0 to disable
LAMBDA_CORAL = 0.05  # CORAL/MMD-style year alignment on representation

# Gate regularization (set 0.0 to disable)
D_MODEL = 128

IN_DIM = 36  # feature dimension

N_HEAD_TIME = 4
FFN_DIM_TIME = 256
N_LAYERS_TIME = 2
DROPOUT_TIME = 0.25

N_HEAD_SCALE = 4
FFN_DIM_SCALE = 256
N_LAYERS_SCALE = 2
DROPOUT_SCALE = 0.15

DROPOUT_HEAD = 0.25


# =========================
# Utils
# =========================
def set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def standardize_train_only(Xtr: np.ndarray, Xva: np.ndarray, Xte: np.ndarray):
    mu = Xtr.reshape(-1, Xtr.shape[-1]).mean(axis=0, keepdims=True)
    sd = Xtr.reshape(-1, Xtr.shape[-1]).std(axis=0, keepdims=True) + 1e-6
    return ((Xtr - mu) / sd).astype(np.float32), ((Xva - mu) / sd).astype(np.float32), ((Xte - mu) / sd).astype(np.float32)


def find_best_threshold_by_f1(y_true: np.ndarray, y_prob: np.ndarray, n_grid: int = 41):
    thrs = np.linspace(0.0, 1.0, n_grid)
    best = {"thr": 0.5, "f1": -1.0, "precision": 0.0, "recall": 0.0}
    for thr in thrs:
        y_pred = (y_prob >= thr).astype(int)
        p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
        if f1 > best["f1"]:
            best = {"thr": float(thr), "f1": float(f1), "precision": float(p), "recall": float(r)}
    return best


def find_threshold_by_paper_rule(y_true: np.ndarray, y_prob: np.ndarray, precision_floor: float = PAPER_PRECISION_FLOOR):
    thrs = np.linspace(0.01, 0.99, 99)
    rows = []
    for thr in thrs:
        y_pred = (y_prob >= thr).astype(int)
        p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
        rows.append({"thr": float(thr), "precision": float(p), "recall": float(r), "f1": float(f1)})

    df = pd.DataFrame(rows)
    feasible = df[df["precision"] >= precision_floor]
    if feasible.empty:
        pick = df.sort_values(by=["precision", "recall", "f1", "thr"], ascending=[False, False, False, True]).iloc[0]
    else:
        pick = feasible.sort_values(by=["recall", "precision", "f1", "thr"], ascending=[False, False, False, True]).iloc[0]
    return float(pick["thr"])



def _covariance(x: torch.Tensor) -> torch.Tensor:
    # x: [n,d]
    n = x.size(0)
    if n <= 1:
        return x.new_zeros((x.size(1), x.size(1)))
    xc = x - x.mean(dim=0, keepdim=True)
    return (xc.t() @ xc) / (n - 1)

def coral_year_loss(repr: torch.Tensor, years: torch.Tensor) -> torch.Tensor:
    """
    CORAL-style year alignment.
    Align per-year covariance (and mean) to the global batch covariance/mean.
    repr: [B, D]
    years: [B] int
    """
    if repr.dim() != 2:
        repr = repr.view(repr.size(0), -1)
    uniq = torch.unique(years)
    if uniq.numel() <= 1:
        return repr.new_tensor(0.0)

    mu_all = repr.mean(dim=0, keepdim=True)
    cov_all = _covariance(repr)

    loss = repr.new_tensor(0.0)
    cnt = 0
    for y in uniq:
        mask = (years == y)
        if mask.sum() < 2:
            continue
        r = repr[mask]
        mu = r.mean(dim=0, keepdim=True)
        cov = _covariance(r)
        loss = loss + F.mse_loss(mu, mu_all) + F.mse_loss(cov, cov_all)
        cnt += 1
    if cnt == 0:
        return repr.new_tensor(0.0)
    return loss / cnt

class FocalWithLogitsLoss(nn.Module):
    def __init__(self, alpha_pos: float, gamma: float, pos_weight: float):
        super().__init__()
        self.alpha_pos = float(alpha_pos)
        self.gamma = float(gamma)
        self.register_buffer("pos_weight", torch.tensor([float(pos_weight)], dtype=torch.float32))

    def forward(self, logits, targets):
        targets = targets.float()
        bce = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=self.pos_weight, reduction="none")
        p = torch.sigmoid(logits)
        pt = torch.where(targets > 0.5, p, 1 - p)
        alpha = torch.where(targets > 0.5, self.alpha_pos, 1 - self.alpha_pos)
        loss = alpha * (1 - pt).pow(self.gamma) * bce
        return loss.mean()




# Semantic input decomposition (level/trend/shock)
USE_SEMANTIC_DECOMP = True
TREND_MODE = "delta"   # "delta" or "slope"
SHOCK_SOURCE = "x5_delta_last"  # "xs_level" or "x5_delta_last"

def semantic_decompose(Xs, Xm, Xl):
    """Semantic decomposition: 5y-level, 3y-trend, 1y-shock."""
    Xl_level = Xl

    if TREND_MODE == 'delta':
        d0 = torch.zeros_like(Xm[:, :1, :])
        d1 = Xm[:, 1:2, :] - Xm[:, 0:1, :]
        d2 = Xm[:, 2:3, :] - Xm[:, 1:2, :]
        Xm_trend = torch.cat([d0, d1, d2], dim=1)
    elif TREND_MODE == 'slope':
        t = torch.tensor([0.0, 1.0, 2.0], device=Xm.device).view(1, 3, 1)
        t_mean = t.mean(dim=1, keepdim=True)
        x_mean = Xm.mean(dim=1, keepdim=True)
        num = ((t - t_mean) * (Xm - x_mean)).sum(dim=1, keepdim=True)
        den = ((t - t_mean) ** 2).sum(dim=1, keepdim=True).clamp_min(1e-6)
        slope = num / den  # [N,1,F]
        Xm_trend = slope.repeat(1, 3, 1)
    else:
        raise ValueError(f"Unknown TREND_MODE: {TREND_MODE}")

    if SHOCK_SOURCE == 'xs_level':
        Xs_shock = Xs
    elif SHOCK_SOURCE == 'x5_delta_last':
        Xs_shock = Xl[:, -1:, :] - Xl[:, -2:-1, :]
    else:
        raise ValueError(f"Unknown SHOCK_SOURCE: {SHOCK_SOURCE}")

    return Xs_shock, Xm_trend, Xl_level

# =========================
# Dataset
# =========================
class MultiWinDataset(Dataset):
    def __init__(self, Xs: np.ndarray, Xm: np.ndarray, Xl: np.ndarray, years: np.ndarray, y: np.ndarray):
        self.Xs = torch.tensor(Xs, dtype=torch.float32)
        self.Xm = torch.tensor(Xm, dtype=torch.float32)
        self.Xl = torch.tensor(Xl, dtype=torch.float32)


        # Optional semantic decomposition (computed on-the-fly from raw windows)
        if USE_SEMANTIC_DECOMP:
            self.Xs, self.Xm, self.Xl = semantic_decompose(self.Xs, self.Xm, self.Xl)
        self.years = torch.tensor(years, dtype=torch.long)
        self.y  = torch.tensor(y,  dtype=torch.float32)

    def __len__(self):
        return self.y.numel()

    def __getitem__(self, idx):
        return self.Xs[idx], self.Xm[idx], self.Xl[idx], self.years[idx], self.y[idx]


# =========================
# Model blocks
# =========================
class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 64):
        super().__init__()
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]


class AttnPool(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.query = nn.Parameter(torch.randn(d_model))

    def forward(self, h):
        attn = torch.softmax(torch.einsum("btd,d->bt", h, self.query), dim=1)
        pooled = torch.einsum("bt,btd->bd", attn, h)
        return pooled, attn


class WindowEncoder(nn.Module):
    def __init__(self, in_dim: int, d_model: int):
        super().__init__()
        self.proj = nn.Linear(in_dim, d_model)
        self.pos = PositionalEncoding(d_model, max_len=16)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=N_HEAD_TIME,
            dim_feedforward=FFN_DIM_TIME, dropout=DROPOUT_TIME,
            batch_first=True, norm_first=True
        )
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=N_LAYERS_TIME)
        self.pool = AttnPool(d_model)

    def forward(self, x):
        h = self.proj(x)
        h = self.pos(h)
        h = self.enc(h)
        z, attn = self.pool(h)
        return z, attn


class ScaleTransformer(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=N_HEAD_SCALE,
            dim_feedforward=FFN_DIM_SCALE, dropout=DROPOUT_SCALE,
            batch_first=True, norm_first=True
        )
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=N_LAYERS_SCALE)

    def forward(self, toks):
        return self.enc(toks)


class CSTT_5ySampleGate(nn.Module):
    def __init__(self, in_dim: int, d_model: int):
        super().__init__()
        self.win = WindowEncoder(in_dim, d_model)

        self.head_base = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(DROPOUT_HEAD),
            nn.Linear(d_model, 1)
        )

        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.cls, std=0.02)
        self.scale_emb = nn.Embedding(3, d_model)
        self.scale_tf = ScaleTransformer(d_model)

        self.head_delta = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(DROPOUT_HEAD),
            nn.Linear(d_model, 1)
        )
        nn.init.normal_(self.head_delta[-1].weight, std=0.02)
        nn.init.zeros_(self.head_delta[-1].bias)

        self.gate_mlp = nn.Sequential(
            nn.LayerNorm(d_model * 3),
            nn.Linear(d_model * 3, d_model),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(d_model, 1)
        )
        nn.init.zeros_(self.gate_mlp[-1].weight)
        nn.init.constant_(self.gate_mlp[-1].bias, -2.2)  # sigmoid(-2.2)≈0.10

    def forward(self, Xs, Xm, Xl, return_repr: bool = False):
        z1, attn1 = self.win(Xs)
        z3, attn3 = self.win(Xm)
        z5, attn5 = self.win(Xl)

        logits_base = self.head_base(z5).squeeze(-1)

        B = Xs.size(0)
        r1 = (z1 - z5)
        r3 = (z3 - z5)
        r5 = z5

        t1 = r1 + self.scale_emb(torch.zeros(B, device=Xs.device, dtype=torch.long))
        t3 = r3 + self.scale_emb(torch.ones(B, device=Xs.device, dtype=torch.long))
        t5 = r5 + self.scale_emb(torch.full((B,), 2, device=Xs.device, dtype=torch.long))

        toks = torch.stack([t1, t3, t5], dim=1)  # [B,3,D]
        cls = self.cls.expand(B, -1, -1)
        seq = torch.cat([cls, toks], dim=1)      # [B,4,D]

        out = self.scale_tf(seq)
        cls_out = out[:, 0, :]
        tok_out = out[:, 1:, :]

        w = torch.softmax(torch.einsum("bd,bld->bl", cls_out, tok_out), dim=1)  # [B,3]
        delta_vec = torch.einsum("bl,bld->bd", w, tok_out)
        logits_delta = self.head_delta(delta_vec).squeeze(-1)

        gate_in = torch.cat([z1, z3, z5], dim=1)
        gate = torch.sigmoid(self.gate_mlp(gate_in)).squeeze(-1)  # [B]

        logits = logits_base + gate * logits_delta
        # representation for year alignment (use scale-transformer CLS)
        rep = cls_out
        if return_repr:
            return logits, (attn1, attn3, attn5), w, gate, rep
        return logits, (attn1, attn3, attn5), w, gate


@torch.no_grad()
def eval_epoch(model, loader):
    model.eval()
    ys, ps = [], []
    attn1_all, attn3_all, attn5_all = [], [], []
    w_all, g_all = [], []

    for Xs_b, Xm_b, Xl_b, yr_b, y_b in loader:
        Xs_b, Xm_b, Xl_b = Xs_b.to(DEVICE), Xm_b.to(DEVICE), Xl_b.to(DEVICE)
        y_b = y_b.to(DEVICE)

        logits, (attn1, attn3, attn5), w, gate = model(Xs_b, Xm_b, Xl_b)
        prob = torch.sigmoid(logits)

        ys.append(y_b.detach().cpu().numpy())
        ps.append(prob.detach().cpu().numpy())
        attn1_all.append(attn1.detach().cpu().numpy())
        attn3_all.append(attn3.detach().cpu().numpy())
        attn5_all.append(attn5.detach().cpu().numpy())
        w_all.append(w.detach().cpu().numpy())
        g_all.append(gate.detach().cpu().numpy())

    y = np.concatenate(ys)
    p = np.concatenate(ps)

    auc = roc_auc_score(y, p) if (y.max() > 0 and y.min() < 1) else float("nan")
    pr  = average_precision_score(y, p) if (y.max() > 0 and y.min() < 1) else float("nan")

    attn1 = np.concatenate(attn1_all, axis=0)
    attn3 = np.concatenate(attn3_all, axis=0)
    attn5 = np.concatenate(attn5_all, axis=0)
    w = np.concatenate(w_all, axis=0)
    g = np.concatenate(g_all, axis=0)

    explain = {
        "attn1_mean": attn1.mean(axis=0),
        "attn3_mean": attn3.mean(axis=0),
        "attn5_mean": attn5.mean(axis=0),
        "w_mean": w.mean(axis=0),
        "w_std":  w.std(axis=0),
        "gate_mean": float(g.mean()),
        "gate_std":  float(g.std()),
        "gate_p50":  float(np.quantile(g, 0.50)),
        "gate_p90":  float(np.quantile(g, 0.90)),
        "gate_p99":  float(np.quantile(g, 0.99)),
    }
    return auc, pr, y, p, explain


def load_eval_split():
    data = np.load(NPZ_PATH, allow_pickle=True)
    Xs, Xm, Xl, y = data["Xs"], data["Xm"], data["Xl"], data["y"]
    meta = pd.read_csv(META_CSV)
    years = meta["anchor_year"].values.astype(int)
    anchor_year = meta["anchor_year"].to_numpy()

    train_idx = np.where(anchor_year <= TRAIN_MAX_YEAR)[0]
    val_idx = np.where(anchor_year == VAL_YEAR)[0]
    test_idx = np.where(anchor_year >= TEST_MIN_YEAR)[0]

    Xs_tr, Xs_va, Xs_te = Xs[train_idx], Xs[val_idx], Xs[test_idx]
    Xm_tr, Xm_va, Xm_te = Xm[train_idx], Xm[val_idx], Xm[test_idx]
    Xl_tr, Xl_va, Xl_te = Xl[train_idx], Xl[val_idx], Xl[test_idx]
    y_va, y_te = y[val_idx], y[test_idx]
    yr_va, yr_te = years[val_idx], years[test_idx]

    Xs_tr, Xs_va, Xs_te = standardize_train_only(Xs_tr, Xs_va, Xs_te)
    Xm_tr, Xm_va, Xm_te = standardize_train_only(Xm_tr, Xm_va, Xm_te)
    Xl_tr, Xl_va, Xl_te = standardize_train_only(Xl_tr, Xl_va, Xl_te)

    val_loader = DataLoader(MultiWinDataset(Xs_va, Xm_va, Xl_va, yr_va, y_va), batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(MultiWinDataset(Xs_te, Xm_te, Xl_te, yr_te, y_te), batch_size=BATCH_SIZE, shuffle=False)
    return val_loader, test_loader


def evaluate_paper_checkpoint():
    set_seed(SEED)
    ckpt_path = os.path.join(PROCESSED_DIR, PAPER_CKPT_NAME)
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Paper checkpoint not found: {ckpt_path}")

    print(f"DEVICE = {DEVICE}")
    print(f"Evaluating paper checkpoint: {PAPER_CKPT_NAME}")
    print(f"Paper operating rule: maximize validation recall under precision>={PAPER_PRECISION_FLOOR:.2f}")

    val_loader, test_loader = load_eval_split()
    model = CSTT_5ySampleGate(in_dim=IN_DIM, d_model=D_MODEL).to(DEVICE)
    try:
        ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=True)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location=DEVICE)
    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state_dict)

    _, _, yv, pv, _ = eval_epoch(model, val_loader)
    thr = find_threshold_by_paper_rule(yv, pv)

    te_auc, te_pr, yt, pt, ex = eval_epoch(model, test_loader)
    y_pred = (pt >= thr).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(yt, y_pred, average="binary", zero_division=0)
    cm = confusion_matrix(yt, y_pred)
    alert_rate = float(y_pred.mean())

    result = {
        "model": "Transformer-135y",
        "checkpoint": PAPER_CKPT_NAME,
        "precision_floor": PAPER_PRECISION_FLOOR,
        "threshold": float(thr),
        "AUC": float(te_auc),
        "PR-AUC": float(te_pr),
        "Precision": float(p),
        "Recall": float(r),
        "F1": float(f1),
        "AlertRate": alert_rate,
        "confusion_matrix": cm.tolist(),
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

    out_dir = os.path.join(os.path.dirname(__file__), "outputs")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "transformer_135y_paper_eval.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print("\n--- Transformer-135y paper checkpoint (TEST) ---")
    print(f"Threshold = {thr:.2f}")
    print(f"AUC       = {te_auc:.6f}")
    print(f"PR-AUC    = {te_pr:.6f}")
    print(f"Precision = {p:.6f} | Recall = {r:.6f} | F1 = {f1:.6f} | AlertRate = {alert_rate:.6f}")
    print("Confusion Matrix [[TN, FP],[FN, TP]]:")
    print(cm)
    print(f"Saved: {out_path}")


def train_one_run():
    set_seed(SEED)
    print(f"DEVICE = {DEVICE}")
    print(f"MODEL_TAG = {MODEL_TAG}")
    print(f"TARGET_GATE = {TARGET_GATE} | LAMBDA_GATE = {LAMBDA_GATE} | LAMBDA_W_UNIFORM = {LAMBDA_W_UNIFORM} | LAMBDA_CORAL = {LAMBDA_CORAL}")

    data = np.load(NPZ_PATH, allow_pickle=True)
    Xs, Xm, Xl, y = data["Xs"], data["Xm"], data["Xl"], data["y"]
    meta = pd.read_csv(META_CSV)
    years = meta['anchor_year'].values.astype(int)
    anchor_year = meta["anchor_year"].to_numpy()

    train_idx = np.where(anchor_year <= TRAIN_MAX_YEAR)[0]
    val_idx   = np.where(anchor_year == VAL_YEAR)[0]
    test_idx  = np.where(anchor_year >= TEST_MIN_YEAR)[0]

    print("Split sizes:")
    print(f"  Train: {len(train_idx)} Val: {len(val_idx)} Test: {len(test_idx)}")
    print("  PosRate Train/Val/Test:", y[train_idx].mean(), y[val_idx].mean(), y[test_idx].mean())

    Xs_tr, Xs_va, Xs_te = Xs[train_idx], Xs[val_idx], Xs[test_idx]
    Xm_tr, Xm_va, Xm_te = Xm[train_idx], Xm[val_idx], Xm[test_idx]
    Xl_tr, Xl_va, Xl_te = Xl[train_idx], Xl[val_idx], Xl[test_idx]
    y_tr,  y_va,  y_te  = y[train_idx],  y[val_idx],  y[test_idx]
    yr_tr, yr_va, yr_te = years[train_idx], years[val_idx], years[test_idx]
    Xs_tr, Xs_va, Xs_te = standardize_train_only(Xs_tr, Xs_va, Xs_te)
    Xm_tr, Xm_va, Xm_te = standardize_train_only(Xm_tr, Xm_va, Xm_te)
    Xl_tr, Xl_va, Xl_te = standardize_train_only(Xl_tr, Xl_va, Xl_te)

    n_pos = float(y_tr.sum())
    n_neg = float(len(y_tr) - n_pos)
    pos_weight = n_neg / max(n_pos, 1.0)
    print(f"Train class counts: neg={int(n_neg)}, pos={int(n_pos)}")
    print(f"pos_weight(raw neg/pos) = {pos_weight:.4f}")

    train_loader = DataLoader(MultiWinDataset(Xs_tr, Xm_tr, Xl_tr, yr_tr, y_tr), batch_size=BATCH_SIZE, shuffle=True, drop_last=False)
    val_loader   = DataLoader(MultiWinDataset(Xs_va, Xm_va, Xl_va, yr_va, y_va), batch_size=BATCH_SIZE, shuffle=False)
    test_loader  = DataLoader(MultiWinDataset(Xs_te, Xm_te, Xl_te, yr_te, y_te), batch_size=BATCH_SIZE, shuffle=False)

    model = CSTT_5ySampleGate(in_dim=IN_DIM, d_model=D_MODEL).to(DEVICE)
    loss_fn = FocalWithLogitsLoss(alpha_pos=FOCAL_ALPHA_POS, gamma=FOCAL_GAMMA, pos_weight=pos_weight)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=LR_FACTOR, patience=LR_PLATEAU_PATIENCE, min_lr=MIN_LR
    )

    print(f"Loss = FocalWithLogitsLoss(alpha_pos={FOCAL_ALPHA_POS}, gamma={FOCAL_GAMMA}, pos_weight={pos_weight:.4f})")

    best_pr, best_epoch, bad = -1.0, -1, 0
    ckpt_path = os.path.join(PROCESSED_DIR, f"{MODEL_TAG}_best.pt")

    for ep in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0

        for Xs_b, Xm_b, Xl_b, yr_b, y_b in train_loader:
            Xs_b, Xm_b, Xl_b = Xs_b.to(DEVICE), Xm_b.to(DEVICE), Xl_b.to(DEVICE)
            y_b = y_b.to(DEVICE)

            optimizer.zero_grad(set_to_none=True)
            logits, _, w, gate, rep = model(Xs_b, Xm_b, Xl_b, return_repr=True)
            loss_main = loss_fn(logits, y_b)
            loss = loss_main
            # target-gate regularization
            if LAMBDA_GATE > 0:
                loss = loss + LAMBDA_GATE * (gate.mean() - TARGET_GATE).pow(2)
            # scale-attn regularization: KL(w || uniform)
            if LAMBDA_W_UNIFORM > 0:
                u = torch.full_like(w, 1.0 / w.size(1))
                kl = (w * (torch.log(w + 1e-8) - torch.log(u + 1e-8))).sum(dim=1).mean()
                loss = loss + LAMBDA_W_UNIFORM * kl
            if LAMBDA_CORAL > 0:
                loss = loss + LAMBDA_CORAL * coral_year_loss(rep, yr_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()

            total_loss += float(loss.detach().cpu().item()) * Xs_b.size(0)

        train_loss = total_loss / len(train_loader.dataset)

        val_auc, val_pr, _, _, ex = eval_epoch(model, val_loader)
        scheduler.step(val_pr)
        lr_now = optimizer.param_groups[0]["lr"]
        print(f"Epoch {ep:03d} | lr={lr_now:.2e} | train_loss={train_loss:.4f} | VAL AUC={val_auc:.4f} | VAL PR-AUC={val_pr:.4f} | gate_mean={ex['gate_mean']:.3f}")

        if val_pr > best_pr + 1e-6:
            best_pr, best_epoch, bad = val_pr, ep, 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            bad += 1
            if bad >= EARLY_STOP_PATIENCE:
                print(f"[EARLY STOP] no improvement for {EARLY_STOP_PATIENCE} epochs. Best epoch={best_epoch}, best VAL PR-AUC={best_pr:.4f}")
                break

    try:
        sd = torch.load(ckpt_path, map_location=DEVICE, weights_only=True)
    except TypeError:
        sd = torch.load(ckpt_path, map_location=DEVICE)
    model.load_state_dict(sd)
    print(f"\nLoaded best model from {ckpt_path} (best VAL PR-AUC={best_pr:.4f}, epoch={best_epoch})")

    _, _, yv, pv, _ = eval_epoch(model, val_loader)
    best_thr = find_best_threshold_by_f1(yv, pv)
    print("\n[VAL] Best threshold by F1:", best_thr)

    te_auc, te_pr, yt, pt, ex = eval_epoch(model, test_loader)
    y_pred = (pt >= best_thr["thr"]).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(yt, y_pred, average="binary", zero_division=0)
    cm = confusion_matrix(yt, y_pred)

    print(f"\n--- {MODEL_TAG} (TEST) @thr=F1 ---")
    print(f"Threshold = {best_thr['thr']:.2f}")
    print(f"AUC     = {te_auc:.4f}")
    print(f"PR-AUC  = {te_pr:.4f}")
    print(f"Precision = {p:.4f} | Recall = {r:.4f} | F1 = {f1:.4f}")
    print("Confusion Matrix [[TN, FP],[FN, TP]]:")
    print(cm)

    print("\n[Explain] TEST delta scale-attn weights mean for (r1=z1-z5, r3=z3-z5, z5):")
    print(ex["w_mean"])
    print("[Explain] TEST delta scale-attn weights std  for (r1, r3, z5):")
    print(ex["w_std"])
    print("\n[Explain] TEST sample-gate stats:")
    print({k: ex[k] for k in ["gate_mean","gate_std","gate_p50","gate_p90","gate_p99"]})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train",
        action="store_true",
        help="Run the historical training entry instead of evaluating the frozen paper checkpoint.",
    )
    args = parser.parse_args()
    if args.train:
        train_one_run()
    else:
        evaluate_paper_checkpoint()


if __name__ == "__main__":
    main()
