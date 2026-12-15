# -*- coding: utf-8 -*-
"""
Standalone quarterly training script generated from the verified source files in this folder.
It keeps the original model, training parameters, recall-priority threshold rule, and safe output path,
but removes project-local module imports so this file can be read and run independently.
"""
import os
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_fscore_support, confusion_matrix
from pathlib import Path

# Single-file path and split configuration
THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = THIS_DIR.parents[1]
PROCESSED_DIR = str(PROJECT_ROOT / "data" / "quarterly" / "processed")
NPZ_PATH = str(Path(PROCESSED_DIR) / "dataset_windows.npz")
META_CSV = str(Path(PROCESSED_DIR) / "meta.csv")
TRAIN_MAX_YEAR = 2020
VAL_YEAR = 2021
TEST_MIN_YEAR = 2022

"""
CSTT: 5y backbone + delta cross-scale with SAMPLE-WISE gate (RESIDUAL TOKENS, NO MASK, single-year val)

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

MODEL_TAG = "cstt_semdecomp_coral05_val2021_nomask_v1"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42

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
        d_rest = Xm[:, 1:, :] - Xm[:, :-1, :]
        Xm_trend = torch.cat([d0, d_rest], dim=1)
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
        self.pos = PositionalEncoding(d_model, max_len=128)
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
        nn.init.constant_(self.gate_mlp[-1].bias, -2.2)  # sigmoid(-2.2) is approximately 0.10.

    def cross_scale_correction(self, z1, z3, z5, use_residual=True):
        if use_residual:
            z1 = z1 - z5
            z3 = z3 - z5
        B = z5.size(0)
        t1 = z1 + self.scale_emb(torch.zeros(B, device=z5.device, dtype=torch.long))
        t3 = z3 + self.scale_emb(torch.ones(B, device=z5.device, dtype=torch.long))
        t5 = z5 + self.scale_emb(torch.full((B,), 2, device=z5.device, dtype=torch.long))

        toks = torch.stack([t1, t3, t5], dim=1)  # [B,3,D]
        cls = self.cls.expand(B, -1, -1)
        seq = torch.cat([cls, toks], dim=1)      # [B,4,D]

        out = self.scale_tf(seq)
        cls_out = out[:, 0, :]
        tok_out = out[:, 1:, :]

        w = torch.softmax(torch.einsum("bd,bld->bl", cls_out, tok_out), dim=1)  # [B,3]
        delta_vec = torch.einsum("bl,bld->bd", w, tok_out)
        logits_delta = self.head_delta(delta_vec).squeeze(-1)
        return logits_delta, w, cls_out

    def forward(self, Xs, Xm, Xl, return_repr: bool = False):
        z1, attn1 = self.win(Xs)
        z3, attn3 = self.win(Xm)
        z5, attn5 = self.win(Xl)

        logits_base = self.head_base(z5).squeeze(-1)
        logits_delta, w, cls_out = self.cross_scale_correction(z1, z3, z5)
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
# Recall-priority q_jump2_gate01 training entry
# =========================
import os
from contextlib import contextmanager

import torch.nn.functional as F
from torch.utils.data import WeightedRandomSampler

from sklearn.metrics import precision_recall_fscore_support, confusion_matrix



def _env_flag(name: str, default: bool = False) -> bool:
    v = os.getenv(name)
    if v is None:
        return bool(default)
    return str(v).strip().lower() in {"1", "true", "yes", "y", "on"}


def _env_float(name: str, default: float) -> float:
    v = os.getenv(name)
    return float(v) if v is not None else float(default)


def _env_int(name: str, default: int) -> int:
    v = os.getenv(name)
    return int(v) if v is not None else int(default)


TRIAL_TAG = os.getenv("OPT_TRIAL_TAG", "q_jump2_gate01")
MODEL_TAG = MODEL_TAG + f"_recallprio_{TRIAL_TAG}"

VAL_MIN_PRECISION = _env_float("OPT_MIN_PRECISION", 0.32)
VAL_MAX_ALERT_RATE = _env_float("OPT_MAX_ALERT_RATE", 0.20)
VAL_RECALL_BETA = _env_float("OPT_BETA", 2.0)
CHECKPOINT_MODE = os.getenv("OPT_CHECKPOINT_MODE", "prauc_first")
EARLY_STOP_PATIENCE_LOCAL = _env_int("OPT_PATIENCE", 4)

# Keep original structure; only improve generalization knobs.
FORCE_USE_INPUT_SMOOTH = _env_flag("OPT_USE_INPUT_SMOOTH", True)
FORCE_SMOOTH_ALPHA = _env_float("OPT_SMOOTH_ALPHA", 0.70)
FORCE_LAMBDA_GATE = _env_float("OPT_LAMBDA_GATE", 0.01)
FORCE_LAMBDA_W_UNIFORM = _env_float("OPT_LAMBDA_W_UNIFORM", 0.00)
FORCE_LAMBDA_CORAL = _env_float("OPT_LAMBDA_CORAL", 0.00)

USE_WEIGHTED_SAMPLER = _env_flag("OPT_USE_WEIGHTED_SAMPLER", False)
SAMPLER_POS_BOOST = _env_float("OPT_SAMPLER_POS_BOOST", 1.0)
SAMPLER_POS_TARGET = _env_float("OPT_SAMPLER_POS_TARGET", 0.30)
POS_WEIGHT_SCALE = _env_float("OPT_POS_WEIGHT_SCALE", 1.0)

USE_REVIN = _env_flag("OPT_USE_REVIN", False)
USE_REVIN_AFFINE = _env_flag("OPT_USE_REVIN_AFFINE", True)

USE_RDROP = _env_flag("OPT_USE_RDROP", False)
RDROP_ALPHA = _env_float("OPT_RDROP_ALPHA", 0.25)

USE_SAM = _env_flag("OPT_USE_SAM", False)
SAM_RHO = _env_float("OPT_SAM_RHO", 0.03)

USE_EMA = _env_flag("OPT_USE_EMA", False)
EMA_DECAY = _env_float("OPT_EMA_DECAY", 0.995)

EPOCHS_OVERRIDE = _env_int("OPT_EPOCHS", 60)
PRAUC_TOLERANCE = _env_float("OPT_PRAUC_TOLERANCE", 0.004)
PRAUC_HARD_DROP = _env_float("OPT_PRAUC_HARD_DROP", 0.010)
OUT_DIR = os.getenv("OPT_OUT_DIR", os.path.join(os.path.dirname(__file__), "outputs_train_single"))
LOCAL_PROCESSED_DIR = PROCESSED_DIR

OVERRIDE_LR = os.getenv("OPT_LR")
OVERRIDE_WEIGHT_DECAY = os.getenv("OPT_WEIGHT_DECAY")
OVERRIDE_DROPOUT_TIME = os.getenv("OPT_DROPOUT_TIME")
OVERRIDE_DROPOUT_SCALE = os.getenv("OPT_DROPOUT_SCALE")
OVERRIDE_DROPOUT_HEAD = os.getenv("OPT_DROPOUT_HEAD")
OVERRIDE_FOCAL_GAMMA = os.getenv("OPT_FOCAL_GAMMA")
OVERRIDE_SEED = os.getenv("OPT_SEED", "42")
OVERRIDE_TREND_MODE = os.getenv("OPT_TREND_MODE")
OVERRIDE_SHOCK_SOURCE = os.getenv("OPT_SHOCK_SOURCE")
OVERRIDE_USE_TIME_NORM = os.getenv("OPT_USE_TIME_NORM")
OVERRIDE_USE_DELTA_AUG = os.getenv("OPT_USE_DELTA_AUG")
OVERRIDE_DELTA_SCALE = os.getenv("OPT_DELTA_SCALE")
OVERRIDE_USE_SEMDECOMP = os.getenv("OPT_USE_SEMDECOMP", "0")
OVERRIDE_D_MODEL = os.getenv("OPT_D_MODEL", "160")
OVERRIDE_N_HEAD_TIME = os.getenv("OPT_N_HEAD_TIME", "8")
OVERRIDE_N_HEAD_SCALE = os.getenv("OPT_N_HEAD_SCALE", "8")


class RevIN1D(torch.nn.Module):
    def __init__(self, n_feat: int, affine: bool = True, eps: float = 1e-5):
        super().__init__()
        self.n_feat = int(n_feat)
        self.affine = bool(affine)
        self.eps = float(eps)
        if self.affine:
            self.gamma = torch.nn.Parameter(torch.ones(1, 1, self.n_feat))
            self.beta = torch.nn.Parameter(torch.zeros(1, 1, self.n_feat))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mu = x.mean(dim=1, keepdim=True)
        sd = x.std(dim=1, keepdim=True, unbiased=False).clamp_min(self.eps)
        z = (x - mu) / sd
        if self.affine:
            z = z * self.gamma + self.beta
        return z


class CSTTWithRevIN(torch.nn.Module):
    def __init__(self, core: torch.nn.Module, in_dim: int, use_revin: bool, affine: bool):
        super().__init__()
        self.core = core
        self.use_revin = bool(use_revin)
        if self.use_revin:
            self.rs = RevIN1D(in_dim, affine=affine)
            self.rm = RevIN1D(in_dim, affine=affine)
            self.rl = RevIN1D(in_dim, affine=affine)

    def forward(self, Xs, Xm, Xl, return_repr: bool = False):
        if self.use_revin:
            Xs = self.rs(Xs)
            Xm = self.rm(Xm)
            Xl = self.rl(Xl)
        return self.core(Xs, Xm, Xl, return_repr=return_repr)


class EMAHelper:
    def __init__(self, model: torch.nn.Module, decay: float = 0.995):
        self.model = model
        self.decay = float(decay)
        self.shadow = {}
        self.backup = {}
        for name, p in model.named_parameters():
            if p.requires_grad:
                self.shadow[name] = p.data.clone()

    @torch.no_grad()
    def update(self):
        for name, p in self.model.named_parameters():
            if p.requires_grad:
                self.shadow[name].mul_(self.decay).add_(p.data, alpha=(1.0 - self.decay))

    @contextmanager
    def average_parameters(self):
        self.backup = {}
        for name, p in self.model.named_parameters():
            if p.requires_grad:
                self.backup[name] = p.data.clone()
                p.data.copy_(self.shadow[name])
        try:
            yield
        finally:
            for name, p in self.model.named_parameters():
                if p.requires_grad:
                    p.data.copy_(self.backup[name])
            self.backup = {}


class SAM:
    def __init__(self, optimizer: torch.optim.Optimizer, rho: float = 0.03, eps: float = 1e-12):
        self.optimizer = optimizer
        self.rho = float(rho)
        self.eps = float(eps)

    @torch.no_grad()
    def first_step(self, zero_grad: bool = True):
        grad_norm = torch.norm(
            torch.stack(
                [
                    p.grad.norm(p=2)
                    for group in self.optimizer.param_groups
                    for p in group["params"]
                    if p.grad is not None
                ]
            ),
            p=2,
        )
        scale = self.rho / (grad_norm + self.eps)
        for group in self.optimizer.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                e_w = p.grad * scale
                p.add_(e_w)
                p.sam_e_w = e_w
        if zero_grad:
            self.optimizer.zero_grad(set_to_none=True)

    @torch.no_grad()
    def second_step(self, zero_grad: bool = True):
        for group in self.optimizer.param_groups:
            for p in group["params"]:
                if hasattr(p, "sam_e_w"):
                    p.sub_(p.sam_e_w)
                    delattr(p, "sam_e_w")
        self.optimizer.step()
        if zero_grad:
            self.optimizer.zero_grad(set_to_none=True)


def bernoulli_sym_kl_from_logits(logits_a: torch.Tensor, logits_b: torch.Tensor) -> torch.Tensor:
    p = torch.sigmoid(logits_a).clamp(1e-6, 1.0 - 1e-6)
    q = torch.sigmoid(logits_b).clamp(1e-6, 1.0 - 1e-6)
    kl_pq = p * (torch.log(p) - torch.log(q)) + (1 - p) * (torch.log(1 - p) - torch.log(1 - q))
    kl_qp = q * (torch.log(q) - torch.log(p)) + (1 - q) * (torch.log(1 - q) - torch.log(1 - p))
    return 0.5 * (kl_pq + kl_qp).mean()


def build_weighted_sampler(y: np.ndarray, positive_target: float) -> WeightedRandomSampler:
    y = np.asarray(y).astype(int)
    pos_mask = y == 1
    neg_mask = ~pos_mask
    n_pos = int(pos_mask.sum())
    n_neg = int(neg_mask.sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Training split must contain both positive and negative samples.")
    pos_per = float(positive_target) / n_pos
    neg_per = (1.0 - float(positive_target)) / n_neg
    weights = np.where(pos_mask, pos_per, neg_per).astype(np.float64)
    return WeightedRandomSampler(weights=torch.tensor(weights, dtype=torch.double), num_samples=len(y), replacement=True)


def find_best_threshold_by_recall(y_true: np.ndarray, y_prob: np.ndarray):
    return search_best_threshold_by_recall_priority(
        y_true,
        y_prob,
        min_precision=VAL_MIN_PRECISION,
        max_alert_rate=VAL_MAX_ALERT_RATE,
        beta=VAL_RECALL_BETA,
    )


def build_checkpoint_key(sel: dict, val_prauc: float, val_auc: float):
    if CHECKPOINT_MODE == "prauc_first":
        pr = -1.0 if val_prauc is None or not np.isfinite(val_prauc) else float(val_prauc)
        auc = -1.0 if val_auc is None or not np.isfinite(val_auc) else float(val_auc)
        return (
            int(bool(sel.get("feasible", False))),
            pr,
            float(sel.get("recall", 0.0)),
            auc,
            float(sel.get("f2", 0.0)),
            float(sel.get("precision", 0.0)),
            -float(sel.get("alert_rate", 1.0)),
            -float(sel.get("thr", 0.5)),
        )
    return make_selection_key(sel, val_prauc, val_auc)


def should_replace_checkpoint(current_best: dict, candidate: dict) -> bool:
    if current_best is None:
        return True
    pr_diff = float(candidate["val_prauc"] - current_best["val_prauc"])
    if pr_diff > PRAUC_TOLERANCE:
        return True
    if pr_diff < -PRAUC_HARD_DROP:
        return False
    cand_sel = candidate["val_sel"]
    best_sel = current_best["val_sel"]
    cand_key = (
        int(bool(cand_sel.get("feasible", False))),
        float(cand_sel.get("recall", 0.0)),
        float(cand_sel.get("f2", 0.0)),
        float(cand_sel.get("precision", 0.0)),
        float(candidate.get("val_auc", -1.0)),
        -float(cand_sel.get("alert_rate", 1.0)),
        -float(cand_sel.get("thr", 0.5)),
    )
    best_key = (
        int(bool(best_sel.get("feasible", False))),
        float(best_sel.get("recall", 0.0)),
        float(best_sel.get("f2", 0.0)),
        float(best_sel.get("precision", 0.0)),
        float(current_best.get("val_auc", -1.0)),
        -float(best_sel.get("alert_rate", 1.0)),
        -float(best_sel.get("thr", 0.5)),
    )
    return cand_key > best_key


def compute_loss_parts(model, Xs_b, Xm_b, Xl_b, yr_b, y_b, loss_fn):
    logits, _, w, gate, rep = model(Xs_b, Xm_b, Xl_b, return_repr=True)
    loss = loss_fn(logits, y_b)
    if LAMBDA_GATE > 0:
        loss = loss + LAMBDA_GATE * (gate.mean() - TARGET_GATE).pow(2)
    if LAMBDA_W_UNIFORM > 0:
        u = torch.full_like(w, 1.0 / w.size(1))
        kl = (w * (torch.log(w + 1e-8) - torch.log(u + 1e-8))).sum(dim=1).mean()
        loss = loss + LAMBDA_W_UNIFORM * kl
    if LAMBDA_CORAL > 0:
        loss = loss + LAMBDA_CORAL * coral_year_loss(rep, yr_b)
    return loss, logits


def main():
    global SEED, PROCESSED_DIR, NPZ_PATH, META_CSV, USE_INPUT_SMOOTH, SMOOTH_ALPHA
    global LAMBDA_GATE, LAMBDA_W_UNIFORM, LAMBDA_CORAL, EPOCHS, LR, WEIGHT_DECAY
    global DROPOUT_TIME, DROPOUT_SCALE, DROPOUT_HEAD, FOCAL_GAMMA, D_MODEL
    global N_HEAD_TIME, N_HEAD_SCALE, TREND_MODE, SHOCK_SOURCE, USE_SAMPLE_TIME_NORM
    global USE_DELTA_AUGMENT, DELTA_SCALE, USE_SEMANTIC_DECOMP
    os.makedirs(OUT_DIR, exist_ok=True)
    if OVERRIDE_SEED is not None:
        SEED = int(OVERRIDE_SEED)
    set_seed(SEED)
    PROCESSED_DIR = LOCAL_PROCESSED_DIR
    NPZ_PATH = os.path.join(PROCESSED_DIR, "dataset_windows.npz")
    META_CSV = os.path.join(PROCESSED_DIR, "meta.csv")
    USE_INPUT_SMOOTH = bool(FORCE_USE_INPUT_SMOOTH)
    SMOOTH_ALPHA = float(FORCE_SMOOTH_ALPHA)
    LAMBDA_GATE = float(FORCE_LAMBDA_GATE)
    LAMBDA_W_UNIFORM = float(FORCE_LAMBDA_W_UNIFORM)
    LAMBDA_CORAL = float(FORCE_LAMBDA_CORAL)
    EPOCHS = int(EPOCHS_OVERRIDE)
    if OVERRIDE_LR is not None:
        LR = float(OVERRIDE_LR)
    if OVERRIDE_WEIGHT_DECAY is not None:
        WEIGHT_DECAY = float(OVERRIDE_WEIGHT_DECAY)
    if OVERRIDE_DROPOUT_TIME is not None:
        DROPOUT_TIME = float(OVERRIDE_DROPOUT_TIME)
    if OVERRIDE_DROPOUT_SCALE is not None:
        DROPOUT_SCALE = float(OVERRIDE_DROPOUT_SCALE)
    if OVERRIDE_DROPOUT_HEAD is not None:
        DROPOUT_HEAD = float(OVERRIDE_DROPOUT_HEAD)
    if OVERRIDE_FOCAL_GAMMA is not None:
        FOCAL_GAMMA = float(OVERRIDE_FOCAL_GAMMA)
    if OVERRIDE_D_MODEL is not None:
        D_MODEL = int(OVERRIDE_D_MODEL)
    if OVERRIDE_N_HEAD_TIME is not None:
        N_HEAD_TIME = int(OVERRIDE_N_HEAD_TIME)
    if OVERRIDE_N_HEAD_SCALE is not None:
        N_HEAD_SCALE = int(OVERRIDE_N_HEAD_SCALE)
    support_time_norm = ("USE_SAMPLE_TIME_NORM" in globals())
    support_delta_aug = ("USE_DELTA_AUGMENT" in globals()) and ("append_delta_feature" in globals())

    if OVERRIDE_TREND_MODE is not None:
        TREND_MODE = str(OVERRIDE_TREND_MODE)
    if OVERRIDE_SHOCK_SOURCE is not None:
        SHOCK_SOURCE = str(OVERRIDE_SHOCK_SOURCE)
    if OVERRIDE_USE_TIME_NORM is not None and support_time_norm:
        USE_SAMPLE_TIME_NORM = str(OVERRIDE_USE_TIME_NORM).strip().lower() in {"1", "true", "yes", "y", "on"}
    if OVERRIDE_USE_DELTA_AUG is not None and support_delta_aug:
        USE_DELTA_AUGMENT = str(OVERRIDE_USE_DELTA_AUG).strip().lower() in {"1", "true", "yes", "y", "on"}
    if OVERRIDE_DELTA_SCALE is not None and support_delta_aug:
        DELTA_SCALE = float(OVERRIDE_DELTA_SCALE)
    if OVERRIDE_USE_SEMDECOMP is not None and ("USE_SEMANTIC_DECOMP" in globals()):
        USE_SEMANTIC_DECOMP = str(OVERRIDE_USE_SEMDECOMP).strip().lower() in {"1", "true", "yes", "y", "on"}

    print(f"DEVICE = {DEVICE}")
    print(f"MODEL_TAG = {MODEL_TAG}")
    print(f"TRIAL = {TRIAL_TAG}")
    print(
        f"VAL rule: min_precision={VAL_MIN_PRECISION:.2f}, max_alert_rate={VAL_MAX_ALERT_RATE:.2f}, "
        f"beta={VAL_RECALL_BETA:.1f}, checkpoint={CHECKPOINT_MODE}"
    )
    print(
        f"OPT switches: revin={USE_REVIN} affine={USE_REVIN_AFFINE} | sam={USE_SAM} rho={SAM_RHO} | "
        f"ema={USE_EMA} decay={EMA_DECAY} | rdrop={USE_RDROP} alpha={RDROP_ALPHA}"
    )
    print(
        f"Train hparams: lr={LR:.2e} wd={WEIGHT_DECAY:.2e} "
        f"drop_t={DROPOUT_TIME:.2f} drop_s={DROPOUT_SCALE:.2f} "
        f"drop_h={DROPOUT_HEAD:.2f} focal_gamma={FOCAL_GAMMA:.2f} d_model={D_MODEL}"
    )
    print(
        f"Data knobs: seed={SEED} trend={TREND_MODE} shock={SHOCK_SOURCE} "
        f"time_norm={globals().get('USE_SAMPLE_TIME_NORM', 'N/A')} "
        f"delta_aug={globals().get('USE_DELTA_AUGMENT', 'N/A')} "
        f"delta_scale={globals().get('DELTA_SCALE', 'N/A')} "
        f"semdecomp={globals().get('USE_SEMANTIC_DECOMP', 'N/A')}"
    )
    print(
        f"Imbalance: weighted_sampler={USE_WEIGHTED_SAMPLER} target={SAMPLER_POS_TARGET:.2f} "
        f"(fallback_boost={SAMPLER_POS_BOOST:.2f}) | pos_weight_scale={POS_WEIGHT_SCALE:.2f}"
    )

    data = np.load(NPZ_PATH, allow_pickle=True)
    meta = pd.read_csv(META_CSV)

    Xs, Xm, Xl, y = data["Xs"], data["Xm"], data["Xl"], data["y"]
    years = meta["anchor_year"].values.astype(int)
    anchor_year = meta["anchor_year"].to_numpy()

    train_idx = np.where(anchor_year <= TRAIN_MAX_YEAR)[0]
    val_idx = np.where(anchor_year == VAL_YEAR)[0]
    test_idx = np.where(anchor_year >= TEST_MIN_YEAR)[0]

    Xs_tr, Xs_va, Xs_te = Xs[train_idx], Xs[val_idx], Xs[test_idx]
    Xm_tr, Xm_va, Xm_te = Xm[train_idx], Xm[val_idx], Xm[test_idx]
    Xl_tr, Xl_va, Xl_te = Xl[train_idx], Xl[val_idx], Xl[test_idx]
    y_tr, y_va, y_te = y[train_idx], y[val_idx], y[test_idx]
    yr_tr, yr_va, yr_te = years[train_idx], years[val_idx], years[test_idx]

    Xs_tr, Xs_va, Xs_te = standardize_train_only(Xs_tr, Xs_va, Xs_te)
    Xm_tr, Xm_va, Xm_te = standardize_train_only(Xm_tr, Xm_va, Xm_te)
    Xl_tr, Xl_va, Xl_te = standardize_train_only(Xl_tr, Xl_va, Xl_te)

    train_ds = MultiWinDataset(Xs_tr, Xm_tr, Xl_tr, yr_tr, y_tr)
    if USE_WEIGHTED_SAMPLER:
        sampler = build_weighted_sampler(y_tr, SAMPLER_POS_TARGET)
        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler, shuffle=False)
    else:
        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(MultiWinDataset(Xs_va, Xm_va, Xl_va, yr_va, y_va), batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(MultiWinDataset(Xs_te, Xm_te, Xl_te, yr_te, y_te), batch_size=BATCH_SIZE, shuffle=False)

    neg = int((y_tr == 0).sum())
    pos = max(1, int((y_tr == 1).sum()))
    pos_weight = (neg / pos) * float(POS_WEIGHT_SCALE)
    loss_fn = FocalWithLogitsLoss(
        alpha_pos=FOCAL_ALPHA_POS,
        gamma=FOCAL_GAMMA,
        pos_weight=pos_weight,
    ).to(DEVICE)

    in_dim = int(IN_DIM) * (2 if globals().get("USE_DELTA_AUGMENT", False) else 1)
    core = CSTT_5ySampleGate(in_dim=in_dim, d_model=D_MODEL).to(DEVICE)
    model = CSTTWithRevIN(core=core, in_dim=in_dim, use_revin=USE_REVIN, affine=USE_REVIN_AFFINE).to(DEVICE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sam = SAM(optimizer, rho=SAM_RHO) if USE_SAM else None
    ema = EMAHelper(model, decay=EMA_DECAY) if USE_EMA else None
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=LR_FACTOR, patience=LR_PLATEAU_PATIENCE, min_lr=MIN_LR
    )

    best_epoch, bad = -1, 0
    best_state = None
    ckpt_path = os.path.join(OUT_DIR, f"{MODEL_TAG}_best.pt")

    for ep in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for Xs_b, Xm_b, Xl_b, yr_b, y_b in train_loader:
            Xs_b, Xm_b, Xl_b = Xs_b.to(DEVICE), Xm_b.to(DEVICE), Xl_b.to(DEVICE)
            yr_b = yr_b.to(DEVICE)
            y_b = y_b.to(DEVICE)

            optimizer.zero_grad(set_to_none=True)
            if USE_SAM:
                loss_a, logits_a = compute_loss_parts(model, Xs_b, Xm_b, Xl_b, yr_b, y_b, loss_fn)
                if USE_RDROP:
                    loss_b, logits_b = compute_loss_parts(model, Xs_b, Xm_b, Xl_b, yr_b, y_b, loss_fn)
                    loss_a = 0.5 * (loss_a + loss_b) + RDROP_ALPHA * bernoulli_sym_kl_from_logits(logits_a, logits_b)
                loss_a.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                sam.first_step(zero_grad=True)

                loss_second, logits_second = compute_loss_parts(model, Xs_b, Xm_b, Xl_b, yr_b, y_b, loss_fn)
                if USE_RDROP:
                    loss_third, logits_third = compute_loss_parts(model, Xs_b, Xm_b, Xl_b, yr_b, y_b, loss_fn)
                    loss_second = 0.5 * (loss_second + loss_third) + RDROP_ALPHA * bernoulli_sym_kl_from_logits(logits_second, logits_third)
                loss_second.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                sam.second_step(zero_grad=True)
                batch_loss = loss_second
            else:
                loss, logits = compute_loss_parts(model, Xs_b, Xm_b, Xl_b, yr_b, y_b, loss_fn)
                if USE_RDROP:
                    loss2, logits2 = compute_loss_parts(model, Xs_b, Xm_b, Xl_b, yr_b, y_b, loss_fn)
                    loss = 0.5 * (loss + loss2) + RDROP_ALPHA * bernoulli_sym_kl_from_logits(logits, logits2)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                optimizer.step()
                batch_loss = loss

            if ema is not None:
                ema.update()
            total_loss += float(batch_loss.detach().cpu().item()) * Xs_b.size(0)

        train_loss = total_loss / len(train_loader.dataset)

        if ema is not None:
            with ema.average_parameters():
                val_auc, val_pr, yv_ep, pv_ep, ex = eval_epoch(model, val_loader)
        else:
            val_auc, val_pr, yv_ep, pv_ep, ex = eval_epoch(model, val_loader)

        val_sel = find_best_threshold_by_recall(yv_ep, pv_ep)
        val_score = make_selection_score(val_sel, val_pr, val_auc)
        val_key = build_checkpoint_key(val_sel, val_pr, val_auc)
        scheduler.step(val_score)
        lr_now = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {ep:03d} | lr={lr_now:.2e} | train_loss={train_loss:.4f} | "
            f"VAL AUC={val_auc:.4f} | VAL PR-AUC={val_pr:.4f} | gate_mean={ex['gate_mean']:.3f} | "
            f"{format_selection(val_sel)}"
        )

        candidate = {"epoch": ep, "val_auc": val_auc, "val_prauc": val_pr, "val_sel": dict(val_sel), "val_key": val_key}
        if should_replace_checkpoint(best_state, candidate):
            best_state, best_epoch, bad = candidate, ep, 0
            payload = {
                "model": model.state_dict(),
                "epoch": ep,
                "val_auc": val_auc,
                "val_prauc": val_pr,
                "val_sel": dict(val_sel),
            }
            if ema is not None:
                payload["ema_shadow"] = {k: v.detach().cpu() for k, v in ema.shadow.items()}
            torch.save(payload, ckpt_path)
        else:
            bad += 1
            if bad >= EARLY_STOP_PATIENCE_LOCAL:
                print(
                    f"[EARLY STOP] no improvement for {EARLY_STOP_PATIENCE_LOCAL} epochs. "
                    f"Best epoch={best_epoch} | val_AUC={best_state['val_auc']:.4f} | "
                    f"val_PR-AUC={best_state['val_prauc']:.4f} | {format_selection(best_state['val_sel'])}"
                )
                break

    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    model.load_state_dict(ckpt["model"])
    if ema is not None and "ema_shadow" in ckpt:
        ema.shadow = {k: v.to(DEVICE) for k, v in ckpt["ema_shadow"].items()}
        with ema.average_parameters():
            _, _, yv, pv, _ = eval_epoch(model, val_loader)
            best_thr = find_best_threshold_by_recall(yv, pv)
            te_auc, te_pr, yt, pt, ex = eval_epoch(model, test_loader)
    else:
        _, _, yv, pv, _ = eval_epoch(model, val_loader)
        best_thr = find_best_threshold_by_recall(yv, pv)
        te_auc, te_pr, yt, pt, ex = eval_epoch(model, test_loader)

    y_pred = (pt >= best_thr["thr"]).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(yt, y_pred, average="binary", zero_division=0)
    cm = confusion_matrix(yt, y_pred)

    print(f"\n--- {MODEL_TAG} (TEST) @thr=recall-priority ---")
    print(f"Threshold = {best_thr['thr']:.2f}")
    print(f"AUC       = {te_auc:.4f}")
    print(f"PR-AUC    = {te_pr:.4f}")
    print(f"Precision = {p:.4f} | Recall = {r:.4f} | F1 = {f1:.4f}")
    print("Confusion Matrix [[TN, FP],[FN, TP]]:")
    print(cm)
    print(f"Explain stats: w_mean={ex.get('w_mean')}, w_std={ex.get('w_std')}, gate_mean={ex.get('gate_mean')}")


if __name__ == "__main__":
    main()
