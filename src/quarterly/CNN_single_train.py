# -*- coding: utf-8 -*-
"""
Standalone quarterly training script generated from the verified source files in this folder.
It keeps the original model, training parameters, recall-priority threshold rule, and safe output path,
but removes project-local module imports so this file can be read and run independently.
"""
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score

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

MODEL_TAG = "cnn_freq_resnet18q"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 41

GRID = 8
UPSAMP = 32
CLIP_Z = 3.0

EPOCHS = 120
BATCH_SIZE = 128
LR = 0.01
MOMENTUM = 0.9
WEIGHT_DECAY = 1e-4
PATIENCE = 18
CLIP_NORM = 1.0
FOCAL_GAMMA = 1.0


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def split_by_anchor(meta: pd.DataFrame):
    a = meta["anchor_year"].astype(int).to_numpy()
    tr = np.where(a <= TRAIN_MAX_YEAR)[0]
    va = np.where(a == VAL_YEAR)[0]
    te = np.where(a >= TEST_MIN_YEAR)[0]
    return tr, va, te


def zscore_float_map(X: np.ndarray, mean: np.ndarray, std: np.ndarray, clip_z: float):
    z = (X - mean[None, :, :]) / (std[None, :, :] + 1e-6)
    z = np.clip(z, -clip_z, clip_z)
    return z.astype(np.float32)


def tabular_to_grid_5ch(Z: np.ndarray, pos_of_feat, grid: int):
    # Kept function name for compatibility; actually supports any T channels.
    N, T, Fdim = Z.shape
    img = np.zeros((N, T, grid, grid), dtype=np.float32)
    for f in range(Fdim):
        p = pos_of_feat[f]
        r, c = divmod(p, grid)
        img[:, :, r, c] = Z[:, :, f]
    return img


class ImgDataset(Dataset):
    def __init__(self, X_img: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X_img, dtype=torch.float32)
        self.y = torch.tensor(y.astype(np.float32))

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, i):
        return self.X[i], self.y[i]


class FocalWithLogitsLoss(nn.Module):
    def __init__(self, gamma: float, pos_weight: torch.Tensor):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("pos_weight", pos_weight)

    def forward(self, logits, targets):
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none", pos_weight=self.pos_weight)
        p = torch.sigmoid(logits)
        pt = torch.where(targets > 0.5, p, 1 - p)
        return ((1 - pt).pow(self.gamma) * bce).mean()


def conv3x3(in_p, out_p, stride=1):
    return nn.Conv2d(in_p, out_p, 3, stride=stride, padding=1, bias=False)


def conv1x1(in_p, out_p, stride=1):
    return nn.Conv2d(in_p, out_p, 1, stride=stride, bias=False)


class BasicBlock(nn.Module):
    def __init__(self, in_p, planes, stride=1, down=None):
        super().__init__()
        self.conv1 = conv3x3(in_p, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes, 1)
        self.bn2 = nn.BatchNorm2d(planes)
        self.down = down

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.down is not None:
            identity = self.down(x)
        return self.relu(out + identity)


class ResNet18Quarter5ch(nn.Module):
    def __init__(self, in_channels: int = 5):
        super().__init__()
        self.inplanes = 16
        self.conv1 = nn.Conv2d(in_channels, 16, 7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
        self.layer1 = self._make_layer(16, 2, stride=1)
        self.layer2 = self._make_layer(32, 2, stride=2)
        self.layer3 = self._make_layer(64, 2, stride=2)
        self.layer4 = self._make_layer(128, 2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(128, 1)

    def _make_layer(self, planes, blocks, stride):
        down = None
        if stride != 1 or self.inplanes != planes:
            down = nn.Sequential(conv1x1(self.inplanes, planes, stride), nn.BatchNorm2d(planes))
        layers = [BasicBlock(self.inplanes, planes, stride, down)]
        self.inplanes = planes
        for _ in range(1, blocks):
            layers.append(BasicBlock(self.inplanes, planes, 1, None))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = torch.flatten(self.avgpool(x), 1)
        return self.fc(x).squeeze(-1)


@torch.no_grad()
def predict_probs(model, loader):
    model.eval()
    ys, ps = [], []
    for xb, yb in loader:
        xb = xb.to(DEVICE)
        logits = model(xb)
        ps.append(torch.sigmoid(logits).cpu().numpy())
        ys.append(yb.numpy())
    return np.concatenate(ys), np.concatenate(ps)


def report_metrics(tag, y_true, y_prob, thr):
    auc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else float("nan")
    pr = average_precision_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else float("nan")
    y_pred = (y_prob >= thr).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    print(f"\n--- {tag} ---")
    print(f"Threshold = {thr:.2f}")
    print(f"AUC     = {auc:.4f}")
    print(f"PR-AUC  = {pr:.4f}")
    print(f"Precision = {p:.4f} | Recall = {r:.4f} | F1 = {f1:.4f}")


def train_one_epoch(model, loader, opt, loss_fn):
    model.train()
    total = 0.0
    for xb, yb in loader:
        xb = xb.to(DEVICE)
        yb = yb.to(DEVICE)
        opt.zero_grad(set_to_none=True)
        logits = model(xb)
        loss = loss_fn(logits, yb)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)
        opt.step()
        total += float(loss.item()) * xb.size(0)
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
SAFE_OUT_DIR = os.getenv("CNN_CHECKPOINT_DIR", os.path.join(os.path.dirname(__file__), "outputs_train_single"))
CKPT_PATH = os.getenv("CNN_CHECKPOINT_OUT", os.path.join(SAFE_OUT_DIR, f"{MODEL_TAG}_best.pt"))

VAL_MIN_PRECISION = 0.31
VAL_MAX_ALERT_RATE = 0.22
VAL_RECALL_BETA = 2.0


def best_threshold_by_recall(y_true, y_prob):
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

    data = np.load(NPZ_PATH, allow_pickle=True)
    meta = pd.read_csv(META_PATH)

    X = data["Xl"].astype(np.float32)
    y = data["y"].astype(int)

    tr_idx, va_idx, te_idx = split_by_anchor(meta)

    X_tr, y_tr = X[tr_idx], y[tr_idx]
    X_va, y_va = X[va_idx], y[va_idx]
    X_te, y_te = X[te_idx], y[te_idx]

    print("Split sizes:")
    print("  Train:", len(tr_idx), "Val:", len(va_idx), "Test:", len(te_idx))
    print("  PosRate Train/Val/Test:", y_tr.mean(), y_va.mean(), y_te.mean())

    mean = X_tr.mean(axis=0)
    std = X_tr.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)

    Z_tr = zscore_float_map(X_tr, mean, std, CLIP_Z)
    Z_va = zscore_float_map(X_va, mean, std, CLIP_Z)
    Z_te = zscore_float_map(X_te, mean, std, CLIP_Z)

    pos_map = list(range(Z_tr.shape[-1]))
    I_tr = tabular_to_grid_5ch(Z_tr, pos_map, GRID)
    I_va = tabular_to_grid_5ch(Z_va, pos_map, GRID)
    I_te = tabular_to_grid_5ch(Z_te, pos_map, GRID)

    def up(img):
        t = torch.tensor(img, dtype=torch.float32)
        t = F.interpolate(t, size=(UPSAMP, UPSAMP), mode="bilinear", align_corners=False)
        return t.numpy()

    I_tr = up(I_tr)
    I_va = up(I_va)
    I_te = up(I_te)

    train_loader = DataLoader(ImgDataset(I_tr, y_tr), batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    val_loader   = DataLoader(ImgDataset(I_va, y_va), batch_size=BATCH_SIZE, shuffle=False)
    test_loader  = DataLoader(ImgDataset(I_te, y_te), batch_size=BATCH_SIZE, shuffle=False)

    neg = int((y_tr == 0).sum())
    pos = max(1, int((y_tr == 1).sum()))
    pos_weight = neg / pos
    print(f"Train class counts: neg={neg}, pos={pos}")
    print(f"pos_weight(raw neg/pos) = {pos_weight:.4f}")

    model = ResNet18Quarter5ch(in_channels=I_tr.shape[1]).to(DEVICE)
    opt = torch.optim.SGD(
        model.parameters(),
        lr=LR,
        momentum=MOMENTUM,
        weight_decay=WEIGHT_DECAY,
        nesterov=True,
    )
    loss_fn = FocalWithLogitsLoss(
        gamma=FOCAL_GAMMA,
        pos_weight=torch.tensor([pos_weight], dtype=torch.float32, device=DEVICE)
    )

    best_val_pr = -1.0
    best_val_auc = -1.0
    best_ep = -1
    best_state = None
    best_sel = None
    best_key = None
    bad = 0

    for ep in range(1, EPOCHS + 1):
        tr_loss = train_one_epoch(model, train_loader, opt, loss_fn)

        vy, vp = predict_probs(model, val_loader)
        val_pr = average_precision_score(vy, vp) if len(np.unique(vy)) > 1 else 0.0
        val_auc = roc_auc_score(vy, vp) if len(np.unique(vy)) > 1 else 0.0
        val_sel = best_threshold_by_recall(vy, vp)
        val_key = make_selection_key(val_sel, val_pr, val_auc)

        print(f"Epoch {ep:03d} | loss={tr_loss:.4f} | VAL PR-AUC={val_pr:.4f} | VAL AUC={val_auc:.4f} | {format_selection(val_sel)}")

        if best_key is None or val_key > best_key:
            best_key = val_key
            best_val_pr = float(val_pr)
            best_val_auc = float(val_auc)
            best_ep = ep
            best_sel = dict(val_sel)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= PATIENCE:
                print(f"[EARLY STOP] Best checkpoint @ epoch={best_ep} | best_val_auc={best_val_auc:.4f} | best_val_prauc={best_val_pr:.4f} | {format_selection(best_sel)}")
                break

    if best_state is not None:
        torch.save(best_state, CKPT_PATH)
    sd = torch.load(CKPT_PATH, map_location="cpu")
    model.load_state_dict(sd)

    print(f"\nLoaded best model from {CKPT_PATH} (epoch={best_ep}, val_auc={best_val_auc:.4f}, val_prauc={best_val_pr:.4f})")
    if best_sel is not None:
        print(f"[VAL] Best checkpoint selection: {format_selection(best_sel)}")

    vy, vp = predict_probs(model, val_loader)
    best_thr = best_threshold_by_recall(vy, vp)
    print(f"\n[VAL] Best threshold by recall-priority: {best_thr}")

    ty, tp = predict_probs(model, test_loader)
    report_metrics(f"{MODEL_TAG} (TEST)", ty, tp, best_thr["thr"])


if __name__ == "__main__":
    main()
