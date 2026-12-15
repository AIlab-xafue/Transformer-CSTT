
# -*- coding: utf-8 -*-
"""
CNN baseline (final) — SINGLE SEED (seed=41)

Config fixed (your chosen baseline):
- split: train<=2020, val=2021, test>=2022
- input: Xl (N,5,36)
- mapping: z-score float, CLIP_Z=3.0
- placement: fixed (feature i -> pixel i, row-major in 8x8)
- image: 5-channel 8x8 -> upsample to 32x32
- model: ResNet-18 quarter channels, conv1 in_channels=5
- optimizer: SGD
- loss: FocalWithLogits + raw pos_weight, gamma=1.0
- early stop: monitor VAL PR-AUC
- threshold: best F1 on VAL
- output style: prints "Loaded best model..." + VAL best threshold + TEST metrics (AUC/PR-AUC/P/R/F1)

Files (in PROCESSED_DIR):
- dataset_windows.npz (Xl, y)
- meta.csv (anchor_year)
"""

import os, random
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_fscore_support


# =========================
# Config
# =========================
PROCESSED_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data", "annual", "processed"))
NPZ_PATH  = os.path.join(PROCESSED_DIR, "dataset_windows.npz")
META_PATH = os.path.join(PROCESSED_DIR, "meta.csv")

MODEL_TAG = "cnn_img5ch5y_zfloat_fixed_resnet18q_clip3_gamma1_seed41"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 41

TRAIN_MAX_YEAR = 2020
VAL_YEAR = 2021
TEST_MIN_YEAR = 2022

# Image
GRID = 8
UPSAMP = 32
CLIP_Z = 3.0

# Training
EPOCHS = 140
BATCH_SIZE = 128
LR = 0.01
MOMENTUM = 0.9
WEIGHT_DECAY = 1e-4
PATIENCE = 18
CLIP_NORM = 1.0

# Loss
FOCAL_GAMMA = 1.0

CKPT_PATH = os.path.join(PROCESSED_DIR, f"{MODEL_TAG}_best.pt")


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
    Z = (X - mean[None, :, :]) / (std[None, :, :] + 1e-6)
    Z = np.clip(Z, -clip_z, clip_z)
    return Z.astype(np.float32)


def tabular_to_grid_5ch(Z5: np.ndarray, pos_of_feat, grid: int):
    N, T, Fdim = Z5.shape
    img = np.zeros((N, T, grid, grid), dtype=np.float32)
    for f in range(Fdim):
        p = pos_of_feat[f]
        r, c = divmod(p, grid)
        img[:, :, r, c] = Z5[:, :, f]
    return img


class ImgDataset(Dataset):
    def __init__(self, X_img: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X_img, dtype=torch.float32)
        self.y = torch.tensor(y.astype(np.float32))
    def __len__(self): return self.X.shape[0]
    def __getitem__(self, i): return self.X[i], self.y[i]


class FocalWithLogitsLoss(nn.Module):
    def __init__(self, gamma: float, pos_weight: torch.Tensor):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("pos_weight", pos_weight)
    def forward(self, logits, targets):
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none", pos_weight=self.pos_weight)
        p = torch.sigmoid(logits)
        pt = torch.where(targets > 0.5, p, 1 - p)
        focal = (1 - pt).pow(self.gamma)
        return (focal * bce).mean()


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
    def __init__(self):
        super().__init__()
        self.inplanes = 16
        self.conv1 = nn.Conv2d(5, 16, 7, stride=2, padding=3, bias=False)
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
        x = self.layer1(x); x = self.layer2(x); x = self.layer3(x); x = self.layer4(x)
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


def best_threshold_by_f1(y_true, y_prob):
    best = {"thr": 0.5, "f1": -1.0, "precision": 0.0, "recall": 0.0}
    for t in np.linspace(0.05, 0.95, 19):
        y_pred = (y_prob >= t).astype(int)
        p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
        if f1 > best["f1"]:
            best = {"thr": float(t), "f1": float(f1), "precision": float(p), "recall": float(r)}
    return best


def report_metrics(tag, y_true, y_prob, thr):
    auc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else float("nan")
    pr  = average_precision_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else float("nan")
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


def main():
    set_seed(SEED)
    print(f"DEVICE = {DEVICE}")
    print(f"MODEL_TAG = {MODEL_TAG}")

    data = np.load(NPZ_PATH)
    X = data["Xl"].astype(np.float32)  # (N,5,36)
    y = data["y"].astype(int)
    meta = pd.read_csv(META_PATH)
    tr_idx, va_idx, te_idx = split_by_anchor(meta)

    X_tr, y_tr = X[tr_idx], y[tr_idx]
    X_va, y_va = X[va_idx], y[va_idx]
    X_te, y_te = X[te_idx], y[te_idx]

    # train-only z-score per (year,feature)
    mean = X_tr.mean(axis=0)  # (5,F)
    std  = X_tr.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)

    Z_tr = zscore_float_map(X_tr, mean, std, CLIP_Z)
    Z_va = zscore_float_map(X_va, mean, std, CLIP_Z)
    Z_te = zscore_float_map(X_te, mean, std, CLIP_Z)

    # fixed placement
    pos_map = list(range(Z_tr.shape[-1]))  # 36 features -> first 36 cells
    I_tr = tabular_to_grid_5ch(Z_tr, pos_map, GRID)
    I_va = tabular_to_grid_5ch(Z_va, pos_map, GRID)
    I_te = tabular_to_grid_5ch(Z_te, pos_map, GRID)

    # upsample 8x8 -> 32x32
    def up(img):
        t = torch.tensor(img, dtype=torch.float32)
        t = F.interpolate(t, size=(UPSAMP, UPSAMP), mode="bilinear", align_corners=False)
        return t.numpy()
    I_tr = up(I_tr); I_va = up(I_va); I_te = up(I_te)

    train_loader = DataLoader(ImgDataset(I_tr, y_tr), batch_size=BATCH_SIZE, shuffle=True, drop_last=False)
    val_loader   = DataLoader(ImgDataset(I_va, y_va), batch_size=BATCH_SIZE, shuffle=False)
    test_loader  = DataLoader(ImgDataset(I_te, y_te), batch_size=BATCH_SIZE, shuffle=False)

    # pos_weight
    pos = max(float((y_tr == 1).sum()), 1.0)
    neg = float((y_tr == 0).sum())
    pos_weight = torch.tensor([neg / pos], dtype=torch.float32, device=DEVICE)
    print(f"Train class counts: neg={int(neg)}, pos={int(pos)}")
    print(f"pos_weight(raw neg/pos) = {float(pos_weight.cpu().numpy()[0]):.4f}")

    model = ResNet18Quarter5ch().to(DEVICE)
    opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)
    loss_fn = FocalWithLogitsLoss(gamma=FOCAL_GAMMA, pos_weight=pos_weight)

    best_val_pr = -1.0
    best_ep = -1
    best_state = None
    bad = 0

    for ep in range(1, EPOCHS + 1):
        tr_loss = train_one_epoch(model, train_loader, opt, loss_fn)

        vy, vp = predict_probs(model, val_loader)
        val_pr = average_precision_score(vy, vp) if len(np.unique(vy)) > 1 else 0.0
        val_auc = roc_auc_score(vy, vp) if len(np.unique(vy)) > 1 else 0.0
        print(f"Epoch {ep:03d} | loss={tr_loss:.4f} | VAL PR-AUC={val_pr:.4f} | VAL AUC={val_auc:.4f}")

        if val_pr > best_val_pr + 1e-6:
            best_val_pr = float(val_pr)
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= PATIENCE:
                print(f"[EARLY STOP] Best VAL PR-AUC={best_val_pr:.4f} @ epoch={best_ep}")
                break

    # save + reload best
    if best_state is not None:
        torch.save(best_state, CKPT_PATH)
    sd = torch.load(CKPT_PATH, map_location="cpu")
    model.load_state_dict(sd)
    print(f"\nLoaded best model from {CKPT_PATH} (best VAL PR-AUC={best_val_pr:.4f}, epoch={best_ep})")

    vy, vp = predict_probs(model, val_loader)
    best_thr = best_threshold_by_f1(vy, vp)
    print(f"\n[VAL] Best threshold by F1: {best_thr}")

    ty, tp = predict_probs(model, test_loader)
    report_metrics(f"{MODEL_TAG} (TEST)", ty, tp, best_thr["thr"])


if __name__ == "__main__":
    main()
