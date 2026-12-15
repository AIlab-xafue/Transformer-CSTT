from pathlib import Path

import numpy as np
import pandas as pd
import shap
import torch

import Transformer_135y_base as base


ROOT = Path(__file__).resolve().parent
DATA_PROC = Path(__file__).resolve().parents[2] / "data" / "annual" / "processed"
CKPT_PATH = ROOT / "results" / "cstt_semdecomp_coral05_search_s04_best.pt"


class ModelProbWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, xs, xm, xl):
        logits, _, _, _ = self.model(xs, xm, xl)
        return torch.sigmoid(logits).unsqueeze(-1)


def main():
    base.PROCESSED_DIR = str(DATA_PROC)
    base.NPZ_PATH = str(DATA_PROC / "dataset_windows.npz")
    base.META_CSV = str(DATA_PROC / "meta.csv")
    base.DEVICE = "cpu"

    ck = torch.load(str(CKPT_PATH), map_location=base.DEVICE)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    model = base.CSTT_5ySampleGate(in_dim=base.IN_DIM, d_model=base.D_MODEL).to(base.DEVICE)
    model.load_state_dict(sd, strict=True)
    model.eval()
    wrapped = ModelProbWrapper(model)

    npz = np.load(base.NPZ_PATH, allow_pickle=True)
    meta = pd.read_csv(base.META_CSV)
    Xs, Xm, Xl = npz["Xs"], npz["Xm"], npz["Xl"]
    anchor = meta["anchor_year"].to_numpy()

    tr = np.where(anchor <= base.TRAIN_MAX_YEAR)[0]
    te = np.where(anchor >= base.TEST_MIN_YEAR)[0]

    Xs_tr, Xs_te = Xs[tr], Xs[te]
    Xm_tr, Xm_te = Xm[tr], Xm[te]
    Xl_tr, Xl_te = Xl[tr], Xl[te]

    Xs_tr, _, Xs_te = base.standardize_train_only(Xs_tr, Xs_tr[:1], Xs_te)
    Xm_tr, _, Xm_te = base.standardize_train_only(Xm_tr, Xm_tr[:1], Xm_te)
    Xl_tr, _, Xl_te = base.standardize_train_only(Xl_tr, Xl_tr[:1], Xl_te)

    bg = [
        torch.tensor(Xs_tr[:16], dtype=torch.float32),
        torch.tensor(Xm_tr[:16], dtype=torch.float32),
        torch.tensor(Xl_tr[:16], dtype=torch.float32),
    ]
    ex = [
        torch.tensor(Xs_te[:8], dtype=torch.float32),
        torch.tensor(Xm_te[:8], dtype=torch.float32),
        torch.tensor(Xl_te[:8], dtype=torch.float32),
    ]

    explainer = shap.GradientExplainer(wrapped, bg)
    shap_values = explainer.shap_values(ex)

    print(type(shap_values))
    if isinstance(shap_values, list):
        print("len", len(shap_values))
        for i, sv in enumerate(shap_values):
            print(i, np.asarray(sv).shape)
    else:
        print(np.asarray(shap_values).shape)


if __name__ == "__main__":
    main()
