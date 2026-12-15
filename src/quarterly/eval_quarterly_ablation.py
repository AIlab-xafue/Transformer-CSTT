"""Evaluate inference-time ablations of the frozen quarterly CSTT checkpoint."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from eval_transformer_135y_paper import base, load_paper_model, load_split


ROOT = Path(__file__).resolve().parent
VARIANTS = ("Full", "w/o Cross-Scale", "gate=0", "gate=1", "w/o Residual")
REFERENCE = ROOT / "results" / "quarterly_ablation_figure4.csv"


@torch.inference_mode()
def evaluate():
    model = load_paper_model()
    _, _, _, _, _, xs, xm, xl, labels, years = load_split()
    loader = base.DataLoader(
        base.MultiWinDataset(xs, xm, xl, years, labels),
        batch_size=base.BATCH_SIZE,
        shuffle=False,
    )
    batches = []
    for short, mid, long, _, _ in loader:
        z1, _ = model.win(short)
        z3, _ = model.win(mid)
        z5, _ = model.win(long)
        baseline = model.head_base(z5).squeeze(-1)
        gate = torch.sigmoid(model.gate_mlp(torch.cat([z1, z3, z5], dim=1))).squeeze(-1)
        delta, _, _ = model.cross_scale_correction(z1, z3, z5)
        absolute_delta, _, _ = model.cross_scale_correction(z1, z3, z5, use_residual=False)
        logits = torch.stack(
            [baseline + gate * delta, baseline, baseline, baseline + delta, baseline + gate * absolute_delta],
            dim=1,
        )
        batches.append(torch.sigmoid(logits).numpy())

    scores = np.concatenate(batches)
    pr_auc = [average_precision_score(labels, p) for p in scores.T]
    return pd.DataFrame({
        "variant": VARIANTS,
        "PR-AUC": pr_auc,
        "delta_PR-AUC": np.asarray(pr_auc) - pr_auc[0],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "quarterly_ablation_evaluated.csv")
    args = parser.parse_args()
    result = evaluate()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(result.to_string(index=False))
    expected = pd.read_csv(REFERENCE)
    if not result.round(4).equals(expected):
        raise SystemExit("Quarterly ablations differ from the values in Figure 4.")
    print(f"Verified all five Figure 4 values. Saved: {args.output}")


if __name__ == "__main__":
    main()
