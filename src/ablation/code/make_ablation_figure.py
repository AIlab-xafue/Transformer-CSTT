from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


FIGURE_ROOT = Path(__file__).resolve().parents[1]
if str(FIGURE_ROOT) not in sys.path:
    sys.path.insert(0, str(FIGURE_ROOT))

from paper_figure_style import EDGE_COLOR, MODEL_COLORS_SHORT, annotate_bars, apply_paper_style, direction_colors, polish_axis


ROOT = Path(__file__).resolve().parents[1]
RESULT_CSV = (ROOT / "results" / "annual_ablation_summary.csv") if (ROOT / "results" / "annual_ablation_summary.csv").exists() else (ROOT / "outputs" / "annual_ablation_summary.csv")
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
apply_paper_style()


LABEL_MAP = {
    "full_retrained": "Full",
    "no_semantic_decomp": "w/o Semantic",
    "no_cross_scale": "w/o Cross-Scale",
    "gate_zero": "gate=0",
    "no_sample_gate": "gate=1",
    "no_coral": "w/o CORAL",
    "no_residual_tokens": "w/o Residual",
}


def main() -> None:
    df = pd.read_csv(RESULT_CSV)
    df["plot_label"] = df["ablation"].map(LABEL_MAP).fillna(df["ablation"])

    variant_palette = ["#CCBB44", "#AA3377", "#EE6677", "#228833", "#8C99A0", "#4477AA"]
    colors = []
    ablated_idx = 0
    for name in df["ablation"]:
        if name == "full_retrained":
            colors.append(MODEL_COLORS_SHORT["Transformer_CSTT"])
        else:
            colors.append(variant_palette[ablated_idx % len(variant_palette)])
            ablated_idx += 1

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), dpi=180, facecolor="white")

    ax = axes[0]
    bars = ax.bar(df["plot_label"], df["PR-AUC"], width=0.66, color=colors, edgecolor=EDGE_COLOR, linewidth=0.32)
    ax.set_title("Annual Ablation on search_s04 Baseline", fontsize=12.5, fontweight="semibold")
    ax.set_ylabel("PR-AUC")
    ax.set_ylim(min(df["PR-AUC"]) - 0.02, max(df["PR-AUC"]) + 0.01)
    polish_axis(ax, "y")
    ax.tick_params(axis="x", rotation=25)
    annotate_bars(ax, bars, df["PR-AUC"], fmt="{:.4f}", offset_frac=0.012, fontsize=8.2)

    ax2 = axes[1]
    delta = df["delta_PR-AUC"]
    bars2 = ax2.bar(df["plot_label"], delta, width=0.66, color=direction_colors(delta, higher_is_better=True), edgecolor=EDGE_COLOR, linewidth=0.32)
    ax2.axhline(0, color="#30343A", linewidth=0.75)
    ax2.set_title("Delta vs Full", fontsize=12.5, fontweight="semibold")
    ax2.set_ylabel("Delta PR-AUC")
    polish_axis(ax2, "y")
    ax2.tick_params(axis="x", rotation=25)
    for bar, value in zip(bars2, delta):
        if abs(float(value)) < 1e-10:
            continue
        ymin, ymax = ax2.get_ylim()
        span = ymax - ymin if ymax > ymin else 1.0
        offset = 0.045 * span if value >= 0 else -0.045 * span
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            value + offset,
            f"{value:+.4f}",
            ha="center",
            va="bottom" if value >= 0 else "top",
            fontsize=8.2,
            color="#30343A",
        )

    fig.tight_layout()
    fig.savefig(FIG_DIR / "annual_ablation_search_s04_summary.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
