from __future__ import annotations

from collections.abc import Iterable

import matplotlib.pyplot as plt
import numpy as np


MODEL_COLORS_SHORT = {
    "LR": "#4477AA",
    "XGBoost": "#CCBB44",
    "CNN": "#228833",
    "LSTM": "#EE6677",
    "T-5y": "#AA3377",
    "Transformer_CSTT": "#66CCEE",
}

MODEL_COLORS = {
    "Logistic Regression": MODEL_COLORS_SHORT["LR"],
    "XGBoost": MODEL_COLORS_SHORT["XGBoost"],
    "CNN": MODEL_COLORS_SHORT["CNN"],
    "LSTM": MODEL_COLORS_SHORT["LSTM"],
    "Transformer-5y": MODEL_COLORS_SHORT["T-5y"],
    "Transformer-135y": MODEL_COLORS_SHORT["Transformer_CSTT"],
}

SCALE_COLORS = {
    "Short": "#4477AA",
    "Mid": "#CCBB44",
    "Long": "#66CCEE",
}

GROUP_COLORS = {
    "TP": "#228833",
    "FP": "#CCBB44",
    "FN": "#EE6677",
    "TN": "#8C99A0",
}

PROFILE_COLORS = ["#4477AA", "#EE6677", "#228833", "#AA3377", "#66CCEE", "#CCBB44"]
DOMAIN_COLORS = ["#4477AA", "#CCBB44", "#228833", "#EE6677", "#AA3377", "#66CCEE"]
POSITIVE_COLOR = "#EE6677"
NEGATIVE_COLOR = "#4477AA"
GOOD_COLOR = "#228833"
BAD_COLOR = "#EE6677"
NEUTRAL_COLOR = "#8C99A0"
GRID_COLOR = "#E3E6EA"
SPINE_COLOR = "#6F747B"
EDGE_COLOR = "#4B5563"
TEXT_MUTED = "#565F68"


def apply_paper_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 160,
            "savefig.dpi": 300,
            "font.family": ["DejaVu Sans", "Microsoft YaHei", "SimHei"],
            "axes.unicode_minus": False,
            "axes.linewidth": 0.65,
            "axes.edgecolor": SPINE_COLOR,
            "xtick.major.width": 0.55,
            "ytick.major.width": 0.55,
            "xtick.color": "#222222",
            "ytick.color": "#222222",
            "text.color": "#161A1D",
            "axes.titleweight": "semibold",
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "lines.linewidth": 1.35,
            "lines.markersize": 5.0,
        }
    )


def polish_axis(ax, grid_axis: str | None = "y", labelsize: float = 9.0) -> None:
    if grid_axis:
        ax.grid(axis=grid_axis, linestyle=(0, (2.5, 2.5)), linewidth=0.55, color=GRID_COLOR)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", labelsize=labelsize, length=3.2, width=0.55, color=SPINE_COLOR)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_linewidth(0.65)
        ax.spines[side].set_color(SPINE_COLOR)


def polish_twin_axis(ax, labelsize: float = 9.0) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["right"].set_linewidth(0.65)
    ax.spines["right"].set_color(SPINE_COLOR)
    ax.tick_params(axis="y", labelsize=labelsize, length=3.2, width=0.55, color=SPINE_COLOR)


def annotate_bars(
    ax,
    bars,
    values: Iterable[float],
    fmt: str = "{:.3f}",
    offset_frac: float = 0.012,
    fontsize: float = 8.0,
) -> None:
    ymin, ymax = ax.get_ylim()
    span = ymax - ymin if ymax > ymin else 1.0
    for bar, value in zip(bars, values):
        value = float(value)
        va = "bottom" if value >= 0 else "top"
        offset = offset_frac * span if value >= 0 else -offset_frac * span
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + offset,
            fmt.format(value),
            ha="center",
            va=va,
            fontsize=fontsize,
            color="#30343A",
        )


def annotate_barh(
    ax,
    bars,
    values: Iterable[float],
    fmt: str = "{:.3f}",
    offset_frac: float = 0.012,
    fontsize: float = 8.0,
) -> None:
    xmin, xmax = ax.get_xlim()
    span = xmax - xmin if xmax > xmin else 1.0
    for bar, value in zip(bars, values):
        value = float(value)
        ha = "left" if value >= 0 else "right"
        offset = offset_frac * span if value >= 0 else -offset_frac * span
        ax.text(
            value + offset,
            bar.get_y() + bar.get_height() / 2,
            fmt.format(value),
            ha=ha,
            va="center",
            fontsize=fontsize,
            color="#30343A",
        )


def plot_signed_lollipop(
    ax,
    labels: Iterable[str],
    values: Iterable[float],
    title: str,
    ylabel: str = "Signed SHAP on logit",
    fmt: str = "{:.3f}",
    fontsize: float = 8.0,
) -> None:
    labels = list(labels)
    vals = np.asarray(list(values), dtype=float)
    colors = signed_colors(vals, positive=POSITIVE_COLOR, negative=NEGATIVE_COLOR)

    ax.set_axis_off()
    signed_ax = ax.inset_axes([0.02, 0.43, 0.96, 0.52])
    share_ax = ax.inset_axes([0.07, 0.08, 0.86, 0.14])

    y = np.arange(len(labels))[::-1]
    bars = signed_ax.barh(y, vals, height=0.26, color=colors, edgecolor=EDGE_COLOR, linewidth=0.28)
    signed_ax.axvline(0.0, color="#30343A", linewidth=0.72)
    signed_ax.set_yticks(y)
    signed_ax.set_yticklabels(labels)
    signed_ax.set_title(title, fontweight="semibold")
    signed_ax.set_xlabel(ylabel)

    xmin = min(0.0, float(vals.min()))
    xmax = max(0.0, float(vals.max()))
    span = xmax - xmin if xmax > xmin else 1.0
    signed_ax.set_xlim(xmin - 0.10 * span, xmax + 0.16 * span)
    annotate_barh(signed_ax, bars, vals, fmt=fmt, offset_frac=0.018, fontsize=fontsize)
    polish_axis(signed_ax, "x", labelsize=8.5)

    abs_vals = np.abs(vals)
    total_abs = float(abs_vals.sum())
    shares = abs_vals / total_abs if total_abs > 0 else np.zeros_like(abs_vals)
    dominant = labels[int(np.argmax(abs_vals))] if len(labels) else ""
    share_text = ", ".join(f"{label} {share:.0%}" for label, share in zip(labels, shares))
    ax.text(
        0.07,
        0.30,
        f"Dominant: {dominant} | abs. share: {share_text}",
        transform=ax.transAxes,
        ha="left",
        va="center",
        fontsize=8.1,
        color=TEXT_MUTED,
    )

    left = 0.0
    for label, share in zip(labels, shares):
        color = SCALE_COLORS.get(label, NEUTRAL_COLOR)
        share_ax.barh([0], [share], left=left, height=0.44, color=color, edgecolor="white", linewidth=0.7)
        if share >= 0.18:
            share_ax.text(
                left + share / 2,
                0,
                f"{label} {share:.0%}",
                ha="center",
                va="center",
                fontsize=7.4,
                color="#161A1D",
            )
        left += float(share)

    share_ax.set_xlim(0, 1)
    share_ax.set_ylim(-0.34, 0.38)
    share_ax.set_yticks([])
    share_ax.set_xticks([0, 0.5, 1.0])
    share_ax.set_xticklabels(["0", "50%", "100%"])
    share_ax.tick_params(axis="x", labelsize=7.2, length=2.5, width=0.45, color=SPINE_COLOR)
    for side in ["left", "right", "top"]:
        share_ax.spines[side].set_visible(False)
    share_ax.spines["bottom"].set_linewidth(0.55)
    share_ax.spines["bottom"].set_color(SPINE_COLOR)


def signed_colors(values: Iterable[float], positive: str = POSITIVE_COLOR, negative: str = NEGATIVE_COLOR) -> list[str]:
    return [positive if float(v) >= 0 else negative for v in values]


def direction_colors(values: Iterable[float], higher_is_better: bool = True) -> list[str]:
    out = []
    for value in values:
        good = float(value) >= 0 if higher_is_better else float(value) <= 0
        out.append(GOOD_COLOR if good else BAD_COLOR)
    return out


def soften_colorbar(cbar) -> None:
    cbar.outline.set_linewidth(0.5)
    cbar.outline.set_edgecolor(SPINE_COLOR)
    cbar.ax.tick_params(labelsize=8.5, length=3.0, width=0.5, color=SPINE_COLOR)
