from __future__ import annotations

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


FIGURE_ROOT = Path(__file__).resolve().parents[2] / "enterprise_heterogeneity"
if str(FIGURE_ROOT) not in sys.path:
    sys.path.insert(0, str(FIGURE_ROOT))

from paper_figure_style import EDGE_COLOR, MODEL_COLORS, PROFILE_COLORS, apply_paper_style, polish_axis, soften_colorbar


ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"
HETER_FIG_DIR = ROOT.parent / "enterprise_heterogeneity" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
HETER_FIG_DIR.mkdir(parents=True, exist_ok=True)

CLUSTER_SUMMARY = ROOT / "data" / "annual_profile_cluster_summary.csv"
CLUSTER_METRICS = ROOT / "data" / "annual_profile_cluster_metrics.csv"
CASE_TRAJ = ROOT / "data" / "annual_case_financial_trajectory.csv"

apply_paper_style()


CASE_LABELS = {
    "002740": "002740 ST Ideal",
    "300029": "300029 ST Tianlong",
    "002951": "002951 ST Jinshi",
    "002485": "002485 ST Xuefa",
    "600185": "600185 Gree Real Estate",
}

CASE_META = {
    "002740": {"cluster": "C1 Profitability and Growth Pressure", "role": "High-Confidence True Positive", "anchor_year": 2022, "group": "TP"},
    "300029": {"cluster": "C2 Neutral Transition", "role": "High-Confidence True Positive", "anchor_year": 2022, "group": "TP"},
    "002951": {"cluster": "C1 Profitability and Growth Pressure", "role": "Borderline False Negative", "anchor_year": 2023, "group": "FN"},
    "002485": {"cluster": "C2 Neutral Transition", "role": "Borderline False Negative", "anchor_year": 2023, "group": "FN"},
    "600185": {"cluster": "C4 Low-Risk Stable", "role": "High-Risk False Positive", "anchor_year": 2023, "group": "FP"},
}


def make_cluster_overview() -> None:
    df = pd.read_csv(CLUSTER_SUMMARY)
    df["sample_share"] = df["n"] / df["n"].sum()
    df["positive_share"] = df["positives"] / df["positives"].sum()
    domain_cols = [
        "solvency_risk",
        "growth_risk",
        "operation_risk",
        "per_share_risk",
        "cashflow_risk",
        "profit_risk",
    ]
    domain_labels = ["Solvency", "Growth", "Operations", "Per Share", "Cash Flow", "Profitability"]
    colors = PROFILE_COLORS[: len(df)]

    fig = plt.figure(figsize=(13.5, 7.7), dpi=220, facecolor="white")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1.15], height_ratios=[1.0, 1.0], wspace=0.28, hspace=0.35)

    ax1 = fig.add_subplot(gs[:, 0])
    x = df["sample_share"].to_numpy()
    y = df["event_rate"].to_numpy()
    size = 4000 * (df["positive_share"].to_numpy() + 0.06)
    for idx, row in df.iterrows():
        ax1.scatter(
            row["sample_share"],
            row["event_rate"],
            s=size[idx],
            color=colors[idx],
            alpha=0.72,
            edgecolor=EDGE_COLOR,
            linewidth=0.55,
        )
        ax1.text(
            row["sample_share"] + 0.008,
            row["event_rate"] + 0.003,
            f"C{int(row['cluster_id'])}\n{row['cluster_label_zh']}",
            fontsize=10,
            weight="bold",
        )
    ax1.set_xlabel("Sample Share")
    ax1.set_ylabel("Distress Rate")
    ax1.set_title("Distribution of Firm Profiles", fontweight="semibold")
    polish_axis(ax1, "both")
    ax1.set_xlim(0, max(x) * 1.25)
    ax1.set_ylim(0, max(y) * 1.18)

    ax2 = fig.add_subplot(gs[0, 1])
    heat = df[domain_cols].to_numpy(dtype=float)
    vmax = max(0.8, float(np.abs(heat).max()))
    im = ax2.imshow(heat, cmap="RdYlBu_r", aspect="auto", vmin=-vmax, vmax=vmax)
    ax2.set_xticks(np.arange(len(domain_labels)))
    ax2.set_xticklabels(domain_labels)
    ax2.set_yticks(np.arange(len(df)))
    ax2.set_yticklabels([f"C{int(i)}" for i in df["cluster_id"]])
    ax2.set_title("Financial Risk by Firm Profile", fontweight="semibold")
    for i in range(heat.shape[0]):
        for j in range(heat.shape[1]):
            ax2.text(j, i, f"{heat[i, j]:.2f}", ha="center", va="center", fontsize=8)
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.03)
    cbar.set_label("Mean Risk-Aligned Score")
    soften_colorbar(cbar)
    polish_axis(ax2, None, labelsize=8.5)

    ax3 = fig.add_subplot(gs[1, 1])
    bars = np.arange(len(df))
    width = 0.36
    ax3.bar(bars - width / 2, df["sample_share"], width=width, color="#4477AA", edgecolor=EDGE_COLOR, linewidth=0.3, label="Sample Share")
    ax3.bar(bars + width / 2, df["positive_share"], width=width, color="#CCBB44", edgecolor=EDGE_COLOR, linewidth=0.3, label="Share of Distressed Samples")
    ax3.set_xticks(bars)
    ax3.set_xticklabels([f"C{int(i)}" for i in df["cluster_id"]])
    ax3.set_title("Shares of All and Distressed Samples by Profile", fontweight="semibold")
    ax3.set_ylabel("Share")
    polish_axis(ax3, "y")
    ax3.legend(frameon=False)
    for i, row in df.iterrows():
        ax3.text(i - width / 2, row["sample_share"] + 0.01, f"{row['sample_share']:.1%}", ha="center", va="bottom", fontsize=8)
        ax3.text(i + width / 2, row["positive_share"] + 0.01, f"{row['positive_share']:.1%}", ha="center", va="bottom", fontsize=8)

    fig.suptitle("Annual Firm Profiles and Financial Risk", fontsize=16, fontweight="semibold", y=0.98)
    fig.savefig(HETER_FIG_DIR / "enterprise_category_overview.png", bbox_inches="tight")
    plt.close(fig)


def make_cluster_value_figure() -> None:
    df = pd.read_csv(CLUSTER_METRICS)
    df = df[df["cluster_id"].isin([1, 2])].copy()
    metrics = ["PR-AUC", "Precision", "F1", "AlertRate"]
    metric_titles = {
        "PR-AUC": "PR-AUC",
        "Precision": "Precision",
        "F1": "F1",
        "AlertRate": "AlertRate",
    }
    models = [
        "Logistic Regression",
        "XGBoost",
        "CNN",
        "LSTM",
        "Transformer-5y",
        "Transformer-135y",
    ]
    model_labels = {
        "Logistic Regression": "LR",
        "XGBoost": "XGBoost",
        "CNN": "CNN",
        "LSTM": "LSTM",
        "Transformer-5y": "Transformer-5y",
        "Transformer-135y": "Transformer_CSTT",
    }
    colors = {model: MODEL_COLORS[model] for model in models}

    fig, axes = plt.subplots(2, 2, figsize=(14.8, 8.1), dpi=220, facecolor="white")
    for ax, metric in zip(axes.ravel(), metrics):
        sub = df[df["model"].isin(models)].copy()
        pivot = sub.pivot(index="cluster_id", columns="model", values=metric).loc[[1, 2], models]
        x = np.arange(len(pivot.index))
        width = 0.12
        offsets = (np.arange(len(models)) - (len(models) - 1) / 2) * width
        for offset, model in zip(offsets, models):
            vals = pivot[model].to_numpy(dtype=float)
            bars = ax.bar(
                x + offset,
                vals,
                width=width,
                color=colors[model],
                label=model_labels[model],
                edgecolor=EDGE_COLOR,
                linewidth=0.35 if model == "Transformer-135y" else 0.25,
                hatch="//" if model == "Transformer-135y" else None,
            )
            for bar, value in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    value + 0.005,
                    f"{value:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.3,
                    rotation=90,
                    color="#30343A",
                )
        ax.set_xticks(x)
        ax.set_xticklabels(["C1 High-Risk Exposure", "C2 Neutral Transition"])
        ax.set_title(metric_titles[metric], fontweight="semibold")
        polish_axis(ax, "y", labelsize=8.6)
        if metric == "AlertRate":
            ax.set_ylabel("Lower Is Better")
        else:
            ax.set_ylabel("Higher Is Better")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=6, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Performance of Six Models in C1 and C2", fontsize=16, fontweight="semibold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(HETER_FIG_DIR / "enterprise_category_model_value.png", bbox_inches="tight")
    fig.savefig(HETER_FIG_DIR / "enterprise_category_model_value_all6.png", bbox_inches="tight")
    plt.close(fig)


def make_case_figure(code: str, df_all: pd.DataFrame) -> None:
    sub = df_all[df_all["code"] == code].copy().sort_values("year")
    meta = CASE_META[code]
    label = CASE_LABELS[code]
    anchor = meta["anchor_year"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5), dpi=220, facecolor="white")

    axes[0].plot(sub["year"], sub["profit__Roe_2"], marker="o", linewidth=1.35, markeredgecolor="white", markeredgewidth=0.45, color="#EE6677", label="ROE")
    axes[0].plot(sub["year"], sub["profit__Roa_2"], marker="s", linewidth=1.35, markeredgecolor="white", markeredgewidth=0.45, color="#CC6677", label="ROA")
    axes[0].plot(sub["year"], sub["per_share__BscEPS"], marker="^", linewidth=1.35, markeredgecolor="white", markeredgewidth=0.45, color="#AA3377", label="EPS")
    axes[0].axvline(anchor, color="#30343A", linestyle=(0, (3, 3)), linewidth=0.8)
    axes[0].set_title("Profitability and Per-Share Indicators", fontweight="semibold")
    polish_axis(axes[0], "both")
    axes[0].legend(frameon=False, fontsize=8)

    axes[1].plot(sub["year"], sub["profit__Salnpm"], marker="o", linewidth=1.35, markeredgecolor="white", markeredgewidth=0.45, color="#4477AA", label="Net Profit Margin")
    axes[1].plot(sub["year"], sub["profit__Salpm"], marker="s", linewidth=1.35, markeredgecolor="white", markeredgewidth=0.45, color="#66CCEE", label="Operating Profit Margin")
    axes[1].plot(sub["year"], sub["growth__Revrt"], marker="^", linewidth=1.35, markeredgecolor="white", markeredgewidth=0.45, color="#228833", label="Revenue Growth")
    axes[1].axvline(anchor, color="#30343A", linestyle=(0, (3, 3)), linewidth=0.8)
    axes[1].set_title("Profit Margins and Growth", fontweight="semibold")
    polish_axis(axes[1], "both")
    axes[1].legend(frameon=False, fontsize=8)

    axes[2].plot(sub["year"], sub["cashflow__Opncf_rev"], marker="o", linewidth=1.35, markeredgecolor="white", markeredgewidth=0.45, color="#CCBB44", label="Operating Cash Flow / Revenue")
    axes[2].plot(sub["year"], sub["solvency__Aslbrt"], marker="s", linewidth=1.35, markeredgecolor="white", markeredgewidth=0.45, color="#AA3377", label="Liabilities / Assets")
    axes[2].plot(sub["year"], sub["solvency__Curtrt"], marker="^", linewidth=1.35, markeredgecolor="white", markeredgewidth=0.45, color="#8C99A0", label="Current Ratio")
    axes[2].axvline(anchor, color="#30343A", linestyle=(0, (3, 3)), linewidth=0.8)
    axes[2].set_title("Cash Flow and Solvency", fontweight="semibold")
    polish_axis(axes[2], "both")
    axes[2].legend(frameon=False, fontsize=8)

    fig.suptitle(
        f"{label} | {meta['cluster']} | {meta['role']} | Anchor Year {anchor}",
        fontsize=14,
        fontweight="semibold",
        y=1.03,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"case_{code}_financial_trajectory.png", bbox_inches="tight")
    plt.close(fig)


def make_case_summary_figure() -> None:
    df = pd.read_csv(CASE_TRAJ, dtype={"code": str})
    df["code"] = df["code"].astype(str).str.zfill(6)
    fig, axes = plt.subplots(2, 3, figsize=(14.8, 7.7), dpi=220, facecolor="white")
    axes = axes.ravel()
    focus_codes = ["002740", "300029", "002951", "002485", "600185"]
    colors = {"TP": "#228833", "FN": "#EE6677", "FP": "#CCBB44"}
    for ax, code in zip(axes, focus_codes):
        sub = df[df["code"] == code].copy().sort_values("year")
        meta = CASE_META[code]
        ax.plot(sub["year"], sub["profit__Roe_2"], marker="o", linewidth=1.25, markeredgecolor="white", markeredgewidth=0.45, color="#EE6677", label="ROE")
        ax.plot(sub["year"], sub["profit__Salnpm"], marker="s", linewidth=1.25, markeredgecolor="white", markeredgewidth=0.45, color="#4477AA", label="Net Profit Margin")
        ax.plot(sub["year"], sub["cashflow__Opncf_rev"], marker="^", linewidth=1.25, markeredgecolor="white", markeredgewidth=0.45, color="#CCBB44", label="Operating Cash Flow / Revenue")
        ax.axvline(meta["anchor_year"], color=colors[meta["group"]], linestyle=(0, (3, 3)), linewidth=0.9)
        ax.set_title(f"{CASE_LABELS[code]}\n{meta['cluster']} | {meta['role']}", fontsize=9.2, fontweight="semibold")
        polish_axis(ax, "both", labelsize=8)
    axes[0].legend(frameon=False, fontsize=8, loc="upper right")
    axes[-1].axis("off")
    axes[-1].text(
        0.0,
        0.72,
        "Dashed lines mark the anchor year.\n"
        "Green: true positive (TP).\n"
        "Red: borderline false negative (FN).\n"
        "Orange: high-risk false positive (FP).",
        fontsize=11,
        va="top",
    )
    fig.suptitle("Financial Trajectories of Representative Firms", fontsize=16, fontweight="semibold", y=0.98)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "case_financial_trajectory_overview.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    make_cluster_overview()
    make_cluster_value_figure()
    df = pd.read_csv(CASE_TRAJ, dtype={"code": str})
    df["code"] = df["code"].astype(str).str.zfill(6)
    for code in CASE_LABELS:
        make_case_figure(code, df)
    make_case_summary_figure()


if __name__ == "__main__":
    main()
