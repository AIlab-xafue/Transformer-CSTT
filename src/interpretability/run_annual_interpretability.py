import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import Transformer_135y_base as base


ROOT = Path(__file__).resolve().parent
RESULT_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

DATA_PROC = Path(__file__).resolve().parents[2] / "data" / "annual" / "processed"
CKPT_PATH = RESULT_DIR / "cstt_semdecomp_coral05_search_s04_best.pt"
OFFICIAL_METRICS_PATH = RESULT_DIR / "cstt_semdecomp_coral05_search_s04_metrics.json"

GROUP_ORDER = ["TP", "FP", "FN", "TN"]
BIN_ORDER = ["Top20%", "20-40%", "40-60%", "60-80%", "Bottom20%"]

plt.rcParams.update(
    {
        "figure.dpi": 160,
        "savefig.dpi": 300,
        "font.family": "DejaVu Sans",
        "axes.unicode_minus": False,
        "axes.linewidth": 0.65,
        "axes.edgecolor": "#6F747B",
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "xtick.color": "#222222",
        "ytick.color": "#222222",
        "text.color": "#161A1D",
        "lines.linewidth": 1.35,
        "lines.markersize": 5.0,
    }
)

SCALE_COLORS = ["#4477AA", "#CCBB44", "#66CCEE"]
LABEL_COLORS = {"Positive": "#EE6677", "Negative": "#4477AA"}
GROUP_COLORS = {"TP": "#228833", "FP": "#CCBB44", "FN": "#EE6677", "TN": "#8C99A0"}
GRID_COLOR = "#E3E6EA"
SPINE_COLOR = "#6F747B"
LIGHT_GRID_COLOR = "#EEF1F4"
LIGHT_SPINE_COLOR = "#9AA2AA"


def polish_axis(ax):
    ax.grid(axis="y", linestyle=(0, (2.5, 2.5)), linewidth=0.55, color=GRID_COLOR)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", labelsize=9, length=3.2, width=0.55, color=SPINE_COLOR)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_linewidth(0.65)
        ax.spines[side].set_color(SPINE_COLOR)


def polish_gate_axis(ax):
    ax.grid(axis="y", linestyle=(0, (2.2, 3.0)), linewidth=0.35, color=LIGHT_GRID_COLOR)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", labelsize=9, length=2.6, width=0.4, color=LIGHT_SPINE_COLOR)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_linewidth(0.42)
        ax.spines[side].set_color(LIGHT_SPINE_COLOR)


def annotate_bars(ax, bars, values, offset=0.006, fmt="{:.3f}"):
    ymin, ymax = ax.get_ylim()
    span = ymax - ymin if ymax > ymin else 1.0
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + offset * span,
            fmt.format(value),
            ha="center",
            va="bottom",
            fontsize=8.4,
            color="#30343A",
        )


def smooth_density(values: np.ndarray, x_min: float, x_max: float, bins: int = 90, bandwidth_bins: float = 3.0):
    counts, edges = np.histogram(values, bins=bins, range=(x_min, x_max), density=True)
    centers = (edges[:-1] + edges[1:]) / 2
    radius = max(4, int(round(4 * bandwidth_bins)))
    kernel_x = np.arange(-radius, radius + 1)
    kernel = np.exp(-0.5 * (kernel_x / bandwidth_bins) ** 2)
    kernel = kernel / kernel.sum()
    density = np.convolve(counts, kernel, mode="same")
    return centers, density


def load_model():
    base.PROCESSED_DIR = str(DATA_PROC)
    base.NPZ_PATH = str(DATA_PROC / "dataset_windows.npz")
    base.META_CSV = str(DATA_PROC / "meta.csv")
    base.DEVICE = "cpu"

    try:
        ck = torch.load(str(CKPT_PATH), map_location=base.DEVICE, weights_only=True)
    except TypeError:
        ck = torch.load(str(CKPT_PATH), map_location=base.DEVICE)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    model = base.CSTT_5ySampleGate(in_dim=base.IN_DIM, d_model=base.D_MODEL).to(base.DEVICE)
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model


def load_data():
    meta = pd.read_csv(base.META_CSV, dtype={"code": str})
    npz = np.load(base.NPZ_PATH, allow_pickle=True)
    Xs, Xm, Xl, y = npz["Xs"], npz["Xm"], npz["Xl"], npz["y"]
    years = meta["anchor_year"].values.astype(int)
    anchor = meta["anchor_year"].to_numpy()

    tr = np.where(anchor <= base.TRAIN_MAX_YEAR)[0]
    te = np.where(anchor >= base.TEST_MIN_YEAR)[0]

    Xs_tr, Xs_te = Xs[tr], Xs[te]
    Xm_tr, Xm_te = Xm[tr], Xm[te]
    Xl_tr, Xl_te = Xl[tr], Xl[te]
    y_te = y[te]
    yr_te = years[te]
    meta_te = meta.iloc[te].reset_index(drop=True).copy()
    meta_te["code"] = meta_te["code"].astype(str).str.zfill(6)

    Xs_tr, _, Xs_te = base.standardize_train_only(Xs_tr, Xs_tr[:1], Xs_te)
    Xm_tr, _, Xm_te = base.standardize_train_only(Xm_tr, Xm_tr[:1], Xm_te)
    Xl_tr, _, Xl_te = base.standardize_train_only(Xl_tr, Xl_tr[:1], Xl_te)

    loader = base.DataLoader(
        base.MultiWinDataset(Xs_te, Xm_te, Xl_te, yr_te, y_te),
        batch_size=base.BATCH_SIZE,
        shuffle=False,
    )
    return loader, meta_te


@torch.no_grad()
def collect_outputs(model, loader):
    ys, ps = [], []
    attn1_all, attn3_all, attn5_all = [], [], []
    w_all, g_all = [], []

    for Xs_b, Xm_b, Xl_b, yr_b, y_b in loader:
        Xs_b, Xm_b, Xl_b = Xs_b.to(base.DEVICE), Xm_b.to(base.DEVICE), Xl_b.to(base.DEVICE)
        y_b = y_b.to(base.DEVICE)

        logits, (attn1, attn3, attn5), w, gate = model(Xs_b, Xm_b, Xl_b)
        prob = torch.sigmoid(logits)

        ys.append(y_b.detach().cpu().numpy())
        ps.append(prob.detach().cpu().numpy())
        attn1_all.append(attn1.detach().cpu().numpy())
        attn3_all.append(attn3.detach().cpu().numpy())
        attn5_all.append(attn5.detach().cpu().numpy())
        w_all.append(w.detach().cpu().numpy())
        g_all.append(gate.detach().cpu().numpy())

    return {
        "y_true": np.concatenate(ys),
        "y_prob": np.concatenate(ps),
        "attn1": np.concatenate(attn1_all, axis=0),
        "attn3": np.concatenate(attn3_all, axis=0),
        "attn5": np.concatenate(attn5_all, axis=0),
        "w": np.concatenate(w_all, axis=0),
        "gate": np.concatenate(g_all, axis=0),
    }


def assign_groups(df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    out = df.copy()
    out["y_pred"] = (out["y_prob"] >= threshold).astype(int)
    out["group"] = np.select(
        [
            (out["y_true"] == 1) & (out["y_pred"] == 1),
            (out["y_true"] == 0) & (out["y_pred"] == 1),
            (out["y_true"] == 1) & (out["y_pred"] == 0),
        ],
        ["TP", "FP", "FN"],
        default="TN",
    )
    out["label_group"] = np.where(out["y_true"] == 1, "Positive", "Negative")
    return out


def build_sample_table(meta_te: pd.DataFrame, outputs: dict, threshold: float) -> pd.DataFrame:
    df = meta_te.copy()
    df["y_true"] = outputs["y_true"].astype(int)
    df["y_prob"] = outputs["y_prob"]
    df["gate"] = outputs["gate"]

    df["w_short"] = outputs["w"][:, 0]
    df["w_mid"] = outputs["w"][:, 1]
    df["w_long"] = outputs["w"][:, 2]

    df["attn_s_t"] = outputs["attn1"][:, 0]

    for i in range(outputs["attn3"].shape[1]):
        df[f"attn_m_t{i-2}"] = outputs["attn3"][:, i]
    for i in range(outputs["attn5"].shape[1]):
        df[f"attn_l_t{i-4}"] = outputs["attn5"][:, i]

    df = assign_groups(df, threshold)

    ranks = np.arange(len(df.sort_values("y_prob", ascending=False)))
    sorted_idx = df.sort_values("y_prob", ascending=False).index
    bin_labels = []
    n = len(df)
    for rank in ranks:
        frac = rank / n
        if frac < 0.2:
            bin_labels.append("Top20%")
        elif frac < 0.4:
            bin_labels.append("20-40%")
        elif frac < 0.6:
            bin_labels.append("40-60%")
        elif frac < 0.8:
            bin_labels.append("60-80%")
        else:
            bin_labels.append("Bottom20%")
    risk_bin_map = pd.Series(bin_labels, index=sorted_idx)
    df["risk_bin"] = df.index.map(risk_bin_map)
    return df


def group_summary(df: pd.DataFrame, by: str) -> pd.DataFrame:
    summary = (
        df.groupby(by, dropna=False)
        .agg(
            n=("y_true", "size"),
            event_rate=("y_true", "mean"),
            score_mean=("y_prob", "mean"),
            score_std=("y_prob", lambda s: s.std(ddof=0)),
            gate_mean=("gate", "mean"),
            gate_std=("gate", lambda s: s.std(ddof=0)),
            w_short_mean=("w_short", "mean"),
            w_mid_mean=("w_mid", "mean"),
            w_long_mean=("w_long", "mean"),
        )
        .reset_index()
    )
    return summary


def temporal_attention_summary(df: pd.DataFrame, by: str) -> pd.DataFrame:
    rows = []
    mid_cols = ["attn_m_t-2", "attn_m_t-1", "attn_m_t0"]
    long_cols = ["attn_l_t-4", "attn_l_t-3", "attn_l_t-2", "attn_l_t-1", "attn_l_t0"]

    for name, g in df.groupby(by, dropna=False):
        row = {by: name}
        for col in mid_cols + long_cols:
            row[col] = float(g[col].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def make_scale_weight_figure(label_summary: pd.DataFrame, confusion_summary: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=180, facecolor="white")

    colors = SCALE_COLORS
    cols = ["w_short_mean", "w_mid_mean", "w_long_mean"]
    legend = ["Short", "Mid", "Long"]

    ax = axes[0]
    x = np.arange(len(label_summary))
    width = 0.22
    for i, (col, lab, c) in enumerate(zip(cols, legend, colors)):
        vals = label_summary[col].to_numpy()
        ax.bar(x + (i - 1) * width, vals, width=width, label=lab, color=c, edgecolor="#4B5563", linewidth=0.35)
    ax.set_xticks(x)
    ax.set_xticklabels(label_summary["label_group"])
    ax.set_ylim(0, 0.8)
    ax.set_ylabel("Mean Scale Weight")
    ax.set_title("Scale Weights by True Label", fontweight="semibold")
    polish_axis(ax)
    ax.legend(frameon=False)

    ax = axes[1]
    conf = confusion_summary.copy()
    conf["group"] = pd.Categorical(conf["group"], categories=GROUP_ORDER, ordered=True)
    conf = conf.sort_values("group")
    x = np.arange(len(conf))
    for i, (col, lab, c) in enumerate(zip(cols, legend, colors)):
        vals = conf[col].to_numpy()
        ax.bar(x + (i - 1) * width, vals, width=width, label=lab, color=c, edgecolor="#4B5563", linewidth=0.35)
    ax.set_xticks(x)
    ax.set_xticklabels(conf["group"])
    ax.set_ylim(0, 0.8)
    ax.set_ylabel("Mean Scale Weight")
    ax.set_title("Scale Weights by Prediction Outcome", fontweight="semibold")
    polish_axis(ax)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "annual_scale_weights_interpretability.png", bbox_inches="tight")
    plt.close(fig)


def make_gate_figure(df: pd.DataFrame, confusion_summary: pd.DataFrame):
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(11.2, 4.2),
        dpi=220,
        facecolor="white",
        gridspec_kw={"width_ratios": [1.25, 0.95], "wspace": 0.25},
    )

    ax = axes[0]
    pos = df.loc[df["label_group"] == "Positive", "gate"].to_numpy()
    neg = df.loc[df["label_group"] == "Negative", "gate"].to_numpy()
    x_min = float(min(pos.min(), neg.min()) - 0.008)
    x_max = float(max(pos.max(), neg.max()) + 0.008)
    neg_x, neg_y = smooth_density(neg, x_min, x_max)
    pos_x, pos_y = smooth_density(pos, x_min, x_max)
    ax.fill_between(neg_x, neg_y, color=LABEL_COLORS["Negative"], alpha=0.18, linewidth=0)
    ax.plot(neg_x, neg_y, color=LABEL_COLORS["Negative"], linewidth=1.15, label="Negative")
    ax.fill_between(pos_x, pos_y, color=LABEL_COLORS["Positive"], alpha=0.20, linewidth=0)
    ax.plot(pos_x, pos_y, color=LABEL_COLORS["Positive"], linewidth=1.15, label="Positive")
    ax.axvline(np.mean(neg), color=LABEL_COLORS["Negative"], linestyle=(0, (3, 3)), linewidth=0.65, alpha=0.85)
    ax.axvline(np.mean(pos), color=LABEL_COLORS["Positive"], linestyle=(0, (3, 3)), linewidth=0.65, alpha=0.85)
    ax.text(-0.06, 1.03, "(a)", transform=ax.transAxes, fontsize=9.5, fontweight="semibold", ha="left", va="bottom")
    ax.set_title("Gate Distribution by True Label", fontsize=10.5, fontweight="semibold", pad=7)
    ax.set_xlabel("Sample Gate")
    ax.set_ylabel("Density")
    ax.legend(frameon=False, loc="upper right")
    ax.set_xlim(x_min, x_max)
    polish_gate_axis(ax)

    ax = axes[1]
    conf = confusion_summary.copy()
    conf["group"] = pd.Categorical(conf["group"], categories=GROUP_ORDER, ordered=True)
    conf = conf.sort_values("group")
    yerr = (conf["gate_std"] / np.sqrt(conf["n"].clip(lower=1))).fillna(0.0).to_numpy()
    bar_colors = [GROUP_COLORS[g] for g in conf["group"]]
    x = np.arange(len(conf))
    means = conf["gate_mean"].to_numpy()
    for xi, mean, err, color in zip(x, means, yerr, bar_colors):
        ax.errorbar(
            xi,
            mean,
            yerr=err,
            fmt="o",
            markersize=6.2,
            markerfacecolor=color,
            markeredgecolor="white",
            markeredgewidth=0.65,
            ecolor="#6F747B",
            elinewidth=0.55,
            capsize=2.4,
            capthick=0.55,
            zorder=3,
        )
    overall_gate = float(df["gate"].mean())
    ax.axhline(overall_gate, color="#9AA2AA", linewidth=0.55, linestyle=(0, (3, 3)), zorder=1)
    ax.text(0.02, 0.94, f"Overall mean = {overall_gate:.3f}", transform=ax.transAxes, ha="left", va="top", fontsize=7.8, color="#565F68")
    ax.text(-0.10, 1.03, "(b)", transform=ax.transAxes, fontsize=9.5, fontweight="semibold", ha="left", va="bottom")
    ax.set_title("Mean Gate by Prediction Outcome", fontsize=10.5, fontweight="semibold", pad=7)
    ax.set_ylabel("Mean Gate")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{g}\n(n={int(n)})" for g, n in zip(conf["group"], conf["n"])])
    ax.set_xlim(-0.55, len(conf) - 0.45)
    y_min = float((means - yerr).min() - 0.0045)
    y_max = float((means + yerr).max() + 0.0045)
    ax.set_ylim(y_min, y_max)
    polish_gate_axis(ax)
    for xi, mean in zip(x, means):
        ax.text(xi, mean + 0.0012, f"{mean:.3f}", ha="center", va="bottom", fontsize=8.2, color="#30343A")

    fig.savefig(FIG_DIR / "annual_gate_interpretability.png", bbox_inches="tight")
    plt.close(fig)


def make_temporal_attention_figure(attn_label: pd.DataFrame, attn_conf: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=180, facecolor="white")

    label_df = attn_label.copy()
    label_df = label_df.set_index("label_group")
    mid_x = [-2, -1, 0]
    long_x = [-4, -3, -2, -1, 0]

    ax = axes[0]
    ax.plot(mid_x, label_df.loc["Positive", ["attn_m_t-2", "attn_m_t-1", "attn_m_t0"]], marker="o", label="Positive", color=LABEL_COLORS["Positive"], markeredgecolor="white", markeredgewidth=0.5)
    ax.plot(mid_x, label_df.loc["Negative", ["attn_m_t-2", "attn_m_t-1", "attn_m_t0"]], marker="o", label="Negative", color=LABEL_COLORS["Negative"], markeredgecolor="white", markeredgewidth=0.5)
    ax.set_title("Mid-Window Attention", fontweight="semibold")
    ax.set_xlabel("Relative Year")
    ax.set_ylabel("Attention Weight")
    ax.set_xticks(mid_x)
    polish_axis(ax)
    ax.legend(frameon=False)

    ax = axes[1]
    conf_df = attn_conf.copy()
    conf_df["group"] = pd.Categorical(conf_df["group"], categories=GROUP_ORDER, ordered=True)
    conf_df = conf_df.sort_values("group").set_index("group")
    palette = GROUP_COLORS
    for group in GROUP_ORDER:
        if group in conf_df.index:
            ax.plot(
                long_x,
                conf_df.loc[group, ["attn_l_t-4", "attn_l_t-3", "attn_l_t-2", "attn_l_t-1", "attn_l_t0"]],
                marker="o",
                label=group,
                color=palette[group],
                markeredgecolor="white",
                markeredgewidth=0.5,
            )
    ax.set_title("Long-Window Attention by Outcome", fontweight="semibold")
    ax.set_xlabel("Relative Year")
    ax.set_ylabel("Attention Weight")
    ax.set_xticks(long_x)
    polish_axis(ax)
    ax.legend(frameon=False, ncol=2)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "annual_temporal_attention_interpretability.png", bbox_inches="tight")
    plt.close(fig)


def make_risk_bin_figure(risk_summary: pd.DataFrame):
    risk = risk_summary.copy()
    risk["risk_bin"] = pd.Categorical(risk["risk_bin"], categories=BIN_ORDER, ordered=True)
    risk = risk.sort_values("risk_bin")

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=180, facecolor="white")

    ax = axes[0]
    bars = ax.bar(risk["risk_bin"], risk["event_rate"], color="#CCBB44", edgecolor="#4B5563", linewidth=0.35)
    ax2 = ax.twinx()
    ax2.plot(risk["risk_bin"], risk["gate_mean"], color="#4477AA", marker="o", linewidth=1.35, markeredgecolor="white", markeredgewidth=0.5)
    ax.set_title("Observed Risk and Gate Across Score Bins", fontweight="semibold")
    ax.set_ylabel("Observed Distress Rate", color="#8B7D24")
    ax2.set_ylabel("Mean Gate", color="#4477AA")
    polish_axis(ax)
    ax2.spines["top"].set_visible(False)
    ax2.spines["left"].set_visible(False)
    ax2.spines["right"].set_linewidth(0.65)
    ax2.spines["right"].set_color(SPINE_COLOR)
    ax2.tick_params(axis="y", labelsize=9, length=3.2, width=0.55, color=SPINE_COLOR)
    ax.tick_params(axis="x", rotation=20)
    annotate_bars(ax, bars, risk["event_rate"].to_numpy(), offset=0.01)

    ax = axes[1]
    bottom = np.zeros(len(risk))
    colors = SCALE_COLORS
    cols = ["w_short_mean", "w_mid_mean", "w_long_mean"]
    labels = ["Short", "Mid", "Long"]
    for col, color, label in zip(cols, colors, labels):
        vals = risk[col].to_numpy()
        ax.bar(risk["risk_bin"], vals, bottom=bottom, color=color, edgecolor="#4B5563", linewidth=0.3, label=label)
        bottom += vals
    ax.set_title("Scale Weights Across Score Bins", fontweight="semibold")
    ax.set_ylabel("Mean Scale Weight")
    ax.tick_params(axis="x", rotation=20)
    polish_axis(ax)
    ax.legend(frameon=False)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "annual_risk_bin_interpretability.png", bbox_inches="tight")
    plt.close(fig)


def make_case_exports(df: pd.DataFrame):
    cols = ["code", "anchor_year", "y_true", "y_prob", "y_pred", "group", "gate", "w_short", "w_mid", "w_long"]
    df.loc[df["group"] == "TP", cols].sort_values("y_prob", ascending=False).head(30).to_csv(
        RESULT_DIR / "annual_top_true_positives.csv", index=False, encoding="utf-8-sig"
    )
    df.loc[df["group"] == "FP", cols].sort_values("y_prob", ascending=False).head(30).to_csv(
        RESULT_DIR / "annual_top_false_positives.csv", index=False, encoding="utf-8-sig"
    )
    df.loc[df["group"] == "FN", cols].sort_values("y_prob", ascending=False).head(30).to_csv(
        RESULT_DIR / "annual_top_false_negatives.csv", index=False, encoding="utf-8-sig"
    )


def build_summary_text(official_threshold: float, label_summary: pd.DataFrame, confusion_summary: pd.DataFrame, risk_summary: pd.DataFrame):
    label = label_summary.set_index("label_group")
    conf = confusion_summary.set_index("group")
    risk = risk_summary.set_index("risk_bin")

    lines = []
    lines.append("# Annual Interpretability Summary")
    lines.append("")
    lines.append(f"- Official operating threshold: `{official_threshold:.2f}`")
    lines.append(
        f"- Positive samples mean gate = `{label.loc['Positive', 'gate_mean']:.4f}`, "
        f"negative samples mean gate = `{label.loc['Negative', 'gate_mean']:.4f}`."
    )
    lines.append(
        f"- Positive samples scale weights: short `{label.loc['Positive', 'w_short_mean']:.4f}`, "
        f"mid `{label.loc['Positive', 'w_mid_mean']:.4f}`, long `{label.loc['Positive', 'w_long_mean']:.4f}`."
    )
    lines.append(
        f"- Negative samples scale weights: short `{label.loc['Negative', 'w_short_mean']:.4f}`, "
        f"mid `{label.loc['Negative', 'w_mid_mean']:.4f}`, long `{label.loc['Negative', 'w_long_mean']:.4f}`."
    )
    if "TP" in conf.index and "FP" in conf.index:
        lines.append(
            f"- TP mean gate = `{conf.loc['TP', 'gate_mean']:.4f}`, FP mean gate = `{conf.loc['FP', 'gate_mean']:.4f}`; "
            f"TP long-scale mean = `{conf.loc['TP', 'w_long_mean']:.4f}`, FP long-scale mean = `{conf.loc['FP', 'w_long_mean']:.4f}`."
        )
    if "Top20%" in risk.index and "Bottom20%" in risk.index:
        lines.append(
            f"- Top20% risk bin observed distress rate = `{risk.loc['Top20%', 'event_rate']:.4f}`, "
            f"Bottom20% = `{risk.loc['Bottom20%', 'event_rate']:.4f}`."
        )
        lines.append(
            f"- Top20% risk bin mean gate = `{risk.loc['Top20%', 'gate_mean']:.4f}`, "
            f"Bottom20% = `{risk.loc['Bottom20%', 'gate_mean']:.4f}`."
        )

    (RESULT_DIR / "annual_interpretability_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    with OFFICIAL_METRICS_PATH.open("r", encoding="utf-8") as f:
        official = json.load(f)
    official_threshold = float(official["test_operating_point"]["threshold"])

    model = load_model()
    loader, meta_te = load_data()
    outputs = collect_outputs(model, loader)

    sample_df = build_sample_table(meta_te, outputs, official_threshold)
    sample_df.to_csv(RESULT_DIR / "annual_interpretability_sample_level.csv", index=False, encoding="utf-8-sig")

    label_summary = group_summary(sample_df, "label_group")
    label_summary.to_csv(RESULT_DIR / "annual_label_group_summary.csv", index=False, encoding="utf-8-sig")

    confusion_summary = group_summary(sample_df, "group")
    confusion_summary["group"] = pd.Categorical(confusion_summary["group"], categories=GROUP_ORDER, ordered=True)
    confusion_summary = confusion_summary.sort_values("group")
    confusion_summary.to_csv(RESULT_DIR / "annual_confusion_group_summary.csv", index=False, encoding="utf-8-sig")

    risk_summary = group_summary(sample_df, "risk_bin")
    risk_summary["risk_bin"] = pd.Categorical(risk_summary["risk_bin"], categories=BIN_ORDER, ordered=True)
    risk_summary = risk_summary.sort_values("risk_bin")
    risk_summary.to_csv(RESULT_DIR / "annual_risk_bin_summary.csv", index=False, encoding="utf-8-sig")

    attn_label = temporal_attention_summary(sample_df, "label_group")
    attn_label.to_csv(RESULT_DIR / "annual_attention_by_label.csv", index=False, encoding="utf-8-sig")
    attn_conf = temporal_attention_summary(sample_df, "group")
    attn_conf["group"] = pd.Categorical(attn_conf["group"], categories=GROUP_ORDER, ordered=True)
    attn_conf = attn_conf.sort_values("group")
    attn_conf.to_csv(RESULT_DIR / "annual_attention_by_confusion_group.csv", index=False, encoding="utf-8-sig")

    review = {
        "official_test_pr_auc": float(official["test_pr"]),
        "official_threshold": official_threshold,
        "recomputed_test_pr_auc": float(base.average_precision_score(sample_df["y_true"], sample_df["y_prob"])),
        "recomputed_auc": float(base.roc_auc_score(sample_df["y_true"], sample_df["y_prob"])),
        "recomputed_precision": float((sample_df["group"] == "TP").sum() / max((sample_df["y_pred"] == 1).sum(), 1)),
        "recomputed_recall": float((sample_df["group"] == "TP").sum() / max((sample_df["y_true"] == 1).sum(), 1)),
        "recomputed_alert_rate": float(sample_df["y_pred"].mean()),
    }
    (RESULT_DIR / "annual_interpretability_review.json").write_text(
        json.dumps(review, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    make_scale_weight_figure(label_summary, confusion_summary)
    make_gate_figure(sample_df, confusion_summary)
    make_temporal_attention_figure(attn_label, attn_conf)
    make_risk_bin_figure(risk_summary)
    make_case_exports(sample_df)
    build_summary_text(official_threshold, label_summary, confusion_summary, risk_summary)


if __name__ == "__main__":
    main()
