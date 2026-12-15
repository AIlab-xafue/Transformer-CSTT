"""Rebuild the manuscript plots from the supplied analysis and comparison tables."""
from pathlib import Path
from csv import DictReader
import csv
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import PercentFormatter, MaxNLocator
import numpy as np
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument('--results',type=Path,default=Path(__file__).resolve().parent / 'results')
parser.add_argument('--figures',type=Path,default=Path(__file__).resolve().parents[2] / 'cstt-plots')
parser.add_argument('--preview',type=Path)
opts=parser.parse_args()
data_path=opts.results
OUTPUT_DIR=opts.figures
PREVIEW_DIR=opts.preview
OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
if PREVIEW_DIR: PREVIEW_DIR.mkdir(parents=True,exist_ok=True)
aux=Path(__file__).resolve().parent/'tables'
SUMMARY=aux/'profile_summary.csv'
def save(fig, stem, title, description):
    number=int(stem.split('_')[1])
    matches=list((aux.parent.parent / 'figures').glob(f'Figure_{number:02}_*.svg'))
    name=matches[0].stem if len(matches)==1 else f'Fig{number:02}'
    metadata={'Title':title,'Description':description,'Date':None}
    fig.savefig(OUTPUT_DIR/(name+'.svg'), facecolor='white',metadata=metadata)
    if PREVIEW_DIR:fig.savefig(PREVIEW_DIR/(name+'.png'),dpi=300,facecolor='white')
    plt.close(fig)

def read_rows(name):
    with (aux/name).open(encoding="utf-8-sig",newline="") as fh:
        return list(DictReader(fh))
INK = "#242D35"
MUTED = "#52616B"
AXIS = "#777F86"
GRID = "#E1E5E8"
BASELINE = "#ABB5BE"
ACCENT = "#245368"
MODELS = ("LR", "XGBoost", "CNN", "LSTM", "T-5y", "Transformer\nCSTT")
METRICS = (
    ("PR-AUC", "Higher is better"),
    ("Precision", "Higher is better"),
    ("F1", "Higher is better"),
    ("Alert rate", "Lower is better"),
    ("FP", "Lower is better"),
    ("Threshold", "Selected on validation data"),
)
ANNUAL_AXES = (
    (.48, ("0.0", "0.1", "0.2", "0.3", "0.4")),
    (.33, ("0.00", "0.05", "0.10", "0.15", "0.20", "0.25", "0.30")),
    (.46, ("0.0", "0.1", "0.2", "0.3", "0.4")),
    (.135, ("0.00", "0.02", "0.04", "0.06", "0.08", "0.10", "0.12")),
    (715, ("0", "150", "300", "450", "600")),
    (.96, ("0.0", "0.2", "0.4", "0.6", "0.8")),
)
QUARTERLY_AXES = (
    (.53, ("0.0", "0.1", "0.2", "0.3", "0.4", "0.5")),
    (.29, ("0.00", "0.05", "0.10", "0.15", "0.20", "0.25")),
    (.44, ("0.00", "0.10", "0.20", "0.30", "0.40")),
    (.22, ("0.000", "0.025", "0.050", "0.075", "0.100", "0.125", "0.150", "0.175", "0.200")),
    (2240, ("0", "500", "1000", "1500", "2000")),
    (.78, ("0.0", "0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7")),
)
def style_axes(ax):
    ax.tick_params(axis="x", length=0, pad=3)
    ax.tick_params(axis="y", length=2.6, width=.55, color=AXIS, pad=2.8)
    ax.grid(axis="y", color=GRID, linewidth=.55, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    for edge in ("bottom", "left"):
        ax.spines[edge].set(color=AXIS, linewidth=.62)


def comparison(data, scales, stem, title):
    fig, axes = plt.subplots(2, 3, figsize=(174 / 25.4, 98 / 25.4))
    fig.subplots_adjust(left=.064, right=.969, top=.871, bottom=.109, wspace=.255, hspace=.76)
    x = (0, 1, 2, 3, 4, 5.35)
    for ax, (metric, direction), labels, (top, ticks) in zip(axes.flat, METRICS, data, scales):
        ax.set_title(metric, loc="left", pad=13.5, size=8.8, weight="semibold")
        ax.text(0, 1.023, direction, transform=ax.transAxes, ha="left", va="bottom", size=6.7, color=MUTED)
        ax.set_ylim(0, top)
        ax.set_xlim(-.61, 5.96)
        ax.set_yticks([float(tick) for tick in ticks], labels=ticks)
        ax.set_xticks(x, labels=MODELS)
        style_axes(ax)
        ax.tick_params(axis="x", labelsize=5.9)
        for tick in ax.get_xticklabels():
            tick.set_linespacing(.96)
        ax.get_xticklabels()[-1].set(color=ACCENT, weight="semibold")
        heights = list(map(float, labels))
        ax.bar(x, heights, width=.66, linewidth=0, color=[BASELINE] * 5 + [ACCENT], zorder=3)
        for index, (position, height, value) in enumerate(zip(x, heights, labels)):
            focused = index == 5
            ax.annotate(value, (position, height), xytext=(0, 2.3), textcoords="offset points",
                        va="bottom", ha="center", size=6.25, weight="semibold" if focused else "regular",
                        color=ACCENT if focused else INK, zorder=4)
    save(fig, stem, title, "Six models evaluated at the thresholds selected on validation data.")
SCALES = tuple(zip(
    ("w_short_mean", "w_mid_mean", "w_long_mean"),
    ("Short", "Mid", "Long"),
    (ACCENT, BASELINE, "#688D83"),
))
RISK_BINS = ("Top20%", "20-40%", "40-60%", "60-80%", "Bottom20%")
DOMAIN_COLORS = {
    "cashflow": "#55778B",
    "growth": "#A89673",
    "operation": "#5D8076",
    "per_share": "#777B8F",
    "profit": ACCENT,
    "solvency": "#8EA8B2",
}
SCALE_LABELS = tuple(label for _, label, _ in SCALES)
SCALE_PALETTE = tuple(color for _, _, color in SCALES)
OUTCOMES = ("TP", "FP", "FN", "TN")
SECOND_AXIS = "#775B4C"
NEGATIVE = "#A5826B"

def configure_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 7.5,
        "axes.titlesize": 8.9,
        "axes.labelsize": 8.0,
        "ytick.labelsize": 7.0,
        "xtick.labelsize": 7.2,
        "legend.fontsize": 7.1,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.labelcolor": INK,
        "text.color": INK,
        "svg.fonttype": "path",
        "svg.hashsalt": "transformer-cstt-shap-figures",
    })

def global_shap():
    rows = pd.read_csv(data_path/'features.csv').head(20).to_dict("records")
    assert len(rows) == 20
    features = [row["feature"].split("__", 1) for row in rows]
    scores = [r["mean_abs_sum"] for r in rows]
    assert scores == sorted(scores, reverse=True)
    assert {domain for domain, _ in features} == set(DOMAIN_COLORS)
    title = "Annual SHAP Global Feature Importance"
    fig, ax = plt.subplots(figsize=(174 / 25.4, 132 / 25.4))
    fig.subplots_adjust(left=.113, right=.986, top=.976, bottom=.110)

    y = range(len(scores))
    ax.set_yticks(y, labels=[f"{domain}\n{name}" for domain, name in features])
    ax.set_ylim(len(scores) - .16, -.78)
    ax.set_xlim(0, .393)
    ticks = [f"{i * .05:.2f}" for i in range(8)]
    ax.set_xticks(list(map(float, ticks)), labels=ticks)
    ax.set_xlabel("Mean sum of absolute SHAP values (logit)", labelpad=5)
    style_axes(ax)
    ax.grid(False, axis="y")
    ax.grid(True, axis="x", color=GRID, linewidth=.55, zorder=0)
    ax.tick_params(axis="x", length=2.6, width=.55, color=AXIS, pad=3)
    for label in ax.get_yticklabels():
        label.set_linespacing(.92)
    ax.barh(y, scores, height=.70, color=[DOMAIN_COLORS[domain] for domain, _ in features], zorder=3)
    for index, value in enumerate(scores):
        ax.annotate(f"{value:.4f}", (value, index), xytext=(3, 0), textcoords="offset points",
                    ha="left", va="center", size=7.2)
    handles = [Patch(facecolor=color, label=domain) for domain, color in DOMAIN_COLORS.items()]
    ax.legend(handles=handles, loc="lower right", ncol=3, frameon=False, columnspacing=1.15)
    save(fig, "Figure_09_Global_SHAP_Importance", title,
         "The twenty highest-ranked features in the 509-record subset.")


def scale_shap():
    records=pd.read_csv(data_path/"windows.csv")
    records["window"]=records["window"].replace("Medium","Mid")
    rows=records[records.group.isin(OUTCOMES)].to_dict("records")
    overall=records[records.group=="All"].set_index("window").loc[list(SCALE_LABELS)]
    groups = {(row["group"], row["window"]): float(row["mean_total_abs"]) for row in rows}
    assert set(groups) == {(outcome, scale) for outcome in OUTCOMES for scale in SCALE_LABELS}
    fig, (left, right) = plt.subplots(1, 2, figsize=(174 / 25.4, 75 / 25.4))
    fig.subplots_adjust(left=.083, right=.99, top=.845, bottom=.15, wspace=.44)
    for ax, title in zip((left, right), ("Overall window importance", "Window importance by outcome")):
        ax.set_title(title, loc="left", pad=22, weight="semibold")
        ax.set_ylabel("Mean total |SHAP|")
        ax.set_ylim(0, 3.34)
        ticks = [f"{i * .5:.1f}" for i in range(7)]
        ax.set_yticks(list(map(float, ticks)), labels=ticks)
        style_axes(ax)

    x = range(len(SCALE_LABELS))
    left.set_xticks(x, labels=SCALE_LABELS)
    totals = overall["mean_total_abs"].to_numpy()
    left.bar(x, totals, width=.60, color=SCALE_PALETTE, zorder=3)
    for index, total in enumerate(totals):
        offset = (-13, 9) if index < 2 else (0, 4)
        left.annotate(f"{total:.4f}", (index, total), xytext=offset,
                      textcoords="offset points", va="bottom", ha="center", size=7.2)
    cell = left.twinx()
    cell.set_ylabel("Mean cell |SHAP|", color=SECOND_AXIS, labelpad=4)
    cell.set_ylim(0, .020)
    ticks = [f"{i * .002:.3f}" for i in range(0, 11)]
    cell.set_yticks(list(map(float, ticks)), labels=ticks)
    cell.spines[["top", "left", "bottom"]].set_visible(False)
    cell.spines["right"].set(color=AXIS, linewidth=.62)
    cell.tick_params(axis="y", colors=SECOND_AXIS, length=2.6, width=.55, pad=2.8)
    cell.plot(x, overall["mean_cell_abs"].to_numpy(), color=SECOND_AXIS, linewidth=1.1,
              marker="o", markersize=3.5, markeredgecolor="white", markeredgewidth=.48, zorder=5)

    positions = range(len(OUTCOMES))
    right.set_xticks(positions, labels=OUTCOMES)
    width = .22
    for i, (label, color) in enumerate(zip(SCALE_LABELS, SCALE_PALETTE)):
        right.bar([p + (i - 1) * width for p in positions],
                  [groups[outcome, label] for outcome in OUTCOMES],
                  width=width, color=color, label=label, zorder=3)
    right.legend(loc="lower left", bbox_to_anchor=(0, 1.011), ncol=3,
                 frameon=False, borderaxespad=.1, columnspacing=1.0)
    save(fig, "Figure_10_Scale_SHAP_Importance", "Scale SHAP Importance",
         "Overall scale SHAP with dual axes, and mean total SHAP by prediction outcome.")


def yearly_domain():
    records=pd.read_csv(data_path/"domains.csv")
    rows=records[records.group.isin(["2022","2023"])].to_dict("records")
    table = {(row["group"], row["domain"]): float(row["mean_total_abs"]) for row in rows}
    years = ("2022", "2023")
    assert set(table) == {(year, domain) for year in years for domain in DOMAIN_COLORS}
    title = "Annual SHAP Domain Importance by Test Year"
    fig, ax = plt.subplots(figsize=(174 / 25.4, 82 / 25.4))
    fig.subplots_adjust(left=.092, right=.988, top=.966, bottom=.21)

    ax.set_ylabel("Mean total |SHAP|")
    ax.set_ylim(0, 1.50)
    y_ticks = [f"{i * .2:.1f}" for i in range(8)]
    ax.set_yticks(list(map(float, y_ticks)), labels=y_ticks)
    positions = range(len(DOMAIN_COLORS))
    ax.set_xticks(positions, labels=["Cash flow", "Growth", "Operations", "Per share", "Profitability", "Solvency"], rotation=18, ha="right", rotation_mode="anchor")
    style_axes(ax)
    width = .34
    for i, (year, color) in enumerate(zip(years, (ACCENT, BASELINE))):
        ax.bar([pos + (i - .5) * width for pos in positions],
               [table[year, domain] for domain in DOMAIN_COLORS], width=width, color=color, label=year, zorder=3)
    ax.legend(loc="upper left", frameon=False)
    save(fig, "Figure_11_Yearly_Domain_SHAP_Importance", title,
         "Six financial domains compared between the 2022 and 2023 test years.")


def signed_panel(ax, title, labels, printed_values, bounds, ticks):
    ax.set_title(title, loc="left", pad=9, weight="semibold")
    ax.set_xlabel("Signed SHAP on logit", labelpad=4)
    ax.set_xlim(bounds)
    ax.set_xticks(list(map(float, ticks)), labels=ticks)
    positions = range(len(labels))
    ax.set_yticks(positions, labels=labels)
    ax.set_ylim(len(labels) - .48, -.52)
    style_axes(ax)
    ax.grid(False, axis="y")
    ax.grid(True, axis="x", color=GRID, linewidth=.55, zorder=0)
    ax.tick_params(axis="x", length=2.6, width=.55, color=AXIS, pad=2.8)
    ax.tick_params(axis="y", length=0)
    for label in ax.get_yticklabels():
        label.set_linespacing(.93)
    ax.axvline(0, color=AXIS, linewidth=.65, zorder=2)
    numeric = list(map(float, printed_values))
    ax.barh(positions, numeric, height=.65 if len(labels) > 3 else .32,
            color=[ACCENT if value >= 0 else NEGATIVE for value in numeric], zorder=3)
    for position, value, label in zip(positions, numeric, printed_values):
        offset, align = (3, "left") if value >= 0 else (-3, "right")
        text = label if isinstance(label, str) else f"{value:.3f}"
        ax.annotate(text, (value, position), xytext=(offset, 0), textcoords="offset points",
                    va="center", ha=align, size=7.0)


def local_shap_plot(stem, title, panel_titles, features, scale_values, expected_percent, case_axes,
                    *, tick_decimals=(1, 1)):
    feature_bounds, feature_ticks, scale_bounds, scale_ticks = case_axes
    feature_decimals, scale_decimals = tick_decimals
    fig = plt.figure(figsize=(174 / 25.4, 80.5 / 25.4))
    gs = fig.add_gridspec(2, 2, width_ratios=(1.72, 1), height_ratios=(2.4, .73),
                          left=.116, right=.977, bottom=.145, top=.898, wspace=.39, hspace=.98)
    feature_ax = fig.add_subplot(gs[:, 0])
    scale_ax = fig.add_subplot(gs[0, 1])
    share_ax = fig.add_subplot(gs[1, 1])
    signed_panel(feature_ax, panel_titles[0],
                 [f"{domain}\n{feature}" for domain, feature, _ in features],
                 [label for _, _, label in features], feature_bounds,
                 [f"{tick:.{feature_decimals}f}" for tick in feature_ticks])
    signed_panel(scale_ax, panel_titles[1], SCALE_LABELS, scale_values,
                 scale_bounds, [f"{tick:.{scale_decimals}f}" for tick in scale_ticks])
    if len(scale_ticks) >= 9:
        scale_ax.tick_params(axis="x", labelsize=6.1)

    absolute = [abs(float(value)) for value in scale_values]
    shares = [value / sum(absolute) for value in absolute]
    assert tuple(round(100 * share,1) for share in shares) == expected_percent
    share_ax.set_xlim(0, 1)
    share_ax.set_ylim(0, 1)
    share_ax.set_xticks((0, .5, 1), labels=("0", "50%", "100%"))
    share_ax.set_yticks([])
    share_ax.spines[["top", "right", "left"]].set_visible(False)
    share_ax.spines["bottom"].set(color=AXIS, linewidth=.62)
    share_ax.tick_params(axis="x", length=2.5, width=.55, color=AXIS, pad=3)
    start = 0.0
    for width, color in zip(shares, SCALE_PALETTE):
        share_ax.barh(.5, width, height=.66, left=start, color=color,
                      edgecolor="white", linewidth=.42)
        start += width
    note = "Share of absolute window totals\n" + ", ".join(
        f"{label} {p:.1f}%" for label, p in zip(SCALE_LABELS, expected_percent)
    )
    share_ax.text(0, 1.26, note, transform=share_ax.transAxes, va="bottom", size=6.15, color=MUTED)
    share_ax.text(1 - shares[-1] / 2, .5, f"Long {expected_percent[-1]:.1f}%",
                  ha="center", va="center", size=7.0, color="white")
    save(fig, stem, title,
         "The ten largest feature effects by magnitude and the three signed window totals on the logit scale.")

DOMAINS = ("Solvency", "Growth", "Operations", "Per\nShare", "Cash\nFlow", "Profitability")
DOMAIN_FIELDS = ("solvency", "growth", "operation", "per_share", "cashflow", "profit")
PROFILE_IDS = ("C1", "C2", "C3", "C4")
PROFILE_NAMES = ("High-risk exposure", "Transitional", "Low risk with fluctuations", "Stable low risk")
PROFILE_COLORS = (ACCENT, "#829BA8", "#6E9187", "#ADBAC4")
HEAT_COLORS = (
    (0.0, "#15355A"),
    (0.25, "#3C80AE"),
    (5 / 12, "#94BFD7"),
    (0.5, "#FAF9F6"),
    (7 / 12, "#E9B087"),
    (0.75, "#C0693A"),
    (1.0, "#8A321F"),
)

STEM="Figure_15_Profiles"
def read_profiles():
    with SUMMARY.open(encoding="utf-8-sig", newline="") as source:
        rows = sorted(csv.DictReader(source), key=lambda row: int(row["cluster_id"]))
    assert [row["cluster_id"] for row in rows] == ["1", "2", "3", "4"]
    n = np.array([int(row["n"]) for row in rows])
    positives = np.array([int(row["positives"]) for row in rows])
    heat = np.array([[float(row[f"{field}_risk"]) for field in DOMAIN_FIELDS] for row in rows])
    assert n.sum() == 7113 and positives.sum() == 289
    assert np.allclose(positives / n, [float(row["event_rate"]) for row in rows])
    return n / n.sum(), positives / n, positives / positives.sum(), heat


def bubble_panel(ax, sample_share, distress_rate, coverage):
    ax.set_title("(a) Enterprise Profile Distribution", loc="left", pad=9, weight="semibold")
    ax.set_xlabel("Share of All Samples", labelpad=5)
    ax.set_ylabel("Financial Distress Rate", labelpad=5)
    ax.set_xlim(0, .625)
    ax.set_ylim(-.012, .256)
    ax.set_xticks(np.arange(0, .61, .1))
    ax.set_yticks(np.arange(0, .26, .05))
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    style_axes(ax)
    ax.grid(axis="x", color=GRID, linewidth=.48, zorder=0)
    ax.axhline(0, linewidth=.55, color=GRID, zorder=1)
    # The archived plot adds a common offset to keep the smallest markers legible.
    ax.scatter(sample_share, distress_rate, s=510 * (coverage + .06), c=PROFILE_COLORS,
               edgecolors="white", linewidths=.75, zorder=3)
    for i, (x, y, dx, dy) in enumerate(zip(sample_share, distress_rate, (13, 0, 9, 9), (0, 10, 0, 0))):
        ax.annotate(PROFILE_IDS[i], (x, y), xytext=(dx, dy), textcoords="offset points",
                    ha="left" if dx else "center", va="center", weight="bold",
                    fontsize=8.0, color=ACCENT if i == 0 else INK)


def heat_panel(fig, ax, cax, heat):
    ax.set_title("(b) Financial Risk Profiles by Cluster", loc="left", pad=9, weight="semibold")
    cmap = LinearSegmentedColormap.from_list("profile_risk", HEAT_COLORS, N=121)
    norm = Normalize(-1.5, 1.5)
    mesh = ax.pcolormesh(np.arange(7), np.arange(5), heat, cmap=cmap, norm=norm,
                         linewidth=.42, edgecolors="white", rasterized=False)
    ax.set_ylim(4, 0)
    ax.set_xticks(np.arange(6) + .5, labels=DOMAINS)
    ax.set_yticks(np.arange(4) + .5, labels=PROFILE_IDS)
    ax.tick_params(axis="both", length=0, pad=3.3)
    ax.tick_params(axis="x", labelsize=6.8)
    for label in ax.get_xticklabels():
        label.set_linespacing(.97)
    ax.spines[:].set_visible(False)
    for row, col in np.ndindex(heat.shape):
        value = heat[row, col]
        bg = cmap(norm(value))[:3]
        linear = [v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4 for v in bg]
        luminance = np.dot((.2126, .7152, .0722), linear)
        ax.text(col + .5, row + .5, f"{value:.2f}", ha="center", va="center",
                fontsize=7.9, color="white" if luminance < .18 else "black")
    colorbar = fig.colorbar(mesh, cax=cax, ticks=(-1.5, -.75, 0, .75, 1.5))
    colorbar.solids.set_rasterized(False)
    colorbar.set_ticklabels(("−1.5", "−0.75", "0", "0.75", "1.5"))
    colorbar.set_label("Mean Risk-Aligned Score", labelpad=4.4, size=7)
    colorbar.outline.set_linewidth(.45)
    colorbar.outline.set_edgecolor(AXIS)
    cax.tick_params(length=2.1, width=.45, labelsize=6.6, pad=2.5)


def coverage_panel(ax, sample_share, coverage):
    ax.set_title("(c) Share of All and Distressed Samples", loc="left", pad=19, weight="semibold")
    ax.set_ylabel("Share", labelpad=5)
    ax.set_ylim(0, .735)
    ax.set_yticks((0, .2, .4, .6))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    positions = np.arange(len(PROFILE_IDS))
    ax.set_xticks(positions, labels=PROFILE_IDS)
    style_axes(ax)
    for series, color, label, offset in (
        (sample_share, BASELINE, "Share of All Samples", -.18),
        (coverage, ACCENT, "Share of All Distressed Samples", .18),
    ):
        ax.bar(positions + offset, series, width=.32, color=color, label=label, zorder=3)
        for x, value in zip(positions + offset, series):
            ax.annotate(f"{value:.1%}", (x, value), xytext=(0, 2), textcoords="offset points",
                        ha="center", va="bottom", size=7.2)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.006), frameon=False,
              ncol=2, borderaxespad=.1, columnspacing=1.15)


def profiles():
    plt.rcParams.update({
        "font.family": ["Arial", "DejaVu Sans"],
        "font.size": 7.8,
        "axes.titlesize": 9.1,
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "legend.fontsize": 7.3,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.labelcolor": INK,
        "text.color": INK,
        "svg.fonttype": "path",
        "svg.hashsalt": "transformer-cstt-enterprise-profiles",
    })
    sample_share, distress_rate, coverage, heat = read_profiles()
    title = "Enterprise Profiles and Risk Structure in the Annual Test Set"
    fig = plt.figure(figsize=(174 / 25.4, 113 / 25.4))
    bubble_panel(fig.add_axes((.089, .233, .316, .65)), sample_share, distress_rate, coverage)
    heat_panel(fig, fig.add_axes((.500, .619, .380, .264)), fig.add_axes((.894, .619, .016, .264)), heat)
    coverage_panel(fig.add_axes((.500, .233, .454, .240)), sample_share, coverage)
    fig.text(.089, .128, "Larger bubbles indicate a higher share of all distressed samples.", color=MUTED, size=7.3)
    fig.text(.089, .077, "   ·   ".join(f"{code} {name}" for code, name in zip(PROFILE_IDS, PROFILE_NAMES)),
             color=MUTED, size=7.3)
    save(fig, STEM, title,
         "Four enterprise profiles with sample shares, distress rates and risk-aligned scores by financial domain.")


TRAJECTORIES = (
    ("Profitability and Per-Share Metrics", ("profit__Roe_2", "profit__Roa_2", "per_share__BscEPS"),
     ("ROE", "ROA", "EPS")),
    ("Profit Margins and Revenue Growth", ("profit__Salnpm", "profit__Salpm", "growth__Revrt"),
     ("Net Profit Margin", "Operating Profit Margin", "Revenue Growth")),
    ("Cash Flow and Solvency", ("cashflow__Opncf_rev", "solvency__Aslbrt", "solvency__Curtrt"),
     ("Operating Cash Flow / Revenue", "Liabilities-to-Assets Ratio", "Current Ratio")),
)
TRAJECTORY_AXES = {
    "002740": (
        ((-105, 56), tuple(range(-100, 41, 20))),
        ((-186, 16), tuple(range(-175, 1, 25))),
        ((-.38, 2.66), (0, .5, 1, 1.5, 2, 2.5)),
    ),
    "300029": (
        ((-105, 56), tuple(range(-100, 41, 20))),
        ((-195, 206), tuple(range(-150, 201, 50))),
        ((-1.31, 1.40), (-1, -.5, 0, .5, 1)),
    ),
    "002951": (
        ((-3.35, 14.65), tuple(range(-2, 15, 2))),
        ((-173, 46), tuple(range(-150, 26, 25))),
        ((-1.13, 6.73), tuple(range(-1, 7))),
    ),
    "002485": (
        ((-24, 8.25), tuple(range(-20, 6, 5))),
        ((-67, 133), tuple(range(-50, 126, 25))),
        ((-.30, 1.62), tuple(i / 4 for i in range(-1, 7))),
    ),
    "600185": (
        ((-37.5, 8.8), tuple(range(-30, 1, 10))),
        ((-72, 58), tuple(range(-60, 41, 20))),
        ((-.64, 4.38), tuple(range(5))),
    ),
}

def financial_trajectory(number, code, case_description, anchor_year, first_year, *, half_year_ticks=False):
    rows = sorted((r for r in read_rows("annual_case_financial_trajectory.csv") if r["code"] == code),
                  key=lambda row: int(row["year"]))
    years = [int(row["year"]) for row in rows]
    assert years == list(range(first_year, 2024)) and anchor_year in years
    title = f"{code} {case_description} | Anchor Year {anchor_year}"
    fig, axes = plt.subplots(1, 3, figsize=(174 / 25.4, 74 / 25.4))
    fig.subplots_adjust(left=.071, right=.988, top=.742, bottom=.14, wspace=.29)
    color = (ACCENT, "#688E83", "#987762")
    markers = ("o", "s", "^")
    styles = ("solid", (0, (4, 2)), (0, (1.28, 1.30)))
    for ax, (label, fields, series), (bounds, ticks) in zip(axes, TRAJECTORIES, TRAJECTORY_AXES[code]):
        ax.set_title(label, loc="left", pad=34, weight="semibold", size=7.65)
        ax.set_xlim(first_year - .27, years[-1] + .27)
        ax.set_ylim(bounds)
        if half_year_ticks:
            x_ticks = np.arange(first_year, years[-1] + .25, .5)
            ax.set_xticks(x_ticks, labels=[f"{tick:.1f}" for tick in x_ticks],
                          rotation=42, ha="right", rotation_mode="anchor")
        else:
            ax.set_xticks(years, labels=[str(year) for year in years])
        ax.set_yticks(ticks)
        style_axes(ax)
        ax.grid(axis="x", color=GRID, linewidth=.46, zorder=0)
        ax.tick_params(axis="x", labelsize=6.2 if half_year_ticks else 6.4)
        ax.axvline(anchor_year, color=AXIS, linewidth=.8, linestyle=(0, (3, 2)), zorder=2)
        for field, name, c, marker, linestyle in zip(fields, series, color, markers, styles):
            ax.plot(years, [float(row[field]) for row in rows], color=c, label=name,
                    marker=marker, markersize=3.5, markeredgecolor="white", markeredgewidth=.45,
                    linestyle=linestyle, linewidth=1.18, zorder=3)
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.019), fontsize=6.9,
                  handlelength=1.75, handletextpad=.45, borderaxespad=.05,
                  frameon=False)
    save(fig, f"Figure_{number:02}_{code}_Financial_Trajectory", title,
         f"{first_year}–2023 financial trajectories in three panels, with the {anchor_year} anchor marked.")



def cases():
    f=pd.read_csv(data_path/'case_features.csv',dtype={'code':str})
    w=pd.read_csv(data_path/'case_windows.csv',dtype={'code':str})
    numbers={12:'002740',13:'300370',14:'000616',18:'002740',20:'300029',22:'002951',24:'002485',26:'600185'}
    def domain(x,width):
        lo=min(0.,min(x)); hi=max(0.,max(x)); span=hi-lo
        mn=lo-span*(width if lo<0 else .018)
        mx=hi+span*width
        tt=MaxNLocator(nbins=6,steps=[1,2,2.5,5,10]).tick_values(mn,mx)
        ticks=[v for v in tt if mn<=v<=mx]
        return (mn,mx),ticks
    for n,k in numbers.items():
        sub=f[f.code==k].iloc[:10]
        row=sub.iloc[0]
        win=w[w.code==k].set_index('window').loc[['Short','Medium','Long']]
        features=[(*r.feature.split('__',1),r.signed_effect)for r in sub.itertuples()]
        a,t=domain(sub.signed_effect,.154)
        c,u=domain(win.signed_effect,.28)
        title=f"{k} ({int(row.anchor_year)}), {row.group}, model score {row.score:.4f}"
        local_shap_plot(f'Figure_{n:02}', title,('Top ten feature contributions','Window contributions'),
                        features,win.signed_effect.to_list(),
                        tuple(round(100*p,1)for p in win.share_of_absolute_window_totals),
                        (a,t,c,u),tick_decimals=(2 if t[1]-t[0]<.0999 else 1,2 if u[1]-u[0]<.0999 else 1))

def draw():
    configure_style()
    for n,axes,frequency in [(2,ANNUAL_AXES,'Annual'),(3,QUARTERLY_AXES,'Quarterly')]:
        frame=pd.read_csv(aux/'comparison.csv',dtype=str)
        frame=frame.loc[frame.frequency==frequency]
        assert len(frame)==6
        comparison([frame[col].tolist()for col in ['PR-AUC','Precision','F1','AlertRate','FP','threshold']],axes,
                   f'Figure_{n:02}',f'{frequency} test performance')
    global_shap()
    scale_shap()
    yearly_domain()
    cases()
    profiles()
    configure_style()
    for n,code,firm,year,first in [(17,'002740','ST Ideal',2022,2018),(19,'300029','ST Tianlong',2022,2018),
               (21,'002951','ST Jinshi',2023,2019),(23,'002485','ST Xuefa',2023,2018),(25,'600185','Gree Real Estate',2023,2018)]:
        financial_trajectory(n,code,firm,year,first)
    print('Created',len(list(OUTPUT_DIR.glob('Fig*.svg'))),'SVG files.')

if __name__=='__main__':
    draw()
