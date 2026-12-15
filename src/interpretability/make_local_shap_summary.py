from pathlib import Path

import matplotlib as mpl
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
BASE = ROOT
FEATURES_PATH = BASE / "results" / "annual_shap_local_case_features.csv"
SCALES_PATH = BASE / "results" / "annual_shap_local_case_scales.csv"
CASES_PATH = BASE / "results" / "annual_shap_selected_cases.csv"
YEARLY_DOMAIN_PATH = BASE / "results" / "annual_shap_yearly_domain_importance.csv"
YEARLY_SCALE_PATH = BASE / "results" / "annual_shap_yearly_scale_importance.csv"
OUT_PATH = BASE / "figures" / "annual_shap_stability_local_summary.png"

mpl.rcParams["font.sans-serif"] = ["DejaVu Sans"]
mpl.rcParams["axes.unicode_minus"] = False
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42

features = pd.read_csv(FEATURES_PATH)
scales = pd.read_csv(SCALES_PATH)
cases = pd.read_csv(CASES_PATH, dtype={"code": str})
yearly_domain = pd.read_csv(YEARLY_DOMAIN_PATH)
yearly_scale = pd.read_csv(YEARLY_SCALE_PATH)

case_order = [
    "TP_high_002740_2022",
    "TP_border_002808_2022",
    "FP_high_300370_2022",
    "FP_border_000668_2023",
    "FN_border_000616_2022",
    "FN_low_000989_2023",
]
case_name = {
    "TP_high_002740_2022": "TP High Confidence\n002740-2022",
    "TP_border_002808_2022": "TP Borderline\n002808-2022",
    "FP_high_300370_2022": "FP High Risk\n300370-2022",
    "FP_border_000668_2023": "FP Borderline\n000668-2023",
    "FN_border_000616_2022": "FN Borderline\n000616-2022",
    "FN_low_000989_2023": "FN Low Score\n000989-2023",
}
case_color = {
    "TP_high_002740_2022": "#2ca25f",
    "TP_border_002808_2022": "#66c2a4",
    "FP_high_300370_2022": "#f28e2b",
    "FP_border_000668_2023": "#ffbe7d",
    "FN_border_000616_2022": "#7b6fd0",
    "FN_low_000989_2023": "#b29be8",
}

domain_map = {
    "profit": "Profitability",
    "per_share": "Per-Share Metrics",
    "growth": "Growth",
    "solvency": "Solvency",
    "cashflow": "Cash Flow Quality",
    "operation": "Operating Efficiency",
}
domain_order = ["profit", "per_share", "growth", "solvency", "cashflow", "operation"]
domain_labels = [domain_map[col] for col in domain_order]
features["domain"] = features["feature"].str.split("__").str[0]
domain = (
    features.groupby(["case_id", "domain"])["total_signed_shap"]
    .sum()
    .unstack(fill_value=0.0)
    .reindex(index=case_order, columns=domain_order)
    .fillna(0.0)
)
domain.columns = domain_labels

yearly_domain_mat = (
    yearly_domain.pivot(index="anchor_year", columns="domain", values="mean_total_abs_shap")
    .reindex(index=[2022, 2023], columns=domain_order)
    .fillna(0.0)
)
yearly_domain_mat.columns = domain_labels

scale_order = ["Short", "Mid", "Long"]
scale_label = {"Short": "Short", "Mid": "Mid", "Long": "Long"}
scale_mat = (
    scales.pivot(index="case_id", columns="scale", values="signed_shap")
    .reindex(index=case_order, columns=scale_order)
    .fillna(0.0)
)
scale_mat.columns = [scale_label[col] for col in scale_mat.columns]

yearly_scale_mat = (
    yearly_scale.pivot(index="anchor_year", columns="scale", values="mean_total_abs_shap")
    .reindex(index=[2022, 2023], columns=scale_order)
    .fillna(0.0)
)
yearly_scale_mat.columns = [scale_label[col] for col in scale_order]

cases["case_id"] = cases.apply(
    lambda row: f"{row['case_tag']}_{str(row['code']).zfill(6)}_{int(row['anchor_year'])}",
    axis=1,
)
prob = cases.set_index("case_id").reindex(case_order)["y_prob"].astype(float)
threshold = float(cases["threshold"].astype(float).iloc[0])

fig = plt.figure(figsize=(8.8, 6.0), dpi=300)
grid = fig.add_gridspec(
    2,
    3,
    width_ratios=[1.15, 1.9, 1.0],
    height_ratios=[0.72, 2.5],
    wspace=0.36,
    hspace=0.38,
)
rows = np.arange(len(case_order))
labels = [case_name[item] for item in case_order]

ax_top1 = fig.add_subplot(grid[0, 0:2])
abs_vmax = max(float(yearly_domain_mat.values.max()), float(yearly_scale_mat.values.max()))
im_abs = ax_top1.imshow(yearly_domain_mat.values, cmap="YlGnBu", vmin=0, vmax=abs_vmax, aspect="auto")
ax_top1.set_xticks(np.arange(yearly_domain_mat.shape[1]))
ax_top1.set_xticklabels(yearly_domain_mat.columns, fontsize=8)
ax_top1.set_yticks(np.arange(yearly_domain_mat.shape[0]))
ax_top1.set_yticklabels(yearly_domain_mat.index.astype(str), fontsize=8)
ax_top1.set_title("(a) Feature Domain Importance in 2022 and 2023", fontsize=9.5, pad=7)
for i in range(yearly_domain_mat.shape[0]):
    for j in range(yearly_domain_mat.shape[1]):
        value = yearly_domain_mat.values[i, j]
        color = "white" if value > abs_vmax * 0.52 else "#222222"
        ax_top1.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=7.2, color=color)
ax_top1.set_xticks(np.arange(-0.5, yearly_domain_mat.shape[1], 1), minor=True)
ax_top1.set_yticks(np.arange(-0.5, yearly_domain_mat.shape[0], 1), minor=True)
ax_top1.grid(which="minor", color="white", linewidth=1.0)
ax_top1.tick_params(which="minor", bottom=False, left=False)
for spine in ax_top1.spines.values():
    spine.set_visible(False)

ax_top2 = fig.add_subplot(grid[0, 2])
ax_top2.imshow(yearly_scale_mat.values, cmap="YlGnBu", vmin=0, vmax=abs_vmax, aspect="auto")
ax_top2.set_xticks(np.arange(yearly_scale_mat.shape[1]))
ax_top2.set_xticklabels(yearly_scale_mat.columns, fontsize=8)
ax_top2.set_yticks(np.arange(yearly_scale_mat.shape[0]))
ax_top2.set_yticklabels([])
ax_top2.set_title("(b) Scale Importance by Year", fontsize=9.5, pad=7)
for i in range(yearly_scale_mat.shape[0]):
    for j in range(yearly_scale_mat.shape[1]):
        value = yearly_scale_mat.values[i, j]
        color = "white" if value > abs_vmax * 0.52 else "#222222"
        ax_top2.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=7.2, color=color)
ax_top2.set_xticks(np.arange(-0.5, yearly_scale_mat.shape[1], 1), minor=True)
ax_top2.set_yticks(np.arange(-0.5, yearly_scale_mat.shape[0], 1), minor=True)
ax_top2.grid(which="minor", color="white", linewidth=1.0)
ax_top2.tick_params(which="minor", bottom=False, left=False)
for spine in ax_top2.spines.values():
    spine.set_visible(False)

ax0 = fig.add_subplot(grid[1, 0])
ax0.barh(
    rows,
    prob.values,
    color=[case_color[item] for item in case_order],
    edgecolor="#444444",
    linewidth=0.4,
    height=0.62,
)
ax0.axvline(threshold, color="#b22222", linestyle="--", linewidth=1.1)
ax0.text(threshold + 0.015, -0.55, "Threshold 0.80", color="#8b1a1a", fontsize=8, va="center")
for y_pos, value in zip(rows, prob.values):
    ax0.text(min(value + 0.025, 0.98), y_pos, f"{value:.3f}", va="center", fontsize=8)
ax0.set_xlim(0, 1.03)
ax0.set_yticks(rows)
ax0.set_yticklabels(labels, fontsize=8)
ax0.invert_yaxis()
ax0.set_xlabel("Predicted Distress Probability", fontsize=9)
ax0.set_title("(c) Predictions for Representative Cases", fontsize=9.5, pad=7)
ax0.grid(axis="x", color="#e6e6e6", linewidth=0.7)
ax0.spines[["top", "right"]].set_visible(False)

ax1 = fig.add_subplot(grid[1, 1])
vmax = np.nanmax(np.abs(domain.values))
im1 = ax1.imshow(domain.values, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
ax1.set_xticks(np.arange(domain.shape[1]))
ax1.set_xticklabels(domain.columns, rotation=35, ha="right", fontsize=8)
ax1.set_yticks(rows)
ax1.set_yticklabels([])
ax1.set_title("(d) Local SHAP by Financial Domain", fontsize=9.5, pad=7)
for i in range(domain.shape[0]):
    for j in range(domain.shape[1]):
        value = domain.values[i, j]
        color = "white" if abs(value) > vmax * 0.45 else "#222222"
        ax1.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=7.2, color=color)
ax1.set_xticks(np.arange(-0.5, domain.shape[1], 1), minor=True)
ax1.set_yticks(np.arange(-0.5, domain.shape[0], 1), minor=True)
ax1.grid(which="minor", color="white", linestyle="-", linewidth=1.0)
ax1.tick_params(which="minor", bottom=False, left=False)
for spine in ax1.spines.values():
    spine.set_visible(False)

ax2 = fig.add_subplot(grid[1, 2])
vmax2 = np.nanmax(np.abs(scale_mat.values))
im2 = ax2.imshow(scale_mat.values, cmap="PuOr_r", vmin=-vmax2, vmax=vmax2, aspect="auto")
ax2.set_xticks(np.arange(scale_mat.shape[1]))
ax2.set_xticklabels(scale_mat.columns, fontsize=8)
ax2.set_yticks(rows)
ax2.set_yticklabels([])
ax2.set_title("(e) Local SHAP by Time Scale", fontsize=9.5, pad=7)
for i in range(scale_mat.shape[0]):
    for j in range(scale_mat.shape[1]):
        value = scale_mat.values[i, j]
        color = "white" if abs(value) > vmax2 * 0.45 else "#222222"
        ax2.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=7.2, color=color)
ax2.set_xticks(np.arange(-0.5, scale_mat.shape[1], 1), minor=True)
ax2.set_yticks(np.arange(-0.5, scale_mat.shape[0], 1), minor=True)
ax2.grid(which="minor", color="white", linestyle="-", linewidth=1.0)
ax2.tick_params(which="minor", bottom=False, left=False)
for spine in ax2.spines.values():
    spine.set_visible(False)

cbar_ax = fig.add_axes([0.37, 0.055, 0.34, 0.016])
cbar = fig.colorbar(im1, cax=cbar_ax, orientation="horizontal")
cbar.ax.tick_params(labelsize=7)
cbar.set_label("Signed SHAP: positive increases risk, negative decreases risk", fontsize=8, labelpad=2)
fig.subplots_adjust(top=0.95, bottom=0.15, left=0.13, right=0.98)
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT_PATH, bbox_inches="tight", dpi=300)
print(OUT_PATH)
