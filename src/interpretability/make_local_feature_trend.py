from pathlib import Path

import matplotlib as mpl
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
BASE = ROOT
LWB_ROOT = ROOT.parents[1]
PANEL_PATH = LWB_ROOT / "data" / "annual" / "processed" / "panel_annual.csv"
CASES_PATH = BASE / "results" / "annual_shap_selected_cases.csv"
FEATURES_PATH = BASE / "results" / "annual_shap_local_case_features.csv"
OUT_PATH = BASE / "figures" / "annual_shap_local_salp_margin_trend.png"

FEATURE = "profit__Salnpm"
FEATURE_CN = "Net Profit Margin"

mpl.rcParams["font.sans-serif"] = ["DejaVu Sans"]
mpl.rcParams["axes.unicode_minus"] = False
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42

case_order = [
    "TP_high_002740_2022",
    "TP_border_002808_2022",
    "FP_high_300370_2022",
    "FP_border_000668_2023",
    "FN_border_000616_2022",
    "FN_low_000989_2023",
]
case_label = {
    "TP_high_002740_2022": "TP High Confidence 002740",
    "TP_border_002808_2022": "TP Borderline 002808",
    "FP_high_300370_2022": "FP High Risk 300370",
    "FP_border_000668_2023": "FP Borderline 000668",
    "FN_border_000616_2022": "FN Borderline 000616",
    "FN_low_000989_2023": "FN Low Score 000989",
}
case_color = {
    "TP_high_002740_2022": "#2ca25f",
    "TP_border_002808_2022": "#66c2a4",
    "FP_high_300370_2022": "#f28e2b",
    "FP_border_000668_2023": "#ffbe7d",
    "FN_border_000616_2022": "#7b6fd0",
    "FN_low_000989_2023": "#b29be8",
}

cases = pd.read_csv(CASES_PATH, dtype={"code": str})
cases["code"] = cases["code"].str.zfill(6)
cases["case_id"] = cases.apply(
    lambda row: f"{row['case_tag']}_{row['code']}_{int(row['anchor_year'])}",
    axis=1,
)
cases = cases.set_index("case_id").reindex(case_order)

panel = pd.read_csv(PANEL_PATH, dtype={"code": str}, usecols=["code", "year", FEATURE])
panel["code"] = panel["code"].str.zfill(6)
local_features = pd.read_csv(FEATURES_PATH)
salnpm_shap = (
    local_features[local_features["feature"].eq(FEATURE)]
    .set_index("case_id")
    .reindex(case_order)["total_signed_shap"]
)

trend_rows = []
for case_id, row in cases.iterrows():
    code = row["code"]
    anchor_year = int(row["anchor_year"])
    window = panel[
        panel["code"].eq(code)
        & panel["year"].between(anchor_year - 4, anchor_year)
    ][["year", FEATURE]].copy()
    window["rel_year"] = window["year"] - anchor_year
    window["case_id"] = case_id
    trend_rows.append(window)
trend = pd.concat(trend_rows, ignore_index=True)

fig = plt.figure(figsize=(8.8, 4.7), dpi=300)
grid = fig.add_gridspec(1, 2, width_ratios=[2.2, 1.0], wspace=0.35)

ax = fig.add_subplot(grid[0, 0])
for case_id in case_order:
    g = trend[trend["case_id"].eq(case_id)].sort_values("rel_year")
    ax.plot(
        g["rel_year"],
        g[FEATURE],
        marker="o",
        linewidth=1.8,
        markersize=4.5,
        color=case_color[case_id],
        label=case_label[case_id],
    )
ax.axhline(0, color="#555555", linestyle="--", linewidth=0.9)
ax.axvline(0, color="#888888", linestyle=":", linewidth=0.9)
ax.set_xticks([-4, -3, -2, -1, 0])
ax.set_xticklabels(["t-4", "t-3", "t-2", "t-1", "t"])
ax.set_ylabel(f"{FEATURE_CN} (%)")
ax.set_xlabel("Years Relative to Anchor")
ax.set_title("(a) Five-Year Net Profit Margin by Case", fontsize=10, pad=8)
ax.grid(True, color="#e6e6e6", linewidth=0.7)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="lower left", fontsize=7.3, ncol=2, frameon=False, borderaxespad=0.2)

ax2 = fig.add_subplot(grid[0, 1])
y = np.arange(len(case_order))
values = salnpm_shap.values.astype(float)
bar_colors = [case_color[case_id] for case_id in case_order]
ax2.barh(y, values, color=bar_colors, edgecolor="#444444", linewidth=0.4, height=0.62)
ax2.axvline(0, color="#555555", linewidth=0.8)
for y_pos, value in zip(y, values):
    xpos = value + 0.025 if value >= 0 else value - 0.025
    ha = "left" if value >= 0 else "right"
    ax2.text(xpos, y_pos, f"{value:.2f}", va="center", ha=ha, fontsize=7.6)
ax2.set_yticks(y)
ax2.set_yticklabels([case_label[item].replace(" ", "\n") for item in case_order], fontsize=7.3)
ax2.invert_yaxis()
ax2.set_xlabel("Signed SHAP")
ax2.set_title(f"(b) {FEATURE_CN} Local Contribution", fontsize=10, pad=8)
ax2.grid(axis="x", color="#e6e6e6", linewidth=0.7)
ax2.spines[["top", "right"]].set_visible(False)
ax2.set_xlim(min(values.min() - 0.1, -0.15), max(values.max() + 0.1, 0.75))

fig.subplots_adjust(left=0.08, right=0.98, top=0.88, bottom=0.18)
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT_PATH, bbox_inches="tight", dpi=300)
print(OUT_PATH)
