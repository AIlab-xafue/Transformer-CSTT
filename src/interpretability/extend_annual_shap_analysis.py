import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import Transformer_135y_base as base

FIGURE_ROOT = Path(__file__).resolve().parents[2]
if str(FIGURE_ROOT) not in sys.path:
    sys.path.insert(0, str(FIGURE_ROOT))

from paper_figure_style import (
    DOMAIN_COLORS,
    EDGE_COLOR,
    NEGATIVE_COLOR,
    POSITIVE_COLOR,
    SCALE_COLORS,
    annotate_barh,
    apply_paper_style,
    polish_axis,
    plot_signed_lollipop,
    signed_colors,
    soften_colorbar,
)

try:
    import shap
except ModuleNotFoundError:
    shap = None


ROOT = Path(__file__).resolve().parent
RESULT_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
apply_paper_style()

DATA_PROC = Path(__file__).resolve().parents[2] / "data" / "annual" / "processed"
CKPT_PATH = RESULT_DIR / "cstt_semdecomp_coral05_search_s04_best.pt"
SHAP_NPZ = RESULT_DIR / "annual_shap_values_subset.npz"
SHAP_SUBSET_CSV = RESULT_DIR / "annual_shap_explained_subset.csv"
TEST_PRED_CSV = RESULT_DIR / "annual_shap_test_predictions.csv"
SHAP_GLOBAL_CSV = RESULT_DIR / "annual_shap_global_feature_importance.csv"
SHAP_REVIEW_JSON = RESULT_DIR / "annual_shap_review.json"

GROUP_ORDER = ["TP", "FP", "FN", "TN"]
SCALE_ORDER = ["Short", "Mid", "Long"]


class ModelLogitWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, xs, xm, xl):
        logits, _, _, _ = self.model(xs, xm, xl)
        return logits.unsqueeze(-1)


def load_base_model():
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


def load_standardized_arrays():
    npz = np.load(base.NPZ_PATH, allow_pickle=True)
    meta = pd.read_csv(base.META_CSV, dtype={"code": str})
    feature_cols = [str(x) for x in npz["feature_cols"].tolist()]
    Xs, Xm, Xl, y = npz["Xs"], npz["Xm"], npz["Xl"], npz["y"]
    anchor = meta["anchor_year"].to_numpy()
    tr = np.where(anchor <= base.TRAIN_MAX_YEAR)[0]
    te = np.where(anchor >= base.TEST_MIN_YEAR)[0]

    Xs_tr, Xs_te = Xs[tr], Xs[te]
    Xm_tr, Xm_te = Xm[tr], Xm[te]
    Xl_tr, Xl_te = Xl[tr], Xl[te]

    Xs_tr, _, Xs_te = base.standardize_train_only(Xs_tr, Xs_tr[:1], Xs_te)
    Xm_tr, _, Xm_te = base.standardize_train_only(Xm_tr, Xm_tr[:1], Xm_te)
    Xl_tr, _, Xl_te = base.standardize_train_only(Xl_tr, Xl_tr[:1], Xl_te)
    meta_te = meta.iloc[te].reset_index(drop=True).copy()
    meta_te["code"] = meta_te["code"].astype(str).str.zfill(6)

    return {
        "Xs_tr": Xs_tr,
        "Xm_tr": Xm_tr,
        "Xl_tr": Xl_tr,
        "Xs_te": Xs_te,
        "Xm_te": Xm_te,
        "Xl_te": Xl_te,
        "meta_te": meta_te,
        "feature_cols": feature_cols,
    }


def load_shap_subset():
    shap_npz = np.load(SHAP_NPZ, allow_pickle=True)
    df_exp = pd.read_csv(SHAP_SUBSET_CSV, dtype={"code": str})
    df_all = pd.read_csv(TEST_PRED_CSV, dtype={"code": str})
    df_global = pd.read_csv(SHAP_GLOBAL_CSV)
    with SHAP_REVIEW_JSON.open("r", encoding="utf-8") as f:
        shap_review = json.load(f)

    sv_xs = shap_npz["sv_xs"]
    sv_xm = shap_npz["sv_xm"]
    sv_xl = shap_npz["sv_xl"]
    bg_idx = shap_npz["bg_idx"]

    return df_exp, df_all, df_global, shap_review, sv_xs, sv_xm, sv_xl, bg_idx


def domain_name(feature: str) -> str:
    return feature.split("__", 1)[0]


def shorten_feature_name(name: str) -> str:
    return name.replace("__", "\n")


def domain_importance(df_global: pd.DataFrame) -> pd.DataFrame:
    out = df_global.copy()
    out["domain"] = out["feature"].map(domain_name)
    res = out.groupby("domain", as_index=False)["total_mean_abs_shap"].sum().sort_values("total_mean_abs_shap", ascending=False)
    return res.reset_index(drop=True)


def yearly_scale_importance(df_exp: pd.DataFrame, sv_xs, sv_xm, sv_xl) -> pd.DataFrame:
    rows = []
    abs_xs = np.abs(sv_xs).sum(axis=(1, 2))
    abs_xm = np.abs(sv_xm).sum(axis=(1, 2))
    abs_xl = np.abs(sv_xl).sum(axis=(1, 2))
    for year in sorted(df_exp["anchor_year"].unique()):
        idx = np.where(df_exp["anchor_year"].to_numpy() == year)[0]
        rows.extend(
            [
                {"anchor_year": year, "scale": "Short", "mean_total_abs_shap": float(abs_xs[idx].mean())},
                {"anchor_year": year, "scale": "Mid", "mean_total_abs_shap": float(abs_xm[idx].mean())},
                {"anchor_year": year, "scale": "Long", "mean_total_abs_shap": float(abs_xl[idx].mean())},
            ]
        )
    return pd.DataFrame(rows)


def yearly_domain_importance(df_exp: pd.DataFrame, sv_xs, sv_xm, sv_xl, feature_cols) -> pd.DataFrame:
    total = np.abs(sv_xs).sum(axis=1) + np.abs(sv_xm).sum(axis=1) + np.abs(sv_xl).sum(axis=1)
    feat_df = pd.DataFrame(total, columns=feature_cols)
    feat_df["anchor_year"] = df_exp["anchor_year"].to_numpy()

    rows = []
    domains = sorted({domain_name(f) for f in feature_cols})
    domain_cols = {d: [f for f in feature_cols if domain_name(f) == d] for d in domains}
    for year in sorted(df_exp["anchor_year"].unique()):
        sub = feat_df[feat_df["anchor_year"] == year]
        for d, cols in domain_cols.items():
            rows.append({"anchor_year": year, "domain": d, "mean_total_abs_shap": float(sub[cols].to_numpy().sum(axis=1).mean())})
    return pd.DataFrame(rows)


def yearly_feature_heatmap(df_exp: pd.DataFrame, sv_xs, sv_xm, sv_xl, feature_cols, top_features) -> pd.DataFrame:
    total = np.abs(sv_xs).sum(axis=1) + np.abs(sv_xm).sum(axis=1) + np.abs(sv_xl).sum(axis=1)
    feat_df = pd.DataFrame(total, columns=feature_cols)
    feat_df["anchor_year"] = df_exp["anchor_year"].to_numpy()
    rows = []
    for year in sorted(df_exp["anchor_year"].unique()):
        sub = feat_df[feat_df["anchor_year"] == year]
        for feat in top_features["feature"]:
            rows.append({"anchor_year": year, "feature": feat, "mean_total_abs_shap": float(sub[feat].mean())})
    return pd.DataFrame(rows)


def select_local_cases(df_all: pd.DataFrame, threshold: float) -> pd.DataFrame:
    cases = []
    tp = df_all[df_all["group"] == "TP"].sort_values("y_prob", ascending=False)
    fp = df_all[df_all["group"] == "FP"].sort_values("y_prob", ascending=False)
    fn = df_all[df_all["group"] == "FN"].sort_values("y_prob", ascending=False)

    if len(tp) > 0:
        cases.append(("TP_high", tp.iloc[0]))
        cases.append(("TP_border", tp.sort_values("y_prob", ascending=True).iloc[0]))
    if len(fp) > 0:
        cases.append(("FP_high", fp.iloc[0]))
        cases.append(("FP_border", fp.sort_values("y_prob", ascending=True).iloc[0]))
    if len(fn) > 0:
        cases.append(("FN_border", fn.iloc[0]))
        cases.append(("FN_low", fn.sort_values("y_prob", ascending=True).iloc[0]))

    rows = []
    for tag, row in cases:
        rows.append(
            {
                "case_tag": tag,
                "row_idx": int(row.name),
                "code": row["code"],
                "anchor_year": int(row["anchor_year"]),
                "y_true": int(row["y_true"]),
                "y_prob": float(row["y_prob"]),
                "y_pred": int(row["y_pred"]),
                "group": row["group"],
                "threshold": float(threshold),
            }
        )
    return pd.DataFrame(rows)


def local_shap_for_cases(model, data_arrays, bg_idx, case_df):
    if shap is None:
        raise RuntimeError("The 'shap' package is required to recompute local case SHAP values.")

    wrapped = ModelLogitWrapper(model)
    bg = [
        torch.tensor(data_arrays["Xs_tr"][bg_idx], dtype=torch.float32),
        torch.tensor(data_arrays["Xm_tr"][bg_idx], dtype=torch.float32),
        torch.tensor(data_arrays["Xl_tr"][bg_idx], dtype=torch.float32),
    ]
    explainer = shap.GradientExplainer(wrapped, bg)

    feature_cols = data_arrays["feature_cols"]
    local_rows = []
    for _, case in case_df.iterrows():
        idx = int(case["row_idx"])
        ex = [
            torch.tensor(data_arrays["Xs_te"][idx:idx + 1], dtype=torch.float32),
            torch.tensor(data_arrays["Xm_te"][idx:idx + 1], dtype=torch.float32),
            torch.tensor(data_arrays["Xl_te"][idx:idx + 1], dtype=torch.float32),
        ]
        shap_values = explainer.shap_values(ex)
        sv_xs = np.asarray(shap_values[0])[0, :, :, 0]
        sv_xm = np.asarray(shap_values[1])[0, :, :, 0]
        sv_xl = np.asarray(shap_values[2])[0, :, :, 0]

        total_feat = sv_xs.sum(axis=0) + sv_xm.sum(axis=0) + sv_xl.sum(axis=0)
        short_feat = sv_xs.sum(axis=0)
        mid_feat = sv_xm.sum(axis=0)
        long_feat = sv_xl.sum(axis=0)

        scale_signed = {
            "Short": float(sv_xs.sum()),
            "Mid": float(sv_xm.sum()),
            "Long": float(sv_xl.sum()),
        }

        case_id = f"{case['case_tag']}_{case['code']}_{case['anchor_year']}"
        rows = []
        for feat, total, short, mid, long in zip(feature_cols, total_feat, short_feat, mid_feat, long_feat):
            rows.append(
                {
                    "case_id": case_id,
                    "case_tag": case["case_tag"],
                    "code": case["code"],
                    "anchor_year": int(case["anchor_year"]),
                    "group": case["group"],
                    "feature": feat,
                    "total_signed_shap": float(total),
                    "short_signed_shap": float(short),
                    "mid_signed_shap": float(mid),
                    "long_signed_shap": float(long),
                    "abs_total_signed_shap": float(abs(total)),
                }
            )
        df_case_feat = pd.DataFrame(rows).sort_values("abs_total_signed_shap", ascending=False).reset_index(drop=True)

        save_local_case_figure(case, df_case_feat, scale_signed)

        yield df_case_feat, scale_signed


def save_local_case_figure(case: pd.Series, df_case_feat: pd.DataFrame, scale_signed: dict[str, float]) -> None:
    case_id = f"{case['case_tag']}_{case['code']}_{int(case['anchor_year'])}"
    fig = plt.figure(figsize=(12.8, 5.15), dpi=180, facecolor="white")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.95, 1.0], wspace=0.25)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]

    top = df_case_feat.sort_values("abs_total_signed_shap", ascending=False).head(10).iloc[::-1]
    colors = signed_colors(top["total_signed_shap"], positive=POSITIVE_COLOR, negative=NEGATIVE_COLOR)
    ax = axes[0]
    bars = ax.barh(top["feature"].map(shorten_feature_name), top["total_signed_shap"], color=colors, edgecolor=EDGE_COLOR, linewidth=0.3)
    ax.axvline(0, color="#30343A", linewidth=0.75)
    ax.set_title(f"{case['case_tag']} Top Feature Contributions", fontweight="semibold")
    ax.set_xlabel("Signed SHAP on logit")
    polish_axis(ax, "x", labelsize=8.2)
    annotate_barh(ax, bars, top["total_signed_shap"], fmt="{:.3f}", offset_frac=0.01, fontsize=7.5)

    ax = axes[1]
    scale_df = pd.DataFrame({"scale": list(scale_signed.keys()), "value": list(scale_signed.values())})
    plot_signed_lollipop(
        ax,
        scale_df["scale"],
        scale_df["value"],
        title=f"{case['case_tag']} Scale Contributions",
        fontsize=8,
    )

    fig.suptitle(
        f"{case['group']} case | code={case['code']} | year={int(case['anchor_year'])} | prob={case['y_prob']:.4f}",
        fontsize=12,
        fontweight="semibold",
    )
    fig.subplots_adjust(left=0.105, right=0.985, top=0.82, bottom=0.14, wspace=0.24)
    fig.savefig(FIG_DIR / f"annual_shap_case_{case_id}.png", bbox_inches="tight")
    plt.close(fig)


def make_domain_figure(df_domain: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=180, facecolor="white")
    dfp = df_domain.iloc[::-1]
    bars = ax.barh(dfp["domain"], dfp["total_mean_abs_shap"], color=DOMAIN_COLORS[: len(dfp)], edgecolor=EDGE_COLOR, linewidth=0.3)
    ax.set_title("Annual SHAP Importance by Financial Domain", fontweight="semibold")
    ax.set_xlabel("Sum of mean |SHAP|")
    polish_axis(ax, "x")
    annotate_barh(ax, bars, dfp["total_mean_abs_shap"], fmt="{:.4f}", offset_frac=0.01, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "annual_shap_domain_importance.png", bbox_inches="tight")
    plt.close(fig)


def make_yearly_scale_figure(df_year_scale: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=180, facecolor="white")
    pivot = df_year_scale.pivot(index="anchor_year", columns="scale", values="mean_total_abs_shap")
    for scale in SCALE_ORDER:
        ax.plot(pivot.index.astype(str), pivot[scale], marker="o", linewidth=1.35, label=scale, color=SCALE_COLORS[scale], markeredgecolor="white", markeredgewidth=0.5)
    ax.set_title("Annual SHAP Scale Importance by Test Year", fontweight="semibold")
    ax.set_ylabel("Mean total |SHAP|")
    polish_axis(ax, "y")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "annual_shap_yearly_scale_importance.png", bbox_inches="tight")
    plt.close(fig)


def make_yearly_domain_figure(df_year_domain: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(10, 5.4), dpi=180, facecolor="white")
    pivot = df_year_domain.pivot(index="domain", columns="anchor_year", values="mean_total_abs_shap")
    years = list(pivot.columns)
    x = np.arange(len(pivot.index))
    width = 0.35 if len(years) == 2 else 0.22
    palette = ["#4477AA", "#CCBB44", "#66CCEE"]
    for i, year in enumerate(years):
        ax.bar(x + (i - (len(years)-1)/2) * width, pivot[year], width=width, label=str(year), color=palette[i], edgecolor=EDGE_COLOR, linewidth=0.3)
    ax.set_xticks(x)
    ax.set_xticklabels(pivot.index, rotation=20)
    ax.set_ylabel("Mean total |SHAP|")
    ax.set_title("Annual SHAP Domain Importance by Test Year", fontweight="semibold")
    polish_axis(ax, "y")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "annual_shap_yearly_domain_importance.png", bbox_inches="tight")
    plt.close(fig)


def make_year_feature_heatmap(df_year_feat: pd.DataFrame, top_features: list):
    pivot = df_year_feat.pivot(index="feature", columns="anchor_year", values="mean_total_abs_shap").reindex(top_features)
    fig, ax = plt.subplots(figsize=(8, 6.8), dpi=180, facecolor="white")
    im = ax.imshow(pivot.to_numpy(), aspect="auto", cmap="YlGnBu")
    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_xticklabels([str(x) for x in pivot.columns])
    ax.set_yticks(np.arange(len(top_features)))
    ax.set_yticklabels([shorten_feature_name(f) for f in top_features])
    ax.set_title("Top SHAP Features by Test Year", fontweight="semibold")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Mean total |SHAP|")
    soften_colorbar(cbar)
    polish_axis(ax, None, labelsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "annual_shap_yearly_feature_heatmap.png", bbox_inches="tight")
    plt.close(fig)


def write_extension_summary(df_domain, df_year_scale, case_df, df_local_all):
    lines = []
    lines.append("# Annual SHAP Extension Summary")
    lines.append("")
    lines.append("## Domain-level findings")
    for _, row in df_domain.iterrows():
        lines.append(f"- `{row['domain']}`: `{row['total_mean_abs_shap']:.6f}`")

    lines.append("")
    lines.append("## Year-level scale findings")
    for year in sorted(df_year_scale["anchor_year"].unique()):
        sub = df_year_scale[df_year_scale["anchor_year"] == year].set_index("scale")
        lines.append(
            f"- `{year}`: Short `{sub.loc['Short', 'mean_total_abs_shap']:.4f}`, "
            f"Mid `{sub.loc['Mid', 'mean_total_abs_shap']:.4f}`, "
            f"Long `{sub.loc['Long', 'mean_total_abs_shap']:.4f}`"
        )

    lines.append("")
    lines.append("## Local case takeaways")
    for _, case in case_df.iterrows():
        case_id = f"{case['case_tag']}_{case['code']}_{case['anchor_year']}"
        top_feat = (
            df_local_all[df_local_all["case_id"] == case_id]
            .sort_values("abs_total_signed_shap", ascending=False)
            .iloc[0]
        )
        lines.append(
            f"- `{case_id}` ({case['group']}, prob={case['y_prob']:.4f}): "
            f"top local feature = `{top_feat['feature']}` "
            f"with signed SHAP `{top_feat['total_signed_shap']:.6f}`"
        )

    (RESULT_DIR / "annual_shap_extension_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    data = load_standardized_arrays()
    df_exp, df_all, df_global, shap_review, sv_xs, sv_xm, sv_xl, bg_idx = load_shap_subset()
    threshold = float(shap_review["official_threshold"])

    df_domain = domain_importance(df_global)
    df_domain.to_csv(RESULT_DIR / "annual_shap_domain_importance.csv", index=False, encoding="utf-8-sig")
    make_domain_figure(df_domain)

    df_year_scale = yearly_scale_importance(df_exp, sv_xs, sv_xm, sv_xl)
    df_year_scale.to_csv(RESULT_DIR / "annual_shap_yearly_scale_importance.csv", index=False, encoding="utf-8-sig")
    make_yearly_scale_figure(df_year_scale)

    df_year_domain = yearly_domain_importance(df_exp, sv_xs, sv_xm, sv_xl, data["feature_cols"])
    df_year_domain.to_csv(RESULT_DIR / "annual_shap_yearly_domain_importance.csv", index=False, encoding="utf-8-sig")
    make_yearly_domain_figure(df_year_domain)

    top_features = df_global.head(12)
    df_year_feat = yearly_feature_heatmap(df_exp, sv_xs, sv_xm, sv_xl, data["feature_cols"], top_features)
    df_year_feat.to_csv(RESULT_DIR / "annual_shap_yearly_feature_importance.csv", index=False, encoding="utf-8-sig")
    make_year_feature_heatmap(df_year_feat, top_features["feature"].tolist())

    case_df = select_local_cases(df_all, threshold)
    case_df.to_csv(RESULT_DIR / "annual_shap_selected_cases.csv", index=False, encoding="utf-8-sig")

    if shap is None:
        df_local_all = pd.read_csv(RESULT_DIR / "annual_shap_local_case_features.csv", dtype={"code": str})
        df_local_scales = pd.read_csv(RESULT_DIR / "annual_shap_local_case_scales.csv", dtype={"code": str})
        for _, case in case_df.iterrows():
            case_id = f"{case['case_tag']}_{case['code']}_{int(case['anchor_year'])}"
            df_case_feat = df_local_all[df_local_all["case_id"] == case_id].copy()
            scale_signed = (
                df_local_scales[df_local_scales["case_id"] == case_id]
                .set_index("scale")["signed_shap"]
                .to_dict()
            )
            save_local_case_figure(case, df_case_feat, scale_signed)
    else:
        model = load_base_model()
        local_parts = []
        local_scale_rows = []
        for df_case_feat, scale_signed in local_shap_for_cases(model, data, bg_idx, case_df):
            local_parts.append(df_case_feat)
            case_id = df_case_feat["case_id"].iloc[0]
            meta = df_case_feat.iloc[0][["case_tag", "code", "anchor_year", "group"]].to_dict()
            for scale, value in scale_signed.items():
                local_scale_rows.append({"case_id": case_id, **meta, "scale": scale, "signed_shap": value})

        df_local_all = pd.concat(local_parts, ignore_index=True)
        df_local_all.to_csv(RESULT_DIR / "annual_shap_local_case_features.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(local_scale_rows).to_csv(RESULT_DIR / "annual_shap_local_case_scales.csv", index=False, encoding="utf-8-sig")

    write_extension_summary(df_domain, df_year_scale, case_df, df_local_all)


if __name__ == "__main__":
    main()
