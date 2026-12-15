import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import torch

import Transformer_135y_base as base

FIGURE_ROOT = Path(__file__).resolve().parents[2]
if str(FIGURE_ROOT) not in sys.path:
    sys.path.insert(0, str(FIGURE_ROOT))

from paper_figure_style import (
    EDGE_COLOR,
    DOMAIN_COLORS,
    GROUP_COLORS,
    NEGATIVE_COLOR,
    POSITIVE_COLOR,
    SCALE_COLORS,
    annotate_barh,
    annotate_bars,
    apply_paper_style,
    polish_axis,
    polish_twin_axis,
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
METRICS_PATH = RESULT_DIR / "cstt_semdecomp_coral05_search_s04_metrics.json"

SEED = 42
BG_PER_CLASS = 32
NEG_EXPLAIN_SAMPLES = 220

GROUP_ORDER = ["TP", "FP", "FN", "TN"]
SCALE_ORDER = ["Short", "Mid", "Long"]


class ModelLogitWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, xs, xm, xl):
        logits, _, _, _ = self.model(xs, xm, xl)
        return logits.unsqueeze(-1)


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)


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


def load_splits():
    meta = pd.read_csv(base.META_CSV, dtype={"code": str})
    npz = np.load(base.NPZ_PATH, allow_pickle=True)
    Xs, Xm, Xl, y = npz["Xs"], npz["Xm"], npz["Xl"], npz["y"]
    feature_cols = [str(x) for x in npz["feature_cols"].tolist()]
    years = meta["anchor_year"].values.astype(int)
    anchor = meta["anchor_year"].to_numpy()

    tr = np.where(anchor <= base.TRAIN_MAX_YEAR)[0]
    te = np.where(anchor >= base.TEST_MIN_YEAR)[0]

    Xs_tr, Xs_te = Xs[tr], Xs[te]
    Xm_tr, Xm_te = Xm[tr], Xm[te]
    Xl_tr, Xl_te = Xl[tr], Xl[te]
    y_tr, y_te = y[tr], y[te]
    yr_te = years[te]
    meta_te = meta.iloc[te].reset_index(drop=True).copy()
    meta_te["code"] = meta_te["code"].astype(str).str.zfill(6)

    Xs_tr, _, Xs_te = base.standardize_train_only(Xs_tr, Xs_tr[:1], Xs_te)
    Xm_tr, _, Xm_te = base.standardize_train_only(Xm_tr, Xm_tr[:1], Xm_te)
    Xl_tr, _, Xl_te = base.standardize_train_only(Xl_tr, Xl_tr[:1], Xl_te)

    return {
        "Xs_tr": Xs_tr,
        "Xm_tr": Xm_tr,
        "Xl_tr": Xl_tr,
        "y_tr": y_tr,
        "Xs_te": Xs_te,
        "Xm_te": Xm_te,
        "Xl_te": Xl_te,
        "y_te": y_te,
        "yr_te": yr_te,
        "meta_te": meta_te,
        "feature_cols": feature_cols,
    }


@torch.no_grad()
def infer_probs(model, Xs, Xm, Xl, batch_size=256):
    probs = []
    for start in range(0, len(Xs), batch_size):
        end = start + batch_size
        xs = torch.tensor(Xs[start:end], dtype=torch.float32, device=base.DEVICE)
        xm = torch.tensor(Xm[start:end], dtype=torch.float32, device=base.DEVICE)
        xl = torch.tensor(Xl[start:end], dtype=torch.float32, device=base.DEVICE)
        logits, _, _, _ = model(xs, xm, xl)
        probs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probs)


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
    return out


def build_background_indices(y_tr: np.ndarray):
    rng = np.random.default_rng(SEED)
    pos_idx = np.where(y_tr == 1)[0]
    neg_idx = np.where(y_tr == 0)[0]
    bg_pos = rng.choice(pos_idx, size=min(BG_PER_CLASS, len(pos_idx)), replace=False)
    bg_neg = rng.choice(neg_idx, size=min(BG_PER_CLASS, len(neg_idx)), replace=False)
    return np.concatenate([bg_pos, bg_neg])


def build_explain_indices(df_te: pd.DataFrame):
    rng = np.random.default_rng(SEED)
    pos_idx = df_te.index[df_te["y_true"] == 1].to_numpy()
    neg_idx = df_te.index[df_te["y_true"] == 0].to_numpy()
    neg_take = rng.choice(neg_idx, size=min(NEG_EXPLAIN_SAMPLES, len(neg_idx)), replace=False)
    exp_idx = np.concatenate([pos_idx, neg_take])
    return np.sort(exp_idx)


def squeeze_shap(arr):
    arr = np.asarray(arr)
    if arr.ndim == 4 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    return arr


def shorten_feature_name(name: str) -> str:
    if "__" in name:
        a, b = name.split("__", 1)
        return f"{a}\n{b}"
    return name


def aggregate_feature_importance(sv_xs, sv_xm, sv_xl, feature_cols):
    abs_xs = np.abs(sv_xs)
    abs_xm = np.abs(sv_xm)
    abs_xl = np.abs(sv_xl)
    total = abs_xs.sum(axis=1) + abs_xm.sum(axis=1) + abs_xl.sum(axis=1)
    short = abs_xs.sum(axis=1)
    mid = abs_xm.sum(axis=1)
    long = abs_xl.sum(axis=1)
    rows = []
    for j, feat in enumerate(feature_cols):
        rows.append(
            {
                "feature": feat,
                "total_mean_abs_shap": float(total[:, j].mean()),
                "short_mean_abs_shap": float(short[:, j].mean()),
                "mid_mean_abs_shap": float(mid[:, j].mean()),
                "long_mean_abs_shap": float(long[:, j].mean()),
            }
        )
    df = pd.DataFrame(rows).sort_values("total_mean_abs_shap", ascending=False).reset_index(drop=True)
    return df


def aggregate_scale_importance(sv_xs, sv_xm, sv_xl):
    abs_xs = np.abs(sv_xs)
    abs_xm = np.abs(sv_xm)
    abs_xl = np.abs(sv_xl)

    rows = []
    for name, arr in [("Short", abs_xs), ("Mid", abs_xm), ("Long", abs_xl)]:
        rows.append(
            {
                "scale": name,
                "mean_total_abs_shap": float(arr.sum(axis=(1, 2)).mean()),
                "mean_cell_abs_shap": float(arr.mean(axis=(1, 2)).mean()),
            }
        )
    return pd.DataFrame(rows)


def aggregate_position_importance(sv_xs, sv_xm, sv_xl):
    rows = []
    scale_defs = [
        ("Short", ["t0"], np.abs(sv_xs)),
        ("Mid", ["t-2", "t-1", "t0"], np.abs(sv_xm)),
        ("Long", ["t-4", "t-3", "t-2", "t-1", "t0"], np.abs(sv_xl)),
    ]
    for scale, labels, arr in scale_defs:
        vals = arr.mean(axis=2)
        for i, label in enumerate(labels):
            rows.append({"scale": scale, "position": label, "mean_abs_shap": float(vals[:, i].mean())})
    return pd.DataFrame(rows)


def aggregate_group_scale_importance(df_exp, sv_xs, sv_xm, sv_xl):
    abs_xs = np.abs(sv_xs)
    abs_xm = np.abs(sv_xm)
    abs_xl = np.abs(sv_xl)
    rows = []
    for group in GROUP_ORDER:
        idx = np.where(df_exp["group"].to_numpy() == group)[0]
        if len(idx) == 0:
            continue
        rows.extend(
            [
                {"group": group, "scale": "Short", "mean_total_abs_shap": float(abs_xs[idx].sum(axis=(1, 2)).mean())},
                {"group": group, "scale": "Mid", "mean_total_abs_shap": float(abs_xm[idx].sum(axis=(1, 2)).mean())},
                {"group": group, "scale": "Long", "mean_total_abs_shap": float(abs_xl[idx].sum(axis=(1, 2)).mean())},
            ]
        )
    return pd.DataFrame(rows)


def aggregate_group_feature_importance(df_exp, sv_xs, sv_xm, sv_xl, feature_cols):
    rows = []
    total = np.abs(sv_xs).sum(axis=1) + np.abs(sv_xm).sum(axis=1) + np.abs(sv_xl).sum(axis=1)
    for group in GROUP_ORDER:
        idx = np.where(df_exp["group"].to_numpy() == group)[0]
        if len(idx) == 0:
            continue
        mean_vals = total[idx].mean(axis=0)
        for feat, value in zip(feature_cols, mean_vals):
            rows.append({"group": group, "feature": feat, "mean_total_abs_shap": float(value)})
    return pd.DataFrame(rows)


def make_global_feature_figure(df_feature: pd.DataFrame):
    top = df_feature.head(20).iloc[::-1]
    domains = sorted({str(feat).split("__", 1)[0] for feat in df_feature["feature"]})
    domain_palette = {domain: DOMAIN_COLORS[i % len(DOMAIN_COLORS)] for i, domain in enumerate(domains)}
    fig, ax = plt.subplots(figsize=(9.5, 7.6), dpi=180, facecolor="white")
    bars = ax.barh(
        top["feature"].map(shorten_feature_name),
        top["total_mean_abs_shap"],
        color=[domain_palette[str(feat).split("__", 1)[0]] for feat in top["feature"]],
        edgecolor=EDGE_COLOR,
        linewidth=0.3,
    )
    ax.set_title("Annual SHAP Global Feature Importance", fontweight="semibold")
    ax.set_xlabel("Mean |SHAP| on logit")
    polish_axis(ax, "x", labelsize=8.5)
    annotate_barh(ax, bars, top["total_mean_abs_shap"], fmt="{:.4f}", offset_frac=0.008, fontsize=7.5)
    used_domains = [d for d in domains if d in {str(feat).split("__", 1)[0] for feat in top["feature"]}]
    handles = [mpatches.Patch(color=domain_palette[d], label=d) for d in used_domains]
    ax.legend(handles=handles, frameon=False, ncol=3, loc="lower right", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "annual_shap_global_feature_importance.png", bbox_inches="tight")
    plt.close(fig)


def make_scale_figure(df_scale: pd.DataFrame, df_group_scale: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=180, facecolor="white")

    ax = axes[0]
    bars = ax.bar(
        df_scale["scale"],
        df_scale["mean_total_abs_shap"],
        width=0.62,
        color=[SCALE_COLORS[s] for s in df_scale["scale"]],
        edgecolor=EDGE_COLOR,
        linewidth=0.3,
    )
    ax2 = ax.twinx()
    ax2.plot(df_scale["scale"], df_scale["mean_cell_abs_shap"], color=POSITIVE_COLOR, marker="o", markeredgecolor="white", markeredgewidth=0.5, linewidth=1.35)
    ax.set_title("Overall Scale SHAP Importance", fontweight="semibold")
    ax.set_ylabel("Mean total |SHAP|")
    ax2.set_ylabel("Mean cell |SHAP|", color=POSITIVE_COLOR)
    polish_axis(ax, "y")
    polish_twin_axis(ax2)
    annotate_bars(ax, bars, df_scale["mean_total_abs_shap"], fmt="{:.4f}", offset_frac=0.01, fontsize=8.2)

    ax = axes[1]
    pivot = df_group_scale.pivot(index="group", columns="scale", values="mean_total_abs_shap").reindex(GROUP_ORDER)
    x = np.arange(len(pivot.index))
    width = 0.22
    for i, scale in enumerate(SCALE_ORDER):
        vals = pivot[scale].to_numpy()
        ax.bar(x + (i - 1) * width, vals, width=width, label=scale, color=SCALE_COLORS[scale], edgecolor=EDGE_COLOR, linewidth=0.3)
    ax.set_xticks(x)
    ax.set_xticklabels(pivot.index)
    ax.set_title("Scale SHAP by Prediction Outcome", fontweight="semibold")
    ax.set_ylabel("Mean total |SHAP|")
    polish_axis(ax, "y")
    ax.legend(frameon=False)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "annual_shap_scale_importance.png", bbox_inches="tight")
    plt.close(fig)


def make_position_figure(df_pos: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=180, facecolor="white")

    mid = df_pos[df_pos["scale"] == "Mid"]
    long = df_pos[df_pos["scale"] == "Long"]

    ax = axes[0]
    ax.plot(mid["position"], mid["mean_abs_shap"], marker="o", color=SCALE_COLORS["Mid"], markeredgecolor="white", markeredgewidth=0.5, linewidth=1.35)
    ax.set_title("Mid-Window Position SHAP", fontweight="semibold")
    ax.set_ylabel("Mean |SHAP|")
    polish_axis(ax, "y")

    ax = axes[1]
    ax.plot(long["position"], long["mean_abs_shap"], marker="o", color=SCALE_COLORS["Long"], markeredgecolor="white", markeredgewidth=0.5, linewidth=1.35)
    ax.set_title("Long-Window Position SHAP", fontweight="semibold")
    ax.set_ylabel("Mean |SHAP|")
    polish_axis(ax, "y")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "annual_shap_time_position_importance.png", bbox_inches="tight")
    plt.close(fig)


def make_group_feature_heatmap(df_group_feature: pd.DataFrame):
    top_feats = (
        df_group_feature.groupby("feature")["mean_total_abs_shap"]
        .mean()
        .sort_values(ascending=False)
        .head(12)
        .index.tolist()
    )
    pivot = (
        df_group_feature[df_group_feature["feature"].isin(top_feats)]
        .pivot(index="feature", columns="group", values="mean_total_abs_shap")
        .reindex(top_feats)
    )
    pivot = pivot[GROUP_ORDER]

    fig, ax = plt.subplots(figsize=(9.5, 6.8), dpi=180, facecolor="white")
    im = ax.imshow(pivot.to_numpy(), aspect="auto", cmap="YlGnBu")
    ax.set_xticks(np.arange(len(GROUP_ORDER)))
    ax.set_xticklabels(GROUP_ORDER)
    ax.set_yticks(np.arange(len(top_feats)))
    ax.set_yticklabels([shorten_feature_name(f) for f in top_feats])
    ax.set_title("Top SHAP Features by Prediction Outcome", fontweight="semibold")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Mean total |SHAP|")
    soften_colorbar(cbar)
    polish_axis(ax, None, labelsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "annual_shap_group_feature_heatmap.png", bbox_inches="tight")
    plt.close(fig)


def write_summary(md_path: Path, df_scale: pd.DataFrame, df_feature: pd.DataFrame, df_pos: pd.DataFrame, df_group_scale: pd.DataFrame, df_exp: pd.DataFrame):
    scale = df_scale.set_index("scale")
    top_feats = df_feature.head(10)
    group_scale = df_group_scale.pivot(index="group", columns="scale", values="mean_total_abs_shap").reindex(GROUP_ORDER)

    lines = []
    lines.append("# Annual SHAP Summary")
    lines.append("")
    lines.append("- SHAP method: `shap.GradientExplainer` on model logits.")
    lines.append(f"- Background samples: `{BG_PER_CLASS * 2}` class-balanced annual training samples.")
    lines.append(f"- Explained samples: `{len(df_exp)}` test samples (`{(df_exp['y_true']==1).sum()}` positives, `{(df_exp['y_true']==0).sum()}` negatives).")
    lines.append("")
    lines.append("## Main findings")
    lines.append(
        f"- Overall scale importance: Short `{scale.loc['Short', 'mean_total_abs_shap']:.4f}`, "
        f"Mid `{scale.loc['Mid', 'mean_total_abs_shap']:.4f}`, Long `{scale.loc['Long', 'mean_total_abs_shap']:.4f}`."
    )
    lines.append(
        f"- Mean cell SHAP: Short `{scale.loc['Short', 'mean_cell_abs_shap']:.4f}`, "
        f"Mid `{scale.loc['Mid', 'mean_cell_abs_shap']:.4f}`, Long `{scale.loc['Long', 'mean_cell_abs_shap']:.4f}`."
    )
    if "TP" in group_scale.index and "FP" in group_scale.index:
        lines.append(
            f"- TP scale SHAP: Short `{group_scale.loc['TP', 'Short']:.4f}`, Mid `{group_scale.loc['TP', 'Mid']:.4f}`, Long `{group_scale.loc['TP', 'Long']:.4f}`."
        )
        lines.append(
            f"- FP scale SHAP: Short `{group_scale.loc['FP', 'Short']:.4f}`, Mid `{group_scale.loc['FP', 'Mid']:.4f}`, Long `{group_scale.loc['FP', 'Long']:.4f}`."
        )
    lines.append("- Top global SHAP features:")
    for _, row in top_feats.iterrows():
        lines.append(f"  - `{row['feature']}`: `{row['total_mean_abs_shap']:.6f}`")

    long_df = df_pos[df_pos["scale"] == "Long"].set_index("position")
    lines.append(
        f"- Long-window position importance peaks at: "
        f"`t-4={long_df.loc['t-4', 'mean_abs_shap']:.4f}`, "
        f"`t-3={long_df.loc['t-3', 'mean_abs_shap']:.4f}`, "
        f"`t0={long_df.loc['t0', 'mean_abs_shap']:.4f}`."
    )

    md_path.write_text("\n".join(lines), encoding="utf-8")


def main():
    set_seed(SEED)
    with METRICS_PATH.open("r", encoding="utf-8") as f:
        official = json.load(f)
    threshold = float(official["test_operating_point"]["threshold"])

    if shap is None:
        df_feature = pd.read_csv(RESULT_DIR / "annual_shap_global_feature_importance.csv")
        df_scale = pd.read_csv(RESULT_DIR / "annual_shap_scale_importance.csv")
        df_pos = pd.read_csv(RESULT_DIR / "annual_shap_position_importance.csv")
        df_group_scale = pd.read_csv(RESULT_DIR / "annual_shap_group_scale_importance.csv")
        df_group_feature = pd.read_csv(RESULT_DIR / "annual_shap_group_feature_importance.csv")
        df_exp = pd.read_csv(RESULT_DIR / "annual_shap_explained_subset.csv", dtype={"code": str})

        make_global_feature_figure(df_feature)
        make_scale_figure(df_scale, df_group_scale)
        make_position_figure(df_pos)
        make_group_feature_heatmap(df_group_feature)
        write_summary(RESULT_DIR / "annual_shap_summary.md", df_scale, df_feature, df_pos, df_group_scale, df_exp)
        return

    model = load_model()
    wrapped = ModelLogitWrapper(model)
    data = load_splits()

    y_prob_full = infer_probs(model, data["Xs_te"], data["Xm_te"], data["Xl_te"])
    df_te = data["meta_te"].copy()
    df_te["y_true"] = data["y_te"].astype(int)
    df_te["y_prob"] = y_prob_full
    df_te = assign_groups(df_te, threshold)
    df_te.to_csv(RESULT_DIR / "annual_shap_test_predictions.csv", index=False, encoding="utf-8-sig")

    bg_idx = build_background_indices(data["y_tr"])
    exp_idx = build_explain_indices(df_te)

    df_exp = df_te.iloc[exp_idx].reset_index(drop=True).copy()
    df_exp.to_csv(RESULT_DIR / "annual_shap_explained_subset.csv", index=False, encoding="utf-8-sig")

    bg = [
        torch.tensor(data["Xs_tr"][bg_idx], dtype=torch.float32),
        torch.tensor(data["Xm_tr"][bg_idx], dtype=torch.float32),
        torch.tensor(data["Xl_tr"][bg_idx], dtype=torch.float32),
    ]
    ex = [
        torch.tensor(data["Xs_te"][exp_idx], dtype=torch.float32),
        torch.tensor(data["Xm_te"][exp_idx], dtype=torch.float32),
        torch.tensor(data["Xl_te"][exp_idx], dtype=torch.float32),
    ]

    explainer = shap.GradientExplainer(wrapped, bg)
    shap_values = explainer.shap_values(ex)
    sv_xs = squeeze_shap(shap_values[0])
    sv_xm = squeeze_shap(shap_values[1])
    sv_xl = squeeze_shap(shap_values[2])

    np.savez_compressed(
        RESULT_DIR / "annual_shap_values_subset.npz",
        sv_xs=sv_xs,
        sv_xm=sv_xm,
        sv_xl=sv_xl,
        exp_idx=exp_idx,
        bg_idx=bg_idx,
    )

    df_feature = aggregate_feature_importance(sv_xs, sv_xm, sv_xl, data["feature_cols"])
    df_feature.to_csv(RESULT_DIR / "annual_shap_global_feature_importance.csv", index=False, encoding="utf-8-sig")

    df_scale = aggregate_scale_importance(sv_xs, sv_xm, sv_xl)
    df_scale.to_csv(RESULT_DIR / "annual_shap_scale_importance.csv", index=False, encoding="utf-8-sig")

    df_pos = aggregate_position_importance(sv_xs, sv_xm, sv_xl)
    df_pos.to_csv(RESULT_DIR / "annual_shap_position_importance.csv", index=False, encoding="utf-8-sig")

    df_group_scale = aggregate_group_scale_importance(df_exp, sv_xs, sv_xm, sv_xl)
    df_group_scale.to_csv(RESULT_DIR / "annual_shap_group_scale_importance.csv", index=False, encoding="utf-8-sig")

    df_group_feature = aggregate_group_feature_importance(df_exp, sv_xs, sv_xm, sv_xl, data["feature_cols"])
    df_group_feature.to_csv(RESULT_DIR / "annual_shap_group_feature_importance.csv", index=False, encoding="utf-8-sig")

    review = {
        "official_threshold": threshold,
        "explained_subset_size": int(len(df_exp)),
        "background_size": int(len(bg_idx)),
        "positive_in_subset": int((df_exp["y_true"] == 1).sum()),
        "negative_in_subset": int((df_exp["y_true"] == 0).sum()),
        "group_counts": df_exp["group"].value_counts().to_dict(),
    }
    (RESULT_DIR / "annual_shap_review.json").write_text(json.dumps(review, ensure_ascii=False, indent=2), encoding="utf-8")

    make_global_feature_figure(df_feature)
    make_scale_figure(df_scale, df_group_scale)
    make_position_figure(df_pos)
    make_group_feature_heatmap(df_group_feature)
    write_summary(RESULT_DIR / "annual_shap_summary.md", df_scale, df_feature, df_pos, df_group_scale, df_exp)


if __name__ == "__main__":
    main()
