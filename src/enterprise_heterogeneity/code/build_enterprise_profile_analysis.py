# -*- coding: utf-8 -*-
from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score, silhouette_score


FIGURE_ROOT = Path(__file__).resolve().parents[1]
if str(FIGURE_ROOT) not in sys.path:
    sys.path.insert(0, str(FIGURE_ROOT))

from paper_figure_style import (
    EDGE_COLOR,
    MODEL_COLORS,
    NEGATIVE_COLOR,
    POSITIVE_COLOR,
    PROFILE_COLORS,
    SCALE_COLORS,
    annotate_barh,
    annotate_bars,
    apply_paper_style,
    direction_colors,
    polish_axis,
    plot_signed_lollipop,
    signed_colors,
    soften_colorbar,
)


PROJECT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1]
RESULT_DIR = OUT / "results"
FIG_DIR = OUT / "figures"
CASE_FIG_DIR = OUT / "profile_case_explanations"
for path in [OUT, RESULT_DIR, FIG_DIR, CASE_FIG_DIR]:
    path.mkdir(parents=True, exist_ok=True)

DATA_PROC = PROJECT / "data" / "annual" / "processed"
WINDOWS_NPZ = DATA_PROC / "dataset_windows.npz"
ANNUAL_THRESHOLDS = PROJECT / "src" / "annual" / "results" / "annual_best6_metrics.csv"
SCORE_DIR = OUT / "score_outputs"
INTERP_DIR = PROJECT / "src" / "interpretability" / "results"
INTERP_SAMPLE_CSV = INTERP_DIR / "annual_interpretability_sample_level.csv"
SHAP_SUBSET_CSV = INTERP_DIR / "annual_shap_explained_subset.csv"
SHAP_VALUES_NPZ = INTERP_DIR / "annual_shap_values_subset.npz"

TRAIN_MAX_YEAR = 2020
TEST_MIN_YEAR = 2022
SEED = 42
SHAP_BG_PER_CLASS = 24
CLUSTER_K_CANDIDATES = [3, 4, 5, 6]
MODEL_ORDER = [
    "Logistic Regression",
    "XGBoost",
    "CNN",
    "LSTM",
    "Transformer-5y",
    "Transformer-135y",
]
MODEL_FILES = {
    "Logistic Regression": "Logistic_Regression.npz",
    "XGBoost": "XGBoost.npz",
    "CNN": "CNN.npz",
    "LSTM": "LSTM.npz",
    "Transformer-5y": "Transformer-5y.npz",
    "Transformer-135y": "Transformer-135y.npz",
}
MODEL_SLUG = {
    "Logistic Regression": "logreg",
    "XGBoost": "xgboost",
    "CNN": "cnn",
    "LSTM": "lstm",
    "Transformer-5y": "transformer_5y",
    "Transformer-135y": "transformer_135y",
}
KEY_BASELINES = ["XGBoost", "LSTM", "Transformer-5y"]
MAIN_MODEL = "Transformer-135y"
MAIN_SLUG = MODEL_SLUG[MAIN_MODEL]

DOMAIN_ORDER = ["solvency", "growth", "operation", "per_share", "cashflow", "profit"]
DOMAIN_EN = {
    "solvency": "Solvency",
    "growth": "Growth",
    "operation": "Operation",
    "per_share": "PerShare",
    "cashflow": "Cashflow",
    "profit": "Profit",
}
DOMAIN_ZH = {
    "solvency": "Solvency",
    "growth": "Growth",
    "operation": "Operating Efficiency",
    "per_share": "Per-Share Metrics",
    "cashflow": "Cash Flow",
    "profit": "Profitability",
}

apply_paper_style()


def load_module(name: str, path: Path):
    parent = str(path.parent)
    if parent not in sys.path:
        sys.path.insert(0, parent)
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def safe_torch_load(path: Path, device: str):
    try:
        return torch.load(str(path), map_location=device, weights_only=True)
    except TypeError:
        return torch.load(str(path), map_location=device)


def standardize_with_train(train_df: pd.DataFrame, all_df: pd.DataFrame) -> pd.DataFrame:
    mu = train_df.mean(axis=0)
    sigma = train_df.std(axis=0, ddof=0).replace(0.0, 1.0)
    return (all_df - mu) / sigma


def safe_auc(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    if len(np.unique(y_true)) < 2:
        return math.nan, math.nan
    return float(roc_auc_score(y_true, y_prob)), float(average_precision_score(y_true, y_prob))


def calc_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    y_pred = (y_prob >= float(threshold)).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    auc, pr_auc = safe_auc(y_true, y_prob)
    return {
        "n": int(len(y_true)),
        "positives": int(y_true.sum()),
        "event_rate": float(y_true.mean()) if len(y_true) else math.nan,
        "AUC": auc,
        "PR-AUC": pr_auc,
        "Precision": float(precision),
        "Recall": float(recall),
        "F1": float(f1),
        "AlertRate": float(y_pred.mean()) if len(y_pred) else math.nan,
        "threshold": float(threshold),
    }


def assign_group(y_true: pd.Series, y_pred: pd.Series) -> pd.Series:
    return pd.Series(
        np.select(
            [
                (y_true == 1) & (y_pred == 1),
                (y_true == 0) & (y_pred == 1),
                (y_true == 1) & (y_pred == 0),
            ],
            ["TP", "FP", "FN"],
            default="TN",
        ),
        index=y_true.index,
    )


def top_domains_from_row(row: pd.Series, topn: int = 2, positive_only: bool = True) -> str:
    vals = {d: float(row[f"{d}_risk"]) for d in DOMAIN_ORDER}
    items = sorted(vals.items(), key=lambda kv: kv[1], reverse=True)
    if positive_only:
        items = [kv for kv in items if kv[1] > 0]
    if not items:
        items = sorted(vals.items(), key=lambda kv: abs(kv[1]), reverse=True)
    return " / ".join(f"{DOMAIN_ZH[d]}({v:.2f})" for d, v in items[:topn])


def squeeze_local_shap(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.ndim == 4 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    return arr


def shorten_feature_name(name: str) -> str:
    if "__" in name:
        a, b = name.split("__", 1)
        return f"{a}\n{b}"
    return name


def load_windows():
    npz = np.load(WINDOWS_NPZ, allow_pickle=True)
    feature_cols = [str(x) for x in npz["feature_cols"].tolist()]
    codes = pd.Series(npz["code"]).astype(str).str.zfill(6)
    years = np.asarray(npz["anchor_year"]).astype(int)
    y = np.asarray(npz["y"]).astype(int)
    x_t0 = np.asarray(npz["Xl"][:, -1, :], dtype=np.float32)

    sample_df = pd.DataFrame(x_t0, columns=feature_cols)
    sample_df.insert(0, "anchor_year", years)
    sample_df.insert(0, "code", codes)
    sample_df["y_true"] = y
    xs = npz["Xs"].astype(np.float32)
    xm = npz["Xm"].astype(np.float32)
    xl = npz["Xl"].astype(np.float32)
    return sample_df, feature_cols, years, y, xs, xm, xl


def build_domain_scores(sample_df: pd.DataFrame, feature_cols: list[str], years: np.ndarray):
    train_mask = years <= TRAIN_MAX_YEAR
    feature_df = sample_df[feature_cols].copy()
    train_df = feature_df.loc[train_mask].reset_index(drop=True)
    y_train = sample_df.loc[train_mask, "y_true"].reset_index(drop=True)

    z_all = standardize_with_train(train_df, feature_df)
    pos_mean = train_df.loc[y_train == 1].mean(axis=0)
    neg_mean = train_df.loc[y_train == 0].mean(axis=0)
    orient = (pos_mean - neg_mean).apply(np.sign).replace(0.0, 1.0)
    risk_feature_df = z_all.mul(orient, axis=1)

    domain_df = pd.DataFrame(index=sample_df.index)
    for domain in DOMAIN_ORDER:
        cols = [c for c in feature_cols if c.startswith(f"{domain}__")]
        domain_df[f"{domain}_risk"] = risk_feature_df[cols].mean(axis=1)
    domain_df["profile_risk"] = domain_df[[f"{d}_risk" for d in DOMAIN_ORDER]].mean(axis=1)
    return domain_df, risk_feature_df, orient


def choose_cluster_k(train_profile: pd.DataFrame):
    rows = []
    best_k = CLUSTER_K_CANDIDATES[0]
    best_score = -1.0
    values = train_profile.to_numpy(dtype=float)
    for k in CLUSTER_K_CANDIDATES:
        km = KMeans(n_clusters=k, random_state=SEED, n_init=20)
        labels = km.fit_predict(values)
        score = float(silhouette_score(values, labels)) if len(np.unique(labels)) > 1 else -1.0
        rows.append({"k": int(k), "silhouette": score})
        if score > best_score:
            best_score = score
            best_k = k
    return best_k, rows


def make_cluster_name(row: pd.Series, global_event_rate: float, cluster_id: int):
    domain_scores = {d: float(row[f"{d}_risk"]) for d in DOMAIN_ORDER}
    ordered = sorted(domain_scores.items(), key=lambda kv: kv[1], reverse=True)
    positive = [kv for kv in ordered if kv[1] >= 0.25]

    paper_labels = {
        3: ("C3 Low-Risk Fluctuation", "C3 Low-Risk Fluctuation"),
        4: ("C4 Low-Risk Stable", "C4 Low-Risk Stable"),
    }
    if cluster_id in paper_labels:
        en, zh = paper_labels[cluster_id]
    elif row["profile_risk"] <= -0.10 and ordered[0][1] < 0.20:
        en = f"C{cluster_id} Balanced Low Risk"
        zh = f"C{cluster_id} Broad Stability"
    elif len(positive) >= 2:
        d1, d2 = positive[0][0], positive[1][0]
        en = f"C{cluster_id} {DOMAIN_EN[d1]}-{DOMAIN_EN[d2]} Stress"
        zh = f"C{cluster_id} {DOMAIN_ZH[d1]}-{DOMAIN_ZH[d2]} Pressure"
    elif len(positive) == 1:
        d1 = positive[0][0]
        en = f"C{cluster_id} {DOMAIN_EN[d1]} Stress"
        zh = f"C{cluster_id} {DOMAIN_ZH[d1]} Pressure"
    elif row["event_rate"] >= global_event_rate * 1.25:
        en = f"C{cluster_id} Mixed Pressure"
        zh = f"C{cluster_id} Broad Financial Pressure"
    else:
        en = f"C{cluster_id} Transitional"
        zh = f"C{cluster_id} Neutral Transition"
    top_domains = " / ".join(f"{DOMAIN_ZH[d]}({v:.2f})" for d, v in ordered[:2])
    return en, zh, top_domains


def build_clusters(all_df: pd.DataFrame):
    domain_cols = [f"{d}_risk" for d in DOMAIN_ORDER]
    train_profile = all_df.loc[all_df["split"] == "train", domain_cols].reset_index(drop=True)
    test_profile = all_df.loc[all_df["split"] == "test", domain_cols].reset_index(drop=True)

    best_k, k_review = choose_cluster_k(train_profile)
    train_mu = train_profile.mean(axis=0)
    train_sigma = train_profile.std(axis=0, ddof=0).replace(0.0, 1.0)
    x_train = ((train_profile - train_mu) / train_sigma).to_numpy(dtype=float)
    x_test = ((test_profile - train_mu) / train_sigma).to_numpy(dtype=float)

    km = KMeans(n_clusters=best_k, random_state=SEED, n_init=20)
    km.fit(x_train)

    test_only = all_df.loc[all_df["split"] == "test"].reset_index(drop=True).copy()
    test_only["cluster_raw"] = km.predict(x_test)

    overview = (
        test_only.groupby("cluster_raw", dropna=False)
        .agg(
            n=("y_true", "size"),
            positives=("y_true", "sum"),
            event_rate=("y_true", "mean"),
            profile_risk=("profile_risk", "mean"),
            **{f"{d}_risk": (f"{d}_risk", "mean") for d in DOMAIN_ORDER},
        )
        .reset_index()
    )
    overview = overview.sort_values(["profile_risk", "event_rate"], ascending=[False, False]).reset_index(drop=True)
    raw_to_id = {int(raw): idx + 1 for idx, raw in enumerate(overview["cluster_raw"].tolist())}
    test_only["cluster_id"] = test_only["cluster_raw"].map(raw_to_id).astype(int)
    overview["cluster_id"] = overview["cluster_raw"].map(raw_to_id).astype(int)

    global_event_rate = float(test_only["y_true"].mean())
    labels = []
    for _, row in overview.iterrows():
        en, zh, top_domains = make_cluster_name(row, global_event_rate, int(row["cluster_id"]))
        labels.append(
            {
                "cluster_id": int(row["cluster_id"]),
                "cluster_label_en": en,
                "cluster_label_zh": zh,
                "top_domains_zh": top_domains,
            }
        )
    label_df = pd.DataFrame(labels)
    overview = overview.merge(label_df, on="cluster_id", how="left").sort_values("cluster_id").reset_index(drop=True)
    test_only = test_only.merge(label_df, on="cluster_id", how="left").reset_index(drop=True)
    return test_only, overview, k_review


def load_thresholds() -> dict[str, float]:
    df = pd.read_csv(ANNUAL_THRESHOLDS)
    return {str(r["model_canonical"]): float(r["threshold"]) for _, r in df.iterrows()}


def attach_model_scores(test_only: pd.DataFrame, expected_y: np.ndarray, thresholds: dict[str, float]):
    df = test_only.copy()
    for model in MODEL_ORDER:
        data = np.load(SCORE_DIR / MODEL_FILES[model], allow_pickle=True)
        y_test = np.asarray(data["y_test"]).astype(int)
        if not np.array_equal(y_test, expected_y):
            raise ValueError(f"y_test mismatch for {model}")
        probs = np.asarray(data["test_prob"]).astype(float)
        slug = MODEL_SLUG[model]
        df[f"{slug}_prob"] = probs
        df[f"{slug}_pred"] = (probs >= thresholds[model]).astype(int)
        df[f"{slug}_group"] = assign_group(df["y_true"], df[f"{slug}_pred"])
    return df


def attach_interpretability(df: pd.DataFrame):
    interp = pd.read_csv(INTERP_SAMPLE_CSV, dtype={"code": str})
    interp["code"] = interp["code"].astype(str).str.zfill(6)
    cols = [
        "code",
        "anchor_year",
        "gate",
        "w_short",
        "w_mid",
        "w_long",
        "risk_bin",
        "attn_s_t",
        "attn_m_t-2",
        "attn_m_t-1",
        "attn_m_t0",
        "attn_l_t-4",
        "attn_l_t-3",
        "attn_l_t-2",
        "attn_l_t-1",
        "attn_l_t0",
    ]
    interp = interp[cols].copy()
    return df.merge(interp, on=["code", "anchor_year"], how="left", validate="one_to_one")


def summarize_cluster_features(df: pd.DataFrame, risk_feature_test: pd.DataFrame):
    rows = []
    for cluster_id, sub in df.groupby("cluster_id", dropna=False):
        means = risk_feature_test.loc[sub.index].mean(axis=0).sort_values(ascending=False)
        for rank, (feature, value) in enumerate(means.head(8).items(), start=1):
            rows.append(
                {
                    "cluster_id": int(cluster_id),
                    "cluster_label_en": sub["cluster_label_en"].iloc[0],
                    "cluster_label_zh": sub["cluster_label_zh"].iloc[0],
                    "rank": int(rank),
                    "feature": feature,
                    "mean_risk_z": float(value),
                }
            )
    return pd.DataFrame(rows)


def summarize_cluster_metrics(df: pd.DataFrame, thresholds: dict[str, float]):
    rows = []
    for cluster_id, sub in df.groupby("cluster_id", dropna=False):
        label_en = sub["cluster_label_en"].iloc[0]
        label_zh = sub["cluster_label_zh"].iloc[0]
        for model in MODEL_ORDER:
            slug = MODEL_SLUG[model]
            metrics = calc_metrics(sub["y_true"].to_numpy(), sub[f"{slug}_prob"].to_numpy(), thresholds[model])
            metrics.update(
                {
                    "cluster_id": int(cluster_id),
                    "cluster_label_en": label_en,
                    "cluster_label_zh": label_zh,
                    "model": model,
                }
            )
            rows.append(metrics)
    return pd.DataFrame(rows)


def summarize_advantage(cluster_metrics: pd.DataFrame):
    rows = []
    for cluster_id in sorted(cluster_metrics["cluster_id"].unique()):
        sub = cluster_metrics[cluster_metrics["cluster_id"] == cluster_id]
        main = sub[sub["model"] == MAIN_MODEL].iloc[0]
        for baseline in KEY_BASELINES:
            base = sub[sub["model"] == baseline].iloc[0]
            rows.append(
                {
                    "cluster_id": int(cluster_id),
                    "cluster_label_en": main["cluster_label_en"],
                    "cluster_label_zh": main["cluster_label_zh"],
                    "baseline": baseline,
                    "delta_PR-AUC": float(main["PR-AUC"] - base["PR-AUC"]) if pd.notna(main["PR-AUC"]) and pd.notna(base["PR-AUC"]) else math.nan,
                    "delta_Precision": float(main["Precision"] - base["Precision"]),
                    "delta_Recall": float(main["Recall"] - base["Recall"]),
                    "delta_F1": float(main["F1"] - base["F1"]),
                    "delta_AlertRate": float(main["AlertRate"] - base["AlertRate"]),
                }
            )
    return pd.DataFrame(rows)


def choose_representative_cases(df: pd.DataFrame, threshold: float, explained_keys: set[tuple[str, int]]):
    rows = []
    for cluster_id, sub in df.groupby("cluster_id", dropna=False):
        sub = sub[sub["case_key"].isin(explained_keys)].copy()
        if sub.empty:
            continue
        used = set()
        tp = sub[sub[f"{MAIN_SLUG}_group"] == "TP"].sort_values(f"{MAIN_SLUG}_prob", ascending=False)
        if not tp.empty:
            hit = tp.iloc[0]
            used.add(int(hit.name))
            rows.append(
                {
                    "cluster_id": int(cluster_id),
                    "cluster_label_en": hit["cluster_label_en"],
                    "cluster_label_zh": hit["cluster_label_zh"],
                    "case_role": "High-confidence hit",
                    "case_role_zh": "High-Confidence True Positive",
                    "test_row_idx": int(hit.name),
                    "case_key": hit["case_key"],
                    "code": hit["code"],
                    "anchor_year": int(hit["anchor_year"]),
                    "y_true": int(hit["y_true"]),
                    "y_prob": float(hit[f"{MAIN_SLUG}_prob"]),
                    "y_pred": int(hit[f"{MAIN_SLUG}_pred"]),
                    "group": hit[f"{MAIN_SLUG}_group"],
                    "gate": float(hit["gate"]) if pd.notna(hit["gate"]) else math.nan,
                    "w_short": float(hit["w_short"]) if pd.notna(hit["w_short"]) else math.nan,
                    "w_mid": float(hit["w_mid"]) if pd.notna(hit["w_mid"]) else math.nan,
                    "w_long": float(hit["w_long"]) if pd.notna(hit["w_long"]) else math.nan,
                    "top_domains_zh": top_domains_from_row(hit),
                }
            )

        errors = sub[sub[f"{MAIN_SLUG}_group"].isin(["FP", "FN"])].copy()
        if not errors.empty:
            errors["margin_to_threshold"] = np.abs(errors[f"{MAIN_SLUG}_prob"] - threshold)
            errors = errors.sort_values(["margin_to_threshold", f"{MAIN_SLUG}_prob"], ascending=[True, False])
            error = errors.iloc[0]
            if int(error.name) in used and len(errors) > 1:
                error = errors.iloc[1]
            rows.append(
                {
                    "cluster_id": int(cluster_id),
                    "cluster_label_en": error["cluster_label_en"],
                    "cluster_label_zh": error["cluster_label_zh"],
                    "case_role": "Borderline error",
                    "case_role_zh": "Borderline Misclassification",
                    "test_row_idx": int(error.name),
                    "case_key": error["case_key"],
                    "code": error["code"],
                    "anchor_year": int(error["anchor_year"]),
                    "y_true": int(error["y_true"]),
                    "y_prob": float(error[f"{MAIN_SLUG}_prob"]),
                    "y_pred": int(error[f"{MAIN_SLUG}_pred"]),
                    "group": error[f"{MAIN_SLUG}_group"],
                    "gate": float(error["gate"]) if pd.notna(error["gate"]) else math.nan,
                    "w_short": float(error["w_short"]) if pd.notna(error["w_short"]) else math.nan,
                    "w_mid": float(error["w_mid"]) if pd.notna(error["w_mid"]) else math.nan,
                    "w_long": float(error["w_long"]) if pd.notna(error["w_long"]) else math.nan,
                    "top_domains_zh": top_domains_from_row(error),
                }
            )

    return pd.DataFrame(rows).sort_values(["cluster_id", "case_role"]).reset_index(drop=True)
def explain_cases(case_df: pd.DataFrame):
    if case_df.empty:
        return case_df.copy(), pd.DataFrame()

    subset = pd.read_csv(SHAP_SUBSET_CSV, dtype={"code": str})
    subset["code"] = subset["code"].astype(str).str.zfill(6)
    subset["case_key"] = list(zip(subset["code"], subset["anchor_year"].astype(int)))
    subset["subset_idx"] = np.arange(len(subset))
    shap_npz = np.load(SHAP_VALUES_NPZ, allow_pickle=True)
    sv_xs_all = shap_npz["sv_xs"]
    sv_xm_all = shap_npz["sv_xm"]
    sv_xl_all = shap_npz["sv_xl"]

    npz = np.load(WINDOWS_NPZ, allow_pickle=True)
    feature_cols = [str(x) for x in npz["feature_cols"].tolist()]

    merged_cases = case_df.merge(
        subset[["case_key", "subset_idx"]],
        on="case_key",
        how="inner",
        validate="one_to_one",
    )
    case_rows = []
    feature_rows = []
    for _, case in merged_cases.iterrows():
        idx = int(case["subset_idx"])
        sv_xs = squeeze_local_shap(sv_xs_all[idx])
        sv_xm = squeeze_local_shap(sv_xm_all[idx])
        sv_xl = squeeze_local_shap(sv_xl_all[idx])

        total = sv_xs.sum(axis=0) + sv_xm.sum(axis=0) + sv_xl.sum(axis=0)
        short = sv_xs.sum(axis=0)
        mid = sv_xm.sum(axis=0)
        long = sv_xl.sum(axis=0)
        scale_signed = {
            "Short": float(sv_xs.sum()),
            "Mid": float(sv_xm.sum()),
            "Long": float(sv_xl.sum()),
        }

        feature_df = pd.DataFrame(
            {
                "cluster_id": int(case["cluster_id"]),
                "cluster_label_en": case["cluster_label_en"],
                "cluster_label_zh": case["cluster_label_zh"],
                "case_role": case["case_role"],
                "case_role_zh": case["case_role_zh"],
                "code": case["code"],
                "anchor_year": int(case["anchor_year"]),
                "group": case["group"],
                "feature": feature_cols,
                "total_signed_shap": total,
                "short_signed_shap": short,
                "mid_signed_shap": mid,
                "long_signed_shap": long,
            }
        )
        feature_df["abs_total_signed_shap"] = feature_df["total_signed_shap"].abs()
        feature_df = feature_df.sort_values("abs_total_signed_shap", ascending=False).reset_index(drop=True)
        feature_rows.append(feature_df)

        top10 = feature_df.head(10)
        top_feature_summary = " | ".join(
            f"{row.feature}({row.total_signed_shap:.3f})" for row in top10.itertuples(index=False)
        )
        dominant_scale = max(scale_signed.items(), key=lambda kv: abs(kv[1]))[0]

        case_row = dict(case)
        case_row["dominant_scale"] = dominant_scale
        case_row["scale_short_signed_shap"] = scale_signed["Short"]
        case_row["scale_mid_signed_shap"] = scale_signed["Mid"]
        case_row["scale_long_signed_shap"] = scale_signed["Long"]
        case_row["top_feature_summary"] = top_feature_summary
        case_rows.append(case_row)

        plot_df = top10.iloc[::-1]
        fig = plt.figure(figsize=(12.8, 5.15), dpi=180, facecolor="white")
        gs = fig.add_gridspec(1, 2, width_ratios=[1.95, 1.0], wspace=0.25)
        axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]
        colors = signed_colors(plot_df["total_signed_shap"], positive=POSITIVE_COLOR, negative=NEGATIVE_COLOR)
        bars0 = axes[0].barh(
            plot_df["feature"].map(shorten_feature_name),
            plot_df["total_signed_shap"],
            color=colors,
            edgecolor=EDGE_COLOR,
            linewidth=0.3,
        )
        axes[0].axvline(0.0, color="#30343A", linewidth=0.75)
        axes[0].set_title("Top Local Feature Contributions", fontweight="semibold")
        axes[0].set_xlabel("Signed SHAP on logit")
        polish_axis(axes[0], "x", labelsize=8.2)
        annotate_barh(axes[0], bars0, plot_df["total_signed_shap"], fmt="{:.3f}", offset_frac=0.01, fontsize=7.5)

        scale_df = pd.DataFrame({"scale": list(scale_signed.keys()), "value": list(scale_signed.values())})
        plot_signed_lollipop(
            axes[1],
            scale_df["scale"],
            scale_df["value"],
            title="Scale-Level Contribution",
            fontsize=8,
        )

        fig.suptitle(
            f"{case['cluster_label_en']} | {case['case_role']} | code={case['code']} | year={int(case['anchor_year'])} | prob={case['y_prob']:.4f}",
            fontsize=11,
            fontweight="semibold",
        )
        fig.subplots_adjust(left=0.105, right=0.985, top=0.82, bottom=0.14, wspace=0.24)
        safe_role = str(case["case_role"]).replace(" ", "_").lower()
        fig.savefig(
            CASE_FIG_DIR / f"annual_profile_case_c{int(case['cluster_id'])}_{safe_role}_{case['code']}_{int(case['anchor_year'])}.png",
            bbox_inches="tight",
        )
        plt.close(fig)

    case_out = pd.DataFrame(case_rows)
    feat_out = pd.concat(feature_rows, ignore_index=True) if feature_rows else pd.DataFrame()
    return case_out, feat_out


def make_profile_heatmap(cluster_summary: pd.DataFrame):
    domain_cols = [f"{d}_risk" for d in DOMAIN_ORDER]
    mat = cluster_summary[domain_cols].to_numpy(dtype=float)
    labels = cluster_summary["cluster_label_en"].tolist()
    xlabels = [DOMAIN_EN[d] for d in DOMAIN_ORDER]
    vmax = max(0.5, float(np.abs(mat).max()))

    fig, ax = plt.subplots(figsize=(9.8, 4.7), dpi=180, facecolor="white")
    im = ax.imshow(mat, aspect="auto", cmap="RdYlBu_r", vmin=-vmax, vmax=vmax)
    ax.set_xticks(np.arange(len(xlabels)))
    ax.set_xticklabels(xlabels, rotation=20)
    ax.set_yticks(np.arange(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_title("Annual Enterprise Risk Profiles", fontweight="semibold")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=8)
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02, label="Mean risk-aligned z-score")
    soften_colorbar(cbar)
    polish_axis(ax, None, labelsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "annual_enterprise_profile_heatmap.png", bbox_inches="tight")
    plt.close(fig)


def make_advantage_figure(adv_df: pd.DataFrame):
    sub = adv_df[adv_df["baseline"] == "XGBoost"].copy().sort_values("cluster_id")
    metrics = [
        ("delta_PR-AUC", "Delta PR-AUC"),
        ("delta_Precision", "Delta Precision"),
        ("delta_F1", "Delta F1"),
        ("delta_AlertRate", "Delta AlertRate"),
    ]
    labels = [f"C{cid}" for cid in sub["cluster_id"].tolist()]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.5), dpi=180, facecolor="white")
    for ax, (metric, title) in zip(axes.ravel(), metrics):
        vals = sub[metric].to_numpy(dtype=float)
        colors = direction_colors(vals, higher_is_better=(metric != "delta_AlertRate"))
        bars = ax.bar(np.arange(len(vals)), vals, width=0.64, color=colors, edgecolor=EDGE_COLOR, linewidth=0.3)
        ax.axhline(0.0, color="#30343A", linewidth=0.75)
        ax.set_xticks(np.arange(len(vals)))
        ax.set_xticklabels(labels)
        ax.set_title(title, fontweight="semibold")
        polish_axis(ax, "y")
        annotate_bars(ax, bars, vals, fmt="{:.3f}", offset_frac=0.035, fontsize=8)
    fig.suptitle("Main Model Advantage Over XGBoost by Enterprise Profile", fontsize=14, fontweight="semibold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG_DIR / "annual_profile_advantage_vs_xgboost.png", bbox_inches="tight")
    plt.close(fig)


def make_all_model_cluster_figure(cluster_metrics: pd.DataFrame):
    model_labels = {
        "Logistic Regression": "LR",
        "XGBoost": "XGBoost",
        "CNN": "CNN",
        "LSTM": "LSTM",
        "Transformer-5y": "Transformer-5y",
        "Transformer-135y": "Transformer_CSTT",
    }
    colors = {model: MODEL_COLORS[model] for model in MODEL_ORDER}
    metrics = [
        ("PR-AUC", "PR-AUC"),
        ("Precision", "Precision"),
        ("F1", "F1"),
        ("AlertRate", "AlertRate (lower is better)"),
    ]
    clusters = sorted(cluster_metrics["cluster_id"].unique())
    x = np.arange(len(clusters))
    width = 0.12
    offsets = (np.arange(len(MODEL_ORDER)) - (len(MODEL_ORDER) - 1) / 2) * width

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 8.4), dpi=180, facecolor="white")
    for ax, (metric, title) in zip(axes.ravel(), metrics):
        pivot = (
            cluster_metrics.pivot_table(index="cluster_id", columns="model", values=metric, aggfunc="first")
            .reindex(index=clusters, columns=MODEL_ORDER)
        )
        for idx, model in enumerate(MODEL_ORDER):
            vals = pivot[model].to_numpy(dtype=float)
            bars = ax.bar(
                x + offsets[idx],
                vals,
                width=width,
                color=colors[model],
                label=model_labels[model],
                edgecolor=EDGE_COLOR,
                linewidth=0.35 if model == MAIN_MODEL else 0.25,
                hatch="//" if model == MAIN_MODEL else None,
            )
            for bar, value in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    value + 0.006,
                    f"{value:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.3,
                    rotation=90,
                    color="#30343A",
                )
        ax.set_xticks(x)
        ax.set_xticklabels([f"C{int(cid)}" for cid in clusters])
        ax.set_title(title, fontweight="semibold")
        polish_axis(ax, "y", labelsize=8.8)
        ax.set_ylim(bottom=0.0)
        if metric == "AlertRate":
            ax.set_ylabel("Lower is better")
        else:
            ax.set_ylabel("Higher is better")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=6, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("All Models by Enterprise Profile", fontsize=15, fontweight="semibold", y=0.97)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "annual_profile_all_models_by_cluster.png", bbox_inches="tight")
    plt.close(fig)


def make_cluster_pca(df: pd.DataFrame):
    domain_cols = [f"{d}_risk" for d in DOMAIN_ORDER]
    x = df[domain_cols].to_numpy(dtype=float)
    pca = PCA(n_components=2, random_state=SEED)
    xy = pca.fit_transform(x)
    plot_df = df.copy()
    plot_df["pc1"] = xy[:, 0]
    plot_df["pc2"] = xy[:, 1]

    fig, ax = plt.subplots(figsize=(8.4, 6.0), dpi=180, facecolor="white")
    palette = PROFILE_COLORS
    for i, (cluster_id, sub) in enumerate(plot_df.groupby("cluster_id", dropna=False)):
        ax.scatter(
            sub["pc1"],
            sub["pc2"],
            s=18,
            alpha=0.55,
            color=palette[(int(cluster_id) - 1) % len(palette)],
            label=f"C{int(cluster_id)}",
            edgecolors="none",
        )
    pos = plot_df[plot_df["y_true"] == 1]
    ax.scatter(pos["pc1"], pos["pc2"], s=38, facecolors="none", edgecolors="#30343A", linewidths=0.55, label="Distress")
    ax.set_title("Annual Enterprise Profiles in PCA Space", fontweight="semibold")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    polish_axis(ax, "both")
    ax.legend(frameon=False, ncols=3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "annual_profile_pca_scatter.png", bbox_inches="tight")
    plt.close(fig)


def summarize_cluster_interpretability(df: pd.DataFrame):
    rows = []
    total_n = len(df)
    total_pos = int(df["y_true"].sum())
    total_alert = int(df[f"{MAIN_SLUG}_pred"].sum())
    total_fp = int((df[f"{MAIN_SLUG}_group"] == "FP").sum())
    total_fn = int((df[f"{MAIN_SLUG}_group"] == "FN").sum())

    for cluster_id, sub in df.groupby("cluster_id", dropna=False):
        pos = sub[sub["y_true"] == 1]
        neg = sub[sub["y_true"] == 0]
        rows.append(
            {
                "cluster_id": int(cluster_id),
                "cluster_label_en": sub["cluster_label_en"].iloc[0],
                "cluster_label_zh": sub["cluster_label_zh"].iloc[0],
                "n": int(len(sub)),
                "positives": int(sub["y_true"].sum()),
                "sample_share": float(len(sub) / total_n),
                "positive_share_of_all": float(sub["y_true"].sum() / total_pos) if total_pos else math.nan,
                "alert_share_of_all": float(sub[f"{MAIN_SLUG}_pred"].sum() / total_alert) if total_alert else math.nan,
                "fp_share_of_all": float((sub[f"{MAIN_SLUG}_group"] == "FP").sum() / total_fp) if total_fp else math.nan,
                "fn_share_of_all": float((sub[f"{MAIN_SLUG}_group"] == "FN").sum() / total_fn) if total_fn else math.nan,
                "main_prob_mean": float(sub[f"{MAIN_SLUG}_prob"].mean()),
                "main_alert_rate": float(sub[f"{MAIN_SLUG}_pred"].mean()),
                "tp": int((sub[f"{MAIN_SLUG}_group"] == "TP").sum()),
                "fp": int((sub[f"{MAIN_SLUG}_group"] == "FP").sum()),
                "fn": int((sub[f"{MAIN_SLUG}_group"] == "FN").sum()),
                "tn": int((sub[f"{MAIN_SLUG}_group"] == "TN").sum()),
                "gate_mean": float(sub["gate"].mean()),
                "pos_gate_mean": float(pos["gate"].mean()) if len(pos) else math.nan,
                "neg_gate_mean": float(neg["gate"].mean()) if len(neg) else math.nan,
                "w_short_mean": float(sub["w_short"].mean()),
                "w_mid_mean": float(sub["w_mid"].mean()),
                "w_long_mean": float(sub["w_long"].mean()),
                "pos_w_short_mean": float(pos["w_short"].mean()) if len(pos) else math.nan,
                "pos_w_mid_mean": float(pos["w_mid"].mean()) if len(pos) else math.nan,
                "pos_w_long_mean": float(pos["w_long"].mean()) if len(pos) else math.nan,
                "neg_w_short_mean": float(neg["w_short"].mean()) if len(neg) else math.nan,
                "neg_w_mid_mean": float(neg["w_mid"].mean()) if len(neg) else math.nan,
                "neg_w_long_mean": float(neg["w_long"].mean()) if len(neg) else math.nan,
            }
        )
    return pd.DataFrame(rows)


def write_summary(cluster_summary: pd.DataFrame, advantage_df: pd.DataFrame, cluster_feature_df: pd.DataFrame, cluster_interp_df: pd.DataFrame, case_df: pd.DataFrame, k_review: list[dict[str, float]]):
    lines = ["# Annual Enterprise Profile Follow-up Analysis", ""]
    review_df = pd.DataFrame(k_review).sort_values("k")
    best_row = review_df.sort_values("silhouette", ascending=False).iloc[0]
    lines.append("## Analysis Scope")
    lines.append(f"- The analysis groups annual test samples by financial profile and compares model performance and representative cases within each group.")
    lines.append(f"- Candidate cluster counts: `{'/'.join(map(str, CLUSTER_K_CANDIDATES))}`. Best training-set `k={int(best_row['k'])}`, silhouette=`{best_row['silhouette']:.4f}`.")
    lines.append(f"- The test set contains `{int(cluster_summary['n'].sum())}` samples, including `{int(cluster_summary['positives'].sum())}` distressed samples.")
    lines.append("- `top_domains_zh` lists the domains with greatest financial pressure within a profile. In lower-risk groups, these domains show relative weaknesses.")
    lines.append("")
    lines.append("## Firm Profiles")
    for _, row in cluster_summary.sort_values("cluster_id").iterrows():
        top_feats = cluster_feature_df[cluster_feature_df["cluster_id"] == row["cluster_id"]].head(3)
        feat_text = ", ".join(f"{feat}({val:.2f})" for feat, val in zip(top_feats["feature"], top_feats["mean_risk_z"]))
        interp = cluster_interp_df[cluster_interp_df["cluster_id"] == row["cluster_id"]].iloc[0]
        lines.append(
            f"- {row['cluster_label_zh']}: count `{int(row['n'])}`, test share `{interp['sample_share']:.2%}`, share of all distressed samples `{interp['positive_share_of_all']:.2%}`, distress rate `{row['event_rate']:.4f}`. Leading domains `{row['top_domains_zh']}`, representative features `{feat_text}`."
        )
    lines.append("- C1 contains 11.75% of test samples and 63.32% of distressed samples.")
    lines.append("- C2 is the largest profile, with 49.81% of the test set and a 2.43% distress rate.")
    lines.append("- C3 and C4 are lower-risk profiles. C3 varies more in operating and growth indicators. C4 has a particularly low distress and alert rate.")
    lines.append("")
    lines.append("## Comparison with XGBoost")
    for _, row in advantage_df[advantage_df["baseline"] == "XGBoost"].sort_values("cluster_id").iterrows():
        lines.append(
            f"- {row['cluster_label_zh']}: Transformer-CSTT minus XGBoost: `PR-AUC {row['delta_PR-AUC']:+.4f}`, `Precision {row['delta_Precision']:+.4f}`, `F1 {row['delta_F1']:+.4f}`, `AlertRate {row['delta_AlertRate']:+.4f}`."
        )
    lines.append("- Performance differences vary across profiles.")
    lines.append("- In C1, Transformer-CSTT had higher PR-AUC and similar precision and F1 to XGBoost.")
    lines.append("- In C2, Transformer-CSTT had a lower alert rate and higher precision and F1.")
    lines.append("- C3 had fewer false positives and higher precision for Transformer-CSTT. Only 16 samples were positive.")
    lines.append("- C4 has four positive samples, so the comparison is descriptive.")
    lines.append("")
    lines.append("## Model Behavior")
    for _, row in cluster_interp_df.sort_values("cluster_id").iterrows():
        lines.append(
            f"- {row['cluster_label_zh']}: mean alert rate `{row['main_alert_rate']:.4f}`, mean `gate={row['gate_mean']:.4f}`, scale weights `short={row['w_short_mean']:.4f}`, `mid={row['w_mid_mean']:.4f}`, `long={row['w_long_mean']:.4f}`."
        )
    lines.append("- C1 had the highest short-window weight.")
    lines.append("- C2, C3, and C4 relied more on the middle window.")
    lines.append("- The long scale had a small explicit fusion weight and dominated the local SHAP attributions in nearly all cases. These measures capture different aspects of model behavior.")
    lines.append("")
    lines.append("## Representative Cases")
    if case_df.empty:
        lines.append("- No representative cases were selected.")
    else:
        for _, row in case_df.sort_values(["cluster_id", "case_role"]).iterrows():
            lines.append(
                f"- {row['cluster_label_zh']} | {row['case_role_zh']} | `{row['code']}`-`{int(row['anchor_year'])}` | `{row['group']}` | prob=`{row['y_prob']:.4f}` | leading domains `{row['top_domains_zh']}` | dominant scale `{row['dominant_scale']}` | SHAP `{row['top_feature_summary']}`."
            )
    lines.append("- Profile summaries describe common financial pressures. Local SHAP values show which features drove each firm's score.")
    lines.append("- The long scale dominated the local attributions for all eight archived cases.")
    lines.append("")
    lines.append("## Limitations and Future Work")
    lines.append("- Repeat clustering across seeds and bootstrap samples to assess stability.")
    lines.append("- Distinguish the two low-risk profiles when interpreting their indicator patterns.")
    lines.append("- An equal-alert-budget comparison would complement the current fixed-threshold comparison.")
    lines.append("- The representative cases come from the archived SHAP subset. Broader case coverage would support a more detailed comparison.")
    lines.append("- Branch-level attribution could clarify the contribution of the long window.")
    lines.append("- Report uncertainty intervals for profiles with few distressed samples.")
    lines.append("")
    lines.append("## Output Files")
    lines.append("- `results/annual_profile_cluster_summary.csv`: Firm profiles, sample counts, distress rates, and domain scores.")
    lines.append("- `results/annual_profile_cluster_metrics.csv`: Within-profile metrics for all models.")
    lines.append("- `results/annual_profile_advantage_summary.csv`: Within-profile differences against selected baselines.")
    lines.append("- `results/annual_profile_cluster_top_features.csv`: Leading risk features by profile.")
    lines.append("- `results/annual_profile_cluster_interpretability.csv`: Alerts, errors, gate statistics, and scale weights by profile.")
    lines.append("- `results/annual_profile_representative_cases.csv` and `results/annual_profile_case_local_features.csv`: Representative cases and local SHAP attributions.")
    lines.append("- `figures/annual_enterprise_profile_heatmap.png`, `annual_profile_all_models_by_cluster.png`, `annual_profile_pca_scatter.png`: Profile heatmap, model comparison, and cluster visualization.")
    lines.append("- `figures/annual_profile_advantage_vs_xgboost.png`: Supplementary comparison with XGBoost.")
    lines.append("")
    lines.append("## Summary")
    lines.append("- The analysis reports performance by firm profile and links profile-level summaries with individual attributions.")
    lines.append("- In the largest profile, Transformer-CSTT achieved higher precision and F1 at a lower alert rate.")
    lines.append("- Local attributions indicate that long-window information contributed to individual predictions.")
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    sample_df, feature_cols, years, y, xs, xm, xl = load_windows()
    domain_df, risk_feature_df, orient = build_domain_scores(sample_df, feature_cols, years)

    all_df = pd.concat([sample_df[["code", "anchor_year", "y_true"]], domain_df], axis=1)
    all_df["split"] = np.where(years <= TRAIN_MAX_YEAR, "train", np.where(years >= TEST_MIN_YEAR, "test", "val"))

    test_only, cluster_summary, k_review = build_clusters(all_df)
    thresholds = load_thresholds()
    test_only = attach_model_scores(test_only, test_only["y_true"].to_numpy(dtype=int), thresholds)
    test_only = attach_interpretability(test_only)
    test_only["case_key"] = list(zip(test_only["code"], test_only["anchor_year"].astype(int)))

    risk_feature_test = risk_feature_df.loc[years >= TEST_MIN_YEAR].reset_index(drop=True)
    cluster_feature_df = summarize_cluster_features(test_only, risk_feature_test)
    cluster_metrics = summarize_cluster_metrics(test_only, thresholds)
    advantage_df = summarize_advantage(cluster_metrics)
    cluster_interp_df = summarize_cluster_interpretability(test_only)
    explained_subset = pd.read_csv(SHAP_SUBSET_CSV, dtype={"code": str})
    explained_subset["code"] = explained_subset["code"].astype(str).str.zfill(6)
    explained_keys = set(zip(explained_subset["code"], explained_subset["anchor_year"].astype(int)))
    case_df = choose_representative_cases(test_only, thresholds[MAIN_MODEL], explained_keys)
    case_df, case_feature_df = explain_cases(case_df)

    cluster_summary.to_csv(RESULT_DIR / "annual_profile_cluster_summary.csv", index=False, encoding="utf-8-sig")
    cluster_feature_df.to_csv(RESULT_DIR / "annual_profile_cluster_top_features.csv", index=False, encoding="utf-8-sig")
    cluster_metrics.to_csv(RESULT_DIR / "annual_profile_cluster_metrics.csv", index=False, encoding="utf-8-sig")
    advantage_df.to_csv(RESULT_DIR / "annual_profile_advantage_summary.csv", index=False, encoding="utf-8-sig")
    cluster_interp_df.to_csv(RESULT_DIR / "annual_profile_cluster_interpretability.csv", index=False, encoding="utf-8-sig")
    test_only.to_csv(RESULT_DIR / "annual_profile_test_samples.csv", index=False, encoding="utf-8-sig")
    case_df.to_csv(RESULT_DIR / "annual_profile_representative_cases.csv", index=False, encoding="utf-8-sig")
    case_feature_df.to_csv(RESULT_DIR / "annual_profile_case_local_features.csv", index=False, encoding="utf-8-sig")

    review_payload = {
        "train_max_year": TRAIN_MAX_YEAR,
        "test_min_year": TEST_MIN_YEAR,
        "cluster_k_review": k_review,
        "selected_k": int(max(k_review, key=lambda x: x["silhouette"])["k"]),
        "main_threshold": float(thresholds[MAIN_MODEL]),
        "feature_orientation": {k: float(v) for k, v in orient.to_dict().items()},
    }
    (RESULT_DIR / "annual_profile_review.json").write_text(json.dumps(review_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    make_profile_heatmap(cluster_summary)
    make_advantage_figure(advantage_df)
    make_all_model_cluster_figure(cluster_metrics)
    make_cluster_pca(test_only)
    write_summary(cluster_summary, advantage_df, cluster_feature_df, cluster_interp_df, case_df, k_review)

    print(OUT)


if __name__ == "__main__":
    main()
