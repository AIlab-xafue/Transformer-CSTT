import os
import numpy as np
import pandas as pd

# Location of the processed annual data.
PROCESSED_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "processed"))

PANEL_FILE = os.path.join(PROCESSED_DIR, "panel_annual.csv")
META_FILE = os.path.join(PROCESSED_DIR, "meta.csv")
NPZ_FILE = os.path.join(PROCESSED_DIR, "dataset_windows.npz")


def print_header(title: str):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def check_files():
    for f in [PANEL_FILE, META_FILE, NPZ_FILE]:
        if not os.path.exists(f):
            raise FileNotFoundError(f"Missing file: {f}")
    print("[OK] All required files found.")


def load_all():
    panel = pd.read_csv(PANEL_FILE, encoding="utf-8-sig", low_memory=False)
    meta = pd.read_csv(META_FILE, encoding="utf-8-sig", low_memory=False)
    data = np.load(NPZ_FILE, allow_pickle=True)
    return panel, meta, data


def check_anchor_distribution(meta: pd.DataFrame, y: np.ndarray):
    print_header("A) Anchor-Year Counts and Class Prevalence")
    df = meta.copy()
    df["y"] = y.astype(int)

    stat = (
        df.groupby("anchor_year")["y"]
        .agg(samples="count", pos="sum", pos_rate="mean")
        .reset_index()
        .sort_values("anchor_year")
    )
    print(stat.to_string(index=False))

    print("\nOverall:")
    print(f"  Samples: {len(df)}")
    print(f"  Pos: {df['y'].sum()}  PosRate: {df['y'].mean():.4f}")

    # Check for years with zero positive samples.
    zero_pos_years = stat[stat["pos"] == 0]["anchor_year"].tolist()
    if zero_pos_years:
        print("\n[WARN] The following anchor years contain no positive samples:", zero_pos_years)
    else:
        print("\n[OK] Every anchor year contains positive samples.")


def check_nan_inf(panel: pd.DataFrame, data: dict):
    print_header("B) Missing and Infinite Values in the Panel and Windows")

    feature_cols = [c for c in panel.columns if c not in ["code", "year", "distress", "y"]]
    nan_counts = panel[feature_cols].isna().sum().sum()
    print(f"panel feature NaN total: {nan_counts}")

    # Check numeric columns for infinity.
    panel_num = panel[feature_cols].apply(pd.to_numeric, errors="coerce")
    inf_counts = np.isinf(panel_num.to_numpy()).sum()
    print(f"panel feature Inf total: {inf_counts}")

    # Check the window tensors.
    for k in ["Xs", "Xm", "Xl"]:
        arr = data[k]
        n_nan = np.isnan(arr).sum()
        n_inf = np.isinf(arr).sum()
        print(f"{k}: shape={arr.shape}, NaN={n_nan}, Inf={n_inf}")

    if nan_counts == 0 and inf_counts == 0:
        print("\n[OK] The panel features contain no NaN or Inf values.")
    else:
        print("\n[WARN] The panel still contains NaN or Inf values. Check imputation and type conversion.")


def check_label_alignment(panel: pd.DataFrame, n_codes: int = 5, n_years_each: int = 4, seed: int = 42):
    """
    Spot-check that y(t) equals distress(t+1).
    Each panel_annual.csv row has one year's features (2012-2023) and its distress status.
          The label y is the distress status in the following year.
    """
    print_header("C) Label Alignment Spot Check: y(t) == distress(t+1)")

    rng = np.random.default_rng(seed)
    codes = panel["code"].astype(str).unique()
    pick_codes = rng.choice(codes, size=min(n_codes, len(codes)), replace=False)

    panel_sorted = panel.sort_values(["code", "year"]).copy()

    ok_all = True
    for code in pick_codes:
        g = panel_sorted[panel_sorted["code"].astype(str) == str(code)].copy()
        if g.empty:
            continue
        g = g.sort_values("year")
        years = g["year"].astype(int).tolist()

        # Sample anchor years that have a following year.
        valid_ts = [y for y in years if (y + 1) in years]
        if not valid_ts:
            print(f"[SKIP] code={code} has no consecutive years to check")
            continue

        pick_ts = rng.choice(valid_ts, size=min(n_years_each, len(valid_ts)), replace=False)
        print(f"\ncode={code} sampled anchor years t: {sorted(pick_ts.tolist())}")

        for t in sorted(pick_ts.tolist()):
            row_t = g[g["year"] == t].iloc[0]
            row_tp1 = g[g["year"] == t + 1].iloc[0]
            y_t = int(row_t["y"])
            distress_tp1 = int(row_tp1["distress"])
            match = (y_t == distress_tp1)
            print(f"  t={t}: y(t)={y_t}  distress(t+1)={distress_tp1}  -> {'OK' if match else 'MISMATCH'}")
            if not match:
                ok_all = False

    print("\nResult:", "[OK] All sampled labels match." if ok_all else "[WARN] Some sampled labels differ. Check label construction.")


def check_feature_extremes(panel: pd.DataFrame):
    print_header("D) Extreme Feature Values by Quantile")

    feature_cols = [c for c in panel.columns if c not in ["code", "year", "distress", "y"]]
    num_df = panel[feature_cols].apply(pd.to_numeric, errors="coerce")

    # Display global quantiles to inspect winsorization.
    qs = [0.0, 0.01, 0.05, 0.5, 0.95, 0.99, 1.0]
    qdf = num_df.quantile(qs).T
    qdf.columns = [f"q{int(q*100):02d}" if q not in (0.0, 1.0) else ("min" if q==0.0 else "max") for q in qs]

    # Focus on growth fields and return ratios.
    focus = [c for c in qdf.index if ("growth__" in c) or ("rt" in c.lower()) or ("roe" in c.lower()) or ("roa" in c.lower())]
    show_cols = focus[:20]  # Limit the display to 20 selected features.

    print("Quantiles for up to 20 selected growth and ratio features:")
    if show_cols:
        print(qdf.loc[show_cols].round(4).to_string())
    else:
        print("[INFO] No selected features matched. Displaying the first 20 feature columns:")
        print(qdf.head(20).round(4).to_string())

    # Show the ten features with the largest absolute values.
    max_abs = num_df.abs().max().sort_values(ascending=False).head(10)
    print("\nTen features with the highest absolute maximum values:")
    print(max_abs.to_string())


def main():
    check_files()
    panel, meta, data = load_all()

    # 1) Anchor-year distribution.
    y = data["y"]
    check_anchor_distribution(meta, y)

    # 2) Check for NaN and Inf.
    check_nan_inf(panel, data)

    # 3) Spot-check label alignment.
    check_label_alignment(panel, n_codes=6, n_years_each=5, seed=2026)

    # 4) Check extreme feature values.
    check_feature_extremes(panel)

    print_header("ALL CHECKS DONE")


if __name__ == "__main__":
    main()
