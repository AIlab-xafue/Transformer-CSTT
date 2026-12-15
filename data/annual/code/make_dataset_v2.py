import os
import re
import glob
import numpy as np
import pandas as pd

DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "raw_data"))
OUT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "processed"))
os.makedirs(OUT_DIR, exist_ok=True)

# File prefixes for the financial domains. Match both numbered shards.
PREFIXES = {
    "solvency": "solvency",     # Matches solvency_1.csv and solvency_2.csv.
    "growth": "growth",
    "operation": "operation",
    "per_share": "per_share",
    "cashflow": "cashflow",
    "profit": "profit",
}

ST_FILE = "st_events.csv"

START_YEAR = 2012
FEATURE_END_YEAR = 2023
LABEL_END_YEAR = 2024   # Final year used for next-year labels.

WINSOR_LOW_Q = 0.01
WINSOR_HIGH_Q = 0.99


def to_code(s):
    s = str(s).strip()
    m = re.search(r"(\d{6})", s)
    return m.group(1) if m else ""


def read_csv_clean(path):
    df = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    # Drop the descriptive row, which has no six-digit stock code.
    if "Scode" in df.columns:
        df = df[df["Scode"].astype(str).str.match(r"\d{6}", na=False)].copy()
    elif "SCode" in df.columns:
        df = df[df["SCode"].astype(str).str.match(r"\d{6}", na=False)].copy()
    return df


def load_concat_annual_features(file_pattern: str):
    """
    file_pattern: e.g. "data/raw_data/solvency_*.csv"
    Stack shards for this indicator group, keep December 31 reports, and return code, year, and feature columns.
    """
    paths = sorted(glob.glob(file_pattern))
    if len(paths) == 0:
        raise FileNotFoundError(f"No matching files: {file_pattern}")

    dfs = []
    for p in paths:
        df = read_csv_clean(p)

        # Standardize the Scode and Date columns.
        if "Scode" not in df.columns:
            raise ValueError(f"{p} lacks Scode. Available columns: {df.columns.tolist()[:20]}")
        if "Date" not in df.columns:
            raise ValueError(f"{p} lacks Date. Available columns: {df.columns.tolist()[:20]}")

        df["code"] = df["Scode"].map(to_code)
        df["date"] = pd.to_datetime(df["Date"], errors="coerce")
        df = df.dropna(subset=["code", "date"])

        dfs.append(df)

    big = pd.concat(dfs, axis=0, ignore_index=True)

    # Keep year-end statements dated December 31.
    big = big[big["date"].dt.strftime("%m-%d") == "12-31"].copy()
    big["year"] = big["date"].dt.year.astype(int)

    big = big[(big["year"] >= START_YEAR) & (big["year"] <= FEATURE_END_YEAR)].copy()

    # Convert financial indicators to numeric values.
    feat_cols = [c for c in big.columns if c not in ["Scode", "Date", "code", "date", "year"]]
    for c in feat_cols:
        big[c] = pd.to_numeric(big[c], errors="coerce")

    # Keep the last record for each firm-year.
    big = big.sort_values(["code", "year", "date"])
    big = big.drop_duplicates(["code", "year"], keep="last")

    return big[["code", "year"] + feat_cols]


def build_distress_from_st_events(st_path):
    st = read_csv_clean(st_path)

    # Required ST event fields.
    for col in ["SCode", "ImpDate", "TCat"]:
        if col not in st.columns:
            raise ValueError(f"ST events lack {col}. Available columns: {st.columns.tolist()[:30]}")

    st["code"] = st["SCode"].map(to_code)
    st["imp_date"] = pd.to_datetime(st["ImpDate"], errors="coerce")
    st = st.dropna(subset=["code", "imp_date"])
    st["year"] = st["imp_date"].dt.year.astype(int)
    st = st.sort_values(["code", "imp_date"])
    st["TCat"] = st["TCat"].astype(str)

    # Set distress state on entry and exit events.
    enter_terms = ["Designated ST", "Designated *ST", "changed to ST", "changed to *ST"]
    exit_terms  = ["ST revoked", "*ST revoked", "changed to PT"]

    def is_enter(t): return any(x in t for x in enter_terms) and ("revoked" not in t)
    def is_exit(t):  return any(x in t for x in exit_terms)

    years = list(range(START_YEAR, LABEL_END_YEAR + 1))
    rows = []

    for code, g in st.groupby("code"):
        event_map = {}
        status = 0
        for _, r in g.iterrows():
            y = int(r["year"])
            if y < START_YEAR or y > LABEL_END_YEAR:
                continue
            tcat = r["TCat"]
            if is_exit(tcat):
                status = 0
                event_map[y] = status
            elif is_enter(tcat):
                status = 1
                event_map[y] = status

        cur = 0
        for y in years:
            if y in event_map:
                cur = event_map[y]
            rows.append((code, y, cur))

    distress = pd.DataFrame(rows, columns=["code", "year", "distress"])
    return distress


def fill_and_winsorize(panel, feature_cols):
    panel = panel.sort_values(["code", "year"]).copy()

    # 1) Forward-fill within each firm.
    panel[feature_cols] = panel.groupby("code")[feature_cols].ffill()

    # 2) Impute with annual medians.
    panel[feature_cols] = panel[feature_cols].fillna(panel.groupby("year")[feature_cols].transform("median"))
    # 3) Use global medians for remaining missing values.
    panel[feature_cols] = panel[feature_cols].fillna(panel[feature_cols].median(numeric_only=True))

    # 4) Winsorize at global quantiles.
    for c in feature_cols:
        s = panel[c]
        lo = s.quantile(WINSOR_LOW_Q)
        hi = s.quantile(WINSOR_HIGH_Q)
        panel[c] = s.clip(lo, hi)

    # =========================
    # 5) Apply additional clipping to heavy-tailed features.
    # =========================
    # 5.1) Clip growth percentages to [-300, 300].
    growth_cols = [c for c in feature_cols if c.startswith("growth__")]
    if growth_cols:
        panel[growth_cols] = panel[growth_cols].clip(-300.0, 300.0)

    # 5.2) Clip the three heavy-tailed coverage and turnover ratios.
    # Interest coverage can be negative. Clip Notie to [-50, 200].
    # Keep small negative turnover values to accommodate anomalies.
    heavy_tail_cols = [
        "solvency__Notie",
        "operation__Actrcbto",
        "operation__Ivtyto",
    ]
    for c in heavy_tail_cols:
        if c in panel.columns:
            panel[c] = panel[c].clip(-50.0, 200.0)

    return panel



def build_windows(panel, feature_cols):
    # Use anchor years 2016-2023. The first full five-year window starts in 2012.
    anchors = list(range(START_YEAR + 4, FEATURE_END_YEAR + 1))


    Xs, Xm, Xl, y_list, meta = [], [], [], [], []
    panel = panel.sort_values(["code", "year"]).reset_index(drop=True)

    for code, g in panel.groupby("code"):
        g = g.sort_values("year")
        year_to_idx = {int(y): i for i, y in enumerate(g["year"].astype(int).tolist())}

        for t in anchors:
            need_1 = [t]
            need_3 = [t-2, t-1, t]
            need_5 = [t-4, t-3, t-2, t-1, t]

            if any(y not in year_to_idx for y in need_5):
                continue  # Skip windows with missing years.

            xs = g.iloc[[year_to_idx[y] for y in need_1]][feature_cols].to_numpy(np.float32)
            xm = g.iloc[[year_to_idx[y] for y in need_3]][feature_cols].to_numpy(np.float32)
            xl = g.iloc[[year_to_idx[y] for y in need_5]][feature_cols].to_numpy(np.float32)

            y_val = int(g.iloc[year_to_idx[t]]["y"])
            Xs.append(xs); Xm.append(xm); Xl.append(xl)
            y_list.append(y_val)
            meta.append((code, t))

    Xs = np.stack(Xs) if Xs else np.zeros((0, 1, len(feature_cols)), np.float32)
    Xm = np.stack(Xm) if Xm else np.zeros((0, 3, len(feature_cols)), np.float32)
    Xl = np.stack(Xl) if Xl else np.zeros((0, 5, len(feature_cols)), np.float32)
    y = np.array(y_list, dtype=np.int64)
    meta_df = pd.DataFrame(meta, columns=["code", "anchor_year"])
    return Xs, Xm, Xl, y, meta_df


def main():
    # 1) Read and merge the six annual domains across both shards.
    dfs = []
    for name, prefix in PREFIXES.items():
        pattern = os.path.join(DATA_DIR, f"{prefix}_*.csv")
        df = load_concat_annual_features(pattern)

        # Prefix feature names with their domain to avoid collisions.
        feat_cols = [c for c in df.columns if c not in ["code", "year"]]
        df = df.rename(columns={c: f"{name}__{c}" for c in feat_cols})
        dfs.append(df)

        print(f"[OK] {prefix}: matched {len(glob.glob(pattern))} files, annual rows={df.shape[0]}")

    panel = dfs[0]
    for df in dfs[1:]:
        panel = panel.merge(df, on=["code", "year"], how="outer")

    # 2) Construct annual distress states and next-year labels.
    distress = build_distress_from_st_events(os.path.join(DATA_DIR, ST_FILE))

    dist_next = distress.copy()
    dist_next["year"] = dist_next["year"] - 1
    dist_next = dist_next.rename(columns={"distress": "y"})

    panel = (
        panel.merge(distress, on=["code", "year"], how="left")
             .merge(dist_next, on=["code", "year"], how="left")
    )
    panel["distress"] = panel["distress"].fillna(0).astype(int)
    panel["y"] = panel["y"].fillna(0).astype(int)

    # 3) Impute and winsorize. Standardize after splitting.
    feature_cols = [c for c in panel.columns if c not in ["code", "year", "distress", "y"]]
    panel = fill_and_winsorize(panel, feature_cols)

    # Save the annual panel.
    panel_path = os.path.join(OUT_DIR, "panel_annual.csv")
    panel.to_csv(panel_path, index=False, encoding="utf-8-sig")

    # 4) Construct one-, three-, and five-year windows.
    Xs, Xm, Xl, y, meta_df = build_windows(panel, feature_cols)
    meta_df.to_csv(os.path.join(OUT_DIR, "meta.csv"), index=False, encoding="utf-8-sig")

    np.savez_compressed(
        os.path.join(OUT_DIR, "dataset_windows.npz"),
        Xs=Xs, Xm=Xm, Xl=Xl, y=y,
        feature_cols=np.array(feature_cols),
        code=meta_df["code"].to_numpy(),
        anchor_year=meta_df["anchor_year"].to_numpy(),
    )

    print("\n=== DONE ===")
    print("panel:", panel.shape, "codes:", panel["code"].nunique(),
          "years:", panel["year"].min(), panel["year"].max())
    print("windows:", Xs.shape, Xm.shape, Xl.shape,
          "pos_rate:", (y == 1).mean() if len(y) > 0 else None)


if __name__ == "__main__":
    main()
