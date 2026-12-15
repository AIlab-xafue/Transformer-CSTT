import glob
import re
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

import exp_config as cfg


PREFIXES: Dict[str, str] = {
    "solvency": "solvency",
    "growth": "growth",
    "operation": "operation",
    "per_share": "per_share",
    "cashflow": "cashflow",
    "profit": "profit",
}

ST_FILE = "st_events.csv"


def to_code(s: str) -> str:
    m = re.search(r"(\d{6})", str(s).strip())
    return m.group(1) if m else ""


def read_csv_clean(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    scode_col = "Scode" if "Scode" in df.columns else ("SCode" if "SCode" in df.columns else None)
    if scode_col is None:
        raise ValueError(f"Missing Scode/SCode in {path}")
    df = df[df[scode_col].astype(str).str.match(r"\d{6}", na=False)].copy()
    return df


def period_from_date(date_series: pd.Series) -> Tuple[pd.Series, pd.Series, pd.Series]:
    dt = pd.to_datetime(date_series, errors="coerce")
    year = dt.dt.year.astype("Int64")
    month = dt.dt.month.astype("Int64")
    if cfg.FREQ == "quarterly":
        period_no = (((month - 1) // 3) + 1).astype("Int64")
        period_idx = (year * 4 + period_no).astype("Int64")
    elif cfg.FREQ == "semiannual":
        period_no = np.where(month <= 6, 1, 2)
        period_no = pd.Series(period_no, index=dt.index, dtype="Int64")
        period_idx = (year * 2 + period_no).astype("Int64")
    else:
        raise ValueError(f"Unsupported FREQ={cfg.FREQ}")
    return year, period_no, period_idx


def keep_target_frequency_rows(df: pd.DataFrame) -> pd.DataFrame:
    dt = pd.to_datetime(df["Date"], errors="coerce")
    if cfg.FREQ == "quarterly":
        keep = dt.dt.strftime("%m-%d").isin(["03-31", "06-30", "09-30", "12-31"])
    else:
        keep = dt.dt.strftime("%m-%d").isin(["06-30", "12-31"])
    return df[keep].copy()


def load_concat_features(file_pattern: str) -> pd.DataFrame:
    paths = sorted(glob.glob(file_pattern))
    if not paths:
        raise FileNotFoundError(file_pattern)

    dfs = []
    for p in paths:
        df = read_csv_clean(p)
        if "Date" not in df.columns:
            raise ValueError(f"Missing Date in {p}")

        df = keep_target_frequency_rows(df)
        df["code"] = df["Scode"].map(to_code) if "Scode" in df.columns else df["SCode"].map(to_code)
        df["date"] = pd.to_datetime(df["Date"], errors="coerce")
        df = df.dropna(subset=["code", "date"])

        df["year"], df["period_no"], df["period_idx"] = period_from_date(df["date"])
        df = df.dropna(subset=["year", "period_no", "period_idx"])
        df["year"] = df["year"].astype(int)
        df["period_no"] = df["period_no"].astype(int)
        df["period_idx"] = df["period_idx"].astype(int)

        df = df[(df["year"] >= cfg.START_YEAR) & (df["year"] <= cfg.FEATURE_END_YEAR)].copy()
        feat_cols = [c for c in df.columns if c not in ["Scode", "SCode", "Date", "code", "date", "year", "period_no", "period_idx"]]
        for c in feat_cols:
            df[c] = pd.to_numeric(df[c], errors="coerce")

        df = df.sort_values(["code", "date"]).drop_duplicates(["code", "period_idx"], keep="last")
        dfs.append(df[["code", "date", "year", "period_no", "period_idx"] + feat_cols])

    out = pd.concat(dfs, axis=0, ignore_index=True)
    out = out.sort_values(["code", "period_idx", "date"]).drop_duplicates(["code", "period_idx"], keep="last")
    return out


def build_state_timeline(st_path: str, all_periods: List[pd.Timestamp]) -> pd.DataFrame:
    st = read_csv_clean(st_path)
    for col in ["SCode", "ImpDate", "TCat"]:
        if col not in st.columns:
            raise ValueError(f"ST file missing {col}")

    st["code"] = st["SCode"].map(to_code)
    st["imp_date"] = pd.to_datetime(st["ImpDate"], errors="coerce")
    st = st.dropna(subset=["code", "imp_date"]).sort_values(["code", "imp_date"])
    st["TCat"] = st["TCat"].astype(str)

    enter_terms = ["Designated ST", "Designated *ST", "changed to ST", "changed to *ST"]
    exit_terms = ["ST revoked", "*ST revoked", "changed to PT"]

    def is_enter(t: str) -> bool:
        return any(x in t for x in enter_terms) and ("revoked" not in t)

    def is_exit(t: str) -> bool:
        return any(x in t for x in exit_terms)

    rows = []
    for code, g in st.groupby("code"):
        status = 0
        i = 0
        events = g[["imp_date", "TCat"]].to_records(index=False)
        for d in all_periods:
            while i < len(events) and pd.Timestamp(events[i][0]) <= d:
                tcat = str(events[i][1])
                if is_exit(tcat):
                    status = 0
                elif is_enter(tcat):
                    status = 1
                i += 1
            year, pno, pidx = period_from_date(pd.Series([d]))
            rows.append((code, d, int(year.iloc[0]), int(pno.iloc[0]), int(pidx.iloc[0]), status))

    return pd.DataFrame(rows, columns=["code", "date", "year", "period_no", "period_idx", "distress"])


def fill_and_winsorize(panel: pd.DataFrame, feature_cols: List[str]) -> pd.DataFrame:
    panel = panel.sort_values(["code", "period_idx"]).copy()
    panel[feature_cols] = panel.groupby("code")[feature_cols].ffill()
    panel[feature_cols] = panel[feature_cols].fillna(panel.groupby("period_idx")[feature_cols].transform("median"))
    panel[feature_cols] = panel[feature_cols].fillna(panel[feature_cols].median(numeric_only=True))

    for c in feature_cols:
        s = panel[c]
        lo = s.quantile(cfg.WINSOR_LOW_Q)
        hi = s.quantile(cfg.WINSOR_HIGH_Q)
        panel[c] = s.clip(lo, hi)

    growth_cols = [c for c in feature_cols if c.startswith("growth__")]
    if growth_cols:
        panel[growth_cols] = panel[growth_cols].clip(-300.0, 300.0)

    for c in ["solvency__Notie", "operation__Actrcbto", "operation__Ivtyto"]:
        if c in panel.columns:
            panel[c] = panel[c].clip(-50.0, 200.0)
    return panel


def build_labels(panel: pd.DataFrame) -> pd.DataFrame:
    panel = panel.sort_values(["code", "period_idx"]).copy()
    panel["y"] = 0
    k = cfg.LOOKAHEAD_STEPS
    for code, idx in panel.groupby("code").groups.items():
        sub = panel.loc[idx].sort_values("period_idx")
        dist = sub["distress"].to_numpy(dtype=np.int64)
        y = np.zeros_like(dist)
        for i in range(len(dist)):
            fut = dist[i + 1 : i + 1 + k]
            y[i] = 1 if fut.size > 0 and fut.max() > 0 else 0
        panel.loc[sub.index, "y"] = y
    return panel


def build_windows(panel: pd.DataFrame, feature_cols: List[str]):
    Xs, Xm, Xl, y, meta = [], [], [], [], []
    sw, mw, lw = cfg.SHORT_WINDOW, cfg.MID_WINDOW, cfg.LONG_WINDOW

    panel = panel.sort_values(["code", "period_idx"]).reset_index(drop=True)
    for code, g in panel.groupby("code"):
        g = g.sort_values("period_idx").reset_index(drop=True)
        pidx = g["period_idx"].to_numpy()
        feat = g[feature_cols].to_numpy(np.float32)
        label = g["y"].to_numpy(np.int64)
        years = g["year"].to_numpy(np.int64)
        pnos = g["period_no"].to_numpy(np.int64)

        for i in range(lw - 1, len(g)):
            hist = pidx[i - lw + 1 : i + 1]
            if not np.all(np.diff(hist) == 1):
                continue

            if i + cfg.LOOKAHEAD_STEPS >= len(g):
                continue
            fut = pidx[i + 1 : i + 1 + cfg.LOOKAHEAD_STEPS]
            if not np.all(np.diff(fut) == 1):
                continue

            Xl.append(feat[i - lw + 1 : i + 1])
            Xm.append(feat[i - mw + 1 : i + 1])
            Xs.append(feat[i - sw + 1 : i + 1])
            y.append(label[i])
            meta.append((code, int(years[i]), int(pnos[i]), int(pidx[i])))

    fdim = len(feature_cols)
    Xs = np.stack(Xs) if Xs else np.zeros((0, sw, fdim), np.float32)
    Xm = np.stack(Xm) if Xm else np.zeros((0, mw, fdim), np.float32)
    Xl = np.stack(Xl) if Xl else np.zeros((0, lw, fdim), np.float32)
    y = np.array(y, dtype=np.int64)
    meta_df = pd.DataFrame(meta, columns=["code", "anchor_year", "anchor_period_no", "anchor_period_idx"])
    return Xs, Xm, Xl, y, meta_df


def main():
    dfs = []
    for name, prefix in PREFIXES.items():
        pattern = str(cfg.DATA_DIR / f"{prefix}_*.csv")
        df = load_concat_features(pattern)
        feat_cols = [c for c in df.columns if c not in ["code", "date", "year", "period_no", "period_idx"]]
        df = df.rename(columns={c: f"{name}__{c}" for c in feat_cols})
        dfs.append(df)
        print(f"[OK] {prefix}: files={len(glob.glob(pattern))}, rows={len(df)}")

    panel = dfs[0]
    for df in dfs[1:]:
        panel = panel.merge(df, on=["code", "date", "year", "period_no", "period_idx"], how="outer")

    all_periods = sorted(pd.to_datetime(panel["date"].dropna().unique()).tolist())
    distress = build_state_timeline(str(cfg.DATA_DIR / ST_FILE), all_periods)
    panel = panel.merge(distress[["code", "period_idx", "distress"]], on=["code", "period_idx"], how="left")
    panel["distress"] = panel["distress"].fillna(0).astype(int)

    feature_cols = [c for c in panel.columns if c not in ["code", "date", "year", "period_no", "period_idx", "distress", "y"]]
    panel = fill_and_winsorize(panel, feature_cols)
    panel = build_labels(panel)
    panel.to_csv(cfg.PANEL_PATH, index=False, encoding="utf-8-sig")

    Xs, Xm, Xl, y, meta_df = build_windows(panel, feature_cols)
    meta_df.to_csv(cfg.META_PATH, index=False, encoding="utf-8-sig")

    np.savez_compressed(
        cfg.NPZ_PATH,
        Xs=Xs,
        Xm=Xm,
        Xl=Xl,
        y=y,
        feature_cols=np.array(feature_cols),
        code=meta_df["code"].to_numpy(),
        anchor_year=meta_df["anchor_year"].to_numpy(),
        anchor_period_no=meta_df["anchor_period_no"].to_numpy(),
        anchor_period_idx=meta_df["anchor_period_idx"].to_numpy(),
    )

    print("\n=== DONE ===")
    print("panel:", panel.shape, "codes:", panel["code"].nunique())
    print("window shapes:", Xs.shape, Xm.shape, Xl.shape)
    print("positive rate:", float((y == 1).mean()) if len(y) else None)
    if len(meta_df):
        print(
            "anchor years:",
            int(meta_df["anchor_year"].min()),
            "->",
            int(meta_df["anchor_year"].max()),
        )


if __name__ == "__main__":
    main()
