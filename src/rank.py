"""Per-year, per-bucket ranking + portfolio construction."""
import numpy as np
import pandas as pd
from .universe import ticker_buckets, load_config


def rank_year(pred: pd.DataFrame, year: int, cfg=None) -> pd.DataFrame:
    """
    Take Dec snapshot of year (or latest month in year), rank each bucket,
    cut bottom quartile, drop MDD > threshold, score-weight cap.
    """
    cfg = cfg or load_config()
    cut_rule = cfg["portfolio"]["cut_rule"]
    mdd_drop = cfg["portfolio"].get("drop_mdd_above")  # may be None
    cap = cfg["portfolio"]["score_weight_cap"]

    bk = ticker_buckets(cfg)
    snap = pred[pd.to_datetime(pred["date"]).dt.year == year]
    if snap.empty:
        return pd.DataFrame()
    # take latest row per ticker in that year
    snap = snap.sort_values("date").groupby("ticker").tail(1)
    rows = []
    for ticker, r in snap.iterrows():
        for bucket in bk.get(r["ticker"], []):
            rows.append({**r.to_dict(), "bucket": bucket})
    df = pd.DataFrame(rows)
    if df.empty:
        return df

    df["pred_combined"] = df[["pred_enet", "pred_xgb"]].mean(axis=1)

    out = []
    for bucket, g in df.groupby("bucket"):
        g = g.copy()
        if mdd_drop is not None:
            g = g[g["mdd"] <= mdd_drop]
        if g.empty:
            continue
        if cut_rule == "bottom_quartile":
            cutoff = g["pred_combined"].quantile(0.25)
            g = g[g["pred_combined"] > cutoff]
        if g.empty:
            continue
        # score-weight (shift to positive, then normalize)
        s = g["pred_combined"] - g["pred_combined"].min() + 1e-6
        w = s / s.sum()
        # cap
        w = np.minimum(w, cap)
        w = w / w.sum()
        g["weight"] = w.values
        g["rank_in_bucket"] = g["pred_combined"].rank(ascending=False).astype(int)
        out.append(g)
    if not out:
        return pd.DataFrame()
    ranked = pd.concat(out, ignore_index=True)
    ranked["year"] = year
    cols = ["year", "bucket", "ticker", "rank_in_bucket", "weight",
            "pred_combined", "pred_enet", "pred_xgb",
            "p_target", "sortino", "alpha", "mom", "cvar", "mdd",
            "fcf_yield", "dcf_upside"]
    cols = [c for c in cols if c in ranked.columns]
    return ranked[cols].sort_values(["bucket", "rank_in_bucket"]).reset_index(drop=True)
