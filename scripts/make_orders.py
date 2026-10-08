"""Build 2027 opening orders CSV: $300k allocation, 80/20 equity/bond,
model weights + values overlay + dedupes."""
import sys
from pathlib import Path
import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CAPITAL = 300_000

BUCKETS = {"tech": 0.35, "consumer_disc": 0.25, "media": 0.20, "bonds": 0.20}

# Concentrated 15-ticker mode
TOP_N_PER_BUCKET = {"tech": 5, "consumer_disc": 4, "media": 3, "bonds": 3}

# Hand-pick overrides when model top-N conflicts with values/diversification
# (ticker list per bucket — if set, uses THIS not model top-N)
PICKS_OVERRIDE = {
    "tech": ["CRWD", "MU", "APP", "MRVL", "TSM"],   # drop INTC speculation, add TSM for geo-diverse
    "consumer_disc": ["EDU", "DUOL", "CCL", "TPR"], # 2 edtech (values), 1 cruise rebound, 1 luxury
    "media": ["SPOT", "RBLX", "WBD"],
    "bonds": ["IEF", "SHY", "EMB"],                 # duration match + short + yield
}

# Values overlay: multiplicative weight boost per ticker (post-model)
VALUE_BOOST = {
    "DUOL": 1.8, "EDU": 1.3, "LRN": 1.3,
    "RBLX": 1.3, "SPOT": 1.1, "NYT": 1.2,
    "TAL": 0.5,
}

# Bonds: user override for duration-match ladder (not model-driven)
BOND_OVERRIDE = {
    "IEF": 0.25, "SHY": 0.20, "TLT": 0.15, "EMB": 0.15,
    "HYG": 0.10, "TIP": 0.10, "SGOV": 0.05,
}

# Resolve duplicates (ticker appears in >1 bucket): assign to primary
PRIMARY_BUCKET = {"APP": "tech", "GOOGL": "media", "META": "media", "AMZN": "consumer_disc"}

MAX_SINGLE_NAME_PCT = 0.15  # concentrated 15-ticker: raise cap to 15%


def main():
    rank = pd.read_csv(ROOT / "outputs" / "ranking_2026.csv")

    # Deduplicate cross-bucket tickers
    for ticker, bucket in PRIMARY_BUCKET.items():
        mask = (rank["ticker"] == ticker) & (rank["bucket"] != bucket)
        rank = rank[~mask]

    # Normalize weights per bucket after dedup
    rank["weight"] = rank.groupby("bucket")["weight"].transform(lambda s: s / s.sum() if s.sum() > 0 else s)

    rows = []
    for bucket, pct in BUCKETS.items():
        bucket_cap = CAPITAL * pct
        n_target = TOP_N_PER_BUCKET.get(bucket)

        if bucket == "bonds":
            picks = PICKS_OVERRIDE["bonds"]
            weights = [BOND_OVERRIDE.get(t, 1.0) for t in picks]
            total = sum(weights)
            sub = pd.DataFrame({
                "ticker": picks,
                "bucket": bucket,
                "weight": [w / total for w in weights],
                "pred_combined": 0.0,
                "rank_in_bucket": list(range(1, len(picks) + 1)),
            })
        else:
            picks = PICKS_OVERRIDE.get(bucket)
            sub_full = rank[rank["bucket"] == bucket].copy()
            if picks:
                sub = sub_full[sub_full["ticker"].isin(picks)].copy()
                if sub.empty:
                    print(f"  WARN: no model rows for {bucket} picks {picks}, using equal-weight")
                    sub = pd.DataFrame({
                        "ticker": picks, "bucket": bucket,
                        "weight": [1 / len(picks)] * len(picks),
                        "pred_combined": 0.0, "rank_in_bucket": list(range(1, len(picks) + 1)),
                    })
            else:
                sub = sub_full.head(n_target).copy()
            # Apply values overlay to model weights
            sub["weight"] = sub.apply(
                lambda r: r.get("pred_combined", 0.1) * VALUE_BOOST.get(r["ticker"], 1.0),
                axis=1,
            )
            sub["weight"] = sub["weight"] / sub["weight"].sum()

        sub["dollar_target"] = sub["weight"] * bucket_cap
        for _, r in sub.iterrows():
            rows.append({
                "bucket": bucket,
                "ticker": r["ticker"],
                "rank_in_bucket": int(r.get("rank_in_bucket", 0)),
                "model_pred": round(r.get("pred_combined", 0), 4),
                "bucket_weight": round(r["weight"], 4),
                "dollar_target": round(r["dollar_target"], 2),
            })

    df = pd.DataFrame(rows)

    # Cap any single name at MAX_SINGLE_NAME_PCT
    cap = CAPITAL * MAX_SINGLE_NAME_PCT
    overcaps = df["dollar_target"] > cap
    overflow = (df.loc[overcaps, "dollar_target"] - cap).sum()
    df.loc[overcaps, "dollar_target"] = cap
    # Redistribute overflow proportionally across non-capped equity names
    non_capped = ~overcaps & (df["bucket"] != "bonds")
    if overflow > 0 and non_capped.sum() > 0:
        add = overflow * (df.loc[non_capped, "dollar_target"] / df.loc[non_capped, "dollar_target"].sum())
        df.loc[non_capped, "dollar_target"] += add

    # Drop near-zero positions (<$500) to reduce noise
    df = df[df["dollar_target"] >= 500].copy()

    # Fetch current prices
    print(f"Fetching current prices for {df['ticker'].nunique()} tickers...")
    tickers = df["ticker"].unique().tolist()
    prices = {}
    for t in tickers:
        try:
            hist = yf.Ticker(t).history(period="10d", interval="1d", auto_adjust=False)
            p = float(hist["Close"].iloc[-1]) if not hist.empty else None
            prices[t] = round(p, 2) if p else None
        except Exception as e:
            print(f"  [price fail {t}] {e}")
            prices[t] = None

    df["current_price"] = df["ticker"].map(prices)
    # Drop tickers with no price (delisted etc)
    dropped = df[df["current_price"].isna()]["ticker"].tolist()
    if dropped:
        print(f"  Dropped (no price / delisted): {dropped}")
    df = df.dropna(subset=["current_price"]).copy()
    df["shares"] = (df["dollar_target"] / df["current_price"]).round().astype("Int64")
    df["actual_dollars"] = (df["shares"] * df["current_price"]).round(2)
    df["action"] = "BUY"
    df["order_type"] = "MARKET"
    df["pct_of_port"] = (df["actual_dollars"] / CAPITAL * 100).round(2)

    df = df[[
        "bucket", "ticker", "action", "shares", "current_price",
        "actual_dollars", "pct_of_port", "dollar_target",
        "bucket_weight", "rank_in_bucket", "model_pred", "order_type",
    ]].sort_values(["bucket", "pct_of_port"], ascending=[True, False]).reset_index(drop=True)

    out = ROOT / "outputs" / "orders_2027_concentrated15.csv"
    df.to_csv(out, index=False)
    print(f"\nWrote: {out}")
    print(f"Positions: {len(df)}, total deployed: ${df['actual_dollars'].sum():,.0f} / ${CAPITAL:,.0f}")
    print(f"Cash residual: ${CAPITAL - df['actual_dollars'].sum():,.0f}")
    print()
    print("=== PREVIEW ===")
    pd.set_option("display.max_rows", None)
    pd.set_option("display.width", 200)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
