"""Latest-year ranking only (no future-year rollup per user request)."""
import pandas as pd
from pathlib import Path
from .universe import load_config, ROOT
from .fetch import fetch_universe, fetch_ff_momentum, fetch_vix, fetch_fundamentals
from .metrics import compute_all
from .universe import ticker_buckets
from .train import walk_forward
from .rank import rank_year


def build_full_plan(force_refetch: bool = False) -> dict:
    cfg = load_config()
    out_dir = ROOT / cfg["output_dir"]
    out_dir.mkdir(exist_ok=True)

    print("[1/5] fetch panel...")
    panel = fetch_universe(cfg, use_cache=not force_refetch)
    print(f"      {panel['ticker'].nunique()} tickers, {len(panel)} rows")

    print("[2/5] fetch FF+MOM + VIX + fundamentals...")
    ff = fetch_ff_momentum()
    vix = fetch_vix() if cfg["ml"].get("include_vix_regime") else None
    fund = fetch_fundamentals(cfg, use_cache=not force_refetch)
    print(f"      fundamentals: {fund['ticker'].nunique() if not fund.empty else 0} tickers, {len(fund)} rows")

    targets = cfg["glide_path_targets"]
    median_target = sorted(targets.values())[len(targets) // 2]

    print(f"[3/5] compute metrics (p_target vs {median_target:.2%})...")
    met = compute_all(panel, ff, target_annual=median_target, vix=vix,
                      fundamentals=fund, cfg=cfg, ticker_bucket_map=ticker_buckets(cfg))
    met.to_parquet(ROOT / "data" / "metrics_panel.parquet")

    print("[4/5] walk-forward train...")
    pred = walk_forward(met, test_start_year=cfg["ml"]["walk_forward_test_start"])
    pred.to_parquet(ROOT / "data" / "predictions.parquet")

    print("[5/5] latest-year ranking...")
    latest = int(pred["year"].max())
    latest_rank = rank_year(pred, latest, cfg)
    latest_csv = out_dir / f"ranking_{latest}.csv"
    latest_rank.to_csv(latest_csv, index=False)
    print(f"\nWrote: {latest_csv}  ({len(latest_rank)} rows)")

    return {"latest": latest_rank, "pred": pred, "metrics": met, "year": latest}


if __name__ == "__main__":
    import sys
    force = "--refetch" in sys.argv
    build_full_plan(force_refetch=force)
