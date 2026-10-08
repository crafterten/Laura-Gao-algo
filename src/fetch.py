"""Price + factor data fetching. LSE primary, yfinance fallback, Ken French for factors."""
import os
from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np
from dotenv import load_dotenv

from .universe import ROOT, load_config, all_tickers

load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

LSE_KEY = os.getenv("LSE_API_KEY")


_LSE_CLIENT = None

def _lse_client():
    global _LSE_CLIENT
    if _LSE_CLIENT is None and LSE_KEY:
        try:
            from lse import LSE
            _LSE_CLIENT = LSE(api_key=LSE_KEY)
        except Exception as e:
            print(f"  [lse init fail] {e}")
    return _LSE_CLIENT


def _lse_monthly(ticker: str, start: str) -> pd.DataFrame | None:
    """LSE candles endpoint. Returns [date, close] or None."""
    c = _lse_client()
    if c is None:
        return None
    try:
        bars = c.candles(ticker, timeframe="1mo", start=start, limit=5000)
        if not bars:
            return None
        df = pd.DataFrame(bars)
        df["date"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
        return df[["date", "close"]].sort_values("date").reset_index(drop=True)
    except Exception as e:
        print(f"  [lse fail {ticker}] {str(e)[:80]}")
        return None


def _yf_monthly(ticker: str, start: str) -> pd.DataFrame | None:
    try:
        import yfinance as yf
    except ImportError:
        return None
    try:
        df = yf.download(
            ticker, start=start, interval="1mo",
            auto_adjust=True, progress=False, threads=False
        )
        if df is None or df.empty:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.reset_index()
        df["date"] = pd.to_datetime(df["Date"])
        return df[["date", "Close"]].rename(columns={"Close": "close"}).dropna()
    except Exception as e:
        print(f"  [yf fail {ticker}] {e}")
        return None


def fetch_ticker(ticker: str, start: str, use_cache: bool = True) -> pd.DataFrame | None:
    cache = DATA_DIR / f"{ticker}.parquet"
    if use_cache and cache.exists():
        return pd.read_parquet(cache)
    df = _lse_monthly(ticker, start) if LSE_KEY else None
    if df is None or df.empty:
        df = _yf_monthly(ticker, start)
    if df is None or df.empty:
        print(f"  [SKIP] no data for {ticker}")
        return None
    df["ticker"] = ticker
    df = df.sort_values("date").reset_index(drop=True)
    df["ret"] = df["close"].pct_change()
    df.to_parquet(cache, index=False)
    return df


def fetch_universe(cfg=None, use_cache: bool = True) -> pd.DataFrame:
    cfg = cfg or load_config()
    start = cfg["history"]["start_date"]
    tickers = all_tickers(cfg)
    frames = []
    for i, t in enumerate(tickers):
        print(f"[{i+1}/{len(tickers)}] {t}")
        df = fetch_ticker(t, start, use_cache)
        if df is not None:
            frames.append(df)
    if not frames:
        raise RuntimeError("No tickers fetched")
    return pd.concat(frames, ignore_index=True)


def fetch_vix(start: str = "2010-01-01") -> pd.DataFrame:
    """Monthly VIX level + rolling 5y percentile. Via yfinance ^VIX."""
    cache = DATA_DIR / "vix.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    try:
        import yfinance as yf
        df = yf.download("^VIX", start=start, interval="1mo",
                         auto_adjust=False, progress=False, threads=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.reset_index()
        df["date"] = pd.to_datetime(df["Date"])
        df = df[["date", "Close"]].rename(columns={"Close": "vix"}).dropna()
        # rolling 60-month percentile (regime indicator)
        df["vix_pct_60m"] = df["vix"].rolling(60, min_periods=12).rank(pct=True)
        df.to_parquet(cache, index=False)
        return df
    except Exception as e:
        print(f"[vix fetch fail] {e}")
        return pd.DataFrame(columns=["date", "vix", "vix_pct_60m"])


def fetch_ff_momentum(start: str = "2010-01-01") -> pd.DataFrame:
    """Ken French FF3 + MOM monthly factors. Returns df indexed by month."""
    cache = DATA_DIR / "ff3_mom.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    from pandas_datareader.data import DataReader
    ff3 = DataReader("F-F_Research_Data_Factors", "famafrench", start=start)[0] / 100.0
    mom = DataReader("F-F_Momentum_Factor", "famafrench", start=start)[0] / 100.0
    mom.columns = ["MOM"]
    df = ff3.join(mom, how="inner").dropna()
    df.index = df.index.to_timestamp("M")
    df.index.name = "date"
    df = df.reset_index()
    df.to_parquet(cache, index=False)
    return df


if __name__ == "__main__":
    panel = fetch_universe()
    print(f"\nFetched {panel['ticker'].nunique()} tickers, {len(panel)} rows")
    print(panel.groupby("ticker")["date"].agg(["min", "max", "count"]).head(10))
    ff = fetch_ff_momentum()
    print(f"\nFF+MOM: {len(ff)} months, cols: {list(ff.columns)}")
