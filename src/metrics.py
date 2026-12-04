"""Feature computations (6 risk-return + 2 valuation). Monthly return series + quarterly fundamentals."""
import numpy as np
import pandas as pd
import statsmodels.api as sm


def rolling_p_target(ret: pd.Series, target_annual: float, lookback: int = 36) -> pd.Series:
    """Parametric P(12m fwd return >= target_annual).
    Model monthly log-returns as iid Normal(mu, sigma^2) over trailing `lookback`.
    Then 12m log-return ~ Normal(12*mu, 12*sigma^2).
    P(ret_12m >= target) = 1 - Phi( (log(1+target) - 12*mu) / (sigma*sqrt(12)) ).
    """
    from scipy.stats import norm
    log_ret = np.log1p(ret)
    def _p(x):
        x = pd.Series(x).dropna()
        if len(x) < 12:
            return np.nan
        mu = x.mean()
        sd = x.std(ddof=1)
        if sd <= 0:
            return np.nan
        z = (np.log1p(target_annual) - 12 * mu) / (sd * np.sqrt(12))
        return 1.0 - norm.cdf(z)
    return log_ret.rolling(lookback).apply(_p, raw=False)


def sortino(ret: pd.Series, mar: float = 0.0, window: int = 36) -> pd.Series:
    excess = ret - mar
    def _s(x):
        x = pd.Series(x).dropna()
        if len(x) < 12:
            return np.nan
        downside = x[x < 0]
        if len(downside) == 0 or downside.std() == 0:
            return np.nan
        return (x.mean() / downside.std()) * np.sqrt(12)
    return excess.rolling(window).apply(_s, raw=False)


def carhart_alpha(ret: pd.Series, ff: pd.DataFrame, min_months: int = 60) -> pd.Series:
    """Expanding Carhart alpha (monthly, annualized). ff has Mkt-RF, SMB, HML, MOM, RF."""
    orig_index = ret.index
    r = ret.copy()
    r.index = pd.to_datetime(r.index).to_period("M")
    ff2 = ff.copy()
    ff2["period"] = pd.to_datetime(ff2["date"]).dt.to_period("M")
    ff2 = ff2.set_index("period").drop(columns=["date"])
    df = pd.DataFrame({"ret": r}).join(ff2, how="inner")
    df["excess"] = df["ret"] - df["RF"]
    out = pd.Series(index=df.index, dtype=float)
    X_cols = ["Mkt-RF", "SMB", "HML", "MOM"]
    for i in range(min_months, len(df) + 1):
        sub = df.iloc[:i].dropna()
        if len(sub) < min_months:
            continue
        try:
            X = sm.add_constant(sub[X_cols])
            res = sm.OLS(sub["excess"], X).fit()
            out.iloc[i - 1] = res.params["const"] * 12
        except Exception:
            continue
    # Map back to original datetime index
    out.index = out.index.to_timestamp("M") + pd.offsets.MonthBegin(0) - pd.offsets.MonthBegin(1)
    return out.reindex(orig_index, method="nearest", tolerance=pd.Timedelta(days=15))


def momentum_12_1(ret: pd.Series) -> pd.Series:
    """12-month total return skipping most recent month."""
    log_ret = np.log1p(ret)
    cum = log_ret.rolling(11).sum().shift(1)  # months t-12 to t-2
    return np.expm1(cum)


def cvar(ret: pd.Series, conf: float = 0.95, window: int = 36) -> pd.Series:
    """Conditional VaR at `conf` level. Monthly, negative-is-bad convention."""
    def _c(x):
        x = pd.Series(x).dropna()
        if len(x) < 12:
            return np.nan
        var_cut = np.quantile(x, 1 - conf)
        tail = x[x <= var_cut]
        if len(tail) == 0:
            return np.nan
        return tail.mean()
    return ret.rolling(window).apply(_c, raw=False)


def max_drawdown(ret: pd.Series) -> pd.Series:
    """Expanding MDD from inception. Returns max observed drawdown as positive number."""
    cum = (1 + ret.fillna(0)).cumprod()
    peak = cum.expanding().max()
    dd = (cum / peak) - 1
    return (-dd).expanding().max()


def _ttm_fcf(fund_tkr: pd.DataFrame) -> pd.DataFrame:
    """Trailing-12m FCF per filing_date (sum of last 4 quarterly FCFs available at that filing)."""
    g = fund_tkr.sort_values("filing_date").copy()
    g["fcf_ttm"] = g["fcf"].rolling(4, min_periods=1).sum()
    return g


def _dcf_equity_value(fcf_ttm: float, g1: float, g_term: float, wacc: float, years: int) -> float:
    """Two-stage DCF. Stage 1: fcf grows at g1 for `years`. Terminal: Gordon with g_term.
    Returns equity value (NaN if invalid)."""
    if fcf_ttm is None or np.isnan(fcf_ttm) or wacc <= g_term or wacc <= 0:
        return np.nan
    if fcf_ttm <= 0:
        # Negative FCF: skip DCF (meaningless)
        return np.nan
    pv = 0.0
    f = fcf_ttm
    for y in range(1, years + 1):
        f = f * (1 + g1)
        pv += f / ((1 + wacc) ** y)
    terminal_fcf = f * (1 + g_term)
    terminal_val = terminal_fcf / (wacc - g_term)
    pv += terminal_val / ((1 + wacc) ** years)
    return pv


def compute_valuation(panel: pd.DataFrame, fund: pd.DataFrame, cfg: dict,
                      ticker_bucket_map: dict) -> pd.DataFrame:
    """Compute monthly fcf_yield + dcf_upside per [date, ticker] using point-in-time fundamentals.
    Returns [date, ticker, fcf_yield, dcf_upside]."""
    vcfg = cfg.get("valuation", {})
    wacc_map = vcfg.get("dcf_wacc_by_bucket", {})
    g_term = vcfg.get("dcf_terminal_growth", 0.025)
    years = vcfg.get("dcf_projection_years", 10)
    cap_lo = vcfg.get("dcf_growth_cap_low", -0.05)
    cap_hi = vcfg.get("dcf_growth_cap_high", 0.25)
    lookback_q = vcfg.get("dcf_growth_lookback_years", 5) * 4

    out_rows = []
    panel_dates_by_tkr = panel.groupby("ticker")["date"].apply(lambda s: sorted(s.unique())).to_dict()

    for tkr, fg in fund.groupby("ticker"):
        pdates = panel_dates_by_tkr.get(tkr, [])
        if not pdates:
            continue
        g = _ttm_fcf(fg).sort_values("filing_date")
        # per-ticker historical FCF growth (geometric)
        fcf_series = g["fcf_ttm"].dropna()
        if len(fcf_series) >= 4:
            start_val = fcf_series.iloc[-min(lookback_q, len(fcf_series))]
            end_val = fcf_series.iloc[-1]
            n_q = min(lookback_q, len(fcf_series)) - 1
            if start_val > 0 and end_val > 0 and n_q > 0:
                g1 = (end_val / start_val) ** (4.0 / n_q) - 1.0
            else:
                g1 = 0.05
        else:
            g1 = 0.05
        g1 = float(np.clip(g1, cap_lo, cap_hi))

        buckets = ticker_bucket_map.get(tkr, [])
        # Use primary bucket's WACC (first in list); None = no DCF
        wacc = None
        for b in buckets:
            w = wacc_map.get(b)
            if w is not None:
                wacc = float(w)
                break

        # For each panel date, find latest filing_date <= panel date
        gi = g.reset_index(drop=True)
        filings = gi["filing_date"].values
        for pd_ in pdates:
            idx = np.searchsorted(filings, np.datetime64(pd.Timestamp(pd_)), side="right") - 1
            if idx < 0:
                continue
            row = gi.iloc[idx]
            fcf_ttm = row["fcf_ttm"]
            mcap = row["market_cap"]
            if mcap is None or mcap <= 0 or pd.isna(fcf_ttm):
                continue
            fcf_yield = fcf_ttm / mcap
            # Sanity clip: FCF yields outside [-30%, 30%] are almost certainly unit mismatches
            # (e.g. ADRs with TWD/HKD financials vs USD mcap). Set to NaN → median-fill.
            if abs(fcf_yield) > 0.30:
                fcf_yield = np.nan
            dcf_up = np.nan
            if wacc is not None and not np.isnan(fcf_yield):
                eq_val = _dcf_equity_value(fcf_ttm, g1, g_term, wacc, years)
                if not np.isnan(eq_val):
                    dcf_up = eq_val / mcap - 1.0
                    # Clip DCF upside to [-95%, 10x]
                    if dcf_up < -0.95 or dcf_up > 10.0:
                        dcf_up = np.nan
            out_rows.append({
                "date": pd.Timestamp(pd_),
                "ticker": tkr,
                "fcf_yield": float(fcf_yield) if not np.isnan(fcf_yield) else np.nan,
                "dcf_upside": float(dcf_up) if not np.isnan(dcf_up) else np.nan,
            })
    return pd.DataFrame(out_rows)


def compute_all(panel: pd.DataFrame, ff: pd.DataFrame, target_annual: float = 0.07,
                vix: pd.DataFrame = None,
                fundamentals: pd.DataFrame = None,
                cfg: dict = None,
                ticker_bucket_map: dict = None) -> pd.DataFrame:
    """
    Input panel: columns [date, ticker, close, ret].
    Returns metrics panel: [date, ticker, p_target, sortino, alpha, mom, cvar, mdd, fcf_yield, dcf_upside, vix, vix_pct_60m, fwd_12m_ret].
    """
    rows = []
    for tkr, g in panel.groupby("ticker"):
        g = g.sort_values("date").set_index("date")
        r = g["ret"]
        m = pd.DataFrame(index=r.index)
        m["ticker"] = tkr
        m["p_target"] = rolling_p_target(r, target_annual)
        m["sortino"] = sortino(r)
        try:
            m["alpha"] = carhart_alpha(r, ff)
        except Exception:
            m["alpha"] = np.nan
        m["mom"] = momentum_12_1(r)
        m["cvar"] = cvar(r)
        m["mdd"] = max_drawdown(r)
        # Forward 12m label
        fwd = (1 + r).shift(-12).rolling(12).apply(np.prod, raw=True) - 1
        # Easier: compound next 12 forward returns
        m["fwd_12m_ret"] = (1 + r.shift(-1)).rolling(12).apply(np.prod, raw=True).shift(-11) - 1
        rows.append(m.reset_index())
    out = pd.concat(rows, ignore_index=True)
    # Merge valuation features (ticker-date level, point-in-time filtered)
    if fundamentals is not None and not fundamentals.empty and cfg is not None and ticker_bucket_map:
        val = compute_valuation(out[["date", "ticker"]], fundamentals, cfg, ticker_bucket_map)
        if not val.empty:
            out = out.merge(val, on=["date", "ticker"], how="left")
        else:
            out["fcf_yield"] = np.nan
            out["dcf_upside"] = np.nan
    else:
        out["fcf_yield"] = np.nan
        out["dcf_upside"] = np.nan
    # Median-fill per date for bonds/missing (neutral signal)
    for col in ["fcf_yield", "dcf_upside"]:
        out[col] = out.groupby("date")[col].transform(lambda s: s.fillna(s.median()))
    # Merge VIX regime (shared across tickers at same date)
    if vix is not None and not vix.empty:
        v = vix.copy()
        v["date_m"] = pd.to_datetime(v["date"]).dt.to_period("M")
        out["date_m"] = pd.to_datetime(out["date"]).dt.to_period("M")
        v = v[["date_m", "vix", "vix_pct_60m"]].drop_duplicates(subset=["date_m"])
        out = out.merge(v, on="date_m", how="left").drop(columns=["date_m"])
    else:
        out["vix"] = np.nan
        out["vix_pct_60m"] = np.nan
    return out


if __name__ == "__main__":
    from .fetch import fetch_universe, fetch_ff_momentum
    panel = fetch_universe()
    ff = fetch_ff_momentum()
    met = compute_all(panel, ff)
    print(met.head())
    print(f"Rows: {len(met)}, non-null alpha: {met['alpha'].notna().sum()}")
