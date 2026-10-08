"""Six-metric computations. All operate on monthly return series."""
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


def compute_all(panel: pd.DataFrame, ff: pd.DataFrame, target_annual: float = 0.07,
                vix: pd.DataFrame = None) -> pd.DataFrame:
    """
    Input panel: columns [date, ticker, close, ret].
    Returns metrics panel: [date, ticker, p_target, sortino, alpha, mom, cvar, mdd, vix, vix_pct_60m, fwd_12m_ret].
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
