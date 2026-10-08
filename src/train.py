"""Walk-forward Elastic Net + XGBoost on 6-feature panel."""
import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNetCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error

CROSS_FEATURES = ["p_target", "sortino", "alpha", "mom", "cvar", "mdd", "fcf_yield", "dcf_upside"]
# VIX is a time-series regime var, same across tickers at date t.
# Keep OUT of cross-section z-score (would be zeroed).
TS_FEATURES = ["vix_pct_60m"]
FEATURES = CROSS_FEATURES + TS_FEATURES


def zscore_cross_section(df: pd.DataFrame, cols=None) -> pd.DataFrame:
    """Per-month cross-sectional z-score so no feature dominates."""
    cols = cols or CROSS_FEATURES
    out = df.copy()
    def _z(g):
        for c in cols:
            s = g[c]
            mu, sd = s.mean(), s.std(ddof=0)
            g[c] = (s - mu) / sd if sd and sd > 0 else 0.0
        return g
    return out.groupby("date", group_keys=False).apply(_z)


def _xgb_fit(X_tr, y_tr):
    try:
        from xgboost import XGBRegressor
    except ImportError:
        return None
    m = XGBRegressor(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
        objective="reg:squarederror", n_jobs=-1, verbosity=0,
    )
    m.fit(X_tr, y_tr)
    return m


def walk_forward(met: pd.DataFrame, test_start_year: int = 2021) -> pd.DataFrame:
    """
    Walk-forward: for each year Y >= test_start_year, train on all data
    through Y-1, predict all months of Y. Return panel with predictions.
    """
    met = met.sort_values(["ticker", "date"]).copy()
    met["alpha"] = met.groupby("ticker")["alpha"].ffill()
    met["alpha"] = met["alpha"].fillna(0.0)
    # ffill valuation per-ticker (quarterly cadence)
    for c in ["fcf_yield", "dcf_upside"]:
        if c in met.columns:
            met[c] = met.groupby("ticker")[c].ffill()
            met[c] = met[c].fillna(met[c].median())
    # VIX ffill (lag-safe since VIX is shared time-series)
    met["vix_pct_60m"] = met["vix_pct_60m"].ffill().fillna(0.5)
    df = met.dropna(subset=CROSS_FEATURES).copy()
    df["year"] = pd.to_datetime(df["date"]).dt.year
    df = zscore_cross_section(df)

    results = []
    years = sorted(df["year"].unique())
    years = [y for y in years if y >= test_start_year]

    for Y in years:
        train = df[(df["year"] < Y) & df["fwd_12m_ret"].notna()]
        test = df[df["year"] == Y]
        if len(train) < 500 or len(test) == 0:
            continue
        X_tr, y_tr = train[FEATURES].values, train["fwd_12m_ret"].values
        X_te = test[FEATURES].values

        enet = ElasticNetCV(l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9], cv=5, max_iter=5000)
        enet.fit(X_tr, y_tr)
        p_enet = enet.predict(X_te)

        xgb = _xgb_fit(X_tr, y_tr)
        p_xgb = xgb.predict(X_te) if xgb is not None else np.full_like(p_enet, np.nan)

        pred = test.copy()
        pred["pred_enet"] = p_enet
        pred["pred_xgb"] = p_xgb
        pred["enet_alpha"] = enet.alpha_
        pred["enet_l1"] = enet.l1_ratio_
        pred["enet_coefs"] = [dict(zip(FEATURES, enet.coef_))] * len(pred)
        results.append(pred)
        has_label = test["fwd_12m_ret"].notna()
        rmse_e = np.sqrt(mean_squared_error(test.loc[has_label, "fwd_12m_ret"], p_enet[has_label.values])) if has_label.sum() > 10 else np.nan
        rmse_x = np.sqrt(mean_squared_error(test.loc[has_label, "fwd_12m_ret"], p_xgb[has_label.values])) if xgb and has_label.sum() > 10 else np.nan
        print(f"  {Y}: train n={len(train)}, test n={len(test)}, "
              f"enet_rmse={rmse_e:.4f}, xgb_rmse={rmse_x:.4f}, "
              f"enet_coefs={dict(zip(FEATURES, np.round(enet.coef_, 3)))}")

    return pd.concat(results, ignore_index=True) if results else pd.DataFrame()
