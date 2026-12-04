# Laura Gao portfolio model

Ranks tickers inside four buckets (tech / consumer discretionary / media / bonds) using 8 risk, return and valuation features. An Elastic Net + XGBoost ensemble, trained walk-forward, predicts each ticker's forward 12-month return. `make_orders.py` turns the ranking into a concentrated 15-name opening book for 2027.

## Setup
```
pip install -r requirements.txt
```
Put your LSE key in `.env` (never committed):
```
LSE_API_KEY=...
```

## Run
```
python run.py --smoke            # 5-ticker sanity test
python run.py                    # full universe, uses data/ cache
python run.py --refetch          # force re-download of prices + fundamentals
python scripts/make_orders.py    # build the 2027 order CSV from the latest ranking
```

## Pipeline
1. **Fetch** (`src/fetch.py`): monthly prices, Fama-French 3 + momentum factors, VIX, and quarterly fundamentals.
2. **Metrics** (`src/metrics.py`): compute the 8 features per ticker per month.
3. **Train** (`src/train.py`): z-score features cross-sectionally each month, walk-forward train ENet + XGB (train from 2013, test from 2021, retrain yearly).
4. **Rank** (`src/rank.py`): latest-year snapshot, rank within each bucket, cut the bottom quartile, score-weight with a 25% cap.
5. **Orders** (`scripts/make_orders.py`): apply bucket splits, hand picks, values overlay and the single-name cap, fetch live prices, write share counts.

## Features
| # | Feature | What it measures |
|---|---|---|
| 1 | `p_target` | Parametric P(12m return ≥ glide-path target), lognormal fit over trailing 36m |
| 2 | `sortino` | 36m rolling Sortino, MAR = 0 |
| 3 | `alpha` | Carhart (FF3 + MOM) alpha, expanding window, ≥60 months, annualized |
| 4 | `mom` | 12-1 month momentum |
| 5 | `cvar` | 95% monthly CVaR, 36m rolling |
| 6 | `mdd` | Expanding max drawdown |
| 7 | `fcf_yield` | Trailing-12m free cash flow / market cap |
| 8 | `dcf_upside` | Two-stage DCF equity value / market cap − 1 |

VIX level and its 60-month percentile are added as regime (time-series) features.

### Valuation features (FCF yield + DCF upside)
- **Data:** LSE `financial_reports` (metrics reports) first, yfinance cash flow statement as fallback. Cached to `data/fundamentals.parquet`.
- **Point-in-time:** each month uses only the latest filing with `filing_date` ≤ that month (yfinance rows assume a 60-day filing lag). No look-ahead.
- **TTM FCF:** rolling sum of the last 4 quarterly FCFs.
- **DCF:** 10-year projection at the ticker's own 5-year historical FCF growth, clipped to [−5%, +25%], then a Gordon terminal value at 2.5% growth.
- **WACC by bucket:** tech 10%, consumer discretionary 9%, media 9%, bonds none (no DCF).
- **Sanity clips:** |FCF yield| > 30% → NaN (catches ADRs with foreign-currency financials vs USD market cap, e.g. TSM). DCF upside outside [−95%, +1000%] → NaN. Negative FCF → no DCF.
- **Missing values:** median-filled per month, so bonds and tickers without fundamentals get a neutral score.

All settings live under `valuation:` in `config.yaml`.

## Portfolio construction (`scripts/make_orders.py`)
- **Capital:** $300,000 opening deposit.
- **Buckets:** tech 35%, consumer discretionary 25%, media 20%, bonds 20%.
- **15 names:** tech CRWD, MU, APP, MRVL, TSM · consumer EDU, DUOL, CCL, TPR · media SPOT, RBLX, WBD · bonds IEF, SHY, EMB.
- **Weights:** model prediction × values overlay (e.g. DUOL 1.8×, EDU 1.3×, RBLX 1.3×), normalized within bucket. Bonds use a fixed duration-matched split (IEF / SHY / EMB).
- **Cap:** 15% max per name. Overflow is redistributed across uncapped equities.
- **Prices:** LSE daily candles → yfinance → last cached close.

## Goal
- **Deposits:** $300k in 2027 + $150k in 2028.
- **Withdrawals:** $80k/yr for 2033–2042 ($800k total).
- **Minimum flat CAGR:** ≈6.0%.
- **Glide path:** 8% (2027) → 4% (2041), linear. This ends with ≈$54k left over and peaks at ≈$669k at the end of 2032.

| Range | Required CAGR (linear glide) |
|---|---|
| 2027–2032 growth phase | 7.28% |
| 2033–2041 payout phase | 5.14% |
| 2027–2041 whole plan | 5.99% |

## Outputs
- `outputs/orders_2027_concentrated15.csv`: **current portfolio** (shares, prices, $ and % per name)
- `outputs/ranking_<year>.csv`: full per-bucket model ranking, including feature values
- `outputs/orders_2027_opening.csv`, `outputs/year_by_year_plan.csv`, `outputs/ranking_2025.csv`: older versions, kept for reference
- `data/*.parquet`: local cache only (not committed)

## Data sources
LSE (London Strategic Edge) is the primary source for prices and fundamentals, with yfinance as fallback. Fama-French factors come from the Ken French library via pandas-datareader.
