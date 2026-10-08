# Laura Gao portfolio model

Scores tickers across tech / consumer-disc / media / bonds using 6 risk-return features, finds nonlinear optimal combination via Elastic Net + XGBoost ensemble, and outputs year-by-year portfolio aligned to the glide path.

## Setup
```
pip install -r requirements.txt
```

## Run
```
python run.py --smoke       # 5-ticker sanity test
python run.py               # full universe, uses data/ cache
python run.py --refetch     # force re-download
```

## Outputs
- `outputs/year_by_year_plan.csv` — plan 2027–2041 per bucket
- `outputs/ranking_<latest>.csv` — latest full ranking
- `data/*.parquet` — cached prices + predictions + metrics

## Features
Each ticker scored on:
1. **p_target** — P(trailing 12m ret ≥ glide target), empirical
2. **sortino** — 36m rolling, MAR=0
3. **alpha** — Carhart FF3+MOM expanding, ≥60m, annualized
4. **mom** — 12-1 month total return
5. **cvar** — 95% monthly conditional VaR, 36m rolling
6. **mdd** — expanding max drawdown (full history)

Cross-sectional z-scored each month so no feature dominates. ML ensemble (ENet + XGB) predicts fwd 12m return. Rank per bucket, drop bottom quartile + MDD >50%, score-weight cap 25%.

## Data
LSE primary (key in `.env`), yfinance fallback. FF+MOM factors from Ken French library via pandas-datareader.
