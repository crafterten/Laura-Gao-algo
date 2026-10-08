"""Universe loader + bucket mapping."""
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]

def load_config():
    with open(ROOT / "config.yaml") as f:
        return yaml.safe_load(f)

def all_tickers(cfg=None):
    cfg = cfg or load_config()
    seen = set()
    out = []
    for bucket, tickers in cfg["universe"].items():
        for t in tickers:
            if t not in seen:
                seen.add(t)
                out.append(t)
    return out

def ticker_buckets(cfg=None):
    """ticker -> list of buckets it belongs to (some tickers in >1 bucket, e.g. META)."""
    cfg = cfg or load_config()
    m = {}
    for bucket, tickers in cfg["universe"].items():
        for t in tickers:
            m.setdefault(t, []).append(bucket)
    return m
