"""Entry point. Run: python run.py  [--refetch] [--smoke]"""
import sys
from src.plan import build_full_plan
from src.universe import load_config, all_tickers

if __name__ == "__main__":
    if "--smoke" in sys.argv:
        # Mutate config in-memory for smoke test: 5 tickers only
        import src.universe as U
        orig = U.load_config
        def smoke_cfg():
            c = orig()
            c["universe"] = {
                "tech": ["AAPL", "MSFT", "NVDA"],
                "bonds": ["TLT", "IEF"],
            }
            return c
        U.load_config = smoke_cfg
    force = "--refetch" in sys.argv
    build_full_plan(force_refetch=force)
