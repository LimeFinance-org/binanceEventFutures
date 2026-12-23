"""
Fast multi-threaded downloader for Multi-Pair Spot/Futures Basket & Mark Open (2025-12 .. 2026-12-08):
  - Spot 1m   : BTCFDUSD, BTCUSDC, ETHFDUSD, ETHUSDC, ETHBTC (open, close, quote_volume, taker_buy_quote_volume)
  - Futures 1m: BTCUSDC, ETHUSDC, SOLUSDT, BTCDOMUSDT (open, close, quote_volume, taker_buy_quote_volume)
  - MarkPrice : BTCUSDT, ETHUSDT (open, high, low, close)
Saves compact float32 parquet to data/cache/multipair_1m.parquet (~25 MB).
"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd
from config import CACHE_DIR
from download_data import download_kline_series

OUT_PATH = CACHE_DIR / "multipair_1m.parquet"

SPECS = [
    ("BTCFDUSD",   "spot",    "klines",          ["open_time", "open", "close", "quote_volume", "taker_buy_quote_volume"], "sp_btcfdusd"),
    ("BTCUSDC",    "spot",    "klines",          ["open_time", "open", "close", "quote_volume", "taker_buy_quote_volume"], "sp_btcusdc"),
    ("ETHFDUSD",   "spot",    "klines",          ["open_time", "open", "close", "quote_volume", "taker_buy_quote_volume"], "sp_ethfdusd"),
    ("ETHUSDC",    "spot",    "klines",          ["open_time", "open", "close", "quote_volume", "taker_buy_quote_volume"], "sp_ethusdc"),
    ("ETHBTC",     "spot",    "klines",          ["open_time", "open", "close", "quote_volume", "taker_buy_quote_volume"], "sp_ethbtc"),
    ("BTCUSDC",    "futures", "klines",          ["open_time", "open", "close", "quote_volume", "taker_buy_quote_volume"], "fu_btcusdc"),
    ("ETHUSDC",    "futures", "klines",          ["open_time", "open", "close", "quote_volume", "taker_buy_quote_volume"], "fu_ethusdc"),
    ("SOLUSDT",    "futures", "klines",          ["open_time", "open", "close", "quote_volume", "taker_buy_quote_volume"], "fu_sol"),
    ("BTCDOMUSDT", "futures", "klines",          ["open_time", "open", "close", "quote_volume", "taker_buy_quote_volume"], "fu_btcdom"),
    ("BTCUSDT",    "futures", "markPriceKlines", ["open_time", "open", "high", "low"],                                     "mk_btc"),
    ("ETHUSDT",    "futures", "markPriceKlines", ["open_time", "open", "high", "low"],                                     "mk_eth"),
]

def main():
    t0 = time.time()
    base_idx = pd.read_parquet(CACHE_DIR / "BTCUSDT_1m.parquet", columns=["timestamp_utc"]).index
    frames = []
    for sym, mkt, dt, cols, pref in SPECS:
        ts = time.time()
        try:
            df = download_kline_series(sym, mkt, dt, cols, pref)
            frames.append(df.reindex(base_idx))
            print(f"  [{pref:12s}] {len(df):,} rows ({time.time()-ts:.1f}s)", flush=True)
        except Exception as e:
            print(f"  [{pref:12s}] SKIP: {e}", flush=True)

    out = pd.concat(frames, axis=1)
    out.to_parquet(OUT_PATH, engine="pyarrow", compression="snappy")
    print(f"Saved {OUT_PATH} {out.shape} ({OUT_PATH.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
