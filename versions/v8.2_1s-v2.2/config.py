"""Configuration for BTC & ETH Event Contract Python Prediction System."""
from pathlib import Path

PROJECT_DIR = Path(r"C:\Users\baby\Desktop\事件合约\py_event_contract")
DATA_DIR = PROJECT_DIR / "data"
CACHE_DIR = DATA_DIR / "cache"
RAW_DIR = DATA_DIR / "raw"
MODEL_DIR = PROJECT_DIR / "models"
REPORT_DIR = PROJECT_DIR / "reports"

for _d in (DATA_DIR, CACHE_DIR, RAW_DIR, MODEL_DIR, REPORT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

SYMBOLS = ["BTCUSDT", "ETHUSDT"]

# Event Contract horizons and payout ratios
HORIZON_MINUTES = 10
HORIZONS = [10, 30, 60]
PAYOUT_BY_HORIZON = {
    10: 0.80,   # Break-even win rate = 55.56%
    30: 0.85,   # Break-even win rate = 54.05%
    60: 0.85,   # Break-even win rate = 54.05%
}
PAYOUT_RATIO = PAYOUT_BY_HORIZON[HORIZON_MINUTES]
STAKE_PER_TRADE = 5.0
BREAKEVEN_WIN_RATE = 1.0 / (1.0 + PAYOUT_RATIO)

# Historical date ranges (latest complete daily data on Binance Vision: 2026-12-08)
MONTHS_TO_DOWNLOAD = [
    "2025-12", "2026-01", "2026-02", "2026-03", "2026-04", "2026-05",
    "2026-06", "2026-07", "2026-08", "2026-09", "2026-10", "2026-11",
]
DAILY_START = "2025-12-01"
DAILY_END = "2026-12-08"
DEC_DAILY_DATES = [f"2026-12-{d:02d}" for d in range(1, 9)]

# Strict 3-month out-of-sample backtest window (91 days)
TEST_START_UTC = "2026-09-09 00:00:00"
TEST_END_UTC = "2026-12-08 23:59:00"

VISION_BASE = "https://data.binance.vision"
