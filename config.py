"""Central configuration for the stock return predictor pipeline."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / "cache"
CACHE_DIR.mkdir(exist_ok=True)

# --- Universe ---
# Full S&P 500 is ~500 tickers; default to a manageable subset for fast iteration.
# Set N_TICKERS = None to use the full S&P 500 list.
N_TICKERS = 50
BENCHMARK = "SPY"

# --- Data window ---
START_DATE = "2012-01-01"
END_DATE = None  # None => today

# --- Features ---
MA_WINDOWS = [5, 10, 20, 50]
LAG_RETURNS = [1, 2, 3, 5, 10]
VOL_WINDOWS = [5, 10, 20]

# --- Train/test split (walk-forward) ---
TRAIN_END = "2021-12-31"
TEST_START = "2022-01-01"

# --- Model ---
RF_PARAMS = dict(
    n_estimators=400,
    max_depth=6,
    min_samples_leaf=50,
    max_features="sqrt",
    n_jobs=-1,
    random_state=42,
)

# --- Strategy ---
LONG_QUANTILE = 0.9   # go long top decile of predicted next-day return
SHORT_QUANTILE = 0.1  # go short bottom decile
MIN_NAMES_PER_SIDE = 3  # skip days where universe is too small for a side
TRANSACTION_COST_BPS = 5  # round-trip cost per rebalance, in basis points

# --- Monte Carlo ---
MC_N_SIMS = 5000
MC_BLOCK_SIZE = 10  # block bootstrap block length (days) to preserve autocorrelation
MC_HORIZON_DAYS = None  # None => same length as the test-period return series
RANDOM_SEED = 42
