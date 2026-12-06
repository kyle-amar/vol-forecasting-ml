"""Default settings of the study."""

# Stocks and ETFs with a full history since 2005 (survivorship bias acknowledged in the README).
TICKERS = [
    # Index and asset-class ETFs
    "SPY", "QQQ", "IWM", "DIA", "EFA", "EEM", "TLT", "GLD",
    # Large US stocks
    "AAPL", "MSFT", "AMZN", "GOOGL", "INTC", "CSCO", "ORCL", "IBM",
    "JPM", "BAC", "WFC", "C", "GS", "AXP",
    "XOM", "CVX", "COP",
    "JNJ", "PFE", "MRK", "ABT", "AMGN", "LLY", "UNH",
    "PG", "KO", "PEP", "WMT", "COST", "HD", "LOW", "MCD", "NKE", "SBUX",
    "DIS", "T", "VZ", "BA", "CAT", "GE", "MMM", "HON", "UPS",
]
VIX_TICKER = "^VIX"

START = "2005-01-01"
END = "2025-12-31"

FIRST_TEST_YEAR = 2010   # walk-forward: first out-of-sample year
VALIDATION_FRACTION = 0.2  # last 20% of training dates used to choose the penalty

RIDGE_ALPHAS = [0.01, 0.1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5]  # sklearn Ridge penalty is not scaled by n
LASSO_ALPHAS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]

MIN_VARIANCE = 1e-8  # floor on daily variance (avoids log(0) on flat days)
