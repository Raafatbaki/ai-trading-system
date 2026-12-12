from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR = Path("data/xgboost_1h")
OUTPUT_DIR = DATA_DIR / "features"
SUMMARY_FILE = OUTPUT_DIR / "feature_summary.csv"

SYMBOLS = [
    "BTCUSDT",
    "ETHUSDT",
    "SOLUSDT",
    "ADAUSDT",
    "DOGEUSDT",
    "LTCUSDT",
    "DOTUSDT",
    "FILUSDT",
    "ICPUSDT",
    "ARUSDT",
    "ETCUSDT",
]


# ============================================================
# INDICATORS
# ============================================================


def rsi(close: pd.Series, period: int = 14):

    delta = close.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / period,
        adjust=False,
        min_periods=period,
    ).mean()

    avg_loss = loss.ewm(
        alpha=1 / period,
        adjust=False,
        min_periods=period,
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    return 100 - (100 / (1 + rs))


def atr(df: pd.DataFrame, period: int = 14):

    previous_close = df["close"].shift(1)

    true_range = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - previous_close).abs(),
            (df["low"] - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    return true_range.ewm(
        alpha=1 / period,
        adjust=False,
        min_periods=period,
    ).mean()


def mfi(df: pd.DataFrame, period: int = 14):

    typical = (df["high"] + df["low"] + df["close"]) / 3

    money_flow = typical * df["volume"]

    direction = typical.diff()

    positive = money_flow.where(
        direction > 0,
        0.0,
    )

    negative = money_flow.where(
        direction < 0,
        0.0,
    )

    positive_sum = positive.rolling(period).sum()

    negative_sum = negative.rolling(period).sum()

    ratio = positive_sum / negative_sum.replace(
        0,
        np.nan,
    )

    return 100 - (100 / (1 + ratio))


# ============================================================
# BUILD FEATURES
# ============================================================


def build_features(
    df: pd.DataFrame,
) -> pd.DataFrame:

    df = df.copy()

    close = df["close"]

    # --------------------------------------------------------
    # RETURNS / MOMENTUM
    # --------------------------------------------------------

    df["ret_1h"] = close.pct_change(1)

    df["ret_3h"] = close.pct_change(3)

    df["ret_6h"] = close.pct_change(6)

    df["ret_12h"] = close.pct_change(12)

    df["ret_24h"] = close.pct_change(24)

    log_return = np.log(close / close.shift(1))

    # --------------------------------------------------------
    # RSI
    # --------------------------------------------------------

    df["rsi_14"] = rsi(close, 14) / 100.0

    # --------------------------------------------------------
    # ROC
    # --------------------------------------------------------

    df["roc_12"] = close / close.shift(12) - 1

    # --------------------------------------------------------
    # SMA DISTANCE
    # --------------------------------------------------------

    sma20 = close.rolling(20).mean()

    sma50 = close.rolling(50).mean()

    df["dist_sma20"] = close / sma20 - 1

    df["dist_sma50"] = close / sma50 - 1

    # --------------------------------------------------------
    # MACD
    # --------------------------------------------------------

    ema12 = close.ewm(
        span=12,
        adjust=False,
    ).mean()

    ema26 = close.ewm(
        span=26,
        adjust=False,
    ).mean()

    macd = ema12 - ema26

    signal = macd.ewm(
        span=9,
        adjust=False,
    ).mean()

    df["macd_pct"] = macd / close

    df["macd_hist_pct"] = (macd - signal) / close

    # --------------------------------------------------------
    # ATR
    # --------------------------------------------------------

    df["atr_14_pct"] = atr(df, 14) / close

    # --------------------------------------------------------
    # VOLATILITY
    # --------------------------------------------------------

    df["volatility_24h"] = log_return.rolling(24).std()

    df["volatility_168h"] = log_return.rolling(168).std()

    # --------------------------------------------------------
    # BOLLINGER POSITION
    # --------------------------------------------------------

    bb_mean = close.rolling(20).mean()

    bb_std = close.rolling(20).std()

    bb_upper = bb_mean + 2 * bb_std

    bb_lower = bb_mean - 2 * bb_std

    bb_width = bb_upper - bb_lower

    df["bollinger_position"] = (close - bb_lower) / bb_width.replace(
        0,
        np.nan,
    )

    # --------------------------------------------------------
    # VWAP DEVIATION — 24 HOURS
    # --------------------------------------------------------

    typical_price = (df["high"] + df["low"] + df["close"]) / 3

    volume_sum = df["volume"].rolling(24).sum()

    vwap24 = (typical_price * df["volume"]).rolling(24).sum() / volume_sum.replace(
        0,
        np.nan,
    )

    df["vwap_24h_deviation"] = close / vwap24 - 1

    # --------------------------------------------------------
    # OBV
    # --------------------------------------------------------

    direction = np.sign(close.diff())

    obv = (direction * df["volume"]).fillna(0).cumsum()

    volume_24 = df["volume"].rolling(24).sum()

    df["obv_24h_slope"] = (obv - obv.shift(24)) / volume_24.replace(
        0,
        np.nan,
    )

    # --------------------------------------------------------
    # MFI
    # --------------------------------------------------------

    df["mfi_14"] = mfi(df, 14) / 100.0

    # --------------------------------------------------------
    # VOLUME Z-SCORE
    # --------------------------------------------------------

    volume_mean = df["volume"].rolling(24).mean()

    volume_std = df["volume"].rolling(24).std()

    df["volume_zscore_24h"] = (df["volume"] - volume_mean) / volume_std.replace(
        0,
        np.nan,
    )

    # --------------------------------------------------------
    # CANDLE STRUCTURE
    # --------------------------------------------------------

    df["candle_range_pct"] = (df["high"] - df["low"]) / close

    df["candle_body_pct"] = (df["close"] - df["open"]) / df["open"]

    # ========================================================
    # TARGET
    #
    # Predict NEXT HOUR log return.
    # ========================================================

    df["target_next_1h"] = np.log(close.shift(-1) / close)

    return df


# ============================================================
# FEATURE LIST — FROZEN
# ============================================================

FEATURE_COLUMNS = [
    "ret_1h",
    "ret_3h",
    "ret_6h",
    "ret_12h",
    "ret_24h",
    "rsi_14",
    "roc_12",
    "dist_sma20",
    "dist_sma50",
    "macd_pct",
    "macd_hist_pct",
    "atr_14_pct",
    "volatility_24h",
    "volatility_168h",
    "bollinger_position",
    "vwap_24h_deviation",
    "obv_24h_slope",
    "mfi_14",
    "volume_zscore_24h",
    "candle_range_pct",
    "candle_body_pct",
]


# ============================================================
# PROCESS SYMBOL
# ============================================================


def process_symbol(
    symbol: str,
):

    input_file = DATA_DIR / f"{symbol}_spot_1h.csv"

    df = pd.read_csv(
        input_file,
        parse_dates=["timestamp"],
    )

    df = df.sort_values("timestamp").reset_index(drop=True)

    raw_rows = len(df)

    df = build_features(df)

    required = FEATURE_COLUMNS + ["target_next_1h"]

    df = (
        df.replace(
            [np.inf, -np.inf],
            np.nan,
        )
        .dropna(subset=required)
        .reset_index(drop=True)
    )

    output_file = OUTPUT_DIR / f"{symbol}_features.csv"

    df[
        [
            "timestamp",
            "open",
            "high",
            "low",
            "close",
            "volume",
        ]
        + FEATURE_COLUMNS
        + ["target_next_1h"]
    ].to_csv(
        output_file,
        index=False,
    )

    return {
        "symbol": symbol,
        "raw_rows": raw_rows,
        "usable_rows": len(df),
        "first_usable": (df["timestamp"].iloc[0]),
        "last_usable": (df["timestamp"].iloc[-1]),
        "features": len(FEATURE_COLUMNS),
    }


# ============================================================
# MAIN
# ============================================================


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    summaries = []

    print()
    print("=" * 100)
    print("STRATEGY #2 — " "XGBOOST 1H FEATURE BUILD")
    print("=" * 100)

    print()
    print(f"Frozen features: " f"{len(FEATURE_COLUMNS)}")

    for symbol in SYMBOLS:

        result = process_symbol(symbol)

        summaries.append(result)

        print(
            f"{symbol:<10} "
            f"usable={result['usable_rows']:>6,} | "
            f"{result['first_usable']} -> "
            f"{result['last_usable']}"
        )

    summary = pd.DataFrame(summaries)

    summary.to_csv(
        SUMMARY_FILE,
        index=False,
    )

    print()
    print("=" * 100)
    print("FEATURE SUMMARY")
    print("=" * 100)
    print()

    print(summary.to_string(index=False))

    common_start = summary["first_usable"].max()

    common_end = summary["last_usable"].min()

    print()
    print(f"Common usable start: " f"{common_start}")

    print(f"Common usable end:   " f"{common_end}")

    print()
    print(f"Saved: " f"{SUMMARY_FILE}")


if __name__ == "__main__":
    main()
