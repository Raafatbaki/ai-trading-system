from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from io import BytesIO
from pathlib import Path
import gzip
import time

import numpy as np
import pandas as pd
import requests

# ============================================================
# CONFIG — FROZEN KILL TEST
# ============================================================

SYMBOLS = [
    "BTCUSDT",
    "ETHUSDT",
    "SOLUSDT",
]

# Fixed before seeing results.
END_DATE = date(2026, 11, 21)
START_DATE = END_DATE - timedelta(days=89)

BASE_URL = "https://public.bybit.com/spot"

MAX_WORKERS = 5
MAX_RETRIES = 4
TIMEOUT = 60


# ============================================================
# PATHS
# ============================================================

OUTPUT_DIR = Path("data/strategy3_orderflow")

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

SUMMARY_FILE = OUTPUT_DIR / "download_summary.csv"


# ============================================================
# DATE RANGE
# ============================================================


def date_range(
    start: date,
    end: date,
):

    current = start

    while current <= end:

        yield current

        current += timedelta(days=1)


# ============================================================
# URL
# ============================================================


def build_url(
    symbol: str,
    day: date,
):

    day_text = day.isoformat()

    return f"{BASE_URL}/" f"{symbol}/" f"{symbol}_{day_text}.csv.gz"


# ============================================================
# DOWNLOAD
# ============================================================


def download_day(
    symbol: str,
    day: date,
):

    url = build_url(
        symbol,
        day,
    )

    for attempt in range(
        1,
        MAX_RETRIES + 1,
    ):

        try:

            response = requests.get(
                url,
                timeout=TIMEOUT,
            )

            if response.status_code == 404:

                return {
                    "status": "missing",
                    "symbol": symbol,
                    "day": day,
                    "url": url,
                }

            response.raise_for_status()

            raw = gzip.decompress(response.content)

            df = pd.read_csv(BytesIO(raw))

            return {
                "status": "ok",
                "symbol": symbol,
                "day": day,
                "url": url,
                "data": df,
                "compressed_bytes": len(response.content),
            }

        except Exception as exc:

            if attempt == MAX_RETRIES:

                return {
                    "status": "error",
                    "symbol": symbol,
                    "day": day,
                    "url": url,
                    "error": str(exc),
                }

            time.sleep(attempt * 2)


# ============================================================
# NORMALIZE + AGGREGATE ONE DAY
# ============================================================


def aggregate_day(
    symbol: str,
    day: date,
    df: pd.DataFrame,
):

    required = {
        "timestamp",
        "price",
        "volume",
        "side",
    }

    missing = required - set(df.columns)

    if missing:

        raise RuntimeError(
            f"{symbol} {day}: "
            f"missing columns {missing}. "
            f"Found: {list(df.columns)}"
        )

    df = df[
        [
            "timestamp",
            "price",
            "volume",
            "side",
        ]
    ].copy()

    df["timestamp"] = pd.to_numeric(
        df["timestamp"],
        errors="coerce",
    )

    df["price"] = pd.to_numeric(
        df["price"],
        errors="coerce",
    )

    df["volume"] = pd.to_numeric(
        df["volume"],
        errors="coerce",
    )

    df["side"] = df["side"].astype(str).str.strip().str.lower()

    df = df.dropna(
        subset=[
            "timestamp",
            "price",
            "volume",
        ]
    )

    df = df[
        df["side"].isin(
            [
                "buy",
                "sell",
            ]
        )
    ].copy()

    if df.empty:

        raise RuntimeError(f"{symbol} {day}: " f"no valid trades.")

    # Bybit Spot archive timestamp:
    # milliseconds since Unix epoch.
    df["timestamp"] = pd.to_datetime(
        df["timestamp"].astype("int64"),
        unit="ms",
        utc=True,
    )

    df = df.sort_values("timestamp").reset_index(drop=True)

    # ========================================================
    # TAKER BUY / SELL
    # ========================================================

    buy_mask = df["side"] == "buy"

    sell_mask = df["side"] == "sell"

    df["buy_volume"] = np.where(
        buy_mask,
        df["volume"],
        0.0,
    )

    df["sell_volume"] = np.where(
        sell_mask,
        df["volume"],
        0.0,
    )

    df["notional"] = df["price"] * df["volume"]

    df["buy_notional"] = np.where(
        buy_mask,
        df["notional"],
        0.0,
    )

    df["sell_notional"] = np.where(
        sell_mask,
        df["notional"],
        0.0,
    )

    df["buy_trade"] = buy_mask.astype(int)

    df["sell_trade"] = sell_mask.astype(int)

    # ========================================================
    # 1H AGGREGATION
    # ========================================================

    df["hour"] = df["timestamp"].dt.floor("h")

    hourly = (
        df.groupby(
            "hour",
            sort=True,
        )
        .agg(
            open=(
                "price",
                "first",
            ),
            high=(
                "price",
                "max",
            ),
            low=(
                "price",
                "min",
            ),
            close=(
                "price",
                "last",
            ),
            volume=(
                "volume",
                "sum",
            ),
            buy_volume=(
                "buy_volume",
                "sum",
            ),
            sell_volume=(
                "sell_volume",
                "sum",
            ),
            notional=(
                "notional",
                "sum",
            ),
            buy_notional=(
                "buy_notional",
                "sum",
            ),
            sell_notional=(
                "sell_notional",
                "sum",
            ),
            trades=(
                "volume",
                "size",
            ),
            buy_trades=(
                "buy_trade",
                "sum",
            ),
            sell_trades=(
                "sell_trade",
                "sum",
            ),
        )
        .reset_index()
        .rename(columns={"hour": "timestamp"})
    )

    # ========================================================
    # ORDER FLOW FEATURES
    # ========================================================

    volume_total = hourly["buy_volume"] + hourly["sell_volume"]

    notional_total = hourly["buy_notional"] + hourly["sell_notional"]

    trade_total = hourly["buy_trades"] + hourly["sell_trades"]

    hourly["volume_imbalance"] = np.where(
        volume_total > 0,
        (hourly["buy_volume"] - hourly["sell_volume"]) / volume_total,
        0.0,
    )

    hourly["notional_imbalance"] = np.where(
        notional_total > 0,
        (hourly["buy_notional"] - hourly["sell_notional"]) / notional_total,
        0.0,
    )

    hourly["trade_imbalance"] = np.where(
        trade_total > 0,
        (hourly["buy_trades"] - hourly["sell_trades"]) / trade_total,
        0.0,
    )

    return (
        hourly,
        len(df),
    )


# ============================================================
# MAIN
# ============================================================


def main():

    print()
    print("=" * 110)
    print("STRATEGY #3 — " "BYBIT SPOT ORDER FLOW 90-DAY KILL TEST")
    print("=" * 110)

    print()
    print(f"Period:  " f"{START_DATE} → {END_DATE}")

    print(f"Symbols: " f"{', '.join(SYMBOLS)}")

    print()

    jobs = []

    for symbol in SYMBOLS:

        for day in date_range(
            START_DATE,
            END_DATE,
        ):

            jobs.append(
                (
                    symbol,
                    day,
                )
            )

    results = []

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:

        futures = {
            executor.submit(
                download_day,
                symbol,
                day,
            ): (
                symbol,
                day,
            )
            for symbol, day in jobs
        }

        completed = 0

        for future in as_completed(futures):

            completed += 1

            result = future.result()

            results.append(result)

            symbol = result["symbol"]

            day = result["day"]

            status = result["status"]

            print(
                f"[{completed:>3}/"
                f"{len(jobs)}] "
                f"{symbol:<8} "
                f"{day} "
                f"{status}"
            )

    # ========================================================
    # PROCESS EACH SYMBOL
    # ========================================================

    summary_rows = []

    for symbol in SYMBOLS:

        symbol_results = [result for result in results if result["symbol"] == symbol]

        symbol_results = sorted(
            symbol_results,
            key=lambda x: x["day"],
        )

        hourly_tables = []

        total_trades = 0
        downloaded_days = 0
        missing_days = 0
        error_days = 0
        compressed_bytes = 0

        print()
        print("=" * 110)
        print(symbol)
        print("=" * 110)

        for result in symbol_results:

            if result["status"] == "missing":

                missing_days += 1
                continue

            if result["status"] == "error":

                error_days += 1

                print("ERROR " f"{result['day']}: " f"{result['error']}")

                continue

            downloaded_days += 1

            compressed_bytes += result["compressed_bytes"]

            hourly, trades = aggregate_day(
                symbol,
                result["day"],
                result["data"],
            )

            hourly_tables.append(hourly)

            total_trades += trades

        if not hourly_tables:

            raise RuntimeError(f"{symbol}: " f"no usable data.")

        combined = pd.concat(
            hourly_tables,
            ignore_index=True,
        )

        combined = (
            combined.sort_values("timestamp")
            .drop_duplicates(subset=["timestamp"])
            .reset_index(drop=True)
        )

        output_file = OUTPUT_DIR / f"{symbol}_orderflow_1h.csv"

        combined.to_csv(
            output_file,
            index=False,
        )

        expected_hours = downloaded_days * 24

        missing_hours = expected_hours - len(combined)

        size_mb = compressed_bytes / 1024 / 1024

        print()
        print(f"Downloaded days: " f"{downloaded_days}")

        print(f"Missing days:    " f"{missing_days}")

        print(f"Error days:      " f"{error_days}")

        print(f"Trades:          " f"{total_trades:,}")

        print(f"Hourly rows:     " f"{len(combined):,}")

        print(f"Missing hours:   " f"{missing_hours}")

        print(f"Downloaded:      " f"{size_mb:.1f} MB")

        print(f"Saved:           " f"{output_file}")

        summary_rows.append(
            {
                "symbol": symbol,
                "downloaded_days": downloaded_days,
                "missing_days": missing_days,
                "error_days": error_days,
                "trades": total_trades,
                "hourly_rows": len(combined),
                "missing_hours": missing_hours,
                "compressed_mb": size_mb,
                "first_hour": combined["timestamp"].min(),
                "last_hour": combined["timestamp"].max(),
            }
        )

    # ========================================================
    # SUMMARY
    # ========================================================

    summary = pd.DataFrame(summary_rows)

    summary.to_csv(
        SUMMARY_FILE,
        index=False,
    )

    print()
    print("=" * 110)
    print("DOWNLOAD SUMMARY")
    print("=" * 110)
    print()

    print(
        summary.to_string(
            index=False,
            float_format=lambda x: (f"{x:.2f}"),
        )
    )

    print()
    print(f"Saved summary: " f"{SUMMARY_FILE}")


if __name__ == "__main__":
    main()
