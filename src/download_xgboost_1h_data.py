from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import time

import pandas as pd
import requests

# ============================================================
# CONFIG
# ============================================================

BASE_URL = "https://api.bybit.com"
ENDPOINT = "/v5/market/kline"

CATEGORY = "spot"
INTERVAL = "60"
LIMIT = 1000

REQUEST_DELAY_SECONDS = 0.08
MAX_RETRIES = 5


# ============================================================
# PATHS
# ============================================================

REFERENCE_DIR = Path("data/reference_tsmom")

UNIVERSE_FILE = REFERENCE_DIR / "universe_screen.csv"

OUTPUT_DIR = Path("data/xgboost_1h")

SUMMARY_FILE = OUTPUT_DIR / "data_summary.csv"


# ============================================================
# FROZEN UNIVERSE
# ============================================================


def load_universe() -> list[str]:

    dataframe = pd.read_csv(UNIVERSE_FILE)

    eligible = dataframe["eligible"].astype(str).str.strip().str.lower().eq("true")

    symbols = (
        dataframe.loc[
            eligible,
            "symbol",
        ]
        .astype(str)
        .tolist()
    )

    if not symbols:
        raise RuntimeError("No eligible symbols found.")

    return symbols


# ============================================================
# LAST FULLY CLOSED 1H CANDLE
# ============================================================


def get_last_closed_hour() -> pd.Timestamp:

    now = pd.Timestamp(datetime.now(timezone.utc))

    current_hour = now.floor("h")

    return current_hour - pd.Timedelta(hours=1)


# ============================================================
# API REQUEST
# ============================================================


def fetch_page(
    symbol: str,
    end_ms: int | None,
) -> list:

    params = {
        "category": CATEGORY,
        "symbol": symbol,
        "interval": INTERVAL,
        "limit": LIMIT,
    }

    if end_ms is not None:
        params["end"] = end_ms

    for attempt in range(
        1,
        MAX_RETRIES + 1,
    ):

        try:

            response = requests.get(
                BASE_URL + ENDPOINT,
                params=params,
                timeout=30,
            )

            response.raise_for_status()

            payload = response.json()

            if payload.get("retCode") != 0:

                raise RuntimeError(payload)

            return payload.get("result", {}).get("list", [])

        except Exception as exc:

            if attempt == MAX_RETRIES:
                raise RuntimeError(
                    f"{symbol}: request failed " f"after {MAX_RETRIES} attempts"
                ) from exc

            time.sleep(attempt)

    return []


# ============================================================
# CONVERT BYBIT ROWS
# ============================================================


def convert_rows(
    rows: list,
) -> pd.DataFrame:

    if not rows:

        return pd.DataFrame(
            columns=[
                "timestamp",
                "open",
                "high",
                "low",
                "close",
                "volume",
                "turnover",
            ]
        )

    dataframe = pd.DataFrame(
        rows,
        columns=[
            "timestamp",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "turnover",
        ],
    )

    dataframe["timestamp"] = pd.to_datetime(
        dataframe["timestamp"].astype("int64"),
        unit="ms",
        utc=True,
    )

    for column in [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "turnover",
    ]:

        dataframe[column] = pd.to_numeric(
            dataframe[column],
            errors="raise",
        )

    return dataframe.sort_values("timestamp").reset_index(drop=True)


# ============================================================
# DOWNLOAD COMPLETE HISTORY
# ============================================================


def download_symbol(
    symbol: str,
    last_closed_hour: pd.Timestamp,
) -> pd.DataFrame:

    all_pages = []

    end_ms = int(
        (
            last_closed_hour + pd.Timedelta(hours=1) - pd.Timedelta(milliseconds=1)
        ).timestamp()
        * 1000
    )

    previous_oldest = None

    page_number = 0

    while True:

        page_number += 1

        rows = fetch_page(
            symbol,
            end_ms,
        )

        if not rows:
            break

        page = convert_rows(rows)

        if page.empty:
            break

        # Remove current/open candles.
        page = page[page["timestamp"] <= last_closed_hour].copy()

        if page.empty:
            break

        oldest = page["timestamp"].min()

        newest = page["timestamp"].max()

        print(
            f"  page {page_number:>3} | "
            f"{len(page):>4} candles | "
            f"{oldest} -> {newest}"
        )

        # Safety against API pagination loops.
        if previous_oldest is not None and oldest >= previous_oldest:

            break

        all_pages.append(page)

        previous_oldest = oldest

        # Next request ends one millisecond
        # before the oldest candle currently fetched.
        end_ms = int(oldest.timestamp() * 1000) - 1

        # A page shorter than LIMIT normally means
        # we reached the earliest available history.
        if len(rows) < LIMIT:
            break

        time.sleep(REQUEST_DELAY_SECONDS)

    if not all_pages:

        raise RuntimeError(f"{symbol}: no 1H data found.")

    dataframe = pd.concat(
        all_pages,
        ignore_index=True,
    )

    dataframe = (
        dataframe.sort_values("timestamp")
        .drop_duplicates(
            subset=["timestamp"],
            keep="first",
        )
        .reset_index(drop=True)
    )

    return dataframe


# ============================================================
# VALIDATION
# ============================================================


def analyze_data(
    symbol: str,
    dataframe: pd.DataFrame,
):

    if dataframe.empty:
        raise RuntimeError(f"{symbol}: empty dataset.")

    if dataframe["timestamp"].duplicated().any():
        raise RuntimeError(f"{symbol}: duplicate timestamps.")

    if not (dataframe["timestamp"].is_monotonic_increasing):
        raise RuntimeError(f"{symbol}: timestamps not sorted.")

    for column in [
        "open",
        "high",
        "low",
        "close",
    ]:

        if (dataframe[column] <= 0).any():

            raise RuntimeError(f"{symbol}: invalid " f"{column} values.")

    first = dataframe["timestamp"].iloc[0]

    last = dataframe["timestamp"].iloc[-1]

    expected = pd.date_range(
        start=first,
        end=last,
        freq="h",
        tz="UTC",
    )

    actual = pd.DatetimeIndex(dataframe["timestamp"])

    missing = expected.difference(actual)

    years = (last - first).total_seconds() / (365.25 * 24 * 60 * 60)

    return {
        "symbol": symbol,
        "candles": len(dataframe),
        "first": first,
        "last": last,
        "years": years,
        "missing_hours": len(missing),
    }


# ============================================================
# MAIN
# ============================================================


def main():

    symbols = load_universe()

    last_closed_hour = get_last_closed_hour()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print()
    print("=" * 110)

    print("STRATEGY #2 — " "XGBOOST 1H DATA DOWNLOAD")

    print("=" * 110)

    print()

    print(f"Universe:          " f"{len(symbols)} assets")

    print(f"Timeframe:         1H")

    print(f"Last closed hour:  " f"{last_closed_hour}")

    print()

    summaries = []

    for (
        index,
        symbol,
    ) in enumerate(
        symbols,
        start=1,
    ):

        print()
        print("=" * 110)

        print(f"[{index}/{len(symbols)}] " f"{symbol}")

        print("=" * 110)

        dataframe = download_symbol(
            symbol,
            last_closed_hour,
        )

        stats = analyze_data(
            symbol,
            dataframe,
        )

        output_file = OUTPUT_DIR / f"{symbol}_spot_1h.csv"

        dataframe.to_csv(
            output_file,
            index=False,
        )

        stats["file"] = str(output_file)

        summaries.append(stats)

        print()
        print(f"Saved:          " f"{output_file}")

        print(f"Candles:        " f"{stats['candles']:,}")

        print(f"History:        " f"{stats['years']:.2f} years")

        print(f"Missing hours:  " f"{stats['missing_hours']}")

    # ========================================================
    # SUMMARY
    # ========================================================

    summary = pd.DataFrame(summaries)

    summary.to_csv(
        SUMMARY_FILE,
        index=False,
    )

    print()
    print("=" * 110)

    print("1H DATASET SUMMARY")

    print("=" * 110)

    print()

    display = summary[
        [
            "symbol",
            "candles",
            "first",
            "last",
            "years",
            "missing_hours",
        ]
    ].copy()

    print(
        display.to_string(
            index=False,
            float_format=lambda x: (f"{x:.2f}"),
        )
    )

    print()
    print(f"Saved summary: " f"{SUMMARY_FILE}")


if __name__ == "__main__":
    main()
