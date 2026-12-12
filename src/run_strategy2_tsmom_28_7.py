from pathlib import Path

import numpy as np
import pandas as pd

# ============================================================
# STRATEGY #2
# CRYPTO TSMOM 28/7 — LONG / CASH
# ============================================================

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

DATA_DIR = Path("data/xgboost_1h")

OUTPUT_DIR = Path("data/strategy2_tsmom_28_7")

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# FROZEN REFERENCE PARAMETERS
# ============================================================

LOOKBACK_DAYS = 28
HOLD_DAYS = 7

TOP_TERCILE = 2.0 / 3.0

# One year is used only as a causal warm-up
# for the expanding historical distribution.
WARMUP_DAYS = 365

INITIAL_CAPITAL = 100.0

N_SLEEVES = 7


# ============================================================
# COST SCENARIOS
#
# Baseline:
# our existing project assumption.
#
# Stress:
# more conservative than baseline.
# ============================================================

SCENARIOS = [
    {
        "name": "baseline",
        "fee": 0.001,
        "slippage": 0.0,
    },
    {
        "name": "stress",
        "fee": 0.0015,
        "slippage": 0.0002,
    },
]


# ============================================================
# MAX DRAWDOWN
# ============================================================


def max_drawdown(
    equity: pd.Series,
) -> float:

    peak = equity.cummax()

    drawdown = equity / peak - 1.0

    return float(drawdown.min() * 100.0)


# ============================================================
# LOAD 1H -> DAILY
# ============================================================


def load_daily(
    symbol: str,
) -> pd.DataFrame:

    path = DATA_DIR / f"{symbol}_spot_1h.csv"

    df = pd.read_csv(
        path,
        parse_dates=["timestamp"],
    )

    df = df.sort_values("timestamp").set_index("timestamp")

    daily = df.resample("1D").agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        hours=("close", "count"),
    )

    # Keep only complete UTC days.
    daily = daily[daily["hours"] == 24].drop(columns=["hours"]).dropna()

    return daily


# ============================================================
# BUILD COMMON DAILY PANELS
# ============================================================


def build_panels():

    daily_data = {symbol: load_daily(symbol) for symbol in SYMBOLS}

    common_index = None

    for df in daily_data.values():

        if common_index is None:

            common_index = df.index

        else:

            common_index = common_index.intersection(df.index)

    common_index = common_index.sort_values()

    opens = pd.DataFrame(
        {
            symbol: (
                daily_data[symbol].loc[
                    common_index,
                    "open",
                ]
            )
            for symbol in SYMBOLS
        }
    )

    closes = pd.DataFrame(
        {
            symbol: (
                daily_data[symbol].loc[
                    common_index,
                    "close",
                ]
            )
            for symbol in SYMBOLS
        }
    )

    return opens, closes


# ============================================================
# BUILD MARKET SIGNAL
# ============================================================


def build_signal(
    closes: pd.DataFrame,
):

    daily_returns = closes.pct_change(fill_method=None)

    # Equal-weight market basket.
    market_return = daily_returns.mean(axis=1)

    market_index = (1.0 + market_return.fillna(0.0)).cumprod()

    momentum_28d = market_index / market_index.shift(LOOKBACK_DAYS) - 1.0

    # IMPORTANT:
    # threshold uses ONLY information available
    # before the current day.
    historical_threshold = (
        momentum_28d.shift(1).expanding(min_periods=1).quantile(TOP_TERCILE)
    )

    signal = (momentum_28d > historical_threshold).astype(int)

    signal_table = pd.DataFrame(
        {
            "market_index": (market_index),
            "momentum_28d": (momentum_28d),
            "top_tercile_threshold": (historical_threshold),
            "signal": (signal),
        }
    )

    return signal_table


# ============================================================
# RUN ONE SLEEVE
# ============================================================


def run_sleeve(
    sleeve_id: int,
    opens: pd.DataFrame,
    closes: pd.DataFrame,
    signal_table: pd.DataFrame,
    start_position: int,
    initial_capital: float,
    fee_rate: float,
    slippage_rate: float,
):

    cash = float(initial_capital)

    quantities = {symbol: 0.0 for symbol in SYMBOLS}

    invested = False

    pending_target = None

    total_fees = 0.0

    entries = 0
    exits = 0

    trade_rows = []
    equity_rows = []

    decision_positions = set(
        range(
            start_position + sleeve_id,
            len(closes) - 1,
            HOLD_DAYS,
        )
    )

    for i in range(
        start_position,
        len(closes),
    ):

        timestamp = closes.index[i]

        # ====================================================
        # EXECUTE YESTERDAY'S DECISION AT TODAY'S OPEN
        # ====================================================

        if pending_target is not None:

            # ------------------------------------------------
            # ENTER MARKET
            # ------------------------------------------------

            if pending_target == 1 and not invested:

                fee = cash * fee_rate

                investable = cash - fee

                allocation = investable / len(SYMBOLS)

                for symbol in SYMBOLS:

                    execution_price = float(
                        opens.loc[
                            timestamp,
                            symbol,
                        ]
                    ) * (1.0 + slippage_rate)

                    quantities[symbol] = allocation / execution_price

                cash = 0.0

                total_fees += fee

                entries += 1

                invested = True

                trade_rows.append(
                    {
                        "timestamp": timestamp,
                        "sleeve": sleeve_id,
                        "action": "BUY",
                        "fee": fee,
                    }
                )

            # ------------------------------------------------
            # EXIT MARKET
            # ------------------------------------------------

            elif pending_target == 0 and invested:

                gross = 0.0

                for symbol in SYMBOLS:

                    execution_price = float(
                        opens.loc[
                            timestamp,
                            symbol,
                        ]
                    ) * (1.0 - slippage_rate)

                    gross += quantities[symbol] * execution_price

                    quantities[symbol] = 0.0

                fee = gross * fee_rate

                cash = gross - fee

                total_fees += fee

                exits += 1

                invested = False

                trade_rows.append(
                    {
                        "timestamp": timestamp,
                        "sleeve": sleeve_id,
                        "action": "EXIT",
                        "fee": fee,
                    }
                )

            pending_target = None

        # ====================================================
        # MARK TO MARKET AT DAILY CLOSE
        # ====================================================

        if invested:

            market_value = sum(
                quantities[symbol]
                * float(
                    closes.loc[
                        timestamp,
                        symbol,
                    ]
                )
                for symbol in SYMBOLS
            )

            equity = market_value

            invested_value = market_value

        else:

            equity = cash

            invested_value = 0.0

        equity_rows.append(
            {
                "timestamp": timestamp,
                "sleeve": sleeve_id,
                "equity": equity,
                "invested_value": (invested_value),
                "invested": int(invested),
            }
        )

        # ====================================================
        # WEEKLY DECISION AT CLOSE
        # EXECUTED NEXT DAY OPEN
        # ====================================================

        if i in decision_positions:

            target = int(
                signal_table.loc[
                    timestamp,
                    "signal",
                ]
            )

            pending_target = target

    # ========================================================
    # FORCE FINAL LIQUIDATION
    # ========================================================

    if invested:

        timestamp = closes.index[-1]

        gross = 0.0

        for symbol in SYMBOLS:

            execution_price = float(
                closes.loc[
                    timestamp,
                    symbol,
                ]
            ) * (1.0 - slippage_rate)

            gross += quantities[symbol] * execution_price

        fee = gross * fee_rate

        cash = gross - fee

        total_fees += fee

        exits += 1

        trade_rows.append(
            {
                "timestamp": timestamp,
                "sleeve": sleeve_id,
                "action": "FORCED_EXIT",
                "fee": fee,
            }
        )

        equity_rows[-1]["equity"] = cash

        equity_rows[-1]["invested_value"] = 0.0

        equity_rows[-1]["invested"] = 0

    equity_df = pd.DataFrame(equity_rows)

    trades_df = pd.DataFrame(trade_rows)

    return {
        "equity": equity_df,
        "trades": trades_df,
        "fees": total_fees,
        "entries": entries,
        "exits": exits,
    }


# ============================================================
# BUY & HOLD BENCHMARK
# ============================================================


def run_benchmark(
    opens: pd.DataFrame,
    closes: pd.DataFrame,
    start_position: int,
    fee_rate: float,
    slippage_rate: float,
):

    start_timestamp = closes.index[start_position]

    cash = INITIAL_CAPITAL

    entry_fee = cash * fee_rate

    investable = cash - entry_fee

    allocation = investable / len(SYMBOLS)

    quantities = {}

    for symbol in SYMBOLS:

        price = float(
            opens.loc[
                start_timestamp,
                symbol,
            ]
        ) * (1.0 + slippage_rate)

        quantities[symbol] = allocation / price

    equity_rows = []

    for timestamp in closes.index[start_position:]:

        equity = sum(
            quantities[symbol]
            * float(
                closes.loc[
                    timestamp,
                    symbol,
                ]
            )
            for symbol in SYMBOLS
        )

        equity_rows.append(
            {
                "timestamp": timestamp,
                "equity": equity,
            }
        )

    final_timestamp = closes.index[-1]

    gross = sum(
        quantities[symbol]
        * float(
            closes.loc[
                final_timestamp,
                symbol,
            ]
        )
        * (1.0 - slippage_rate)
        for symbol in SYMBOLS
    )

    exit_fee = gross * fee_rate

    final_capital = gross - exit_fee

    equity_df = pd.DataFrame(equity_rows)

    equity_df.loc[
        equity_df.index[-1],
        "equity",
    ] = final_capital

    return {
        "final_capital": (final_capital),
        "return_pct": (final_capital / INITIAL_CAPITAL - 1.0) * 100.0,
        "max_drawdown_pct": (max_drawdown(equity_df["equity"])),
    }


# ============================================================
# RUN SCENARIO
# ============================================================


def run_scenario(
    name: str,
    fee_rate: float,
    slippage_rate: float,
    opens: pd.DataFrame,
    closes: pd.DataFrame,
    signal_table: pd.DataFrame,
    start_position: int,
):

    sleeve_capital = INITIAL_CAPITAL / N_SLEEVES

    sleeve_results = []

    all_trades = []

    for sleeve_id in range(N_SLEEVES):

        result = run_sleeve(
            sleeve_id=sleeve_id,
            opens=opens,
            closes=closes,
            signal_table=signal_table,
            start_position=start_position,
            initial_capital=sleeve_capital,
            fee_rate=fee_rate,
            slippage_rate=slippage_rate,
        )

        sleeve_results.append(result)

        if not result["trades"].empty:

            all_trades.append(result["trades"])

    # ========================================================
    # AGGREGATE 7 SLEEVES
    # ========================================================

    base = sleeve_results[0]["equity"][
        [
            "timestamp",
        ]
    ].copy()

    total_equity = np.zeros(len(base))

    total_invested = np.zeros(len(base))

    active_sleeves = np.zeros(len(base))

    for result in sleeve_results:

        eq = result["equity"]

        total_equity += eq["equity"].to_numpy()

        total_invested += eq["invested_value"].to_numpy()

        active_sleeves += eq["invested"].to_numpy()

    portfolio = base.copy()

    portfolio["equity"] = total_equity

    portfolio["invested_value"] = total_invested

    portfolio["active_sleeves"] = active_sleeves

    portfolio["exposure_pct"] = np.where(
        portfolio["equity"] > 0,
        portfolio["invested_value"] / portfolio["equity"] * 100.0,
        0.0,
    )

    final_capital = float(portfolio["equity"].iloc[-1])

    return_pct = (final_capital / INITIAL_CAPITAL - 1.0) * 100.0

    dd = max_drawdown(portfolio["equity"])

    total_entries = sum(result["entries"] for result in sleeve_results)

    total_exits = sum(result["exits"] for result in sleeve_results)

    total_fees = sum(result["fees"] for result in sleeve_results)

    # One transition means 11 exchange orders.
    total_orders = (total_entries + total_exits) * len(SYMBOLS)

    test_days = (closes.index[-1] - closes.index[start_position]).days + 1

    test_months = test_days / 30.4375

    completed_cycles = min(
        total_entries,
        total_exits,
    )

    cycles_per_month = completed_cycles / test_months

    benchmark = run_benchmark(
        opens=opens,
        closes=closes,
        start_position=start_position,
        fee_rate=fee_rate,
        slippage_rate=slippage_rate,
    )

    portfolio.to_csv(
        OUTPUT_DIR / f"{name}_equity.csv",
        index=False,
    )

    if all_trades:

        trades_df = pd.concat(
            all_trades,
            ignore_index=True,
        )

        trades_df.to_csv(
            OUTPUT_DIR / f"{name}_trades.csv",
            index=False,
        )

    summary = {
        "scenario": name,
        "fee_per_side_pct": (fee_rate * 100.0),
        "slippage_per_side_pct": (slippage_rate * 100.0),
        "initial_capital": (INITIAL_CAPITAL),
        "final_capital": (final_capital),
        "return_pct": (return_pct),
        "max_drawdown_pct": (dd),
        "entries": (total_entries),
        "exits": (total_exits),
        "completed_cycles": (completed_cycles),
        "cycles_per_month": (cycles_per_month),
        "exchange_orders": (total_orders),
        "average_exposure_pct": float(portfolio["exposure_pct"].mean()),
        "average_active_sleeves": float(portfolio["active_sleeves"].mean()),
        "total_fees": (total_fees),
        "benchmark_return_pct": (benchmark["return_pct"]),
        "benchmark_max_drawdown_pct": (benchmark["max_drawdown_pct"]),
    }

    return summary


# ============================================================
# MAIN
# ============================================================


def main():

    print()
    print("=" * 110)

    print("STRATEGY #2 — " "CRYPTO TSMOM 28/7 LONG-ONLY")

    print("=" * 110)

    opens, closes = build_panels()

    signal_table = build_signal(closes)

    common_start = closes.index[0]

    common_end = closes.index[-1]

    requested_start = common_start + pd.Timedelta(days=WARMUP_DAYS)

    valid_positions = np.where(closes.index >= requested_start)[0]

    if len(valid_positions) == 0:

        raise RuntimeError("Not enough history " "for warm-up.")

    start_position = int(valid_positions[0])

    test_start = closes.index[start_position]

    signal_table.to_csv(OUTPUT_DIR / "signal_debug.csv")

    print()
    print(f"Universe:          " f"{len(SYMBOLS)} assets")

    print(f"Daily common data: " f"{common_start.date()} " f"→ " f"{common_end.date()}")

    print(f"Test start:        " f"{test_start.date()}")

    print(f"Lookback:          " f"{LOOKBACK_DAYS} days")

    print(f"Holding cycle:     " f"{HOLD_DAYS} days")

    print(f"Sleeves:           " f"{N_SLEEVES}")

    print(f"Entry threshold:   " f"top historical tercile")

    print()

    summaries = []

    for scenario in SCENARIOS:

        summary = run_scenario(
            name=scenario["name"],
            fee_rate=scenario["fee"],
            slippage_rate=scenario["slippage"],
            opens=opens,
            closes=closes,
            signal_table=signal_table,
            start_position=start_position,
        )

        summaries.append(summary)

        print("=" * 110)

        print(scenario["name"].upper())

        print("=" * 110)

        print(f"Final capital:       " f"{summary['final_capital']:.2f} USDT")

        print(f"Net return:          " f"{summary['return_pct']:+.2f}%")

        print(f"Maximum drawdown:    " f"{summary['max_drawdown_pct']:.2f}%")

        print(f"Completed cycles:    " f"{summary['completed_cycles']}")

        print(f"Cycles / month:      " f"{summary['cycles_per_month']:.2f}")

        print(f"Exchange orders:     " f"{summary['exchange_orders']}")

        print(f"Average exposure:    " f"{summary['average_exposure_pct']:.2f}%")

        print(f"Avg active sleeves:  " f"{summary['average_active_sleeves']:.2f}/7")

        print(f"Total fees:          " f"{summary['total_fees']:.4f} USDT")

        print()

        print(f"Buy&Hold return:     " f"{summary['benchmark_return_pct']:+.2f}%")

        print(f"Buy&Hold DD:         " f"{summary['benchmark_max_drawdown_pct']:.2f}%")

        print()

    summary_df = pd.DataFrame(summaries)

    summary_df.to_csv(
        OUTPUT_DIR / "summary.csv",
        index=False,
    )

    print(f"Saved: " f"{OUTPUT_DIR / 'summary.csv'}")


if __name__ == "__main__":
    main()
