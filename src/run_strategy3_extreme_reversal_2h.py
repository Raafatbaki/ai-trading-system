from pathlib import Path

import numpy as np
import pandas as pd

# ============================================================
# STRATEGY #3
# 2H EXTREME-MOVE MEAN REVERSION — LONG ONLY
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

OUTPUT_DIR = Path("data/strategy3_extreme_reversal_2h")

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# FROZEN PARAMETERS
# ============================================================

TIMEFRAME_HOURS = 2

JUMP_SIGMA = 3.0

# One year causal warm-up for volatility estimation.
WARMUP_DAYS = 365

BARS_PER_DAY = 24 // TIMEFRAME_HOURS

WARMUP_BARS = WARMUP_DAYS * BARS_PER_DAY

INITIAL_CAPITAL = 100.0


# ============================================================
# COST SCENARIOS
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
# HELPERS
# ============================================================


def max_drawdown(
    equity: pd.Series,
) -> float:

    peak = equity.cummax()

    drawdown = equity / peak - 1.0

    return float(drawdown.min() * 100.0)


# ============================================================
# LOAD 1H -> 2H
# ============================================================


def load_2h(
    symbol: str,
) -> pd.DataFrame:

    path = DATA_DIR / f"{symbol}_spot_1h.csv"

    df = pd.read_csv(
        path,
        parse_dates=["timestamp"],
    )

    df = df.sort_values("timestamp").set_index("timestamp")

    bars = df.resample(
        "2h",
        origin="epoch",
        label="left",
        closed="left",
    ).agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
        count=("close", "count"),
    )

    # Only complete 2-hour bars.
    bars = bars[bars["count"] == 2].drop(columns=["count"]).dropna()

    return bars


# ============================================================
# BUILD COMMON DATASET
# ============================================================


def build_common_data():

    data = {symbol: load_2h(symbol) for symbol in SYMBOLS}

    common_index = None

    for df in data.values():

        if common_index is None:

            common_index = df.index

        else:

            common_index = common_index.intersection(df.index)

    common_index = common_index.sort_values()

    for symbol in SYMBOLS:

        data[symbol] = data[symbol].loc[common_index].copy()

    return data


# ============================================================
# SIGNAL
# ============================================================


def build_signal(
    df: pd.DataFrame,
) -> pd.DataFrame:

    df = df.copy()

    df["return_2h"] = df["close"] / df["close"].shift(1) - 1.0

    # ========================================================
    # CRITICAL:
    #
    # Volatility at time t is calculated ONLY from returns
    # known before t.
    #
    # No look-ahead.
    # ========================================================

    df["historical_sigma"] = (
        df["return_2h"].shift(1).expanding(min_periods=WARMUP_BARS).std()
    )

    df["jump_threshold"] = -JUMP_SIGMA * df["historical_sigma"]

    # Long only:
    # Trade only after an extreme NEGATIVE move.
    df["signal"] = df["return_2h"] <= df["jump_threshold"]

    return df


# ============================================================
# RUN ONE ASSET
# ============================================================


def run_asset(
    symbol: str,
    df: pd.DataFrame,
    start_position: int,
    initial_capital: float,
    fee_rate: float,
    slippage_rate: float,
):

    cash = float(initial_capital)

    quantity = 0.0

    pending_entry = None
    exit_index = None

    entry_equity = None
    entry_price = None
    entry_timestamp = None

    total_fees = 0.0

    trades = []
    equity_rows = []

    for i in range(
        start_position,
        len(df),
    ):

        timestamp = df.index[i]

        open_price = float(df.iloc[i]["open"])

        close_price = float(df.iloc[i]["close"])

        # ====================================================
        # EXIT AT OPEN
        #
        # Position was held for exactly one complete 2H bar.
        # ====================================================

        if exit_index is not None and i == exit_index and quantity > 0:

            execution_price = open_price * (1.0 - slippage_rate)

            gross = quantity * execution_price

            fee = gross * fee_rate

            cash = gross - fee

            total_fees += fee

            pnl = cash - entry_equity

            return_pct = (cash / entry_equity - 1.0) * 100.0

            trades.append(
                {
                    "symbol": symbol,
                    "entry_timestamp": entry_timestamp,
                    "exit_timestamp": timestamp,
                    "entry_price": entry_price,
                    "exit_price": execution_price,
                    "pnl_usdt": pnl,
                    "return_pct": return_pct,
                    "forced_exit": False,
                }
            )

            quantity = 0.0

            entry_equity = None
            entry_price = None
            entry_timestamp = None

            exit_index = None

        # ====================================================
        # ENTRY AT OPEN
        #
        # Signal came from the previously CLOSED 2H bar.
        # ====================================================

        if pending_entry is not None and i == pending_entry and quantity == 0:

            execution_price = open_price * (1.0 + slippage_rate)

            entry_equity = cash

            fee = cash * fee_rate

            investable = cash - fee

            quantity = investable / execution_price

            cash = 0.0

            total_fees += fee

            entry_price = execution_price

            entry_timestamp = timestamp

            # Hold exactly one full 2H bar.
            exit_index = i + 1

            pending_entry = None

        # ====================================================
        # MARK TO MARKET
        # ====================================================

        if quantity > 0:

            equity = quantity * close_price

            invested = 1

        else:

            equity = cash

            invested = 0

        equity_rows.append(
            {
                "timestamp": timestamp,
                "equity": equity,
                "invested": invested,
            }
        )

        # ====================================================
        # NEW SIGNAL AT CLOSED BAR
        #
        # Need two future bars:
        #
        # next bar open = entry
        # following bar open = exit
        # ====================================================

        if (
            quantity == 0
            and pending_entry is None
            and bool(df.iloc[i]["signal"])
            and i + 2 < len(df)
        ):

            pending_entry = i + 1

    # ========================================================
    # SAFETY FINAL LIQUIDATION
    # ========================================================

    if quantity > 0:

        final_timestamp = df.index[-1]

        execution_price = float(df.iloc[-1]["close"]) * (1.0 - slippage_rate)

        gross = quantity * execution_price

        fee = gross * fee_rate

        cash = gross - fee

        total_fees += fee

        pnl = cash - entry_equity

        return_pct = (cash / entry_equity - 1.0) * 100.0

        trades.append(
            {
                "symbol": symbol,
                "entry_timestamp": entry_timestamp,
                "exit_timestamp": final_timestamp,
                "entry_price": entry_price,
                "exit_price": execution_price,
                "pnl_usdt": pnl,
                "return_pct": return_pct,
                "forced_exit": True,
            }
        )

        equity_rows[-1]["equity"] = cash

        equity_rows[-1]["invested"] = 0

    equity_df = pd.DataFrame(equity_rows)

    trades_df = pd.DataFrame(trades)

    final_capital = float(equity_df["equity"].iloc[-1])

    result = {
        "symbol": symbol,
        "initial_capital": initial_capital,
        "final_capital": final_capital,
        "return_pct": (final_capital / initial_capital - 1.0) * 100.0,
        "max_drawdown_pct": max_drawdown(equity_df["equity"]),
        "trades": len(trades_df),
        "fees": total_fees,
        "win_rate_pct": (
            float((trades_df["pnl_usdt"] > 0).mean() * 100.0)
            if not trades_df.empty
            else np.nan
        ),
    }

    return (
        result,
        equity_df,
        trades_df,
    )


# ============================================================
# RUN SCENARIO
# ============================================================


def run_scenario(
    name: str,
    fee_rate: float,
    slippage_rate: float,
    data: dict,
    start_position: int,
):

    sleeve_capital = INITIAL_CAPITAL / len(SYMBOLS)

    results = []
    equities = []
    trade_tables = []

    print()
    print("=" * 110)

    print(name.upper())

    print("=" * 110)

    for symbol in SYMBOLS:

        (
            result,
            equity,
            trades,
        ) = run_asset(
            symbol=symbol,
            df=data[symbol],
            start_position=start_position,
            initial_capital=sleeve_capital,
            fee_rate=fee_rate,
            slippage_rate=slippage_rate,
        )

        results.append(result)

        equities.append(
            equity[
                [
                    "timestamp",
                    "equity",
                ]
            ].rename(columns={"equity": f"{symbol}_equity"})
        )

        if not trades.empty:

            trade_tables.append(trades)

        print(
            f"{symbol:<10} "
            f"Return="
            f"{result['return_pct']:>8.2f}% | "
            f"DD="
            f"{result['max_drawdown_pct']:>7.2f}% | "
            f"Trades="
            f"{result['trades']:>4} | "
            f"Win="
            f"{result['win_rate_pct']:>6.2f}%"
        )

    results_df = pd.DataFrame(results)

    portfolio = equities[0].copy()

    for table in equities[1:]:

        portfolio = portfolio.merge(
            table,
            on="timestamp",
            how="inner",
        )

    equity_columns = [f"{symbol}_equity" for symbol in SYMBOLS]

    portfolio["equity"] = portfolio[equity_columns].sum(axis=1)

    final_capital = float(portfolio["equity"].iloc[-1])

    net_return = (final_capital / INITIAL_CAPITAL - 1.0) * 100.0

    dd = max_drawdown(portfolio["equity"])

    total_trades = int(results_df["trades"].sum())

    profitable_assets = int((results_df["return_pct"] > 0).sum())

    total_fees = float(results_df["fees"].sum())

    if trade_tables:

        all_trades = pd.concat(
            trade_tables,
            ignore_index=True,
        )

        overall_win_rate = float((all_trades["pnl_usdt"] > 0).mean() * 100.0)

        all_trades.to_csv(
            OUTPUT_DIR / f"{name}_trades.csv",
            index=False,
        )

    else:

        overall_win_rate = np.nan

    test_start = portfolio["timestamp"].iloc[0]

    test_end = portfolio["timestamp"].iloc[-1]

    months = (test_end - test_start).total_seconds() / (30.4375 * 24 * 3600)

    trades_per_month = total_trades / months

    results_df.to_csv(
        OUTPUT_DIR / f"{name}_assets.csv",
        index=False,
    )

    portfolio.to_csv(
        OUTPUT_DIR / f"{name}_equity.csv",
        index=False,
    )

    summary = {
        "scenario": name,
        "final_capital": final_capital,
        "return_pct": net_return,
        "max_drawdown_pct": dd,
        "trades": total_trades,
        "trades_per_month": trades_per_month,
        "win_rate_pct": overall_win_rate,
        "profitable_assets": profitable_assets,
        "losing_assets": len(SYMBOLS) - profitable_assets,
        "total_fees": total_fees,
    }

    print()
    print(f"Final capital:       " f"{final_capital:.2f} USDT")

    print(f"Net return:          " f"{net_return:+.2f}%")

    print(f"Maximum drawdown:    " f"{dd:.2f}%")

    print(f"Trades:              " f"{total_trades}")

    print(f"Trades / month:      " f"{trades_per_month:.2f}")

    print(f"Win rate:            " f"{overall_win_rate:.2f}%")

    print(f"Profitable assets:   " f"{profitable_assets}/" f"{len(SYMBOLS)}")

    print(f"Total fees:          " f"{total_fees:.4f} USDT")

    return summary


# ============================================================
# MAIN
# ============================================================


def main():

    print()
    print("=" * 110)

    print("STRATEGY #3 — " "2H EXTREME-MOVE MEAN REVERSION")

    print("=" * 110)

    data = build_common_data()

    for symbol in SYMBOLS:

        data[symbol] = build_signal(data[symbol])

    common_index = data[SYMBOLS[0]].index

    # All symbols share the same index.
    valid = np.ones(
        len(common_index),
        dtype=bool,
    )

    for symbol in SYMBOLS:

        valid &= data[symbol]["historical_sigma"].notna().to_numpy()

    valid_positions = np.where(valid)[0]

    if len(valid_positions) == 0:

        raise RuntimeError("Not enough history.")

    start_position = int(valid_positions[0])

    print()
    print(f"Universe:       " f"{len(SYMBOLS)} assets")

    print(f"Timeframe:      " f"{TIMEFRAME_HOURS}H")

    print(f"Trigger:        " f"negative move <= " f"-{JUMP_SIGMA:.1f} sigma")

    print(f"Holding period: " f"{TIMEFRAME_HOURS} hours")

    print(f"Warm-up:        " f"{WARMUP_DAYS} days")

    print(f"Test start:     " f"{common_index[start_position]}")

    print(f"Test end:       " f"{common_index[-1]}")

    summaries = []

    for scenario in SCENARIOS:

        summary = run_scenario(
            name=scenario["name"],
            fee_rate=scenario["fee"],
            slippage_rate=scenario["slippage"],
            data=data,
            start_position=start_position,
        )

        summaries.append(summary)

    summary_df = pd.DataFrame(summaries)

    summary_file = OUTPUT_DIR / "summary.csv"

    summary_df.to_csv(
        summary_file,
        index=False,
    )

    print()
    print(f"Saved: " f"{summary_file}")


if __name__ == "__main__":
    main()
