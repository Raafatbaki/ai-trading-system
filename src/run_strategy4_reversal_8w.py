from pathlib import Path
import math

import numpy as np
import pandas as pd

# ============================================================
# STRATEGY #4
# 8-WEEK CROSS-SECTIONAL REVERSAL
#
# Reference adaptation:
# - 8-week formation
# - high-volatility sub-universe
# - long recent losers only
# - weekly rebalance
# - 7 staggered sleeves to remove weekday dependency
# - Spot / Long-only / No leverage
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

OUTPUT_DIR = Path("data/strategy4_reversal_8w")

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# FROZEN PARAMETERS
# ============================================================

FORMATION_DAYS = 56  # 8 weeks
VOLATILITY_DAYS = 56

HIGH_VOL_FRACTION = 0.50
LOSER_FRACTION = 1.0 / 3.0

HOLD_DAYS = 7
N_SLEEVES = 7

INITIAL_CAPITAL = 100.0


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
):

    peak = equity.cummax()

    dd = equity / peak - 1.0

    return float(dd.min() * 100.0)


# ============================================================
# LOAD DAILY DATA
# ============================================================


def load_daily(
    symbol: str,
):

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

    daily = daily[daily["hours"] == 24].drop(columns=["hours"]).dropna()

    return daily


# ============================================================
# COMMON PANEL
# ============================================================


def build_panels():

    data = {symbol: load_daily(symbol) for symbol in SYMBOLS}

    common_index = None

    for df in data.values():

        if common_index is None:

            common_index = df.index

        else:

            common_index = common_index.intersection(df.index)

    common_index = common_index.sort_values()

    opens = pd.DataFrame(
        {
            symbol: data[symbol].loc[
                common_index,
                "open",
            ]
            for symbol in SYMBOLS
        }
    )

    closes = pd.DataFrame(
        {
            symbol: data[symbol].loc[
                common_index,
                "close",
            ]
            for symbol in SYMBOLS
        }
    )

    return opens, closes


# ============================================================
# BUILD CROSS-SECTIONAL REVERSAL SIGNAL
# ============================================================


def build_weights(
    closes: pd.DataFrame,
):

    daily_returns = closes.pct_change(fill_method=None)

    formation_return = closes / closes.shift(FORMATION_DAYS) - 1.0

    realized_vol = daily_returns.rolling(VOLATILITY_DAYS).std()

    weights = pd.DataFrame(
        np.nan,
        index=closes.index,
        columns=SYMBOLS,
    )

    selection_rows = []

    high_vol_count = math.ceil(len(SYMBOLS) * HIGH_VOL_FRACTION)

    loser_count = math.ceil(high_vol_count * LOSER_FRACTION)

    for timestamp in closes.index:

        momentum = formation_return.loc[timestamp]

        volatility = realized_vol.loc[timestamp]

        if momentum.isna().any() or volatility.isna().any():

            continue

        # ====================================================
        # STEP 1:
        # Highest-volatility half of the universe.
        # ====================================================

        high_vol_symbols = volatility.nlargest(high_vol_count).index.tolist()

        # ====================================================
        # STEP 2:
        # Within high-volatility assets,
        # buy the bottom tercile of 8-week performers.
        # ====================================================

        recent_losers = momentum[high_vol_symbols].nsmallest(loser_count).index.tolist()

        weights.loc[timestamp] = 0.0

        equal_weight = 1.0 / len(recent_losers)

        for symbol in recent_losers:

            weights.loc[
                timestamp,
                symbol,
            ] = equal_weight

        selection_rows.append(
            {
                "timestamp": timestamp,
                "high_vol_count": high_vol_count,
                "loser_count": loser_count,
                "selected": ",".join(recent_losers),
            }
        )

    selections = pd.DataFrame(selection_rows)

    return (
        weights,
        selections,
        formation_return,
        realized_vol,
    )


# ============================================================
# EXECUTE ONE SLEEVE
# ============================================================


def run_sleeve(
    sleeve_id,
    weights,
    opens,
    closes,
    start_signal_position,
    fee_rate,
    slippage_rate,
):

    initial_capital = INITIAL_CAPITAL / N_SLEEVES

    cash = float(initial_capital)

    quantities = {symbol: 0.0 for symbol in SYMBOLS}

    transaction_rows = []
    equity_rows = []

    total_fees = 0.0
    transactions = 0
    rebalance_count = 0

    # Each sleeve rebalances every 7 days.
    # Offsets 0..6 eliminate arbitrary weekday choice.
    decision_positions = set(
        range(
            start_signal_position + sleeve_id,
            len(weights) - 1,
            HOLD_DAYS,
        )
    )

    pending_weights = None

    for i in range(
        start_signal_position,
        len(opens),
    ):

        timestamp = opens.index[i]

        # ====================================================
        # EXECUTE PREVIOUS CLOSE'S SIGNAL
        # AT CURRENT OPEN
        # ====================================================

        if pending_weights is not None:

            rebalance_count += 1

            # -----------------------------------------------
            # Equity at current market open.
            # -----------------------------------------------

            equity_open = cash

            for symbol in SYMBOLS:

                equity_open += quantities[symbol] * float(
                    opens.loc[
                        timestamp,
                        symbol,
                    ]
                )

            target_qty = {}

            for symbol in SYMBOLS:

                market_price = float(
                    opens.loc[
                        timestamp,
                        symbol,
                    ]
                )

                target_value = equity_open * float(pending_weights[symbol])

                target_qty[symbol] = target_value / market_price

            # =================================================
            # SELL EXCESS POSITIONS FIRST
            # =================================================

            for symbol in SYMBOLS:

                current_qty = quantities[symbol]

                desired_qty = target_qty[symbol]

                if current_qty <= desired_qty + 1e-12:

                    continue

                sell_qty = current_qty - desired_qty

                market_price = float(
                    opens.loc[
                        timestamp,
                        symbol,
                    ]
                )

                execution_price = market_price * (1.0 - slippage_rate)

                gross = sell_qty * execution_price

                fee = gross * fee_rate

                cash += gross - fee

                quantities[symbol] -= sell_qty

                total_fees += fee
                transactions += 1

                transaction_rows.append(
                    {
                        "timestamp": timestamp,
                        "sleeve": sleeve_id,
                        "symbol": symbol,
                        "action": "SELL",
                        "fee": fee,
                    }
                )

            # =================================================
            # CALCULATE ALL REQUIRED BUYS
            # =================================================

            buy_requests = {}

            total_cash_required = 0.0

            for symbol in SYMBOLS:

                desired_qty = target_qty[symbol]

                current_qty = quantities[symbol]

                if desired_qty <= current_qty + 1e-12:

                    continue

                buy_qty = desired_qty - current_qty

                market_price = float(
                    opens.loc[
                        timestamp,
                        symbol,
                    ]
                )

                execution_price = market_price * (1.0 + slippage_rate)

                gross = buy_qty * execution_price

                cost = gross * (1.0 + fee_rate)

                buy_requests[symbol] = (
                    buy_qty,
                    execution_price,
                )

                total_cash_required += cost

            # Scale all purchases equally if fees/slippage
            # make the exact target slightly unaffordable.
            if total_cash_required > 0:

                scale = min(
                    1.0,
                    cash / total_cash_required,
                )

            else:

                scale = 0.0

            # =================================================
            # EXECUTE BUYS
            # =================================================

            for (
                symbol,
                (
                    requested_qty,
                    execution_price,
                ),
            ) in buy_requests.items():

                buy_qty = requested_qty * scale

                gross = buy_qty * execution_price

                fee = gross * fee_rate

                total_cost = gross + fee

                cash -= total_cost

                quantities[symbol] += buy_qty

                total_fees += fee
                transactions += 1

                transaction_rows.append(
                    {
                        "timestamp": timestamp,
                        "sleeve": sleeve_id,
                        "symbol": symbol,
                        "action": "BUY",
                        "fee": fee,
                    }
                )

            pending_weights = None

        # ====================================================
        # MARK TO MARKET AT CLOSE
        # ====================================================

        invested = 0.0

        for symbol in SYMBOLS:

            invested += quantities[symbol] * float(
                closes.loc[
                    timestamp,
                    symbol,
                ]
            )

        equity = cash + invested

        equity_rows.append(
            {
                "timestamp": timestamp,
                "sleeve": sleeve_id,
                "equity": equity,
                "cash": cash,
                "invested": invested,
            }
        )

        # ====================================================
        # WEEKLY DECISION AT CLOSE
        # ====================================================

        if i in decision_positions:

            signal = weights.iloc[i]

            if not signal.isna().any():

                pending_weights = signal.copy()

    # ========================================================
    # FINAL LIQUIDATION
    # ========================================================

    final_timestamp = closes.index[-1]

    for symbol in SYMBOLS:

        qty = quantities[symbol]

        if qty <= 1e-12:
            continue

        market_price = float(
            closes.loc[
                final_timestamp,
                symbol,
            ]
        )

        execution_price = market_price * (1.0 - slippage_rate)

        gross = qty * execution_price

        fee = gross * fee_rate

        cash += gross - fee

        total_fees += fee
        transactions += 1

        transaction_rows.append(
            {
                "timestamp": final_timestamp,
                "sleeve": sleeve_id,
                "symbol": symbol,
                "action": "FINAL_SELL",
                "fee": fee,
            }
        )

        quantities[symbol] = 0.0

    equity_df = pd.DataFrame(equity_rows)

    equity_df.loc[
        equity_df.index[-1],
        "equity",
    ] = cash

    equity_df.loc[
        equity_df.index[-1],
        "cash",
    ] = cash

    equity_df.loc[
        equity_df.index[-1],
        "invested",
    ] = 0.0

    return {
        "equity": equity_df,
        "transactions": pd.DataFrame(transaction_rows),
        "fees": total_fees,
        "transaction_count": transactions,
        "rebalance_count": rebalance_count,
    }


# ============================================================
# BUY & HOLD BENCHMARK
# ============================================================


def benchmark(
    opens,
    closes,
    start_position,
    fee_rate,
    slippage_rate,
):

    start_timestamp = opens.index[start_position]

    capital = INITIAL_CAPITAL

    allocation = capital / len(SYMBOLS)

    quantities = {}

    total_fees = 0.0

    for symbol in SYMBOLS:

        fee = allocation * fee_rate

        investable = allocation - fee

        execution_price = float(
            opens.loc[
                start_timestamp,
                symbol,
            ]
        ) * (1.0 + slippage_rate)

        quantities[symbol] = investable / execution_price

        total_fees += fee

    rows = []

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

        rows.append(
            {
                "timestamp": timestamp,
                "equity": equity,
            }
        )

    final_timestamp = closes.index[-1]

    final_cash = 0.0

    for symbol in SYMBOLS:

        execution_price = float(
            closes.loc[
                final_timestamp,
                symbol,
            ]
        ) * (1.0 - slippage_rate)

        gross = quantities[symbol] * execution_price

        fee = gross * fee_rate

        final_cash += gross - fee

        total_fees += fee

    equity_df = pd.DataFrame(rows)

    equity_df.loc[
        equity_df.index[-1],
        "equity",
    ] = final_cash

    return {
        "return_pct": (final_cash / INITIAL_CAPITAL - 1.0) * 100.0,
        "max_drawdown_pct": max_drawdown(equity_df["equity"]),
    }


# ============================================================
# SCENARIO
# ============================================================


def run_scenario(
    name,
    fee_rate,
    slippage_rate,
    weights,
    opens,
    closes,
    start_signal_position,
):

    sleeve_results = []
    transaction_tables = []

    for sleeve_id in range(N_SLEEVES):

        result = run_sleeve(
            sleeve_id=sleeve_id,
            weights=weights,
            opens=opens,
            closes=closes,
            start_signal_position=start_signal_position,
            fee_rate=fee_rate,
            slippage_rate=slippage_rate,
        )

        sleeve_results.append(result)

        if not result["transactions"].empty:

            transaction_tables.append(result["transactions"])

    # ========================================================
    # COMBINE SLEEVES
    # ========================================================

    portfolio = sleeve_results[0]["equity"][
        [
            "timestamp",
        ]
    ].copy()

    total_equity = np.zeros(len(portfolio))

    total_invested = np.zeros(len(portfolio))

    for result in sleeve_results:

        total_equity += result["equity"]["equity"].to_numpy()

        total_invested += result["equity"]["invested"].to_numpy()

    portfolio["equity"] = total_equity

    portfolio["invested"] = total_invested

    portfolio["exposure"] = np.where(
        portfolio["equity"] > 0,
        portfolio["invested"] / portfolio["equity"],
        0.0,
    )

    final_capital = float(portfolio["equity"].iloc[-1])

    return_pct = (final_capital / INITIAL_CAPITAL - 1.0) * 100.0

    dd = max_drawdown(portfolio["equity"])

    test_days = (portfolio["timestamp"].iloc[-1] - portfolio["timestamp"].iloc[0]).days

    years = test_days / 365.25

    cagr = ((final_capital / INITIAL_CAPITAL) ** (1.0 / years) - 1.0) * 100.0

    total_transactions = sum(result["transaction_count"] for result in sleeve_results)

    total_rebalances = sum(result["rebalance_count"] for result in sleeve_results)

    total_fees = sum(result["fees"] for result in sleeve_results)

    if transaction_tables:

        transactions = pd.concat(
            transaction_tables,
            ignore_index=True,
        )

    else:

        transactions = pd.DataFrame()

    benchmark_result = benchmark(
        opens=opens,
        closes=closes,
        start_position=(start_signal_position + N_SLEEVES),
        fee_rate=fee_rate,
        slippage_rate=slippage_rate,
    )

    portfolio.to_csv(
        OUTPUT_DIR / f"{name}_equity.csv",
        index=False,
    )

    transactions.to_csv(
        OUTPUT_DIR / f"{name}_transactions.csv",
        index=False,
    )

    return {
        "scenario": name,
        "final_capital": final_capital,
        "return_pct": return_pct,
        "cagr_pct": cagr,
        "max_drawdown_pct": dd,
        "transactions": total_transactions,
        "rebalances": total_rebalances,
        "average_exposure_pct": float(portfolio["exposure"].mean() * 100.0),
        "fees": total_fees,
        "benchmark_return_pct": benchmark_result["return_pct"],
        "benchmark_dd_pct": benchmark_result["max_drawdown_pct"],
    }


# ============================================================
# MAIN
# ============================================================


def main():

    print()
    print("=" * 110)
    print("STRATEGY #4 — " "8-WEEK CROSS-SECTIONAL REVERSAL")
    print("=" * 110)

    opens, closes = build_panels()

    (
        weights,
        selections,
        formation_returns,
        realized_vol,
    ) = build_weights(closes)

    valid = weights.notna().all(axis=1)

    valid_positions = np.where(valid.to_numpy())[0]

    if not len(valid_positions):

        raise RuntimeError("No valid signal period.")

    start_signal_position = int(valid_positions[0])

    high_vol_count = math.ceil(len(SYMBOLS) * HIGH_VOL_FRACTION)

    loser_count = math.ceil(high_vol_count * LOSER_FRACTION)

    print()
    print(f"Universe:              " f"{len(SYMBOLS)} assets")

    print(f"Formation period:      " f"{FORMATION_DAYS} days")

    print(f"Volatility window:     " f"{VOLATILITY_DAYS} days")

    print(f"High-vol universe:     " f"{high_vol_count}/{len(SYMBOLS)}")

    print(f"Long recent losers:    " f"{loser_count}")

    print(f"Holding/rebalance:     " f"{HOLD_DAYS} days")

    print(f"Overlapping sleeves:   " f"{N_SLEEVES}")

    print(f"First signal:          " f"{weights.index[start_signal_position].date()}")

    print(f"Last data:             " f"{weights.index[-1].date()}")

    selections.to_csv(
        OUTPUT_DIR / "selections.csv",
        index=False,
    )

    summaries = []

    for scenario in SCENARIOS:

        result = run_scenario(
            name=scenario["name"],
            fee_rate=scenario["fee"],
            slippage_rate=scenario["slippage"],
            weights=weights,
            opens=opens,
            closes=closes,
            start_signal_position=start_signal_position,
        )

        summaries.append(result)

        print()
        print("=" * 110)
        print(scenario["name"].upper())
        print("=" * 110)
        print()

        print(f"Final capital:       " f"{result['final_capital']:.2f} USDT")

        print(f"Net return:          " f"{result['return_pct']:+.2f}%")

        print(f"CAGR:                " f"{result['cagr_pct']:+.2f}%")

        print(f"Maximum drawdown:    " f"{result['max_drawdown_pct']:.2f}%")

        print(f"Transactions:        " f"{result['transactions']}")

        print(f"Weekly rebalances:   " f"{result['rebalances']}")

        print(f"Average exposure:    " f"{result['average_exposure_pct']:.2f}%")

        print(f"Total fees:          " f"{result['fees']:.4f} USDT")

        print()
        print(f"Buy&Hold return:     " f"{result['benchmark_return_pct']:+.2f}%")

        print(f"Buy&Hold DD:         " f"{result['benchmark_dd_pct']:.2f}%")

    pd.DataFrame(summaries).to_csv(
        OUTPUT_DIR / "summary.csv",
        index=False,
    )

    print()
    print(f"Saved: " f"{OUTPUT_DIR / 'summary.csv'}")


if __name__ == "__main__":
    main()
