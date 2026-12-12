from pathlib import Path
import math

import numpy as np
import pandas as pd

# ============================================================
# STRATEGY #4
# LOW-VOLATILITY CROSS-SECTIONAL — LONG ONLY
#
# Frozen before results:
# - 90-day realized volatility
# - select lowest-volatility tercile
# - monthly rebalance
# - equal weight
# - next-day-open execution
# - spot / long only / no leverage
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

OUTPUT_DIR = Path("data/strategy4_low_volatility")

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

VOL_WINDOW = 90

SELECT_FRACTION = 1.0 / 3.0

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


def max_drawdown(equity):

    peak = equity.cummax()

    dd = equity / peak - 1.0

    return float(dd.min() * 100.0)


def metrics(equity):

    equity = equity.dropna()

    returns = equity.pct_change(fill_method=None).dropna()

    initial = float(equity.iloc[0])

    final = float(equity.iloc[-1])

    total_return = (final / initial - 1.0) * 100.0

    days = (equity.index[-1] - equity.index[0]).days

    years = days / 365.25

    cagr = ((final / initial) ** (1.0 / years) - 1.0) * 100.0

    annual_vol = returns.std() * np.sqrt(365.0) * 100.0

    sharpe = (
        returns.mean() / returns.std() * np.sqrt(365.0) if returns.std() > 0 else np.nan
    )

    return {
        "return_pct": total_return,
        "cagr_pct": cagr,
        "annual_vol_pct": annual_vol,
        "sharpe": sharpe,
        "max_drawdown_pct": max_drawdown(equity),
    }


# ============================================================
# LOAD 1H -> DAILY
# ============================================================


def load_daily(symbol):

    path = DATA_DIR / f"{symbol}_spot_1h.csv"

    df = pd.read_csv(
        path,
        parse_dates=["timestamp"],
    )

    df = df.sort_values("timestamp").set_index("timestamp")

    daily = df.resample("1D").agg(
        open=("open", "first"),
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
# VOLATILITY SIGNAL
# ============================================================


def build_signal(closes):

    returns = closes.pct_change(fill_method=None)

    realized_vol = returns.rolling(VOL_WINDOW).std() * np.sqrt(365.0)

    n_selected = math.ceil(len(SYMBOLS) * SELECT_FRACTION)

    targets = pd.DataFrame(
        np.nan,
        index=closes.index,
        columns=SYMBOLS,
    )

    selections = []

    for i, timestamp in enumerate(closes.index):

        # Only make decisions at calendar month-end.
        if i == len(closes) - 1:

            continue

        next_timestamp = closes.index[i + 1]

        if timestamp.month == next_timestamp.month:

            continue

        vol = realized_vol.loc[timestamp]

        if vol.isna().any():

            continue

        selected = vol.nsmallest(n_selected).index.tolist()

        targets.loc[timestamp] = 0.0

        weight = 1.0 / len(selected)

        for symbol in selected:

            targets.loc[
                timestamp,
                symbol,
            ] = weight

        selections.append(
            {
                "signal_date": timestamp,
                "execution_date": next_timestamp,
                "selected": ",".join(selected),
                "mean_selected_vol_pct": float(vol[selected].mean() * 100.0),
            }
        )

    return (
        targets,
        pd.DataFrame(selections),
        realized_vol,
    )


# ============================================================
# BACKTEST
# ============================================================


def run_backtest(
    targets,
    opens,
    closes,
    fee_rate,
    slippage_rate,
):

    valid = targets.notna().all(axis=1)

    decision_positions = np.where(valid.to_numpy())[0]

    if not len(decision_positions):

        raise RuntimeError("No valid monthly signals.")

    first_decision = int(decision_positions[0])

    first_execution = first_decision + 1

    cash = float(INITIAL_CAPITAL)

    quantities = {symbol: 0.0 for symbol in SYMBOLS}

    pending_target = None

    total_fees = 0.0
    transactions = 0
    rebalances = 0

    rows = []
    transaction_rows = []

    for i in range(
        first_execution,
        len(opens),
    ):

        timestamp = opens.index[i]

        previous_date = opens.index[i - 1]

        if bool(valid.iloc[i - 1]):

            pending_target = targets.iloc[i - 1].astype(float).copy()

        # ====================================================
        # MONTHLY REBALANCE AT OPEN
        # ====================================================

        if pending_target is not None:

            rebalances += 1

            equity_open = cash

            current_values = {}

            for symbol in SYMBOLS:

                price = float(
                    opens.loc[
                        timestamp,
                        symbol,
                    ]
                )

                value = quantities[symbol] * price

                current_values[symbol] = value

                equity_open += value

            desired_values = {
                symbol: equity_open * float(pending_target[symbol])
                for symbol in SYMBOLS
            }

            # ================================================
            # SELL FIRST
            # ================================================

            for symbol in SYMBOLS:

                current_value = current_values[symbol]

                desired_value = desired_values[symbol]

                if current_value <= desired_value + 1e-12:

                    continue

                market_price = float(
                    opens.loc[
                        timestamp,
                        symbol,
                    ]
                )

                value_to_sell = current_value - desired_value

                qty_to_sell = value_to_sell / market_price

                execution_price = market_price * (1.0 - slippage_rate)

                gross = qty_to_sell * execution_price

                fee = gross * fee_rate

                cash += gross - fee

                quantities[symbol] -= qty_to_sell

                total_fees += fee
                transactions += 1

                transaction_rows.append(
                    {
                        "timestamp": timestamp,
                        "symbol": symbol,
                        "action": "SELL",
                        "fee": fee,
                    }
                )

            # ================================================
            # BUY REQUESTS
            # ================================================

            requests = {}
            total_required = 0.0

            for symbol in SYMBOLS:

                market_price = float(
                    opens.loc[
                        timestamp,
                        symbol,
                    ]
                )

                current_value = quantities[symbol] * market_price

                desired_value = desired_values[symbol]

                if desired_value <= current_value + 1e-12:

                    continue

                value_to_buy = desired_value - current_value

                execution_price = market_price * (1.0 + slippage_rate)

                # quantity based on desired
                # market value at open.
                qty = value_to_buy / market_price

                gross = qty * execution_price

                fee = gross * fee_rate

                requests[symbol] = (
                    qty,
                    execution_price,
                )

                total_required += gross + fee

            scale = (
                min(
                    1.0,
                    cash / total_required,
                )
                if total_required > 0
                else 0.0
            )

            # ================================================
            # BUY
            # ================================================

            for (
                symbol,
                (
                    requested_qty,
                    execution_price,
                ),
            ) in requests.items():

                qty = requested_qty * scale

                gross = qty * execution_price

                fee = gross * fee_rate

                cash -= gross + fee

                quantities[symbol] += qty

                total_fees += fee
                transactions += 1

                transaction_rows.append(
                    {
                        "timestamp": timestamp,
                        "symbol": symbol,
                        "action": "BUY",
                        "fee": fee,
                    }
                )

            pending_target = None

        # ====================================================
        # MARK TO MARKET
        # ====================================================

        invested = sum(
            quantities[symbol]
            * float(
                closes.loc[
                    timestamp,
                    symbol,
                ]
            )
            for symbol in SYMBOLS
        )

        equity = cash + invested

        rows.append(
            {
                "timestamp": timestamp,
                "equity": equity,
                "cash": cash,
                "invested": invested,
                "exposure": (invested / equity if equity > 0 else 0.0),
            }
        )

    # ========================================================
    # FINAL LIQUIDATION
    # ========================================================

    final_timestamp = closes.index[-1]

    for symbol in SYMBOLS:

        qty = quantities[symbol]

        if qty <= 1e-12:

            continue

        execution_price = float(
            closes.loc[
                final_timestamp,
                symbol,
            ]
        ) * (1.0 - slippage_rate)

        gross = qty * execution_price

        fee = gross * fee_rate

        cash += gross - fee

        total_fees += fee
        transactions += 1

    equity_df = pd.DataFrame(rows).set_index("timestamp")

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

    equity_df.loc[
        equity_df.index[-1],
        "exposure",
    ] = 0.0

    result_metrics = metrics(equity_df["equity"])

    return {
        **result_metrics,
        "final_capital": cash,
        "transactions": transactions,
        "rebalances": rebalances,
        "fees": total_fees,
        "average_exposure_pct": float(equity_df["exposure"].mean() * 100.0),
        "equity": equity_df,
        "transactions_df": pd.DataFrame(transaction_rows),
    }


# ============================================================
# MAIN
# ============================================================


def main():

    print()
    print("=" * 110)
    print("STRATEGY #4 — " "LOW-VOLATILITY CROSS-SECTIONAL")
    print("=" * 110)

    opens, closes = build_panels()

    (
        targets,
        selections,
        realized_vol,
    ) = build_signal(closes)

    n_selected = math.ceil(len(SYMBOLS) * SELECT_FRACTION)

    print()
    print(f"Universe:           " f"{len(SYMBOLS)} assets")

    print(f"Volatility window:  " f"{VOL_WINDOW} days")

    print(f"Selected:           " f"{n_selected} lowest-vol assets")

    print(f"Rebalance:          " f"monthly")

    print(f"Leverage:           " f"none")

    print(
        f"Data:               "
        f"{closes.index[0].date()} "
        f"→ "
        f"{closes.index[-1].date()}"
    )

    selections.to_csv(
        OUTPUT_DIR / "selections.csv",
        index=False,
    )

    summaries = []

    for scenario in SCENARIOS:

        result = run_backtest(
            targets=targets,
            opens=opens,
            closes=closes,
            fee_rate=scenario["fee"],
            slippage_rate=scenario["slippage"],
        )

        name = scenario["name"]

        result["equity"].to_csv(OUTPUT_DIR / f"{name}_equity.csv")

        result["transactions_df"].to_csv(
            OUTPUT_DIR / f"{name}_transactions.csv",
            index=False,
        )

        summary = {
            "scenario": name,
            "final_capital": result["final_capital"],
            "return_pct": result["return_pct"],
            "cagr_pct": result["cagr_pct"],
            "annual_vol_pct": result["annual_vol_pct"],
            "sharpe": result["sharpe"],
            "max_drawdown_pct": result["max_drawdown_pct"],
            "transactions": result["transactions"],
            "rebalances": result["rebalances"],
            "average_exposure_pct": result["average_exposure_pct"],
            "fees": result["fees"],
        }

        summaries.append(summary)

        print()
        print("=" * 110)
        print(name.upper())
        print("=" * 110)
        print()

        print(f"Final capital:       " f"{result['final_capital']:.2f} USDT")

        print(f"Net return:          " f"{result['return_pct']:+.2f}%")

        print(f"CAGR:                " f"{result['cagr_pct']:+.2f}%")

        print(f"Annual volatility:   " f"{result['annual_vol_pct']:.2f}%")

        print(f"Sharpe:              " f"{result['sharpe']:.2f}")

        print(f"Maximum drawdown:    " f"{result['max_drawdown_pct']:.2f}%")

        print(f"Transactions:        " f"{result['transactions']}")

        print(f"Monthly rebalances:  " f"{result['rebalances']}")

        print(f"Average exposure:    " f"{result['average_exposure_pct']:.2f}%")

        print(f"Total fees:          " f"{result['fees']:.4f} USDT")

    pd.DataFrame(summaries).to_csv(
        OUTPUT_DIR / "summary.csv",
        index=False,
    )

    print()
    print(f"Saved: " f"{OUTPUT_DIR / 'summary.csv'}")


if __name__ == "__main__":
    main()
