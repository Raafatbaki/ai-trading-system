from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

# ============================================================
# CONFIG — FIXED BEFORE RESULTS
# ============================================================

SYMBOLS = [
    "BTCUSDT",
    "ETHUSDT",
    "SOLUSDT",
]

DATA_DIR = Path("data/strategy3_orderflow")

OUTPUT_DIR = DATA_DIR / "killtest"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

INITIAL_CAPITAL = 100.0

# About first half of 90-day sample.
MIN_TRAIN_DAYS = 45

# Predicted return must clear baseline
# round-trip transaction cost.
SIGNAL_THRESHOLD = 0.002  # 0.20%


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


FEATURES = [
    "log_order_flow",
    "volume_imbalance",
    "trade_imbalance",
    "orderflow_3d",
    "orderflow_7d",
    "return_1d",
    "return_3d",
    "return_7d",
    "intraday_volatility",
    "volume_change_1d",
]


MODEL_PARAMS = {
    "n_estimators": 250,
    "max_depth": 3,
    "learning_rate": 0.03,
    "min_child_weight": 5,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "objective": "reg:squarederror",
    "tree_method": "hist",
    "random_state": 42,
    "n_jobs": -1,
}


# ============================================================
# HELPERS
# ============================================================


def max_drawdown(
    equity: pd.Series,
):

    peak = equity.cummax()

    drawdown = equity / peak - 1.0

    return float(drawdown.min() * 100.0)


# ============================================================
# LOAD HOURLY ORDER FLOW
# ============================================================


def load_hourly(
    symbol: str,
):

    path = DATA_DIR / f"{symbol}_orderflow_1h.csv"

    df = pd.read_csv(
        path,
        parse_dates=["timestamp"],
    )

    return df.sort_values("timestamp").reset_index(drop=True)


# ============================================================
# HOURLY -> DAILY FEATURES
# ============================================================


def build_daily(
    symbol: str,
):

    hourly = load_hourly(symbol)

    hourly["day"] = hourly["timestamp"].dt.floor("D")

    hourly["hour_return"] = hourly["close"].pct_change(fill_method=None)

    daily = hourly.groupby(
        "day",
        sort=True,
    ).agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
        buy_volume=(
            "buy_volume",
            "sum",
        ),
        sell_volume=(
            "sell_volume",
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
        buy_trades=(
            "buy_trades",
            "sum",
        ),
        sell_trades=(
            "sell_trades",
            "sum",
        ),
        intraday_volatility=(
            "hour_return",
            "std",
        ),
        hours=(
            "timestamp",
            "size",
        ),
    )

    # All days should be complete.
    daily = daily[daily["hours"] == 24].copy()

    # --------------------------------------------------------
    # ORDER FLOW
    #
    # Paper-style concept:
    # log(buyer-initiated / seller-initiated volume)
    # Here we use USD notional on Bybit Spot.
    # --------------------------------------------------------

    eps = 1e-12

    daily["log_order_flow"] = np.log(
        (daily["buy_notional"] + eps) / (daily["sell_notional"] + eps)
    )

    total_volume = daily["buy_volume"] + daily["sell_volume"]

    daily["volume_imbalance"] = (
        daily["buy_volume"] - daily["sell_volume"]
    ) / total_volume.replace(
        0,
        np.nan,
    )

    total_trades = daily["buy_trades"] + daily["sell_trades"]

    daily["trade_imbalance"] = (
        daily["buy_trades"] - daily["sell_trades"]
    ) / total_trades.replace(
        0,
        np.nan,
    )

    # --------------------------------------------------------
    # ORDER FLOW MEMORY
    # --------------------------------------------------------

    daily["orderflow_3d"] = daily["log_order_flow"].rolling(3).mean()

    daily["orderflow_7d"] = daily["log_order_flow"].rolling(7).mean()

    # --------------------------------------------------------
    # LAGGED RETURNS
    #
    # Important because the published paper finds
    # order flow and lagged returns contain opposing
    # information components.
    # --------------------------------------------------------

    daily["return_1d"] = daily["close"].pct_change(
        1,
        fill_method=None,
    )

    daily["return_3d"] = daily["close"].pct_change(
        3,
        fill_method=None,
    )

    daily["return_7d"] = daily["close"].pct_change(
        7,
        fill_method=None,
    )

    daily["volume_change_1d"] = daily["volume"].pct_change(
        1,
        fill_method=None,
    )

    # ========================================================
    # TARGET
    #
    # Features are known after day D closes.
    #
    # Execute:
    # D+1 OPEN
    #
    # Exit / rebalance:
    # D+2 OPEN
    # ========================================================

    daily["entry_open"] = daily["open"].shift(-1)

    daily["exit_open"] = daily["open"].shift(-2)

    daily["target_return"] = daily["exit_open"] / daily["entry_open"] - 1.0

    timestamps = pd.Series(
        daily.index,
        index=daily.index,
    )

    daily["entry_timestamp"] = timestamps.shift(-1)

    daily["exit_timestamp"] = timestamps.shift(-2)

    daily["symbol"] = symbol

    return daily


# ============================================================
# BUILD POOLED DATASET
# ============================================================


def build_dataset():

    tables = []

    price_tables = {}

    for symbol in SYMBOLS:

        daily = build_daily(symbol)

        price_tables[symbol] = daily.copy()

        usable = (
            daily.replace(
                [np.inf, -np.inf],
                np.nan,
            )
            .dropna(
                subset=(
                    FEATURES
                    + [
                        "target_return",
                        "entry_timestamp",
                        "exit_timestamp",
                    ]
                )
            )
            .copy()
        )

        tables.append(usable)

    pooled = pd.concat(tables)

    pooled = pooled.reset_index().rename(columns={"day": "decision_date"})

    return (
        pooled,
        price_tables,
    )


# ============================================================
# WALK-FORWARD PREDICTIONS
# ============================================================


def walk_forward(
    pooled: pd.DataFrame,
):

    dates = sorted(pooled["decision_date"].unique())

    if len(dates) <= MIN_TRAIN_DAYS:

        raise RuntimeError("Not enough daily observations.")

    predictions = []

    first_test_date = dates[MIN_TRAIN_DAYS]

    test_dates = [date for date in dates if date >= first_test_date]

    print()
    print(f"First OOS decision: " f"{pd.Timestamp(first_test_date).date()}")

    print(f"OOS decision days:  " f"{len(test_dates)}")

    for counter, decision_date in enumerate(
        test_dates,
        start=1,
    ):

        decision_date = pd.Timestamp(decision_date)

        # ====================================================
        # CAUSAL TRAINING
        #
        # At the END of decision_date D,
        # only targets whose exit open has
        # already occurred are allowed.
        # ====================================================

        train = pooled[pooled["exit_timestamp"] <= decision_date].copy()

        current = pooled[pooled["decision_date"] == decision_date].copy()

        if len(train) < 60 or current.empty:

            continue

        model = XGBRegressor(**MODEL_PARAMS)

        model.fit(
            train[FEATURES],
            train["target_return"],
        )

        prediction = model.predict(current[FEATURES])

        current["predicted_return"] = prediction

        # Best coin for next 24-hour holding period.
        best = current.sort_values(
            "predicted_return",
            ascending=False,
        ).iloc[0]

        predicted_return = float(best["predicted_return"])

        # Cost-aware long/cash filter.
        if predicted_return > SIGNAL_THRESHOLD:

            target_symbol = best["symbol"]

        else:

            target_symbol = "CASH"

        predictions.append(
            {
                "decision_date": decision_date,
                "entry_timestamp": best["entry_timestamp"],
                "exit_timestamp": best["exit_timestamp"],
                "target_symbol": target_symbol,
                "best_symbol": best["symbol"],
                "predicted_return": predicted_return,
                "actual_return": float(best["target_return"]),
            }
        )

        print(
            f"[{counter:>2}/"
            f"{len(test_dates)}] "
            f"{decision_date.date()} | "
            f"{target_symbol:<8} | "
            f"pred="
            f"{predicted_return * 100:+.3f}%"
        )

    result = pd.DataFrame(predictions)

    result.to_csv(
        OUTPUT_DIR / "oos_predictions.csv",
        index=False,
    )

    return result


# ============================================================
# BACKTEST
# ============================================================


def run_backtest(
    predictions: pd.DataFrame,
    price_tables: dict,
    fee_rate: float,
    slippage_rate: float,
):

    cash = INITIAL_CAPITAL

    current_symbol = None
    quantity = 0.0

    total_fees = 0.0
    transactions = 0

    equity_rows = []
    trade_rows = []

    for _, decision in predictions.sort_values("entry_timestamp").iterrows():

        timestamp = pd.Timestamp(decision["entry_timestamp"])

        target_symbol = decision["target_symbol"]

        # ====================================================
        # CHANGE POSITION AT NEXT-DAY OPEN
        # ====================================================

        if current_symbol != target_symbol:

            # -----------------------------------------------
            # SELL EXISTING
            # -----------------------------------------------

            if current_symbol is not None:

                open_price = float(
                    price_tables[current_symbol].loc[
                        timestamp,
                        "open",
                    ]
                )

                execution = open_price * (1.0 - slippage_rate)

                gross = quantity * execution

                fee = gross * fee_rate

                cash = gross - fee

                total_fees += fee
                transactions += 1

                trade_rows.append(
                    {
                        "timestamp": timestamp,
                        "action": "SELL",
                        "symbol": current_symbol,
                        "price": execution,
                        "fee": fee,
                    }
                )

                current_symbol = None
                quantity = 0.0

            # -----------------------------------------------
            # BUY NEW TARGET
            # -----------------------------------------------

            if target_symbol != "CASH":

                open_price = float(
                    price_tables[target_symbol].loc[
                        timestamp,
                        "open",
                    ]
                )

                execution = open_price * (1.0 + slippage_rate)

                fee = cash * fee_rate

                investable = cash - fee

                quantity = investable / execution

                cash = 0.0

                total_fees += fee
                transactions += 1

                current_symbol = target_symbol

                trade_rows.append(
                    {
                        "timestamp": timestamp,
                        "action": "BUY",
                        "symbol": target_symbol,
                        "price": execution,
                        "fee": fee,
                    }
                )

        # ====================================================
        # MARK TO MARKET AT THAT DAY CLOSE
        # ====================================================

        if current_symbol is None:

            equity = cash

        else:

            close_price = float(
                price_tables[current_symbol].loc[
                    timestamp,
                    "close",
                ]
            )

            equity = quantity * close_price

        equity_rows.append(
            {
                "timestamp": timestamp,
                "equity": equity,
                "symbol": (current_symbol if current_symbol is not None else "CASH"),
            }
        )

    # ========================================================
    # FINAL EXIT AT LAST MODEL HORIZON OPEN
    # ========================================================

    final_timestamp = pd.Timestamp(predictions["exit_timestamp"].iloc[-1])

    if current_symbol is not None:

        open_price = float(
            price_tables[current_symbol].loc[
                final_timestamp,
                "open",
            ]
        )

        execution = open_price * (1.0 - slippage_rate)

        gross = quantity * execution

        fee = gross * fee_rate

        cash = gross - fee

        total_fees += fee
        transactions += 1

        trade_rows.append(
            {
                "timestamp": final_timestamp,
                "action": "FINAL_SELL",
                "symbol": current_symbol,
                "price": execution,
                "fee": fee,
            }
        )

    equity_rows.append(
        {
            "timestamp": final_timestamp,
            "equity": cash,
            "symbol": "CASH",
        }
    )

    equity_df = pd.DataFrame(equity_rows)

    trades_df = pd.DataFrame(trade_rows)

    final_capital = float(cash)

    net_return = (final_capital / INITIAL_CAPITAL - 1.0) * 100.0

    dd = max_drawdown(equity_df["equity"])

    return {
        "final_capital": final_capital,
        "return_pct": net_return,
        "max_drawdown_pct": dd,
        "transactions": transactions,
        "total_fees": total_fees,
        "equity": equity_df,
        "trades": trades_df,
    }


# ============================================================
# MAIN
# ============================================================


def main():

    print()
    print("=" * 110)
    print("STRATEGY #3 — " "ORDER FLOW NONLINEAR KILL TEST")
    print("=" * 110)

    print()
    print(f"Universe:          " f"{', '.join(SYMBOLS)}")

    print(f"Minimum training:  " f"{MIN_TRAIN_DAYS} days")

    print(f"Signal threshold:  " f"{SIGNAL_THRESHOLD * 100:.2f}%")

    pooled, price_tables = build_dataset()

    predictions = walk_forward(pooled)

    if predictions.empty:

        raise RuntimeError("No OOS predictions generated.")

    # ========================================================
    # FORECAST DIAGNOSTICS
    # ========================================================

    active = predictions[predictions["target_symbol"] != "CASH"]

    signal_days = len(active)

    cash_days = len(predictions) - signal_days

    if signal_days:

        signal_hit_rate = float((active["actual_return"] > 0).mean() * 100.0)

        mean_signal_return = float(active["actual_return"].mean() * 100.0)

    else:

        signal_hit_rate = np.nan
        mean_signal_return = np.nan

    print()
    print("=" * 110)
    print("OOS FORECAST SUMMARY")
    print("=" * 110)

    print()
    print(f"Decision days:          " f"{len(predictions)}")

    print(f"Long signal days:       " f"{signal_days}")

    print(f"Cash days:              " f"{cash_days}")

    print(f"Signal hit rate:        " f"{signal_hit_rate:.2f}%")

    print(f"Mean raw signal return: " f"{mean_signal_return:+.3f}%")

    # ========================================================
    # COST TESTS
    # ========================================================

    summaries = []

    for scenario in SCENARIOS:

        result = run_backtest(
            predictions,
            price_tables,
            fee_rate=(scenario["fee"]),
            slippage_rate=(scenario["slippage"]),
        )

        result["equity"].to_csv(
            OUTPUT_DIR / (scenario["name"] + "_equity.csv"),
            index=False,
        )

        result["trades"].to_csv(
            OUTPUT_DIR / (scenario["name"] + "_trades.csv"),
            index=False,
        )

        summaries.append(
            {
                "scenario": scenario["name"],
                "final_capital": result["final_capital"],
                "return_pct": result["return_pct"],
                "max_drawdown_pct": result["max_drawdown_pct"],
                "transactions": result["transactions"],
                "total_fees": result["total_fees"],
            }
        )

        print()
        print("=" * 110)
        print(scenario["name"].upper())
        print("=" * 110)

        print()
        print(f"Final capital:     " f"{result['final_capital']:.2f} USDT")

        print(f"Net return:        " f"{result['return_pct']:+.2f}%")

        print(f"Maximum drawdown:  " f"{result['max_drawdown_pct']:.2f}%")

        print(f"Transactions:      " f"{result['transactions']}")

        print(f"Total fees:        " f"{result['total_fees']:.4f} USDT")

    pd.DataFrame(summaries).to_csv(
        OUTPUT_DIR / "summary.csv",
        index=False,
    )

    print()
    print(f"Saved: " f"{OUTPUT_DIR / 'summary.csv'}")


if __name__ == "__main__":
    main()
