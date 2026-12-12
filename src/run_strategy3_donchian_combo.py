from pathlib import Path

import numpy as np
import pandas as pd

# ============================================================
# STRATEGY #3
# DONCHIAN ENSEMBLE TREND FOLLOWING
#
# Reference adaptation of:
# "Catching Crypto Trends"
#
# Long-only / No leverage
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

LOOKBACKS = [
    5,
    10,
    20,
    30,
    60,
    90,
    150,
    250,
    360,
]

VOL_WINDOW = 90
TARGET_VOL = 0.25

# User constraint:
# no leverage.
MAX_ASSET_EXPOSURE = 1.0

REBALANCE_THRESHOLD = 0.20

INITIAL_CAPITAL = 100.0

DATA_DIR = Path("data/xgboost_1h")

OUTPUT_DIR = Path("data/strategy3_donchian_combo")

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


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

    drawdown = equity / peak - 1.0

    return float(drawdown.min() * 100.0)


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
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
        hours=("close", "count"),
    )

    daily = daily[daily["hours"] == 24].drop(columns=["hours"]).dropna()

    return daily


# ============================================================
# COMMON DATA
# ============================================================


def build_common_data():

    data = {symbol: load_daily(symbol) for symbol in SYMBOLS}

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
# DONCHIAN ENSEMBLE
# ============================================================


def build_asset_signal(df):

    df = df.copy()

    returns = df["close"].pct_change(fill_method=None)

    # Crypto trades 365 days/year.
    df["annual_vol"] = returns.rolling(VOL_WINDOW).std() * np.sqrt(365.0)

    horizon_positions = {}

    signal_change = np.zeros(
        len(df),
        dtype=bool,
    )

    for n in LOOKBACKS:

        upper = df["close"].rolling(n).max()

        lower = df["close"].rolling(n).min()

        midpoint = (upper + lower) / 2.0

        position = np.zeros(len(df))

        trailing_stop = np.full(
            len(df),
            np.nan,
        )

        current_position = 0
        current_stop = np.nan

        for i in range(len(df)):

            close = float(df["close"].iloc[i])

            up = upper.iloc[i]
            mid = midpoint.iloc[i]

            previous_position = current_position

            if pd.isna(up) or pd.isna(mid):

                position[i] = 0
                continue

            # ================================================
            # PAPER SIGNAL:
            #
            # LONG when Close == Donchian Upper
            # EXIT when Close <= trailing stop
            # ================================================

            if np.isclose(
                close,
                float(up),
                rtol=1e-10,
                atol=1e-12,
            ):

                if current_position == 0:

                    current_position = 1
                    current_stop = float(mid)

                else:

                    current_stop = max(
                        current_stop,
                        float(mid),
                    )

            elif current_position == 1 and close <= current_stop:

                current_position = 0
                current_stop = np.nan

            elif current_position == 1:

                current_stop = max(
                    current_stop,
                    float(mid),
                )

            position[i] = current_position

            if current_position == 1:

                trailing_stop[i] = current_stop

            if current_position != previous_position:

                signal_change[i] = True

        horizon_positions[n] = position

    # ========================================================
    # ENSEMBLE
    # ========================================================

    position_matrix = np.column_stack([horizon_positions[n] for n in LOOKBACKS])

    active_fraction = position_matrix.mean(axis=1)

    vol_scale = TARGET_VOL / df["annual_vol"]

    vol_scale = vol_scale.clip(upper=MAX_ASSET_EXPOSURE)

    raw_target = active_fraction * vol_scale

    raw_target = raw_target.clip(
        lower=0.0,
        upper=1.0,
    )

    # ========================================================
    # 20% REBALANCE BAND
    #
    # Signal changes are ALWAYS applied.
    #
    # Volatility-only changes are applied only when the
    # target allocation differs by >20%.
    # ========================================================

    effective = np.full(
        len(df),
        np.nan,
    )

    previous_effective = 0.0

    for i in range(len(df)):

        target = raw_target.iloc[i]

        if pd.isna(target):

            effective[i] = np.nan
            continue

        if signal_change[i]:

            previous_effective = float(target)

        elif abs(float(target) - previous_effective) > REBALANCE_THRESHOLD:

            previous_effective = float(target)

        effective[i] = previous_effective

    df["active_models"] = position_matrix.sum(axis=1)

    df["raw_target"] = raw_target

    df["target"] = effective

    df["signal_change"] = signal_change

    return df


# ============================================================
# BUILD TARGET PANEL
# ============================================================


def build_target_panel(data):

    targets = {}
    opens = {}
    closes = {}

    processed = {}

    for symbol in SYMBOLS:

        processed[symbol] = build_asset_signal(data[symbol])

        targets[symbol] = processed[symbol]["target"]

        opens[symbol] = data[symbol]["open"]

        closes[symbol] = data[symbol]["close"]

    target_df = pd.DataFrame(targets)

    open_df = pd.DataFrame(opens)

    close_df = pd.DataFrame(closes)

    # Equal capital budget for each asset,
    # as in the diversified paper portfolio.
    portfolio_targets = target_df / len(SYMBOLS)

    return (
        portfolio_targets,
        open_df,
        close_df,
        processed,
    )


# ============================================================
# BACKTEST
# ============================================================


def run_backtest(
    target_df,
    open_df,
    close_df,
    fee_rate,
    slippage_rate,
):

    # Need all 360-day Donchian models
    # and 90-day volatility ready.
    valid = target_df.notna().all(axis=1)

    valid_positions = np.where(valid.to_numpy())[0]

    if not len(valid_positions):

        raise RuntimeError("No valid test period.")

    signal_start = int(valid_positions[0])

    # Signal from day t executes
    # at OPEN of day t+1.
    start_position = signal_start + 1

    cash = INITIAL_CAPITAL

    quantity = {symbol: 0.0 for symbol in SYMBOLS}

    total_fees = 0.0
    transactions = 0

    equity_rows = []
    transaction_rows = []

    for i in range(start_position, len(open_df)):

        timestamp = open_df.index[i]

        previous_signal_date = target_df.index[i - 1]

        target_weights = target_df.loc[previous_signal_date]

        # ====================================================
        # PORTFOLIO VALUE AT CURRENT OPEN
        # ====================================================

        current_values = {}

        equity_open = cash

        for symbol in SYMBOLS:

            open_price = float(
                open_df.loc[
                    timestamp,
                    symbol,
                ]
            )

            value = quantity[symbol] * open_price

            current_values[symbol] = value

            equity_open += value

        # ====================================================
        # TARGET VALUES
        # ====================================================

        desired_values = {
            symbol: (equity_open * float(target_weights[symbol])) for symbol in SYMBOLS
        }

        # ====================================================
        # SELL FIRST
        # ====================================================

        for symbol in SYMBOLS:

            current_value = current_values[symbol]

            desired_value = desired_values[symbol]

            if desired_value >= current_value:

                continue

            value_to_sell = current_value - desired_value

            if value_to_sell <= 1e-10:
                continue

            open_price = float(
                open_df.loc[
                    timestamp,
                    symbol,
                ]
            )

            execution_price = open_price * (1.0 - slippage_rate)

            qty_to_sell = value_to_sell / open_price

            qty_to_sell = min(
                qty_to_sell,
                quantity[symbol],
            )

            gross = qty_to_sell * execution_price

            fee = gross * fee_rate

            cash += gross - fee

            quantity[symbol] -= qty_to_sell

            total_fees += fee
            transactions += 1

            transaction_rows.append(
                {
                    "timestamp": timestamp,
                    "symbol": symbol,
                    "action": "SELL",
                    "value": gross,
                    "fee": fee,
                }
            )

        # ====================================================
        # BUY
        # ====================================================

        # Recalculate current value after sells.
        for symbol in SYMBOLS:

            open_price = float(
                open_df.loc[
                    timestamp,
                    symbol,
                ]
            )

            current_value = quantity[symbol] * open_price

            desired_value = desired_values[symbol]

            if desired_value <= current_value:

                continue

            value_to_buy = desired_value - current_value

            # Need cash for both purchase and fee.
            max_trade = cash / (1.0 + fee_rate)

            value_to_buy = min(
                value_to_buy,
                max_trade,
            )

            if value_to_buy <= 1e-10:
                continue

            execution_price = open_price * (1.0 + slippage_rate)

            qty_to_buy = value_to_buy / execution_price

            fee = value_to_buy * fee_rate

            cash -= value_to_buy + fee

            quantity[symbol] += qty_to_buy

            total_fees += fee
            transactions += 1

            transaction_rows.append(
                {
                    "timestamp": timestamp,
                    "symbol": symbol,
                    "action": "BUY",
                    "value": value_to_buy,
                    "fee": fee,
                }
            )

        # ====================================================
        # MARK TO MARKET AT CLOSE
        # ====================================================

        equity_close = cash
        invested_value = 0.0

        for symbol in SYMBOLS:

            close_price = float(
                close_df.loc[
                    timestamp,
                    symbol,
                ]
            )

            value = quantity[symbol] * close_price

            equity_close += value
            invested_value += value

        exposure = invested_value / equity_close if equity_close > 0 else 0.0

        equity_rows.append(
            {
                "timestamp": timestamp,
                "equity": equity_close,
                "cash": cash,
                "invested": invested_value,
                "exposure": exposure,
            }
        )

    # ========================================================
    # FINAL LIQUIDATION
    # ========================================================

    final_timestamp = close_df.index[-1]

    for symbol in SYMBOLS:

        if quantity[symbol] <= 0:
            continue

        close_price = float(
            close_df.loc[
                final_timestamp,
                symbol,
            ]
        )

        execution_price = close_price * (1.0 - slippage_rate)

        gross = quantity[symbol] * execution_price

        fee = gross * fee_rate

        cash += gross - fee

        total_fees += fee
        transactions += 1

        transaction_rows.append(
            {
                "timestamp": final_timestamp,
                "symbol": symbol,
                "action": "FINAL_SELL",
                "value": gross,
                "fee": fee,
            }
        )

        quantity[symbol] = 0.0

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

    equity_df.loc[
        equity_df.index[-1],
        "exposure",
    ] = 0.0

    trades_df = pd.DataFrame(transaction_rows)

    final_capital = float(cash)

    net_return = (final_capital / INITIAL_CAPITAL - 1.0) * 100.0

    dd = max_drawdown(equity_df["equity"])

    test_days = (equity_df["timestamp"].iloc[-1] - equity_df["timestamp"].iloc[0]).days

    test_years = test_days / 365.25

    if test_years > 0 and final_capital > 0:

        cagr = ((final_capital / INITIAL_CAPITAL) ** (1.0 / test_years) - 1.0) * 100.0

    else:

        cagr = np.nan

    return {
        "equity": equity_df,
        "trades": trades_df,
        "start": equity_df["timestamp"].iloc[0],
        "end": equity_df["timestamp"].iloc[-1],
        "final_capital": final_capital,
        "return_pct": net_return,
        "cagr_pct": cagr,
        "max_drawdown_pct": dd,
        "transactions": transactions,
        "fees": total_fees,
        "average_exposure_pct": float(equity_df["exposure"].mean() * 100.0),
    }


# ============================================================
# MAIN
# ============================================================


def main():

    print()
    print("=" * 110)

    print("STRATEGY #3 — " "DONCHIAN COMBO TREND FOLLOWING")

    print("=" * 110)

    print()
    print(f"Universe:       " f"{len(SYMBOLS)} assets")

    print(f"Lookbacks:      " f"{LOOKBACKS}")

    print(f"Volatility:     " f"{VOL_WINDOW} days")

    print(f"Target vol:     " f"{TARGET_VOL * 100:.0f}%")

    print(f"Leverage cap:   " f"{MAX_ASSET_EXPOSURE:.0f}x")

    print(f"Rebalance band: " f"{REBALANCE_THRESHOLD * 100:.0f}%")

    data = build_common_data()

    (
        targets,
        opens,
        closes,
        processed,
    ) = build_target_panel(data)

    print()
    print(f"Data: " f"{opens.index[0].date()} " f"→ " f"{opens.index[-1].date()}")

    print()

    summaries = []

    for scenario in SCENARIOS:

        result = run_backtest(
            target_df=targets,
            open_df=opens,
            close_df=closes,
            fee_rate=scenario["fee"],
            slippage_rate=scenario["slippage"],
        )

        name = scenario["name"]

        result["equity"].to_csv(
            OUTPUT_DIR / f"{name}_equity.csv",
            index=False,
        )

        result["trades"].to_csv(
            OUTPUT_DIR / f"{name}_transactions.csv",
            index=False,
        )

        summary = {
            "scenario": name,
            "start": result["start"],
            "end": result["end"],
            "final_capital": result["final_capital"],
            "return_pct": result["return_pct"],
            "cagr_pct": result["cagr_pct"],
            "max_drawdown_pct": result["max_drawdown_pct"],
            "transactions": result["transactions"],
            "fees": result["fees"],
            "average_exposure_pct": result["average_exposure_pct"],
        }

        summaries.append(summary)

        print("=" * 110)

        print(name.upper())

        print("=" * 110)

        print()

        print(
            f"Test:              "
            f"{result['start'].date()} "
            f"→ "
            f"{result['end'].date()}"
        )

        print(f"Final capital:     " f"{result['final_capital']:.2f} USDT")

        print(f"Net return:        " f"{result['return_pct']:+.2f}%")

        print(f"CAGR:              " f"{result['cagr_pct']:+.2f}%")

        print(f"Maximum drawdown:  " f"{result['max_drawdown_pct']:.2f}%")

        print(f"Transactions:      " f"{result['transactions']}")

        print(f"Average exposure:  " f"{result['average_exposure_pct']:.2f}%")

        print(f"Total fees:        " f"{result['fees']:.4f} USDT")

        print()

    pd.DataFrame(summaries).to_csv(
        OUTPUT_DIR / "summary.csv",
        index=False,
    )

    print(f"Saved: " f"{OUTPUT_DIR / 'summary.csv'}")


if __name__ == "__main__":
    main()
