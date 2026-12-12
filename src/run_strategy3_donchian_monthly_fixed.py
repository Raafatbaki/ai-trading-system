from pathlib import Path

import numpy as np
import pandas as pd

from run_strategy3_donchian_combo import (
    SYMBOLS,
    LOOKBACKS,
    VOL_WINDOW,
    TARGET_VOL,
    MAX_ASSET_EXPOSURE,
    REBALANCE_THRESHOLD,
    INITIAL_CAPITAL,
    SCENARIOS,
    OUTPUT_DIR,
    build_common_data,
    build_asset_signal,
    max_drawdown,
)

# ============================================================
# STRATEGY #3
# DONCHIAN COMBO
#
# METHODOLOGY FIX:
#
# 1. Full 365-day warm-up.
# 2. Equal capital allocation across assets monthly.
# 3. Each asset runs independently inside its sleeve.
# 4. Signal changes remain immediate.
# 5. Existing 20% volatility rebalance threshold unchanged.
# ============================================================

WARMUP_DAYS = 365

RESULT_DIR = OUTPUT_DIR / "monthly_portfolio_fixed"

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# BUILD RAW PER-ASSET TARGETS
#
# IMPORTANT:
# These are NOT divided by number of assets.
#
# Each asset receives 1/N capital at monthly rebalance.
# Then its own Combo target controls exposure inside that sleeve.
# ============================================================


def build_panels(data):

    targets = {}
    opens = {}
    closes = {}

    for symbol in SYMBOLS:

        processed = build_asset_signal(data[symbol])

        targets[symbol] = processed["target"]

        opens[symbol] = data[symbol]["open"]

        closes[symbol] = data[symbol]["close"]

    return (
        pd.DataFrame(targets),
        pd.DataFrame(opens),
        pd.DataFrame(closes),
    )


# ============================================================
# MONTH-END CHECK
# ============================================================


def is_month_end(
    timestamp: pd.Timestamp,
):

    tomorrow = timestamp + pd.Timedelta(days=1)

    return tomorrow.month != timestamp.month


# ============================================================
# TRADE HELPERS
# ============================================================


def sell_position(
    symbol,
    qty_to_sell,
    timestamp,
    open_df,
    quantities,
    fee_rate,
    slippage_rate,
):

    if qty_to_sell <= 1e-12:

        return 0.0, 0.0

    market_price = float(
        open_df.loc[
            timestamp,
            symbol,
        ]
    )

    qty_to_sell = min(
        qty_to_sell,
        quantities[symbol],
    )

    execution_price = market_price * (1.0 - slippage_rate)

    gross = qty_to_sell * execution_price

    fee = gross * fee_rate

    proceeds = gross - fee

    quantities[symbol] -= qty_to_sell

    return (
        proceeds,
        fee,
    )


def buy_position(
    symbol,
    trade_value,
    timestamp,
    open_df,
    quantities,
    fee_rate,
    slippage_rate,
):

    if trade_value <= 1e-12:

        return 0.0, 0.0

    market_price = float(
        open_df.loc[
            timestamp,
            symbol,
        ]
    )

    execution_price = market_price * (1.0 + slippage_rate)

    fee = trade_value * fee_rate

    qty = trade_value / execution_price

    quantities[symbol] += qty

    total_cost = trade_value + fee

    return (
        total_cost,
        fee,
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

    # ========================================================
    # FULL ONE-YEAR WARM-UP
    # ========================================================

    first_date = target_df.index[0]

    history_ready_date = first_date + pd.Timedelta(days=WARMUP_DAYS)

    valid_positions = np.where(
        (target_df.index >= history_ready_date)
        & target_df.notna().all(axis=1).to_numpy()
    )[0]

    if not len(valid_positions):

        raise RuntimeError("No valid period after " "365-day warm-up.")

    first_signal_position = int(valid_positions[0])

    # Signal known at close t,
    # execution open t+1.
    start_position = first_signal_position + 1

    # ========================================================
    # PORTFOLIO STATE
    #
    # Each asset has its own cash sleeve.
    # ========================================================

    initial_sleeve = INITIAL_CAPITAL / len(SYMBOLS)

    sleeve_cash = {symbol: initial_sleeve for symbol in SYMBOLS}

    quantities = {symbol: 0.0 for symbol in SYMBOLS}

    previous_targets = pd.Series(
        0.0,
        index=SYMBOLS,
        dtype=float,
    )

    total_fees = 0.0
    transactions = 0

    monthly_rebalances = 0
    signal_rebalance_days = 0

    transaction_rows = []
    equity_rows = []

    first_execution = True

    # ========================================================
    # DAILY LOOP
    # ========================================================

    for i in range(
        start_position,
        len(open_df),
    ):

        timestamp = open_df.index[i]

        signal_date = target_df.index[i - 1]

        current_targets = target_df.loc[signal_date].astype(float)

        monthly_event = first_execution or is_month_end(signal_date)

        # ====================================================
        # MONTHLY CROSS-SECTIONAL REBALANCE
        #
        # Equal AUM assigned to every asset sleeve.
        # ====================================================

        if monthly_event:

            monthly_rebalances += 1

            # -----------------------------------------------
            # Total portfolio equity at current OPEN.
            # -----------------------------------------------

            total_equity = 0.0

            for symbol in SYMBOLS:

                price = float(
                    open_df.loc[
                        timestamp,
                        symbol,
                    ]
                )

                total_equity += sleeve_cash[symbol] + quantities[symbol] * price

            equal_aum = total_equity / len(SYMBOLS)

            desired_position_values = {
                symbol: (equal_aum * float(current_targets[symbol]))
                for symbol in SYMBOLS
            }

            # Pool cash because monthly rebalance
            # reallocates capital across sleeves.
            global_cash = sum(sleeve_cash.values())

            monthly_fees = {symbol: 0.0 for symbol in SYMBOLS}

            # -----------------------------------------------
            # SELL FIRST
            # -----------------------------------------------

            for symbol in SYMBOLS:

                price = float(
                    open_df.loc[
                        timestamp,
                        symbol,
                    ]
                )

                current_value = quantities[symbol] * price

                desired_value = desired_position_values[symbol]

                if current_value <= desired_value + 1e-12:
                    continue

                value_to_sell = current_value - desired_value

                qty_to_sell = value_to_sell / price

                proceeds, fee = sell_position(
                    symbol=symbol,
                    qty_to_sell=qty_to_sell,
                    timestamp=timestamp,
                    open_df=open_df,
                    quantities=quantities,
                    fee_rate=fee_rate,
                    slippage_rate=slippage_rate,
                )

                global_cash += proceeds

                total_fees += fee
                monthly_fees[symbol] += fee
                transactions += 1

                transaction_rows.append(
                    {
                        "timestamp": timestamp,
                        "signal_date": signal_date,
                        "type": "MONTHLY",
                        "symbol": symbol,
                        "action": "SELL",
                        "target": float(current_targets[symbol]),
                        "fee": fee,
                    }
                )

            # -----------------------------------------------
            # BUY SECOND
            # -----------------------------------------------

            for symbol in SYMBOLS:

                price = float(
                    open_df.loc[
                        timestamp,
                        symbol,
                    ]
                )

                current_value = quantities[symbol] * price

                desired_value = desired_position_values[symbol]

                if current_value >= desired_value - 1e-12:
                    continue

                value_to_buy = desired_value - current_value

                max_trade = global_cash / (1.0 + fee_rate)

                value_to_buy = min(
                    value_to_buy,
                    max_trade,
                )

                if value_to_buy <= 1e-12:
                    continue

                total_cost, fee = buy_position(
                    symbol=symbol,
                    trade_value=value_to_buy,
                    timestamp=timestamp,
                    open_df=open_df,
                    quantities=quantities,
                    fee_rate=fee_rate,
                    slippage_rate=slippage_rate,
                )

                global_cash -= total_cost

                total_fees += fee
                monthly_fees[symbol] += fee
                transactions += 1

                transaction_rows.append(
                    {
                        "timestamp": timestamp,
                        "signal_date": signal_date,
                        "type": "MONTHLY",
                        "symbol": symbol,
                        "action": "BUY",
                        "target": float(current_targets[symbol]),
                        "fee": fee,
                    }
                )

            # -----------------------------------------------
            # Re-create sleeve cash buckets.
            #
            # Ideally each sleeve:
            #
            # equal_aum =
            # position value + sleeve cash.
            #
            # Fees reduce total available cash,
            # so remaining cash is distributed
            # proportionally to desired cash.
            # -----------------------------------------------

            desired_cash = {}

            for symbol in SYMBOLS:

                price = float(
                    open_df.loc[
                        timestamp,
                        symbol,
                    ]
                )

                position_value = quantities[symbol] * price

                desired_cash[symbol] = max(
                    equal_aum - position_value,
                    0.0,
                )

            desired_cash_total = sum(desired_cash.values())

            if desired_cash_total > 0:

                for symbol in SYMBOLS:

                    sleeve_cash[symbol] = (
                        global_cash * desired_cash[symbol] / desired_cash_total
                    )

            else:

                equal_cash = global_cash / len(SYMBOLS)

                for symbol in SYMBOLS:

                    sleeve_cash[symbol] = equal_cash

            previous_targets = current_targets.copy()

            first_execution = False

        # ====================================================
        # NORMAL INTRA-MONTH SIGNAL / VOL TARGET CHANGE
        # ====================================================

        else:

            changed = (current_targets - previous_targets).abs() > 1e-12

            changed_symbols = [symbol for symbol in SYMBOLS if bool(changed[symbol])]

            if changed_symbols:

                signal_rebalance_days += 1

            for symbol in changed_symbols:

                price = float(
                    open_df.loc[
                        timestamp,
                        symbol,
                    ]
                )

                position_value = quantities[symbol] * price

                sleeve_equity = sleeve_cash[symbol] + position_value

                desired_position = sleeve_equity * float(current_targets[symbol])

                # -------------------------------------------
                # SELL
                # -------------------------------------------

                if position_value > desired_position + 1e-12:

                    value_to_sell = position_value - desired_position

                    qty_to_sell = value_to_sell / price

                    proceeds, fee = sell_position(
                        symbol=symbol,
                        qty_to_sell=qty_to_sell,
                        timestamp=timestamp,
                        open_df=open_df,
                        quantities=quantities,
                        fee_rate=fee_rate,
                        slippage_rate=slippage_rate,
                    )

                    sleeve_cash[symbol] += proceeds

                    total_fees += fee
                    transactions += 1

                    transaction_rows.append(
                        {
                            "timestamp": timestamp,
                            "signal_date": signal_date,
                            "type": "SIGNAL",
                            "symbol": symbol,
                            "action": "SELL",
                            "target": float(current_targets[symbol]),
                            "fee": fee,
                        }
                    )

                # -------------------------------------------
                # BUY
                # -------------------------------------------

                elif position_value < desired_position - 1e-12:

                    value_to_buy = desired_position - position_value

                    max_trade = sleeve_cash[symbol] / (1.0 + fee_rate)

                    value_to_buy = min(
                        value_to_buy,
                        max_trade,
                    )

                    if value_to_buy > 1e-12:

                        total_cost, fee = buy_position(
                            symbol=symbol,
                            trade_value=value_to_buy,
                            timestamp=timestamp,
                            open_df=open_df,
                            quantities=quantities,
                            fee_rate=fee_rate,
                            slippage_rate=slippage_rate,
                        )

                        sleeve_cash[symbol] -= total_cost

                        total_fees += fee
                        transactions += 1

                        transaction_rows.append(
                            {
                                "timestamp": timestamp,
                                "signal_date": signal_date,
                                "type": "SIGNAL",
                                "symbol": symbol,
                                "action": "BUY",
                                "target": float(current_targets[symbol]),
                                "fee": fee,
                            }
                        )

            previous_targets = current_targets.copy()

        # ====================================================
        # MARK TO MARKET
        # ====================================================

        total_equity_close = 0.0
        total_invested = 0.0

        sleeve_values = {}

        for symbol in SYMBOLS:

            close_price = float(
                close_df.loc[
                    timestamp,
                    symbol,
                ]
            )

            position_value = quantities[symbol] * close_price

            sleeve_value = sleeve_cash[symbol] + position_value

            sleeve_values[symbol] = sleeve_value

            total_equity_close += sleeve_value

            total_invested += position_value

        exposure = (
            total_invested / total_equity_close if total_equity_close > 0 else 0.0
        )

        row = {
            "timestamp": timestamp,
            "equity": total_equity_close,
            "invested": total_invested,
            "cash": (total_equity_close - total_invested),
            "exposure": exposure,
            "monthly_rebalance": int(monthly_event),
        }

        for symbol in SYMBOLS:

            row[f"{symbol}_sleeve"] = sleeve_values[symbol]

        equity_rows.append(row)

    # ========================================================
    # FINAL LIQUIDATION
    # ========================================================

    final_timestamp = close_df.index[-1]

    final_cash = sum(sleeve_cash.values())

    for symbol in SYMBOLS:

        qty = quantities[symbol]

        if qty <= 1e-12:
            continue

        close_price = float(
            close_df.loc[
                final_timestamp,
                symbol,
            ]
        )

        execution_price = close_price * (1.0 - slippage_rate)

        gross = qty * execution_price

        fee = gross * fee_rate

        final_cash += gross - fee

        total_fees += fee
        transactions += 1

        transaction_rows.append(
            {
                "timestamp": final_timestamp,
                "signal_date": final_timestamp,
                "type": "FINAL",
                "symbol": symbol,
                "action": "SELL",
                "target": 0.0,
                "fee": fee,
            }
        )

        quantities[symbol] = 0.0

    equity_df = pd.DataFrame(equity_rows)

    equity_df.loc[
        equity_df.index[-1],
        "equity",
    ] = final_cash

    equity_df.loc[
        equity_df.index[-1],
        "cash",
    ] = final_cash

    equity_df.loc[
        equity_df.index[-1],
        "invested",
    ] = 0.0

    equity_df.loc[
        equity_df.index[-1],
        "exposure",
    ] = 0.0

    transactions_df = pd.DataFrame(transaction_rows)

    # ========================================================
    # METRICS
    # ========================================================

    final_capital = float(final_cash)

    total_return = (final_capital / INITIAL_CAPITAL - 1.0) * 100.0

    dd = max_drawdown(equity_df["equity"])

    test_days = (equity_df["timestamp"].iloc[-1] - equity_df["timestamp"].iloc[0]).days

    years = test_days / 365.25

    cagr = ((final_capital / INITIAL_CAPITAL) ** (1.0 / years) - 1.0) * 100.0

    daily_returns = equity_df["equity"].pct_change(fill_method=None).dropna()

    annual_vol = daily_returns.std() * np.sqrt(365.0) * 100.0

    if daily_returns.std() > 0:

        sharpe = daily_returns.mean() / daily_returns.std() * np.sqrt(365.0)

    else:

        sharpe = np.nan

    return {
        "equity": equity_df,
        "transactions_df": transactions_df,
        "start": equity_df["timestamp"].iloc[0],
        "end": equity_df["timestamp"].iloc[-1],
        "final_capital": final_capital,
        "return_pct": total_return,
        "cagr_pct": cagr,
        "annual_vol_pct": annual_vol,
        "sharpe": sharpe,
        "max_drawdown_pct": dd,
        "transactions": transactions,
        "monthly_rebalances": monthly_rebalances,
        "signal_rebalance_days": signal_rebalance_days,
        "average_exposure_pct": float(equity_df["exposure"].mean() * 100.0),
        "fees": total_fees,
    }


# ============================================================
# MAIN
# ============================================================


def main():

    print()
    print("=" * 110)
    print("STRATEGY #3 — " "DONCHIAN COMBO — " "MONTHLY PORTFOLIO FIX")
    print("=" * 110)

    print()
    print(f"Assets:             " f"{len(SYMBOLS)}")

    print(f"Lookbacks:          " f"{LOOKBACKS}")

    print(f"Full warm-up:       " f"{WARMUP_DAYS} days")

    print(f"Target volatility:  " f"{TARGET_VOL * 100:.0f}%")

    print(f"Max leverage:       " f"{MAX_ASSET_EXPOSURE:.0f}x")

    print(f"Vol rebalance band: " f"{REBALANCE_THRESHOLD * 100:.0f}%")

    print("Capital allocation: equal monthly")

    data = build_common_data()

    (
        targets,
        opens,
        closes,
    ) = build_panels(data)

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
            RESULT_DIR / f"{name}_equity.csv",
            index=False,
        )

        result["transactions_df"].to_csv(
            RESULT_DIR / f"{name}_transactions.csv",
            index=False,
        )

        summary = {
            "scenario": name,
            "start": result["start"],
            "end": result["end"],
            "final_capital": result["final_capital"],
            "return_pct": result["return_pct"],
            "cagr_pct": result["cagr_pct"],
            "annual_vol_pct": result["annual_vol_pct"],
            "sharpe": result["sharpe"],
            "max_drawdown_pct": result["max_drawdown_pct"],
            "transactions": result["transactions"],
            "monthly_rebalances": result["monthly_rebalances"],
            "signal_rebalance_days": result["signal_rebalance_days"],
            "average_exposure_pct": result["average_exposure_pct"],
            "fees": result["fees"],
        }

        summaries.append(summary)

        print()
        print("=" * 110)
        print(name.upper())
        print("=" * 110)
        print()

        print(
            f"Test:                  "
            f"{result['start'].date()} "
            f"→ "
            f"{result['end'].date()}"
        )

        print(f"Final capital:         " f"{result['final_capital']:.2f} USDT")

        print(f"Net return:            " f"{result['return_pct']:+.2f}%")

        print(f"CAGR:                  " f"{result['cagr_pct']:+.2f}%")

        print(f"Annual volatility:     " f"{result['annual_vol_pct']:.2f}%")

        print(f"Sharpe:                " f"{result['sharpe']:.2f}")

        print(f"Maximum drawdown:      " f"{result['max_drawdown_pct']:.2f}%")

        print(f"Transactions:          " f"{result['transactions']}")

        print(f"Monthly rebalances:    " f"{result['monthly_rebalances']}")

        print(f"Signal rebalance days: " f"{result['signal_rebalance_days']}")

        print(f"Average exposure:      " f"{result['average_exposure_pct']:.2f}%")

        print(f"Total fees:            " f"{result['fees']:.4f} USDT")

    pd.DataFrame(summaries).to_csv(
        RESULT_DIR / "summary.csv",
        index=False,
    )

    print()
    print(f"Saved: " f"{RESULT_DIR / 'summary.csv'}")


if __name__ == "__main__":
    main()
