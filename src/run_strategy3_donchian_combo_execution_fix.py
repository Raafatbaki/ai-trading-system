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
    build_target_panel,
    max_drawdown,
)

# ============================================================
# FIXED EVENT-DRIVEN BACKTEST
#
# IMPORTANT:
# We trade ONLY when the strategy target weight changes.
#
# We do NOT rebalance every day merely because price movement
# caused the current portfolio weight to drift.
# ============================================================

FIXED_OUTPUT_DIR = OUTPUT_DIR / "execution_fix"

FIXED_OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


def run_backtest(
    target_df,
    open_df,
    close_df,
    fee_rate,
    slippage_rate,
):

    valid = target_df.notna().all(axis=1)

    valid_positions = np.where(valid.to_numpy())[0]

    if not len(valid_positions):
        raise RuntimeError("No valid test period.")

    signal_start = int(valid_positions[0])

    # Signal on close t -> execution open t+1.
    start_position = signal_start + 1

    cash = float(INITIAL_CAPITAL)

    quantity = {symbol: 0.0 for symbol in SYMBOLS}

    # Before first valid signal,
    # portfolio target is effectively zero.
    previous_targets = pd.Series(
        0.0,
        index=SYMBOLS,
    )

    total_fees = 0.0
    transactions = 0
    rebalance_days = 0

    equity_rows = []
    transaction_rows = []

    for i in range(
        start_position,
        len(open_df),
    ):

        timestamp = open_df.index[i]

        signal_date = target_df.index[i - 1]

        current_targets = target_df.loc[signal_date].astype(float)

        # ====================================================
        # WHICH ASSETS ACTUALLY CHANGED TARGET?
        # ====================================================

        changed = (current_targets - previous_targets).abs() > 1e-12

        changed_symbols = [symbol for symbol in SYMBOLS if bool(changed[symbol])]

        # ====================================================
        # PORTFOLIO VALUE AT OPEN
        # ====================================================

        equity_open = cash

        current_values = {}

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
        # REBALANCE ONLY ON TARGET CHANGE
        # ====================================================

        if changed_symbols:

            rebalance_days += 1

            desired_values = {
                symbol: (equity_open * float(current_targets[symbol]))
                for symbol in changed_symbols
            }

            # -----------------------------------------------
            # SELL FIRST
            # -----------------------------------------------

            for symbol in changed_symbols:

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

                qty_to_sell = value_to_sell / open_price

                qty_to_sell = min(
                    qty_to_sell,
                    quantity[symbol],
                )

                execution_price = open_price * (1.0 - slippage_rate)

                gross = qty_to_sell * execution_price

                fee = gross * fee_rate

                cash += gross - fee

                quantity[symbol] -= qty_to_sell

                total_fees += fee
                transactions += 1

                transaction_rows.append(
                    {
                        "timestamp": timestamp,
                        "signal_date": signal_date,
                        "symbol": symbol,
                        "action": "SELL",
                        "old_target": float(previous_targets[symbol]),
                        "new_target": float(current_targets[symbol]),
                        "value": gross,
                        "fee": fee,
                    }
                )

            # -----------------------------------------------
            # BUY SECOND
            # -----------------------------------------------

            for symbol in changed_symbols:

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

                max_trade = cash / (1.0 + fee_rate)

                value_to_buy = min(
                    value_to_buy,
                    max_trade,
                )

                if value_to_buy <= 1e-10:
                    continue

                execution_price = open_price * (1.0 + slippage_rate)

                quantity_to_buy = value_to_buy / execution_price

                fee = value_to_buy * fee_rate

                cash -= value_to_buy + fee

                quantity[symbol] += quantity_to_buy

                total_fees += fee
                transactions += 1

                transaction_rows.append(
                    {
                        "timestamp": timestamp,
                        "signal_date": signal_date,
                        "symbol": symbol,
                        "action": "BUY",
                        "old_target": float(previous_targets[symbol]),
                        "new_target": float(current_targets[symbol]),
                        "value": value_to_buy,
                        "fee": fee,
                    }
                )

        # Strategy targets now become previous targets.
        previous_targets = current_targets.copy()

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
                "target_exposure": float(current_targets.sum()),
                "target_changes": len(changed_symbols),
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
                "signal_date": final_timestamp,
                "symbol": symbol,
                "action": "FINAL_SELL",
                "old_target": np.nan,
                "new_target": 0.0,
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

    transactions_df = pd.DataFrame(transaction_rows)

    final_capital = float(cash)

    return_pct = (final_capital / INITIAL_CAPITAL - 1.0) * 100.0

    dd = max_drawdown(equity_df["equity"])

    test_days = (equity_df["timestamp"].iloc[-1] - equity_df["timestamp"].iloc[0]).days

    test_years = test_days / 365.25

    cagr = ((final_capital / INITIAL_CAPITAL) ** (1.0 / test_years) - 1.0) * 100.0

    return {
        "equity": equity_df,
        "transactions_df": transactions_df,
        "start": equity_df["timestamp"].iloc[0],
        "end": equity_df["timestamp"].iloc[-1],
        "final_capital": final_capital,
        "return_pct": return_pct,
        "cagr_pct": cagr,
        "max_drawdown_pct": dd,
        "transactions": transactions,
        "rebalance_days": rebalance_days,
        "fees": total_fees,
        "average_exposure_pct": float(equity_df["exposure"].mean() * 100.0),
        "average_target_exposure_pct": float(
            equity_df["target_exposure"].mean() * 100.0
        ),
    }


# ============================================================
# MAIN
# ============================================================


def main():

    print()
    print("=" * 110)
    print("STRATEGY #3 — " "DONCHIAN COMBO — EXECUTION FIX")
    print("=" * 110)

    print()
    print("Signals and parameters are unchanged.")

    print("Only execution/rebalancing logic is corrected.")

    data = build_common_data()

    (
        targets,
        opens,
        closes,
        _,
    ) = build_target_panel(data)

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
            FIXED_OUTPUT_DIR / f"{name}_equity.csv",
            index=False,
        )

        result["transactions_df"].to_csv(
            FIXED_OUTPUT_DIR / f"{name}_transactions.csv",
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
            "rebalance_days": result["rebalance_days"],
            "fees": result["fees"],
            "average_exposure_pct": result["average_exposure_pct"],
            "average_target_exposure_pct": result["average_target_exposure_pct"],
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

        print(f"Maximum drawdown:    " f"{result['max_drawdown_pct']:.2f}%")

        print(f"Transactions:        " f"{result['transactions']}")

        print(f"Rebalance days:      " f"{result['rebalance_days']}")

        print(f"Average exposure:    " f"{result['average_exposure_pct']:.2f}%")

        print(f"Target exposure:     " f"{result['average_target_exposure_pct']:.2f}%")

        print(f"Total fees:          " f"{result['fees']:.4f} USDT")

    pd.DataFrame(summaries).to_csv(
        FIXED_OUTPUT_DIR / "summary.csv",
        index=False,
    )

    print()
    print(f"Saved: " f"{FIXED_OUTPUT_DIR / 'summary.csv'}")


if __name__ == "__main__":
    main()
