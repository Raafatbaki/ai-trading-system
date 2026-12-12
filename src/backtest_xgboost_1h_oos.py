from pathlib import Path

import numpy as np
import pandas as pd

# ============================================================
# CONFIG
# ============================================================

INITIAL_CAPITAL = 100.0

FEE_RATE = 0.001

# Baseline first.
# We will stress-test slippage only if this survives.
SLIPPAGE_RATE = 0.0


# ============================================================
# PATHS
# ============================================================

DATA_DIR = Path("data/xgboost_1h")

PREDICTION_DIR = DATA_DIR / "walkforward" / "predictions"

OUTPUT_DIR = DATA_DIR / "backtest_oos"

ASSET_RESULTS_FILE = OUTPUT_DIR / "asset_results.csv"

PORTFOLIO_EQUITY_FILE = OUTPUT_DIR / "portfolio_equity.csv"

TRADES_FILE = OUTPUT_DIR / "trades.csv"

SUMMARY_FILE = OUTPUT_DIR / "portfolio_summary.csv"


# ============================================================
# UNIVERSE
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


# ============================================================
# LOAD
# ============================================================


def load_prices(
    symbol: str,
):

    file_path = DATA_DIR / f"{symbol}_spot_1h.csv"

    dataframe = pd.read_csv(
        file_path,
        parse_dates=["timestamp"],
    )

    return dataframe.sort_values("timestamp").reset_index(drop=True)


def load_predictions(
    symbol: str,
):

    file_path = PREDICTION_DIR / f"{symbol}_oos_predictions.csv"

    dataframe = pd.read_csv(
        file_path,
        parse_dates=["timestamp"],
    )

    return dataframe.sort_values("timestamp").reset_index(drop=True)


# ============================================================
# MAX DRAWDOWN
# ============================================================


def max_drawdown(
    equity: pd.Series,
):

    peak = equity.cummax()

    drawdown = equity / peak - 1.0

    return float(drawdown.min() * 100.0)


# ============================================================
# BACKTEST ONE ASSET
# ============================================================


def run_asset(
    symbol: str,
    initial_capital: float,
):

    prices = load_prices(symbol)

    predictions = load_predictions(symbol)

    start = predictions["timestamp"].min()

    end = predictions["timestamp"].max()

    prices = (
        prices[(prices["timestamp"] >= start) & (prices["timestamp"] <= end)]
        .copy()
        .reset_index(drop=True)
    )

    action_map = dict(
        zip(
            predictions["timestamp"],
            predictions["action"],
        )
    )

    cash = float(initial_capital)

    quantity = 0.0

    pending_action = None

    entry_equity = None
    entry_price = None
    entry_timestamp = None

    total_fees = 0.0

    trade_rows = []
    equity_rows = []

    for _, row in prices.iterrows():

        timestamp = row["timestamp"]

        open_price = float(row["open"])

        close_price = float(row["close"])

        # ====================================================
        # EXECUTE PREVIOUS HOUR SIGNAL AT CURRENT OPEN
        # ====================================================

        if pending_action == "BUY":

            if quantity == 0:

                execution_price = open_price * (1.0 + SLIPPAGE_RATE)

                entry_equity = cash

                fee = cash * FEE_RATE

                investable = cash - fee

                quantity = investable / execution_price

                cash = 0.0

                total_fees += fee

                entry_price = execution_price

                entry_timestamp = timestamp

        elif pending_action == "EXIT":

            if quantity > 0:

                execution_price = open_price * (1.0 - SLIPPAGE_RATE)

                gross = quantity * execution_price

                fee = gross * FEE_RATE

                cash = gross - fee

                total_fees += fee

                pnl = cash - entry_equity

                trade_return = (cash / entry_equity - 1.0) * 100.0

                trade_rows.append(
                    {
                        "symbol": symbol,
                        "entry_timestamp": (entry_timestamp),
                        "exit_timestamp": (timestamp),
                        "entry_price": (entry_price),
                        "exit_price": (execution_price),
                        "pnl_usdt": (pnl),
                        "return_pct": (trade_return),
                        "forced_exit": False,
                    }
                )

                quantity = 0.0

                entry_equity = None
                entry_price = None
                entry_timestamp = None

        # ====================================================
        # MARK TO MARKET AT CURRENT CLOSE
        # ====================================================

        if quantity > 0:

            position_value = quantity * close_price

            equity = position_value

            invested_value = position_value

        else:

            equity = cash

            invested_value = 0.0

        equity_rows.append(
            {
                "timestamp": timestamp,
                "equity": equity,
                "invested_value": (invested_value),
                "position": (1 if quantity > 0 else 0),
            }
        )

        # ====================================================
        # CURRENT SIGNAL BECOMES NEXT-HOUR ORDER
        # ====================================================

        action = action_map.get(
            timestamp,
            "HOLD",
        )

        if action in (
            "BUY",
            "EXIT",
        ):

            pending_action = action

        else:

            pending_action = None

    # ========================================================
    # FORCE FINAL LIQUIDATION FOR COMPARABLE TERMINAL RESULT
    # ========================================================

    forced_exit = False

    if quantity > 0:

        forced_exit = True

        final_row = prices.iloc[-1]

        final_price = float(final_row["close"])

        execution_price = final_price * (1.0 - SLIPPAGE_RATE)

        gross = quantity * execution_price

        fee = gross * FEE_RATE

        cash = gross - fee

        total_fees += fee

        pnl = cash - entry_equity

        trade_return = (cash / entry_equity - 1.0) * 100.0

        trade_rows.append(
            {
                "symbol": symbol,
                "entry_timestamp": (entry_timestamp),
                "exit_timestamp": (final_row["timestamp"]),
                "entry_price": (entry_price),
                "exit_price": (execution_price),
                "pnl_usdt": (pnl),
                "return_pct": (trade_return),
                "forced_exit": True,
            }
        )

        quantity = 0.0

        equity_rows[-1]["equity"] = cash

        equity_rows[-1]["invested_value"] = 0.0

        equity_rows[-1]["position"] = 0

    equity_df = pd.DataFrame(equity_rows)

    trades_df = pd.DataFrame(trade_rows)

    final_capital = cash

    return_pct = (final_capital / initial_capital - 1.0) * 100.0

    dd = max_drawdown(equity_df["equity"])

    if trades_df.empty:

        win_rate = np.nan

    else:

        win_rate = float((trades_df["pnl_usdt"] > 0).mean() * 100.0)

    result = {
        "symbol": symbol,
        "initial_capital": (initial_capital),
        "final_capital": (final_capital),
        "return_pct": (return_pct),
        "max_drawdown_pct": (dd),
        "trades": (len(trades_df)),
        "win_rate_pct": (win_rate),
        "fees_usdt": (total_fees),
        "forced_exit": (forced_exit),
    }

    return (
        result,
        equity_df,
        trades_df,
    )


# ============================================================
# MAIN
# ============================================================


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    sleeve_capital = INITIAL_CAPITAL / len(SYMBOLS)

    asset_results = []

    equity_tables = []

    trade_tables = []

    print()
    print("=" * 110)

    print("STRATEGY #2 — " "XGBOOST 1H OOS BACKTEST")

    print("=" * 110)

    print()

    print(f"Initial portfolio: " f"{INITIAL_CAPITAL:.2f} USDT")

    print(f"Capital per asset:  " f"{sleeve_capital:.4f} USDT")

    print(f"Fee per side:       " f"{FEE_RATE * 100:.3f}%")

    print(f"Slippage per side:  " f"{SLIPPAGE_RATE * 100:.3f}%")

    print()

    for symbol in SYMBOLS:

        (
            result,
            equity,
            trades,
        ) = run_asset(
            symbol,
            sleeve_capital,
        )

        asset_results.append(result)

        equity = equity.rename(
            columns={
                "equity": (f"{symbol}_equity"),
                "invested_value": (f"{symbol}_invested"),
            }
        )

        equity_tables.append(
            equity[
                [
                    "timestamp",
                    f"{symbol}_equity",
                    f"{symbol}_invested",
                ]
            ]
        )

        if not trades.empty:

            trade_tables.append(trades)

        print(
            f"{symbol:<10} "
            f"Return={result['return_pct']:>8.2f}% | "
            f"DD={result['max_drawdown_pct']:>8.2f}% | "
            f"Trades={result['trades']:>4} | "
            f"Win={result['win_rate_pct']:>6.2f}%"
        )

    # ========================================================
    # ASSET RESULTS
    # ========================================================

    asset_results_df = pd.DataFrame(asset_results)

    asset_results_df.to_csv(
        ASSET_RESULTS_FILE,
        index=False,
    )

    # ========================================================
    # AGGREGATE PORTFOLIO
    # ========================================================

    portfolio = equity_tables[0].copy()

    for table in equity_tables[1:]:

        portfolio = portfolio.merge(
            table,
            on="timestamp",
            how="inner",
        )

    equity_columns = [f"{symbol}_equity" for symbol in SYMBOLS]

    invested_columns = [f"{symbol}_invested" for symbol in SYMBOLS]

    portfolio["portfolio_equity"] = portfolio[equity_columns].sum(axis=1)

    portfolio["invested_value"] = portfolio[invested_columns].sum(axis=1)

    portfolio["exposure"] = portfolio["invested_value"] / portfolio["portfolio_equity"]

    portfolio.to_csv(
        PORTFOLIO_EQUITY_FILE,
        index=False,
    )

    # ========================================================
    # TRADES
    # ========================================================

    if trade_tables:

        all_trades = pd.concat(
            trade_tables,
            ignore_index=True,
        )

    else:

        all_trades = pd.DataFrame()

    all_trades.to_csv(
        TRADES_FILE,
        index=False,
    )

    # ========================================================
    # PORTFOLIO STATS
    # ========================================================

    final_capital = float(portfolio["portfolio_equity"].iloc[-1])

    portfolio_return = (final_capital / INITIAL_CAPITAL - 1.0) * 100.0

    portfolio_dd = max_drawdown(portfolio["portfolio_equity"])

    average_exposure = float(portfolio["exposure"].mean() * 100.0)

    total_fees = float(asset_results_df["fees_usdt"].sum())

    total_trades = int(asset_results_df["trades"].sum())

    profitable_assets = int((asset_results_df["return_pct"] > 0).sum())

    if all_trades.empty:

        overall_win_rate = np.nan

    else:

        overall_win_rate = float((all_trades["pnl_usdt"] > 0).mean() * 100.0)

    summary = pd.DataFrame(
        [
            {
                "initial_capital": (INITIAL_CAPITAL),
                "final_capital": (final_capital),
                "return_pct": (portfolio_return),
                "max_drawdown_pct": (portfolio_dd),
                "trades": (total_trades),
                "win_rate_pct": (overall_win_rate),
                "profitable_assets": (profitable_assets),
                "losing_assets": (len(SYMBOLS) - profitable_assets),
                "average_exposure_pct": (average_exposure),
                "total_fees_usdt": (total_fees),
            }
        ]
    )

    summary.to_csv(
        SUMMARY_FILE,
        index=False,
    )

    # ========================================================
    # PRINT
    # ========================================================

    print()
    print("=" * 110)

    print("PORTFOLIO OOS RESULT")

    print("=" * 110)

    print()

    print(f"Initial capital:     " f"{INITIAL_CAPITAL:.2f} USDT")

    print(f"Final capital:       " f"{final_capital:.2f} USDT")

    print(f"Net return:          " f"{portfolio_return:+.2f}%")

    print(f"Maximum drawdown:    " f"{portfolio_dd:.2f}%")

    print(f"Trades:              " f"{total_trades}")

    print(f"Win rate:            " f"{overall_win_rate:.2f}%")

    print(f"Profitable assets:   " f"{profitable_assets}/{len(SYMBOLS)}")

    print(f"Average exposure:    " f"{average_exposure:.2f}%")

    print(f"Total fees:          " f"{total_fees:.4f} USDT")

    print()
    print(f"Asset results: " f"{ASSET_RESULTS_FILE}")

    print(f"Portfolio:     " f"{PORTFOLIO_EQUITY_FILE}")

    print(f"Trades:        " f"{TRADES_FILE}")

    print(f"Summary:       " f"{SUMMARY_FILE}")


if __name__ == "__main__":
    main()
