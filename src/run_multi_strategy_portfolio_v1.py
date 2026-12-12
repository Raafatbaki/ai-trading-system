from pathlib import Path

import numpy as np
import pandas as pd

# ============================================================
# MULTI-STRATEGY PORTFOLIO V1
#
# Strategy #1: TSMOM 12M
# Strategy #2: TSMOM 28/7
# Strategy #3: Donchian Combo
#
# Equal strategy allocation.
# Monthly rebalance.
# ============================================================

INITIAL_CAPITAL = 100.0
N_STRATEGIES = 3

OUTPUT_DIR = Path("data/multi_strategy_portfolio_v1")

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# KNOWN FILES
# ============================================================

STRATEGY_2_FILE = Path("data/strategy2_tsmom_28_7/" "baseline_equity.csv")

STRATEGY_3_FILE = Path(
    "data/strategy3_donchian_combo/" "monthly_portfolio_fixed/" "baseline_equity.csv"
)


# ============================================================
# FIND STRATEGY #1 EQUITY FILE
#
# Strategy #1 was created earlier, before we standardized
# output paths. Find its portfolio equity automatically.
# ============================================================


def find_strategy1_file():

    explicit_candidates = [
        Path("data/reference_tsmom/" "portfolio_equity.csv"),
        Path("data/reference_tsmom/" "baseline_equity.csv"),
        Path("data/reference_tsmom/" "equity.csv"),
        Path("data/reference_tsmom/" "backtest/" "portfolio_equity.csv"),
    ]

    for path in explicit_candidates:

        if path.exists():
            return path

    candidates = []

    for path in Path("data").rglob("*.csv"):

        path_text = str(path).lower()

        if "tsmom" not in path_text:
            continue

        if "strategy2" in path_text:
            continue

        if "forward" in path_text:
            continue

        if "oos" in path_text:
            continue

        if "freeze" in path_text:
            continue

        name = path.name.lower()

        if "equity" not in name and "portfolio" not in name:
            continue

        score = 0

        if "reference_tsmom" in path_text:
            score += 10

        if "portfolio" in name:
            score += 5

        if "equity" in name:
            score += 5

        if "baseline" in name:
            score += 2

        candidates.append(
            (
                score,
                path,
            )
        )

    if not candidates:

        raise FileNotFoundError(
            "\nCould not find Strategy #1 "
            "equity CSV.\n"
            "Run Strategy #1 portfolio "
            "backtest first."
        )

    candidates.sort(
        key=lambda x: (
            x[0],
            str(x[1]),
        ),
        reverse=True,
    )

    best_score = candidates[0][0]

    best = [path for score, path in candidates if score == best_score]

    if len(best) > 1:

        print()
        print("Multiple Strategy #1 " "equity candidates found:")

        for path in best:
            print(f"  {path}")

        raise RuntimeError("Ambiguous Strategy #1 " "equity file.")

    return best[0]


# ============================================================
# LOAD EQUITY FILE
# ============================================================


def load_equity(
    path: Path,
    strategy_name: str,
):

    if not path.exists():

        raise FileNotFoundError(f"Missing: {path}")

    df = pd.read_csv(path)

    # ========================================================
    # TIMESTAMP COLUMN
    # ========================================================

    timestamp_candidates = [
        "timestamp",
        "date",
        "datetime",
        "time",
    ]

    timestamp_col = None

    for candidate in timestamp_candidates:

        if candidate in df.columns:

            timestamp_col = candidate

            break

    if timestamp_col is None:

        raise RuntimeError(
            f"{path}: " f"no timestamp/date column. " f"Columns={list(df.columns)}"
        )

    # ========================================================
    # EQUITY COLUMN
    # ========================================================

    equity_candidates = [
        "equity",
        "portfolio_equity",
        "total_equity",
        "capital",
        "balance",
    ]

    equity_col = None

    for candidate in equity_candidates:

        if candidate in df.columns:

            equity_col = candidate

            break

    if equity_col is None:

        raise RuntimeError(
            f"{path}: " f"no equity column. " f"Columns={list(df.columns)}"
        )

    result = df[
        [
            timestamp_col,
            equity_col,
        ]
    ].copy()

    result.columns = [
        "timestamp",
        strategy_name,
    ]

    result["timestamp"] = pd.to_datetime(
        result["timestamp"],
        utc=True,
    )

    result[strategy_name] = pd.to_numeric(
        result[strategy_name],
        errors="coerce",
    )

    result = (
        result.dropna()
        .sort_values("timestamp")
        .drop_duplicates(
            subset=["timestamp"],
            keep="last",
        )
        .set_index("timestamp")
    )

    # Convert intraday timestamps
    # to daily dates if necessary.
    result.index = result.index.normalize()

    result = result.groupby(result.index).last()

    return result


# ============================================================
# METRICS
# ============================================================


def max_drawdown(
    equity: pd.Series,
):

    peak = equity.cummax()

    drawdown = equity / peak - 1.0

    return float(drawdown.min() * 100.0)


def performance_metrics(
    equity: pd.Series,
):

    equity = equity.dropna()

    daily_returns = equity.pct_change(fill_method=None).dropna()

    final = float(equity.iloc[-1])

    initial = float(equity.iloc[0])

    total_return = (final / initial - 1.0) * 100.0

    days = (equity.index[-1] - equity.index[0]).days

    years = days / 365.25

    if years > 0 and initial > 0 and final > 0:

        cagr = ((final / initial) ** (1.0 / years) - 1.0) * 100.0

    else:

        cagr = np.nan

    annual_vol = daily_returns.std() * np.sqrt(365.0) * 100.0

    if len(daily_returns) and daily_returns.std() > 0:

        sharpe = daily_returns.mean() / daily_returns.std() * np.sqrt(365.0)

    else:

        sharpe = np.nan

    return {
        "return_pct": total_return,
        "cagr_pct": cagr,
        "annual_vol_pct": annual_vol,
        "sharpe": sharpe,
        "max_drawdown_pct": max_drawdown(equity),
    }


# ============================================================
# ALIGN STRATEGY EQUITY CURVES
# ============================================================


def build_common_returns(
    strategy1,
    strategy2,
    strategy3,
):

    combined = (
        strategy1.join(
            strategy2,
            how="inner",
        )
        .join(
            strategy3,
            how="inner",
        )
        .dropna()
    )

    if combined.empty:

        raise RuntimeError("No common dates between " "the three strategies.")

    # ========================================================
    # Normalize each strategy to 100
    # on the common starting date.
    # ========================================================

    normalized = combined / combined.iloc[0] * 100.0

    returns = normalized.pct_change(fill_method=None).fillna(0.0)

    return (
        normalized,
        returns,
    )


# ============================================================
# MONTHLY EQUAL-WEIGHT STRATEGY PORTFOLIO
# ============================================================


def run_portfolio(
    strategy_returns,
):

    columns = list(strategy_returns.columns)

    sleeve_values = {strategy: INITIAL_CAPITAL / N_STRATEGIES for strategy in columns}

    rows = []

    dates = strategy_returns.index

    rebalance_count = 0

    for i, timestamp in enumerate(dates):

        # ====================================================
        # APPLY DAILY STRATEGY RETURNS
        # ====================================================

        if i > 0:

            for strategy in columns:

                daily_return = float(
                    strategy_returns.loc[
                        timestamp,
                        strategy,
                    ]
                )

                sleeve_values[strategy] *= 1.0 + daily_return

        total_equity = sum(sleeve_values.values())

        # ====================================================
        # MONTH-END STRATEGY REBALANCE
        #
        # Rebalance at close of final available
        # day of each month.
        # ====================================================

        month_end = False

        if i == len(dates) - 1:

            month_end = False

        else:

            current_month = timestamp.month

            next_month = dates[i + 1].month

            if current_month != next_month:

                month_end = True

        if month_end:

            equal_value = total_equity / N_STRATEGIES

            for strategy in columns:

                sleeve_values[strategy] = equal_value

            rebalance_count += 1

        total_equity = sum(sleeve_values.values())

        row = {
            "timestamp": timestamp,
            "equity": total_equity,
            "monthly_rebalance": int(month_end),
        }

        for strategy in columns:

            row[f"{strategy}_sleeve"] = sleeve_values[strategy]

            row[f"{strategy}_weight"] = sleeve_values[strategy] / total_equity

        rows.append(row)

    return (
        pd.DataFrame(rows).set_index("timestamp"),
        rebalance_count,
    )


# ============================================================
# YEARLY RETURNS
# ============================================================


def yearly_returns(
    equity: pd.Series,
):

    daily_returns = equity.pct_change(fill_method=None).fillna(0.0)

    table = pd.DataFrame(
        {
            "return": daily_returns,
        }
    )

    table["year"] = table.index.year

    rows = []

    for year, group in table.groupby("year"):

        return_pct = ((1.0 + group["return"]).prod() - 1.0) * 100.0

        rows.append(
            {
                "year": int(year),
                "return_pct": return_pct,
            }
        )

    return pd.DataFrame(rows)


# ============================================================
# MAIN
# ============================================================


def main():

    print()
    print("=" * 110)
    print("MULTI-STRATEGY PORTFOLIO V1")
    print("=" * 110)

    strategy1_file = find_strategy1_file()

    print()
    print(f"Strategy #1: " f"{strategy1_file}")

    print(f"Strategy #2: " f"{STRATEGY_2_FILE}")

    print(f"Strategy #3: " f"{STRATEGY_3_FILE}")

    strategy1 = load_equity(
        strategy1_file,
        "strategy_1_tsmom_12m",
    )

    strategy2 = load_equity(
        STRATEGY_2_FILE,
        "strategy_2_tsmom_28_7",
    )

    strategy3 = load_equity(
        STRATEGY_3_FILE,
        "strategy_3_donchian",
    )

    (
        normalized,
        returns,
    ) = build_common_returns(
        strategy1,
        strategy2,
        strategy3,
    )

    print()
    print(
        f"Common test: "
        f"{normalized.index[0].date()} "
        f"→ "
        f"{normalized.index[-1].date()}"
    )

    print(f"Days:        " f"{len(normalized)}")

    # ========================================================
    # INDIVIDUAL STRATEGY METRICS
    # ========================================================

    individual_rows = []

    for strategy in normalized.columns:

        metrics = performance_metrics(normalized[strategy])

        individual_rows.append(
            {
                "strategy": strategy,
                **metrics,
            }
        )

    individual_df = pd.DataFrame(individual_rows)

    # ========================================================
    # COMBINED PORTFOLIO
    # ========================================================

    (
        portfolio,
        rebalance_count,
    ) = run_portfolio(returns)

    portfolio_metrics = performance_metrics(portfolio["equity"])

    # ========================================================
    # MONTHLY RETURN CORRELATIONS
    # ========================================================

    monthly_returns = (
        normalized.resample("ME").last().pct_change(fill_method=None).dropna()
    )

    correlation = monthly_returns.corr()

    years = yearly_returns(portfolio["equity"])

    # ========================================================
    # SAVE
    # ========================================================

    normalized.to_csv(OUTPUT_DIR / "normalized_strategy_equities.csv")

    returns.to_csv(OUTPUT_DIR / "strategy_daily_returns.csv")

    portfolio.to_csv(OUTPUT_DIR / "portfolio_equity.csv")

    individual_df.to_csv(
        OUTPUT_DIR / "individual_metrics.csv",
        index=False,
    )

    correlation.to_csv(OUTPUT_DIR / "monthly_return_correlation.csv")

    years.to_csv(
        OUTPUT_DIR / "yearly_returns.csv",
        index=False,
    )

    # ========================================================
    # OUTPUT
    # ========================================================

    print()
    print("=" * 110)
    print("INDIVIDUAL STRATEGIES " "— COMMON PERIOD")
    print("=" * 110)
    print()

    print(
        individual_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.2f}",
        )
    )

    print()
    print("=" * 110)
    print("MONTHLY RETURN CORRELATION")
    print("=" * 110)
    print()

    print(
        correlation.to_string(
            float_format=lambda x: f"{x:.3f}",
        )
    )

    print()
    print("=" * 110)
    print("COMBINED PORTFOLIO")
    print("=" * 110)
    print()

    print(f"Initial capital:      " f"{INITIAL_CAPITAL:.2f} USDT")

    print(f"Final capital:        " f"{portfolio['equity'].iloc[-1]:.2f} USDT")

    print(f"Net return:           " f"{portfolio_metrics['return_pct']:+.2f}%")

    print(f"CAGR:                 " f"{portfolio_metrics['cagr_pct']:+.2f}%")

    print(f"Annual volatility:    " f"{portfolio_metrics['annual_vol_pct']:.2f}%")

    print(f"Sharpe:               " f"{portfolio_metrics['sharpe']:.2f}")

    print(f"Maximum drawdown:     " f"{portfolio_metrics['max_drawdown_pct']:.2f}%")

    print(f"Monthly rebalances:   " f"{rebalance_count}")

    print()
    print("=" * 110)
    print("YEARLY PORTFOLIO RETURNS")
    print("=" * 110)
    print()

    print(
        years.to_string(
            index=False,
            float_format=lambda x: f"{x:+.2f}",
        )
    )

    print()
    print(f"Saved: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
