import numpy as np
import pandas as pd

from run_strategy2_tsmom_28_7 import (
    SYMBOLS,
    INITIAL_CAPITAL,
    N_SLEEVES,
    HOLD_DAYS,
    WARMUP_DAYS,
    build_panels,
    build_signal,
    run_sleeve,
    max_drawdown,
)

# ============================================================
# FROZEN BASELINE COSTS
# ============================================================

FEE_RATE = 0.001
SLIPPAGE_RATE = 0.0


# ============================================================
# MAIN
# ============================================================


def main():

    opens, closes = build_panels()
    signal_table = build_signal(closes)

    common_start = closes.index[0]

    requested_start = common_start + pd.Timedelta(days=WARMUP_DAYS)

    valid_positions = np.where(closes.index >= requested_start)[0]

    start_position = int(valid_positions[0])

    sleeve_capital = INITIAL_CAPITAL / N_SLEEVES

    print()
    print("=" * 100)
    print("STRATEGY #2 — TSMOM 28/7 ROBUSTNESS")
    print("=" * 100)

    print()
    print(
        f"Test period: "
        f"{closes.index[start_position].date()} "
        f"→ {closes.index[-1].date()}"
    )

    print(f"Sleeves: {N_SLEEVES}")

    print(f"Fee: {FEE_RATE * 100:.3f}%")

    # ========================================================
    # RUN ALL 7 SLEEVES
    # ========================================================

    sleeve_results = []
    sleeve_equities = []

    for sleeve_id in range(N_SLEEVES):

        result = run_sleeve(
            sleeve_id=sleeve_id,
            opens=opens,
            closes=closes,
            signal_table=signal_table,
            start_position=start_position,
            initial_capital=sleeve_capital,
            fee_rate=FEE_RATE,
            slippage_rate=SLIPPAGE_RATE,
        )

        equity = result["equity"].copy()

        final_capital = float(equity["equity"].iloc[-1])

        return_pct = (final_capital / sleeve_capital - 1.0) * 100.0

        dd = max_drawdown(equity["equity"])

        sleeve_results.append(
            {
                "sleeve": sleeve_id,
                "return_pct": return_pct,
                "max_drawdown_pct": dd,
                "entries": result["entries"],
                "exits": result["exits"],
                "fees": result["fees"],
            }
        )

        sleeve_equities.append(
            equity[
                [
                    "timestamp",
                    "equity",
                ]
            ].rename(columns={"equity": f"sleeve_{sleeve_id}"})
        )

    sleeve_df = pd.DataFrame(sleeve_results)

    print()
    print("=" * 100)
    print("SLEEVE ROBUSTNESS")
    print("=" * 100)
    print()

    print(
        sleeve_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.2f}",
        )
    )

    profitable_sleeves = int((sleeve_df["return_pct"] > 0).sum())

    print()
    print(f"Profitable sleeves: " f"{profitable_sleeves}/{N_SLEEVES}")

    print(f"Median sleeve return: " f"{sleeve_df['return_pct'].median():+.2f}%")

    print(f"Worst sleeve return: " f"{sleeve_df['return_pct'].min():+.2f}%")

    print(f"Best sleeve return: " f"{sleeve_df['return_pct'].max():+.2f}%")

    # ========================================================
    # AGGREGATE PORTFOLIO
    # ========================================================

    portfolio = sleeve_equities[0].copy()

    for table in sleeve_equities[1:]:

        portfolio = portfolio.merge(
            table,
            on="timestamp",
            how="inner",
        )

    sleeve_columns = [f"sleeve_{i}" for i in range(N_SLEEVES)]

    portfolio["equity"] = portfolio[sleeve_columns].sum(axis=1)

    portfolio = portfolio.sort_values("timestamp").reset_index(drop=True)

    # ========================================================
    # CALENDAR-YEAR ROBUSTNESS
    # ========================================================

    portfolio["daily_return"] = (
        portfolio["equity"].pct_change(fill_method=None).fillna(0.0)
    )

    portfolio["year"] = portfolio["timestamp"].dt.year

    year_rows = []

    for year, group in portfolio.groupby("year"):

        yearly_return = ((1.0 + group["daily_return"]).prod() - 1.0) * 100.0

        yearly_dd = max_drawdown(group["equity"])

        year_rows.append(
            {
                "year": int(year),
                "return_pct": yearly_return,
                "max_drawdown_pct": yearly_dd,
                "days": len(group),
            }
        )

    yearly_df = pd.DataFrame(year_rows)

    print()
    print("=" * 100)
    print("CALENDAR-YEAR ROBUSTNESS")
    print("=" * 100)
    print()

    print(
        yearly_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.2f}",
        )
    )

    profitable_years = int((yearly_df["return_pct"] > 0).sum())

    print()
    print(f"Positive calendar periods: " f"{profitable_years}/" f"{len(yearly_df)}")

    # ========================================================
    # ROLLING 365-DAY ROBUSTNESS
    # ========================================================

    portfolio["rolling_365_return"] = (
        portfolio["equity"] / portfolio["equity"].shift(365) - 1.0
    ) * 100.0

    rolling = portfolio["rolling_365_return"].dropna()

    positive_rolling = (rolling > 0).mean() * 100.0

    print()
    print("=" * 100)
    print("ROLLING 365-DAY ROBUSTNESS")
    print("=" * 100)
    print()

    print(f"Windows:              " f"{len(rolling)}")

    print(f"Positive windows:     " f"{positive_rolling:.2f}%")

    print(f"Median 365d return:   " f"{rolling.median():+.2f}%")

    print(f"Worst 365d return:    " f"{rolling.min():+.2f}%")

    print(f"Best 365d return:     " f"{rolling.max():+.2f}%")

    # ========================================================
    # FINAL DECISION INFORMATION
    # ========================================================

    total_return = (portfolio["equity"].iloc[-1] / INITIAL_CAPITAL - 1.0) * 100.0

    total_dd = max_drawdown(portfolio["equity"])

    print()
    print("=" * 100)
    print("OVERALL")
    print("=" * 100)
    print()

    print(f"Return:       " f"{total_return:+.2f}%")

    print(f"Max drawdown: " f"{total_dd:.2f}%")


if __name__ == "__main__":
    main()
