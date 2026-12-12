from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
)

from xgboost import XGBRegressor

# ============================================================
# PATHS
# ============================================================

DATA_DIR = Path("data/xgboost_1h")

FEATURE_DIR = DATA_DIR / "features"

OUTPUT_DIR = DATA_DIR / "walkforward"

PREDICTION_DIR = OUTPUT_DIR / "predictions"

FOLD_RESULTS_FILE = OUTPUT_DIR / "fold_results.csv"

SUMMARY_FILE = OUTPUT_DIR / "walkforward_summary.csv"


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
# FROZEN FEATURE SET
# ============================================================

FEATURE_COLUMNS = [
    "ret_1h",
    "ret_3h",
    "ret_6h",
    "ret_12h",
    "ret_24h",
    "rsi_14",
    "roc_12",
    "dist_sma20",
    "dist_sma50",
    "macd_pct",
    "macd_hist_pct",
    "atr_14_pct",
    "volatility_24h",
    "volatility_168h",
    "bollinger_position",
    "vwap_24h_deviation",
    "obv_24h_slope",
    "mfi_14",
    "volume_zscore_24h",
    "candle_range_pct",
    "candle_body_pct",
]

TARGET_COLUMN = "target_next_1h"


# ============================================================
# RESEARCH CONFIGURATION — FROZEN V1
# ============================================================

TRAIN_MONTHS = 12
VALIDATION_MONTHS = 3
TEST_MONTHS = 3
STEP_MONTHS = 3

# Cost-aware threshold:
#
# c = 0.001
# lambda = 2
#
# threshold = 0.002
# ~= 0.20%

COST = 0.001
LAMBDA = 2.0

SIGNAL_THRESHOLD = COST * LAMBDA


# ============================================================
# FIXED MODEL PARAMETERS
#
# No parameter search in this first reference run.
# ============================================================

MODEL_PARAMS = {
    "n_estimators": 300,
    "max_depth": 4,
    "learning_rate": 0.03,
    "min_child_weight": 5,
    "subsample": 0.80,
    "colsample_bytree": 0.80,
    "reg_alpha": 0.0,
    "reg_lambda": 1.0,
    "objective": "reg:squarederror",
    "tree_method": "hist",
    "random_state": 42,
    "n_jobs": -1,
}


# ============================================================
# LOAD DATA
# ============================================================


def load_symbol(
    symbol: str,
) -> pd.DataFrame:

    file_path = FEATURE_DIR / f"{symbol}_features.csv"

    if not file_path.exists():

        raise FileNotFoundError(f"Missing feature file: " f"{file_path}")

    dataframe = pd.read_csv(
        file_path,
        parse_dates=["timestamp"],
    )

    dataframe = dataframe.sort_values("timestamp").reset_index(drop=True)

    return dataframe


# ============================================================
# COMMON PERIOD
# ============================================================


def calculate_common_period(
    data: dict[str, pd.DataFrame],
):

    common_start = max(dataframe["timestamp"].min() for dataframe in data.values())

    common_end = min(dataframe["timestamp"].max() for dataframe in data.values())

    return (
        common_start,
        common_end,
    )


# ============================================================
# BUILD WALK-FORWARD FOLDS
# ============================================================


def build_folds(
    common_start: pd.Timestamp,
    common_end: pd.Timestamp,
):

    folds = []

    train_start = common_start

    fold_number = 1

    while True:

        train_end = train_start + pd.DateOffset(months=TRAIN_MONTHS)

        validation_end = train_end + pd.DateOffset(months=VALIDATION_MONTHS)

        test_end = validation_end + pd.DateOffset(months=TEST_MONTHS)

        if test_end > common_end:

            break

        folds.append(
            {
                "fold": fold_number,
                "train_start": (train_start),
                "train_end": (train_end),
                "validation_start": (train_end),
                "validation_end": (validation_end),
                "test_start": (validation_end),
                "test_end": (test_end),
            }
        )

        train_start = train_start + pd.DateOffset(months=STEP_MONTHS)

        fold_number += 1

    return folds


# ============================================================
# TIME SLICE
# ============================================================


def time_slice(
    dataframe: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
):

    return (
        dataframe[(dataframe["timestamp"] >= start) & (dataframe["timestamp"] < end)]
        .copy()
        .reset_index(drop=True)
    )


# ============================================================
# MODEL
# ============================================================


def build_model():

    return XGBRegressor(**MODEL_PARAMS)


# ============================================================
# METRICS
# ============================================================


def calculate_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
):

    rmse = float(
        np.sqrt(
            mean_squared_error(
                actual,
                predicted,
            )
        )
    )

    mae = float(
        mean_absolute_error(
            actual,
            predicted,
        )
    )

    direction_accuracy = float((np.sign(actual) == np.sign(predicted)).mean() * 100.0)

    long_mask = predicted > SIGNAL_THRESHOLD

    short_mask = predicted < -SIGNAL_THRESHOLD

    long_count = int(long_mask.sum())

    exit_count = int(short_mask.sum())

    if long_count:

        long_hit_rate = float((actual[long_mask] > 0).mean() * 100.0)

        long_actual_mean = float(actual[long_mask].mean() * 100.0)

    else:

        long_hit_rate = np.nan
        long_actual_mean = np.nan

    if exit_count:

        exit_hit_rate = float((actual[short_mask] < 0).mean() * 100.0)

    else:

        exit_hit_rate = np.nan

    return {
        "rmse": rmse,
        "mae": mae,
        "direction_accuracy_pct": (direction_accuracy),
        "long_predictions": (long_count),
        "exit_predictions": (exit_count),
        "long_hit_rate_pct": (long_hit_rate),
        "exit_hit_rate_pct": (exit_hit_rate),
        "mean_actual_return_long_pct": (long_actual_mean),
    }


# ============================================================
# RUN ONE SYMBOL
# ============================================================


def run_symbol(
    symbol: str,
    dataframe: pd.DataFrame,
    folds: list,
):

    fold_rows = []
    prediction_tables = []

    print()
    print("=" * 110)

    print(symbol)

    print("=" * 110)

    for fold in folds:

        train = time_slice(
            dataframe,
            fold["train_start"],
            fold["train_end"],
        )

        validation = time_slice(
            dataframe,
            fold["validation_start"],
            fold["validation_end"],
        )

        test = time_slice(
            dataframe,
            fold["test_start"],
            fold["test_end"],
        )

        if train.empty or validation.empty or test.empty:

            raise RuntimeError(f"{symbol}: empty " f"walk-forward split.")

        model = build_model()

        # ----------------------------------------------------
        # Train ONLY on training period.
        #
        # Validation and test are not included in fit().
        # ----------------------------------------------------

        model.fit(
            train[FEATURE_COLUMNS],
            train[TARGET_COLUMN],
        )

        validation_prediction = model.predict(validation[FEATURE_COLUMNS])

        test_prediction = model.predict(test[FEATURE_COLUMNS])

        validation_metrics = calculate_metrics(
            validation[TARGET_COLUMN].to_numpy(),
            validation_prediction,
        )

        test_metrics = calculate_metrics(
            test[TARGET_COLUMN].to_numpy(),
            test_prediction,
        )

        row = {
            "symbol": symbol,
            "fold": (fold["fold"]),
            "train_start": (fold["train_start"]),
            "train_end": (fold["train_end"]),
            "validation_start": (fold["validation_start"]),
            "validation_end": (fold["validation_end"]),
            "test_start": (fold["test_start"]),
            "test_end": (fold["test_end"]),
            "train_rows": (len(train)),
            "validation_rows": (len(validation)),
            "test_rows": (len(test)),
            "validation_direction_accuracy_pct": validation_metrics[
                "direction_accuracy_pct"
            ],
            "test_direction_accuracy_pct": test_metrics["direction_accuracy_pct"],
            "test_rmse": (test_metrics["rmse"]),
            "test_mae": (test_metrics["mae"]),
            "test_long_predictions": (test_metrics["long_predictions"]),
            "test_exit_predictions": (test_metrics["exit_predictions"]),
            "test_long_hit_rate_pct": (test_metrics["long_hit_rate_pct"]),
            "test_exit_hit_rate_pct": (test_metrics["exit_hit_rate_pct"]),
            "test_mean_actual_return_long_pct": test_metrics[
                "mean_actual_return_long_pct"
            ],
        }

        fold_rows.append(row)

        prediction_table = test[
            [
                "timestamp",
                "open",
                "high",
                "low",
                "close",
                TARGET_COLUMN,
            ]
        ].copy()

        prediction_table["predicted_next_1h"] = test_prediction

        prediction_table["fold"] = fold["fold"]

        prediction_tables.append(prediction_table)

        print(
            f"Fold {fold['fold']:>2} | "
            f"Test "
            f"{fold['test_start']} "
            f"→ "
            f"{fold['test_end']} | "
            f"Dir="
            f"{test_metrics['direction_accuracy_pct']:.2f}% | "
            f"LongSignals="
            f"{test_metrics['long_predictions']}"
        )

    predictions = pd.concat(
        prediction_tables,
        ignore_index=True,
    )

    predictions = predictions.sort_values("timestamp").reset_index(drop=True)

    # ========================================================
    # STATEFUL SIGNAL
    #
    # LONG when prediction > +0.20%
    # CASH when prediction < -0.20%
    # Otherwise maintain previous state.
    # ========================================================

    position = 0

    states = []
    actions = []

    for prediction in predictions["predicted_next_1h"]:

        action = "HOLD"

        if position == 0 and prediction > SIGNAL_THRESHOLD:

            position = 1
            action = "BUY"

        elif position == 1 and prediction < -SIGNAL_THRESHOLD:

            position = 0
            action = "EXIT"

        states.append(position)

        actions.append(action)

    predictions["target_position"] = states

    predictions["action"] = actions

    output_file = PREDICTION_DIR / f"{symbol}_oos_predictions.csv"

    predictions.to_csv(
        output_file,
        index=False,
    )

    buys = int((predictions["action"] == "BUY").sum())

    exits = int((predictions["action"] == "EXIT").sum())

    print()

    print(f"OOS BUY transitions: " f"{buys}")

    print(f"OOS EXIT transitions: " f"{exits}")

    return (
        fold_rows,
        predictions,
    )


# ============================================================
# MAIN
# ============================================================


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    PREDICTION_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    data = {symbol: (load_symbol(symbol)) for symbol in SYMBOLS}

    (
        common_start,
        common_end,
    ) = calculate_common_period(data)

    folds = build_folds(
        common_start,
        common_end,
    )

    print()
    print("=" * 110)

    print("STRATEGY #2 — " "XGBOOST 1H WALK-FORWARD")

    print("=" * 110)

    print()

    print(f"Common start:     " f"{common_start}")

    print(f"Common end:       " f"{common_end}")

    print(f"Walk-forward folds: " f"{len(folds)}")

    print()

    print(f"Train:       " f"{TRAIN_MONTHS} months")

    print(f"Validation:  " f"{VALIDATION_MONTHS} months")

    print(f"Test:        " f"{TEST_MONTHS} months")

    print(f"Step:        " f"{STEP_MONTHS} months")

    print()

    print(f"Cost:        " f"{COST:.4f}")

    print(f"Lambda:      " f"{LAMBDA:.2f}")

    print(f"Threshold:   " f"{SIGNAL_THRESHOLD * 100:.3f}%")

    all_fold_rows = []
    symbol_summary = []

    for symbol in SYMBOLS:

        (
            fold_rows,
            predictions,
        ) = run_symbol(
            symbol,
            data[symbol],
            folds,
        )

        all_fold_rows.extend(fold_rows)

        buys = int((predictions["action"] == "BUY").sum())

        exits = int((predictions["action"] == "EXIT").sum())

        total_hours = len(predictions)

        invested_hours = int(predictions["target_position"].sum())

        symbol_summary.append(
            {
                "symbol": symbol,
                "oos_hours": (total_hours),
                "buy_transitions": (buys),
                "exit_transitions": (exits),
                "invested_hours": (invested_hours),
                "exposure_pct": (invested_hours / total_hours * 100.0),
            }
        )

    folds_dataframe = pd.DataFrame(all_fold_rows)

    folds_dataframe.to_csv(
        FOLD_RESULTS_FILE,
        index=False,
    )

    summary = pd.DataFrame(symbol_summary)

    summary.to_csv(
        SUMMARY_FILE,
        index=False,
    )

    print()
    print("=" * 110)

    print("OOS SIGNAL SUMMARY")

    print("=" * 110)

    print()

    print(
        summary.to_string(
            index=False,
            float_format=lambda x: (f"{x:.2f}"),
        )
    )

    print()

    print(f"Total BUY transitions: " f"{summary['buy_transitions'].sum()}")

    print(f"Total EXIT transitions: " f"{summary['exit_transitions'].sum()}")

    print()

    print(f"Fold results: " f"{FOLD_RESULTS_FILE}")

    print(f"Summary:      " f"{SUMMARY_FILE}")


if __name__ == "__main__":
    main()
