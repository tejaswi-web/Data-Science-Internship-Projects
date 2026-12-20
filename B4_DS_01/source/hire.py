
import os
import gc
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
print("=" * 60)
print("HIERARCHICAL FORECAST RECONCILIATION")
print("=" * 60)

PREDICTION_PATH = "data/processed/lstm_predictions.parquet"
SALES_PATH = "data/processed/sales_cleaned.csv"
OUTPUT_PATH = "data/processed/hierarchical_forecasts.parquet"

# 1. Load LSTM predictions
print("\nLoading LSTM predictions...")

pred = pd.read_parquet(PREDICTION_PATH)

print("Prediction rows:", len(pred))
print("Unique product-store series:", pred["id"].nunique())

# 2. Load hierarchy metadata only
print("\nLoading product hierarchy...")

metadata = pd.read_csv(
    SALES_PATH,
    usecols=[
        "id", "item_id", "dept_id",
        "cat_id", "store_id", "state_id"
    ]
)

# 3. Attach hierarchy to predictions
print("\nJoining hierarchy information...")

df = pred.merge(
    metadata,
    on="id",
    how="left",
    validate="many_to_one"
)

if df["state_id"].isna().any():
    raise ValueError("Some predictions have no matching hierarchy metadata.")

del pred, metadata
gc.collect()

# 4. Define hierarchy levels
hierarchy_levels = {
    "total": [],
    "state": ["state_id"],
    "store": ["store_id"],
    "category": ["cat_id"],
    "department": ["dept_id"],
    "state_category": ["state_id", "cat_id"],
    "store_category": ["store_id", "cat_id"],
    "state_department": ["state_id", "dept_id"],
    "store_department": ["store_id", "dept_id"],
    "item": ["item_id"],
    "item_store": ["item_id", "store_id"]
}

# 5. Aggregate forecasts from bottom level
print("\nAggregating forecasts across hierarchy...")

results = []

for level, columns in hierarchy_levels.items():

    if not columns:
        grouped = (
            df.groupby("day", as_index=False)
            .agg(
                actual=("actual", "sum"),
                prediction=("prediction", "sum")
            )
        )

        grouped["hierarchy_id"] = "Walmart_Total"

    else:
        grouped = (
            df.groupby(
                columns + ["day"],
                as_index=False,
                observed=True
            )
            .agg(
                actual=("actual", "sum"),
                prediction=("prediction", "sum")
            )
        )

        grouped["hierarchy_id"] = (
            grouped[columns]
            .astype(str)
            .agg("_".join, axis=1)
        )

    grouped["hierarchy_level"] = level

    results.append(
        grouped[
            [
                "hierarchy_level",
                "hierarchy_id",
                "day",
                "actual",
                "prediction"
            ]
        ]
    )

    print(
        f"Completed {level}: "
        f"{len(grouped):,} aggregated forecasts"
    )

# 6. Combine all hierarchy levels
hierarchical = pd.concat(
    results,
    ignore_index=True
)

del results, df
gc.collect()

# 7. Validate coherence
print("\nChecking forecast consistency...")

totals = (
    hierarchical[
        hierarchical["hierarchy_level"] == "total"
    ]
    .set_index("day")
)

checks = ["state", "store", "category", "department"]

for level in checks:

    level_data = hierarchical[
        hierarchical["hierarchy_level"] == level
    ]

    summed = level_data.groupby("day")[
        ["actual", "prediction"]
    ].sum()

    actual_difference = np.max(
        np.abs(
            summed["actual"].values -
            totals.loc[summed.index, "actual"].values
        )
    )

    prediction_difference = np.max(
        np.abs(
            summed["prediction"].values -
            totals.loc[summed.index, "prediction"].values
        )
    )

    print(
        f"{level}: "
        f"actual difference={actual_difference:.8f}, "
        f"forecast difference={prediction_difference:.8f}"
    )

    if prediction_difference > 0.01:
        raise ValueError(
            f"Forecast coherence check failed for {level}"
        )

# 8. Save results
os.makedirs("data/processed", exist_ok=True)

hierarchical.to_parquet(
    OUTPUT_PATH,
    index=False
)

print("\n" + "=" * 60)
print("HIERARCHICAL RECONCILIATION COMPLETED")
print("=" * 60)

print("Total hierarchical rows:", len(hierarchical))
print("Forecast days:", hierarchical["day"].nunique())
print("Hierarchy levels:", hierarchical["hierarchy_level"].nunique())
print("Saved:", OUTPUT_PATH)


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

PREDICTION_PATH = "data/processed/lstm_predictions.parquet"
SALES_PATH = "data/processed/sales_cleaned.csv"

OUTPUT_PATH = "data/processed/lstm_prediction_intervals.parquet"
METRICS_PATH = "data/processed/prediction_interval_metrics.csv"
CHART_PATH = "models/lstm_prediction_intervals.png"

COVERAGE_LEVEL = 0.90
VALIDATION_ORIGIN = 1885

os.makedirs("models", exist_ok=True)

print("=" * 60)
print("LSTM - PREDICTION INTERVALS")
print("=" * 60)

# --------------------------------------------------
# 2. LOAD LSTM VALIDATION PREDICTIONS
# --------------------------------------------------

print("\nLoading LSTM predictions...")

pred = pd.read_parquet(PREDICTION_PATH)

pred["horizon"] = (
    pred["day"].str.replace("d_", "", regex=False).astype(int)
    - VALIDATION_ORIGIN
)

if pred["id"].nunique() != 30490:
    raise ValueError("Expected 30,490 product-store series.")

if pred["horizon"].nunique() != 28:
    raise ValueError("Expected a 28-day forecast horizon.")

# --------------------------------------------------
# 3. CALCULATE RECENT DEMAND SCALE
# --------------------------------------------------

print("\nCalculating recent demand scale...")

# The 56 days immediately before the forecast origin:
# d_1830 through d_1885.

day_cols = [f"d_{i}" for i in range(1830, 1886)]

sales = pd.read_csv(
    SALES_PATH,
    usecols=["id"] + day_cols
)

sales["demand_scale"] = (
    sales[day_cols].mean(axis=1) + 1.0
)

scale_df = sales[["id", "demand_scale"]].copy()

del sales
gc.collect()

# --------------------------------------------------
# 4. JOIN SCALE TO VALIDATION PREDICTIONS
# --------------------------------------------------

print("\nPreparing forecast errors...")

df = pred.merge(
    scale_df,
    on="id",
    how="left",
    validate="many_to_one"
)

if df["demand_scale"].isna().any():
    raise ValueError("Missing demand scale for some series.")

del pred, scale_df
gc.collect()

# --------------------------------------------------
# 5. CALIBRATE ERROR QUANTILES BY HORIZON
# --------------------------------------------------

print("\nCalibrating 90% prediction intervals...")

df["normalized_abs_error"] = (
    np.abs(df["actual"] - df["prediction"])
    / df["demand_scale"]
)

quantiles = (
    df.groupby("horizon")["normalized_abs_error"]
    .quantile(COVERAGE_LEVEL)
    .rename("error_quantile")
    .reset_index()
)

df = df.merge(
    quantiles,
    on="horizon",
    how="left",
    validate="many_to_one"
)

# --------------------------------------------------
# 6. CALCULATE LOWER AND UPPER BOUNDS
# --------------------------------------------------

df["interval_margin"] = (
    df["error_quantile"] * df["demand_scale"]
)

df["lower_bound"] = np.maximum(
    0,
    df["prediction"] - df["interval_margin"]
)

df["upper_bound"] = (
    df["prediction"] + df["interval_margin"]
)

# --------------------------------------------------
# 7. EVALUATE INTERVAL COVERAGE
# --------------------------------------------------

print("\nEvaluating prediction intervals...")

df["covered"] = (
    (df["actual"] >= df["lower_bound"])
    & (df["actual"] <= df["upper_bound"])
)

df["interval_width"] = (
    df["upper_bound"] - df["lower_bound"]
)

overall_coverage = df["covered"].mean()
average_width = df["interval_width"].mean()

print("\nOverall interval results:")
print(f"Target coverage: {COVERAGE_LEVEL:.0%}")
print(f"Observed coverage: {overall_coverage:.2%}")
print(f"Average interval width: {average_width:.4f}")

horizon_metrics = (
    df.groupby("horizon")
    .agg(
        coverage=("covered", "mean"),
        average_width=("interval_width", "mean")
    )
    .reset_index()
)

print("\nCoverage by forecast horizon:")
print(horizon_metrics.to_string(index=False))

# --------------------------------------------------
# 8. SAVE INTERVAL PREDICTIONS
# --------------------------------------------------

print("\nSaving prediction intervals...")

output = df[
    [
        "id",
        "day",
        "horizon",
        "actual",
        "prediction",
        "lower_bound",
        "upper_bound"
    ]
].copy()

output.to_parquet(
    OUTPUT_PATH,
    index=False
)

# Save summary metrics
metrics = pd.DataFrame({
    "metric": [
        "target_coverage",
        "observed_coverage",
        "average_interval_width",
        "series_count",
        "forecast_days"
    ],
    "value": [
        COVERAGE_LEVEL,
        overall_coverage,
        average_width,
        df["id"].nunique(),
        df["horizon"].nunique()
    ]
})

metrics.to_csv(METRICS_PATH, index=False)

horizon_metrics.to_csv(
    "data/processed/prediction_interval_horizon_metrics.csv",
    index=False
)

# --------------------------------------------------
# 9. CREATE TOTAL DEMAND INTERVAL CHART
# --------------------------------------------------

print("\nCreating prediction interval chart...")

daily = (
    df.groupby("horizon", as_index=False)
    .agg(
        actual=("actual", "sum"),
        prediction=("prediction", "sum"),
        lower_bound=("lower_bound", "sum"),
        upper_bound=("upper_bound", "sum")
    )
)

plt.figure(figsize=(12, 6))

plt.plot(
    daily["horizon"],
    daily["actual"],
    label="Actual Demand"
)

plt.plot(
    daily["horizon"],
    daily["prediction"],
    label="LSTM Forecast"
)

plt.fill_between(
    daily["horizon"],
    daily["lower_bound"],
    daily["upper_bound"],
    alpha=0.2,
    label="Aggregated Interval Bounds"
)

plt.title("LSTM - 90% Demand Prediction Intervals")
plt.xlabel("Forecast Horizon (Days)")
plt.ylabel("Total Units Sold")
plt.legend()
plt.tight_layout()

plt.savefig(CHART_PATH, dpi=150)
plt.close()

# --------------------------------------------------
# 10. FINISH
# --------------------------------------------------

print("\n" + "=" * 60)
print("PREDICTION INTERVALS COMPLETED")
print("=" * 60)

print("Saved outputs:")
print("1.", OUTPUT_PATH)
print("2.", METRICS_PATH)
print("3. data/processed/prediction_interval_horizon_metrics.csv")
print("4.", CHART_PATH)

print("\nTotal interval rows:", len(output))
print("Product-store series:", output["id"].nunique())
print("Forecast days:", output["day"].nunique())

del df, output, daily, horizon_metrics, quantiles
gc.collect()
