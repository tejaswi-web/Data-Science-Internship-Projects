
import os
os.environ["OMP_NUM_THREADS"] = "2"

import gc
import duckdb
import lightgbm as lgb
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------
# 1. PATHS AND SETTINGS
# ---------------------------------------------

TRAIN_FILE = "models/lightgbm_train.parquet"
VALID_FILE = "models/lightgbm_validation.parquet"
FULL_DATA = "models/forecasting_dataset.parquet"

os.makedirs("models", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)

print("=" * 60)
print("LIGHTGBM - M5 DEMAND FORECASTING")
print("=" * 60)

# ---------------------------------------------
# 2. LOAD MEMORY-CONTROLLED TRAINING DATA
# ---------------------------------------------

print("\nLoading training data...")

con = duckdb.connect()
con.execute("SET memory_limit='2GB'")
con.execute("SET threads=2")
con.execute("SET preserve_insertion_order=false")

# Select three historical origins.
# Every product-store combination and all 28 horizons
# are retained for each selected origin.

train_df = con.execute(f"""
    SELECT *
    FROM read_parquet('{TRAIN_FILE}')
    WHERE (target_day - horizon)
        IN (1760, 1809, 1851)
""").fetchdf()

valid_df = con.execute(f"""
    SELECT *
    FROM read_parquet('{VALID_FILE}')
""").fetchdf()

print("Training rows:", len(train_df))
print("Validation rows:", len(valid_df))

# ---------------------------------------------
# 3. SEPARATE FEATURES AND TARGET
# ---------------------------------------------

target = "target_sales"

y_train = train_df.pop(target).astype("float32")
y_valid = valid_df.pop(target).astype("float32")

categorical_features = [
    "item_id",
    "dept_id",
    "cat_id",
    "store_id",
    "state_id"
]

# Use identical category mappings in both datasets.
for col in categorical_features:
    train_df[col] = train_df[col].astype("category")

    valid_df[col] = pd.Categorical(
        valid_df[col],
        categories=train_df[col].cat.categories
    )

# Reduce numeric memory usage.
for col in train_df.columns:
    if col not in categorical_features:
        train_df[col] = pd.to_numeric(
            train_df[col], errors="coerce"
        ).astype("float32")

        valid_df[col] = pd.to_numeric(
            valid_df[col], errors="coerce"
        ).astype("float32")

print("\nFeature count:", len(train_df.columns))
print("Categorical features:", categorical_features)

print("\nTraining feature preparation complete.")

# ---------------------------------------------
# 4. CREATE LIGHTGBM DATASETS
# ---------------------------------------------

print("\nPreparing LightGBM datasets...")

train_set = lgb.Dataset(
    train_df,
    label=y_train,
    categorical_feature=categorical_features,
    free_raw_data=True
)

valid_set = lgb.Dataset(
    valid_df,
    label=y_valid,
    categorical_feature=categorical_features,
    reference=train_set,
    free_raw_data=True
)

# ---------------------------------------------
# 5. LIGHTGBM PARAMETERS
# ---------------------------------------------

params = {
    "objective": "tweedie",
    "tweedie_variance_power": 1.1,
    "metric": "l1",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "max_depth": -1,
    "min_data_in_leaf": 100,
    "max_bin": 63,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbosity": -1,
    "num_threads": 2,
    "seed": 42
}

# ---------------------------------------------
# 6. TRAIN MODEL
# ---------------------------------------------

print("\nStarting LightGBM training...")

model = lgb.train(
    params,
    train_set,
    num_boost_round=1500,
    valid_sets=[valid_set],
    valid_names=["validation"],
    callbacks=[
        lgb.early_stopping(100),
        lgb.log_evaluation(100)
    ]
)

print("\nTraining completed!")
print("Best iteration:", model.best_iteration)

# ---------------------------------------------
# 7. SAVE MODEL
# ---------------------------------------------

model_path = "models/lightgbm_m5.txt"
model.save_model(
    model_path,
    num_iteration=model.best_iteration
)

print("\nModel saved:", model_path)

# ---------------------------------------------
# 8. GENERATE VALIDATION PREDICTIONS
# ---------------------------------------------

print("\nGenerating 28-day forecasts...")

predictions = model.predict(
    valid_df,
    num_iteration=model.best_iteration
)

predictions = np.maximum(predictions, 0)

results = pd.DataFrame({
    "item_id": valid_df["item_id"].astype(str).to_numpy(),
    "store_id": valid_df["store_id"].astype(str).to_numpy(),
    "target_day": valid_df["target_day"].to_numpy(),
    "actual": y_valid.to_numpy(),
    "prediction": predictions
})

# ---------------------------------------------
# 9. CALCULATE WAPE
# ---------------------------------------------

absolute_error = np.abs(
    results["actual"] - results["prediction"]
)

wape = (
    absolute_error.sum() /
    results["actual"].sum()
)

# ---------------------------------------------
# 10. CALCULATE RMSSE
# ---------------------------------------------

print("\nCalculating RMSSE...")

# Scale = mean squared day-to-day difference
# for each product-store series over training history.

scale_df = con.execute(f"""
    SELECT
        item_id,
        store_id,
        AVG(
            POWER(
                CAST(sales AS DOUBLE) -
                CAST(lag_1 AS DOUBLE),
                2
            )
        ) AS scale
    FROM read_parquet('{FULL_DATA}')
    WHERE CAST(SUBSTRING(d, 3) AS INTEGER)
        BETWEEN 2 AND 1885
      AND lag_1 IS NOT NULL
    GROUP BY item_id, store_id
""").fetchdf()

results["squared_error"] = (
    results["actual"] - results["prediction"]
) ** 2

series_errors = (
    results.groupby(
        ["item_id", "store_id"]
    )["squared_error"]
    .mean()
    .reset_index(name="mse")
)

series_metrics = series_errors.merge(
    scale_df,
    on=["item_id", "store_id"],
    how="inner"
)

series_metrics = series_metrics[
    series_metrics["scale"] > 0
].copy()

series_metrics["rmsse"] = np.sqrt(
    series_metrics["mse"] / series_metrics["scale"]
)

rmsse = series_metrics["rmsse"].mean()

# ---------------------------------------------
# 11. DISPLAY AND SAVE METRICS
# ---------------------------------------------

print("\n" + "=" * 60)
print("LIGHTGBM VALIDATION RESULTS")
print("=" * 60)

print(f"WAPE:  {wape:.6f} ({wape * 100:.2f}%)")
print(f"RMSSE: {rmsse:.6f}")
print("Series included in RMSSE:", len(series_metrics))

metrics = pd.DataFrame([{
    "model": "LightGBM",
    "WAPE": wape,
    "RMSSE": rmsse,
    "best_iteration": model.best_iteration
}])

metrics.to_csv(
    "models/lightgbm_metrics.csv",
    index=False
)

results.drop(columns=["squared_error"]).to_parquet(
    "models/lightgbm_predictions.parquet",
    index=False
)

print("\nMetrics and predictions saved.")

# ---------------------------------------------
# 12. FEATURE IMPORTANCE
# ---------------------------------------------

importance = pd.DataFrame({
    "feature": model.feature_name(),
    "importance": model.feature_importance(
        importance_type="gain"
    )
}).sort_values("importance", ascending=False)

importance.to_csv(
    "models/lightgbm_feature_importance.csv",
    index=False
)

print("\nTop 15 important features:")
print(importance.head(15).to_string(index=False))

# ---------------------------------------------
# 13. DAILY FORECAST VISUALISATION
# ---------------------------------------------

daily = (
    results.groupby("target_day")
    .agg(
        actual=("actual", "sum"),
        forecast=("prediction", "sum")
    )
    .reset_index()
)

plt.figure(figsize=(13, 6))

plt.plot(
    daily["target_day"],
    daily["actual"],
    label="Actual Sales"
)

plt.plot(
    daily["target_day"],
    daily["forecast"],
    label="LightGBM Forecast"
)

plt.title("M5 - Actual vs LightGBM Forecast")
plt.xlabel("Target Day")
plt.ylabel("Total Daily Sales")
plt.xticks(
    daily["target_day"],
    rotation=45
)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    "models/lightgbm_forecast.png",
    dpi=150
)

plt.close()

# ---------------------------------------------
# 14. FEATURE IMPORTANCE VISUALISATION
# ---------------------------------------------

top_features = importance.head(15).sort_values(
    "importance"
)

plt.figure(figsize=(10, 7))

plt.barh(
    top_features["feature"],
    top_features["importance"]
)

plt.title("LightGBM - Top 15 Feature Importance")
plt.xlabel("Importance (Gain)")
plt.tight_layout()

plt.savefig(
    "models/lightgbm_feature_importance.png",
    dpi=150
)

plt.close()

# ---------------------------------------------
# 15. FINAL VERIFICATION
# ---------------------------------------------

con.close()

del train_df, valid_df, y_train, y_valid
del train_set, valid_set

gc.collect()

print("\n" + "=" * 60)
print("LIGHTGBM PIPELINE COMPLETED")
print("=" * 60)

print("Saved model: models/lightgbm_m5.txt")
print("Saved metrics: models/lightgbm_metrics.csv")
print("Saved predictions: models/lightgbm_predictions.parquet")
print("Saved feature importance: models/lightgbm_feature_importance.csv")
print("Saved forecast chart: models/lightgbm_forecast.png")
print("Saved importance chart: models/lightgbm_feature_importance.png")
