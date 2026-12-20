
import duckdb
import lightgbm as lgb
import joblib
import os
import gc

con = duckdb.connect()
con.execute("SET memory_limit='1GB'")
con.execute("SET threads=1")

input_path = "models/upper_level_training_data.parquet"
model_dir = "models/upper_level_models"

os.makedirs(model_dir, exist_ok=True)

features = [
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "rolling_mean_7",
    "rolling_mean_14",
    "rolling_mean_28"
]

levels = [
    "total",
    "state",
    "store",
    "category",
    "department",
    "state_category"
]

print("Starting independent upper-level model training...")

for level in levels:

    print(f"\nTraining model for: {level}")

    df = con.execute(f"""
        SELECT
            {", ".join(features)},
            sales
        FROM read_parquet('{input_path}')
        WHERE hierarchy_level = '{level}'
        AND date <= DATE '2016-03-27'
        AND lag_28 IS NOT NULL
        AND rolling_mean_28 IS NOT NULL
        ORDER BY hierarchy_id, date
    """).fetchdf()

    if df.empty:
        print(f"No training data available for {level}. Skipping.")
        continue

    X = df[features]
    y = df["sales"]

    model = lgb.LGBMRegressor(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=15,
        max_depth=6,
        random_state=42,
        n_jobs=1,
        verbosity=-1
    )

    model.fit(X, y)

    model_path = os.path.join(model_dir, f"{level}_model.pkl")
    joblib.dump(model, model_path)

    print("Rows used:", len(df))
    print("Model saved:", model_path)

    del df, X, y, model
    gc.collect()

print("\nAll upper-level models trained successfully!")

con.close()
