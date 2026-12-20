
import os
import gc
import duckdb
import lightgbm as lgb
import pandas as pd
import numpy as np

TRAIN_FILE = "models/lightgbm_train.parquet"
MODEL_FILE = "models/lightgbm_m5.txt"
OUTPUT_DIR = "outputs/historical_errors"

os.makedirs(OUTPUT_DIR, exist_ok=True)

model = lgb.Booster(model_file=MODEL_FILE)

con = duckdb.connect()
con.execute("SET memory_limit='1GB'")
con.execute("SET threads=1")

origins = list(range(1760, 1852, 7))

features = model.feature_name()

print("Generating historical predictions...")

for origin in origins:

    print(f"\nProcessing origin: {origin}")

    df = con.execute(f"""
        SELECT *
        FROM read_parquet('{TRAIN_FILE}')
        WHERE target_day - horizon = {origin}
    """).fetchdf()

    y_actual = df["target_sales"].to_numpy(
        dtype=np.float32
    )

    X = df[features].copy()

    for col in [
        "item_id", "dept_id", "cat_id",
        "store_id", "state_id"
    ]:
        X[col] = X[col].astype("category")

    predictions = model.predict(
        X,
        num_iteration=model.best_iteration
    )

    output = pd.DataFrame({
        "item_id": df["item_id"].astype(str),
        "store_id": df["store_id"].astype(str),
        "target_day": df["target_day"],
        "horizon": df["horizon"],
        "actual": y_actual,
        "prediction": np.maximum(predictions, 0)
    })

    output["error"] = (
        output["actual"] - output["prediction"]
    )

    output_path = os.path.join(
        OUTPUT_DIR,
        f"errors_{origin}.parquet"
    )

    output.to_parquet(
        output_path,
        index=False
    )

    print("Saved:", output_path)
    print("Rows:", len(output))

    del df, X, output, predictions, y_actual
    gc.collect()

con.close()

print("\nHistorical prediction generation completed!")
