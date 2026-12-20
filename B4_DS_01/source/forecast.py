
import duckdb
import pandas as pd
import joblib
import os
import gc

con = duckdb.connect()
con.execute("SET memory_limit='1GB'")
con.execute("SET threads=1")

data_path = "models/upper_level_training_data.parquet"
model_dir = "models/upper_level_models"
output_path = "outputs/upper_level_forecasts.parquet"


actual_path = "models/aggregated_training_data.parquet"
output_path2 = "outputs/upper_level_forecast_metrics.csv"


os.makedirs("outputs", exist_ok=True)

features = [
    "lag_1", "lag_7", "lag_14", "lag_28",
    "rolling_mean_7", "rolling_mean_14", "rolling_mean_28"
]

levels = [
    "total", "state", "store",
    "category", "department", "state_category"
]

all_forecasts = []

print("Generating independent upper-level forecasts...")

for level in levels:

    print(f"\nForecasting: {level}")

    model_path = os.path.join(model_dir, f"{level}_model.pkl")
    model = joblib.load(model_path)

    history = con.execute(f"""
        SELECT hierarchy_id, date, sales
        FROM read_parquet('{data_path}')
        WHERE hierarchy_level = '{level}'
          AND date <= DATE '2016-03-27'
        ORDER BY hierarchy_id, date
    """).fetchdf()

    level_forecasts = []

    for hierarchy_id, group in history.groupby("hierarchy_id"):

        values = group["sales"].astype(float).tolist()
        last_date = pd.Timestamp(group["date"].max())

        for step in range(1, 29):

            if len(values) < 28:
                continue

            row = pd.DataFrame([{
                "lag_1": values[-1],
                "lag_7": values[-7],
                "lag_14": values[-14],
                "lag_28": values[-28],
                "rolling_mean_7": sum(values[-7:]) / 7,
                "rolling_mean_14": sum(values[-14:]) / 14,
                "rolling_mean_28": sum(values[-28:]) / 28
            }])

            prediction = max(0, float(model.predict(row[features])[0]))

            forecast_date = last_date + pd.Timedelta(days=step)

            level_forecasts.append({
                "hierarchy_level": level,
                "hierarchy_id": hierarchy_id,
                "date": forecast_date,
                "day": step,
                "prediction": prediction
            })

            values.append(prediction)

    all_forecasts.extend(level_forecasts)

    print("Forecast rows:", len(level_forecasts))

    del history, model, level_forecasts
    gc.collect()

result = pd.DataFrame(all_forecasts)

result.to_parquet(output_path, index=False)

print("\nFORECAST SUMMARY")
print(result.groupby("hierarchy_level").size())

print("\nTotal forecast rows:", len(result))
print("Saved to:", output_path)



print("Validating upper-level forecasts...")

metrics = con.execute(f"""
    SELECT
        f.hierarchy_level,
        COUNT(*) AS forecast_rows,

        AVG(ABS(f.prediction - a.sales)) AS MAE,

        SQRT(AVG(
            POWER(f.prediction - a.sales, 2)
        )) AS RMSE,

        100.0 * SUM(ABS(f.prediction - a.sales))
        / NULLIF(SUM(a.sales), 0) AS WAPE,

        AVG(f.prediction - a.sales) AS bias

    FROM read_parquet('{forecast_path}') f

    INNER JOIN read_parquet('{actual_path}') a
        ON f.hierarchy_level = a.hierarchy_level
        AND f.hierarchy_id = a.hierarchy_id
        AND CAST(f.date AS DATE) = CAST(a.date AS DATE)

    GROUP BY f.hierarchy_level
    ORDER BY f.hierarchy_level
""").fetchdf()

print("\nUPPER-LEVEL FORECAST PERFORMANCE")
print(metrics.to_string(index=False))

metrics.to_csv(output_path2, index=False)

print("\nTotal forecast rows evaluated:", metrics["forecast_rows"].sum())
print("Metrics saved to:", output_path2)

con.close()

