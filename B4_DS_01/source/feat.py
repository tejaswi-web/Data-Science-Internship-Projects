
import pandas as pd
import numpy as np
import os
import gc
# STEP 7.1: CALENDAR FEATURE ENGINEERING

print("Loading calendar data...")

calendar = pd.read_csv("data/processed/calendar_cleaned.csv")

# Convert date column
calendar["date"] = pd.to_datetime(calendar["date"])

# Extract date features
calendar["day"] = calendar["date"].dt.day
calendar["month"] = calendar["date"].dt.month
calendar["year"] = calendar["date"].dt.year
calendar["weekday"] = calendar["date"].dt.weekday
calendar["week_of_year"] = calendar["date"].dt.isocalendar().week.astype(int)
calendar["quarter"] = calendar["date"].dt.quarter

# Weekend indicator
calendar["is_weekend"] = (
    calendar["weekday"] >= 5
).astype("int8")

# Event indicators
calendar["has_event"] = (
    calendar["event_name_1"] != "No Event"
).astype("int8")

calendar["has_event_2"] = (
    calendar["event_name_2"] != "No Event"
).astype("int8")

# SNAP indicators
snap_columns = ["snap_CA", "snap_TX", "snap_WI"]

for col in snap_columns:
    calendar[col] = calendar[col].astype("int8")

# Select useful columns
calendar_features = calendar[
    [
        "d",
        "date",
        "wm_yr_wk",
        "day",
        "month",
        "year",
        "weekday",
        "week_of_year",
        "quarter",
        "is_weekend",
        "has_event",
        "has_event_2",
        "snap_CA",
        "snap_TX",
        "snap_WI"
    ]
].copy()

# Save calendar features
calendar_features.to_csv(
    "data/processed/calendar_features.csv",
    index=False
)

print("\nCalendar feature engineering completed!")
print("\nDataset shape:", calendar_features.shape)
print("\nAvailable features:")
print(calendar_features.columns.tolist())

print("\nSample records:")
print(calendar_features.head())

print("\nSaved: data/processed/calendar_features.csv")

# STEP 7.2: MEMORY-EFFICIENT LAG FEATURE GENERATION

print("\nCreating lag features in batches...")

sales = pd.read_csv("data/processed/sales_cleaned.csv")

daily_columns = [
    col for col in sales.columns
    if col.startswith("d_")
]

# Process 200 product-store records at a time
batch_size = 1000

output_file = "data/processed/sales_lag_features.csv"

total_batches = (len(sales) + batch_size - 1) // batch_size

for batch_number, start in enumerate(
    range(0, len(sales), batch_size), start=1
):

    batch = sales.iloc[start:start + batch_size].copy()

    # Convert only this batch to long format
    sales_long = batch.melt(
        id_vars=[
            "id", "item_id", "dept_id",
            "cat_id", "store_id", "state_id"
        ],
        value_vars=daily_columns,
        var_name="d",
        value_name="sales"
    )

    # Extract numeric day to ensure correct chronological order
    sales_long["day_num"] = (
        sales_long["d"].str.extract(r"(\d+)").astype("int32")
    )

    sales_long = sales_long.sort_values(
        ["id", "day_num"]
    )

    # Generate lag features
    for lag in [1, 7, 14, 28]:
        sales_long[f"lag_{lag}"] = (
            sales_long.groupby("id", sort=False)["sales"]
            .shift(lag)
        )

    # Remove temporary sorting column
    sales_long.drop(columns=["day_num"], inplace=True)

    # Save each batch
    sales_long.to_csv(
        output_file,
        mode="w" if batch_number == 1 else "a",
        header=(batch_number == 1),
        index=False
    )

    print(
        f"Completed batch {batch_number}/{total_batches}"
    )

print("\nLag features created successfully!")
print("Saved:", output_file)

# STEP 7.3: ROLLING AVERAGE FEATURES

print("\nGenerating rolling average features...")

sales = pd.read_csv("data/processed/sales_cleaned.csv")

daily_columns = [
    col for col in sales.columns
    if col.startswith("d_")
]

output_file = "data/processed/sales_rolling_features.csv"

batch_size = 1000

for start in range(0, len(sales), batch_size):

    batch = sales.iloc[start:start + batch_size].copy()

    sales_long = batch.melt(
        id_vars=[
            "id", "item_id", "dept_id",
            "cat_id", "store_id", "state_id"
        ],
        value_vars=daily_columns,
        var_name="d",
        value_name="sales"
    )

    # Calculate rolling averages using previous days
    for window in [7, 14, 28]:

        sales_long[f"rolling_mean_{window}"] = (
            sales_long.groupby("id", sort=False)["sales"]
            .transform(
                lambda x: x.shift(1)
                .rolling(window=window, min_periods=1)
                .mean()
            )
        )

    # Save each batch into one CSV file
    sales_long.to_csv(
        output_file,
        mode="w" if start == 0 else "a",
        header=(start == 0),
        index=False
    )

    del batch, sales_long
    gc.collect()

print("\nRolling average features generated successfully!")
print("Saved:", output_file)
