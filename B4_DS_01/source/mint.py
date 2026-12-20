
import pandas as pd
import os

bottom_path = "models/hierarchical_forecasts.parquet"
upper_path = "outputs/upper_level_forecasts.parquet"
output_path = "outputs/mint_base_forecasts.parquet"

input_path = "outputs/item_store_hierarchy_metadata.parquet"
output_path2 = "outputs/hierarchy_mapping.parquet"
df = pd.read_parquet(input_path)
print("Loading bottom-level forecasts...")

bottom = pd.read_parquet(bottom_path)

# Keep only bottom-level item-store forecasts
bottom = bottom[
    bottom["hierarchy_level"] == "item_store"
].copy()

# Convert day labels into forecast dates
day_number = bottom["day"].str.replace("d_", "").astype(int)

bottom["date"] = (
    pd.Timestamp("2011-01-29")
    + pd.to_timedelta(day_number - 1, unit="D")
)

bottom = bottom.rename(
    columns={"prediction": "base_forecast"}
)

bottom = bottom[
    ["hierarchy_level", "hierarchy_id", "date", "base_forecast"]
]

print("Bottom-level rows:", len(bottom))

print("\nLoading independent upper-level forecasts...")

upper = pd.read_parquet(upper_path)

upper = upper.rename(
    columns={"prediction": "base_forecast"}
)

upper = upper[
    ["hierarchy_level", "hierarchy_id", "date", "base_forecast"]
]

print("Upper-level rows:", len(upper))

# Combine independent base forecasts
combined = pd.concat(
    [bottom, upper],
    ignore_index=True
)

combined.to_parquet(output_path, index=False)

print("\nBASE FORECAST SUMMARY")
print(combined.groupby("hierarchy_level").size())

print("\nTotal base forecasts:", len(combined))
print("Saved to:", output_path)
print("Creating hierarchy mapping...")

# Create parent hierarchy identifiers
df["item"] = df["item_id"]
df["store"] = df["store_id"]
df["state"] = df["state_id"]
df["category"] = df["cat_id"]
df["department"] = df["dept_id"]

# Combined hierarchy identifiers
df["state_category"] = (
    df["state_id"] + "_" + df["cat_id"]
)

df["state_department"] = (
    df["state_id"] + "_" + df["dept_id"]
)

df["store_category"] = (
    df["store_id"] + "_" + df["cat_id"]
)

df["store_department"] = (
    df["store_id"] + "_" + df["dept_id"]
)

df["total"] = "Walmart_Total"

# Keep mapping columns
columns = [
    "item_id",
    "store_id",
    "dept_id",
    "cat_id",
    "state_id",
    "item",
    "store",
    "state",
    "category",
    "department",
    "state_category",
    "state_department",
    "store_category",
    "store_department",
    "total"
]

mapping = df[columns].copy()

mapping.to_parquet(output_path2, index=False)

print("\nHIERARCHY MAPPING SUMMARY")
print("Item-store series:", len(mapping))
print("Unique items:", mapping["item"].nunique())
print("Unique stores:", mapping["store"].nunique())
print("Unique states:", mapping["state"].nunique())
print("Unique categories:", mapping["category"].nunique())
print("Unique departments:", mapping["department"].nunique())

print("\nSaved to:", output_path2)

print("\nSample mapping:")
print(mapping.head().to_string(index=False))
