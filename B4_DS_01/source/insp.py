
import pandas as pd
from config import MODEL_DIR, OUTPUT_DIR

file_path = MODEL_DIR/ "hierarchical_forecasts.parquet"

df = pd.read_parquet(file_path)

print("=" * 60)
print("HIERARCHICAL FORECAST DATA INSPECTION")
print("=" * 60)

print("\nShape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nFirst 10 rows:")
print(df.head(10).to_string())

print("\nData types:")
print(df.dtypes)

print("\nMissing values:")
print(df.isnull().sum())

print("\nUnique values per column:")
for column in df.columns:
    if df[column].nunique() < 30:
        print(f"{column}: {df[column].unique()[:30]}")
    else:
        print(f"{column}: {df[column].nunique()} unique values")

print("\nInspection completed.")


print("\n===== HIERARCHY COUNTS =====")

counts = df.groupby("hierarchy_level")["hierarchy_id"].nunique()

print(counts)

print("\n===== SAMPLE HIERARCHY IDs =====")

for level in df["hierarchy_level"].unique():

    ids = (
        df[df["hierarchy_level"] == level]["hierarchy_id"]
        .drop_duplicates()
        .head(10)
        .tolist()
    )

    print(f"\n{level.upper()}")
    for hierarchy_id in ids:
        print(hierarchy_id)

print("\nHierarchy inspection completed.")

# Keep lowest-level forecasts only
bottom = df[df["hierarchy_level"] == "item_store"].copy()

print(f"\nBottom-level rows: {len(bottom):,}")

# Extract store from item-store ID
stores = [
    "CA_1", "CA_2", "CA_3", "CA_4",
    "TX_1", "TX_2", "TX_3",
    "WI_1", "WI_2", "WI_3"
]

def extract_store(hierarchy_id):
    for store in stores:
        if hierarchy_id.endswith("_" + store):
            return store
    return None

bottom["store"] = bottom["hierarchy_id"].apply(extract_store)

# Extract item ID
bottom["item"] = bottom.apply(
    lambda row: row["hierarchy_id"][
        :-(len(row["store"]) + 1)
    ] if row["store"] else None,
    axis=1
)

# Extract state, category and department
bottom["state"] = bottom["store"].str[:2]

bottom["category"] = bottom["item"].apply(
    lambda x: x.split("_")[0]
)

bottom["department"] = bottom["item"].apply(
    lambda x: "_".join(x.split("_")[:2])
)

# Create all hierarchy IDs
bottom["state_category"] = (
    bottom["state"] + "_" + bottom["category"]
)

bottom["store_category"] = (
    bottom["store"] + "_" + bottom["category"]
)

bottom["state_department"] = (
    bottom["state"] + "_" + bottom["department"]
)

bottom["store_department"] = (
    bottom["store"] + "_" + bottom["department"]
)

print("\nHierarchy mapping completed.")

# Aggregation definitions
hierarchy_groups = {
    "total": [],
    "state": ["state"],
    "store": ["store"],
    "category": ["category"],
    "department": ["department"],
    "state_category": ["state_category"],
    "store_category": ["store_category"],
    "state_department": ["state_department"],
    "store_department": ["store_department"],
    "item": ["item"],
    "item_store": ["hierarchy_id"]
}

results = []

# Bottom-up aggregation
for level, group_columns in hierarchy_groups.items():

    if level == "total":

        aggregated = (
            bottom.groupby("day")[["actual", "prediction"]]
            .sum()
            .reset_index()
        )

        aggregated["hierarchy_id"] = "Walmart_Total"

    else:

        aggregated = (
            bottom.groupby(group_columns + ["day"])[
                ["actual", "prediction"]
            ]
            .sum()
            .reset_index()
        )

        aggregated["hierarchy_id"] = aggregated[
            group_columns[0]
        ]

    aggregated["hierarchy_level"] = level

    results.append(
        aggregated[
            [
                "hierarchy_level",
                "hierarchy_id",
                "day",
                "actual",
                "prediction"
            ]
        ]
    )

# Combine all levels
bottom_up = pd.concat(results, ignore_index=True)

# Sort output
bottom_up = bottom_up.sort_values(
    ["hierarchy_level", "hierarchy_id", "day"]
).reset_index(drop=True)

# Save reconciled forecasts
output_path = OUTPUT_DIR / "bottom_up_forecasts.parquet"

bottom_up.to_parquet(output_path, index=False)

print("\n" + "=" * 60)
print("BOTTOM-UP RECONCILIATION COMPLETED")
print("=" * 60)

print(f"\nOutput shape: {bottom_up.shape}")

print("\nHierarchy counts:")
print(
    bottom_up.groupby("hierarchy_level")[
        "hierarchy_id"
    ].nunique()
)

print(f"\nSaved to: {output_path}")
