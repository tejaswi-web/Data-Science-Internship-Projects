
import pandas as pd
import numpy as np
import duckdb
import os
import gc

from scipy.sparse import coo_matrix, diags

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

FORECAST_PATH = "outputs/mint_base_forecasts.parquet"
VARIANCE_PATH = "outputs/hierarchical_error_variances_fixed.parquet"
MAPPING_PATH = "outputs/hierarchy_mapping.parquet"

OUTPUT_PATH = "outputs/mint_reconciled_forecasts.parquet"

UPPER_COLUMNS = {
    "total": "total",
    "state": "state",
    "store": "store",
    "category": "category",
    "department": "department",
    "state_category": "state_category"
}

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("Loading forecast data...")

con = duckdb.connect()
con.execute("SET memory_limit='1GB'")
con.execute("SET threads=1")

forecasts = con.execute(f"""
    SELECT hierarchy_level, hierarchy_id, date, base_forecast
    FROM read_parquet('{FORECAST_PATH}')
""").fetchdf()

variances = con.execute(f"""
    SELECT hierarchy_level, hierarchy_id,
           horizon, error_variance
    FROM read_parquet('{VARIANCE_PATH}')
""").fetchdf()

con.close()

mapping = pd.read_parquet(MAPPING_PATH)

forecasts["date"] = pd.to_datetime(forecasts["date"])

print("Forecast records:", len(forecasts))
print("Variance records:", len(variances))
print("Mapping records:", len(mapping))

# --------------------------------------------------
# PREPARE BOTTOM-LEVEL SERIES
# --------------------------------------------------

print("\nPreparing hierarchy structure...")

# Do NOT drop duplicate item IDs:
# each item can belong to multiple stores.

mapping["item_store"] = (
    mapping["item_id"].astype(str)
    + "_"
    + mapping["store_id"].astype(str)
)

if mapping["item_store"].nunique() != len(mapping):
    raise ValueError("Duplicate item-store mapping detected.")

bottom_ids = sorted(mapping["item_store"].unique())

bottom_index = {
    node: i for i, node in enumerate(bottom_ids)
}

# Create all upper-level node identifiers
upper_nodes = []

for level, column in UPPER_COLUMNS.items():
    nodes = mapping[column].drop_duplicates().tolist()

    for node in nodes:
        upper_nodes.append((level, str(node)))

upper_nodes = sorted(set(upper_nodes))

upper_index = {
    node: i for i, node in enumerate(upper_nodes)
}

print("Bottom-level nodes:", len(bottom_ids))
print("Upper-level nodes:", len(upper_nodes))

# --------------------------------------------------
# BUILD SPARSE SUMMING MATRIX
# --------------------------------------------------

print("\nBuilding sparse summing matrix...")

row_indices = []
col_indices = []

for _, row in mapping.iterrows():

    bottom_col = bottom_index[row["item_store"]]

    for level, column in UPPER_COLUMNS.items():

        parent = (level, str(row[column]))
        upper_row = upper_index[parent]

        row_indices.append(upper_row)
        col_indices.append(bottom_col)

A = coo_matrix(
    (
        np.ones(len(row_indices), dtype=np.float64),
        (row_indices, col_indices)
    ),
    shape=(len(upper_nodes), len(bottom_ids))
).tocsr()

print("Sparse matrix shape:", A.shape)
print("Non-zero relationships:", A.nnz)

# --------------------------------------------------
# INDEX FORECASTS AND VARIANCES
# --------------------------------------------------

print("\nIndexing forecasts and variances...")

forecasts["horizon"] = (
    forecasts["date"] - pd.Timestamp("2016-03-27")
).dt.days

forecast_series = forecasts.set_index(
    ["date", "hierarchy_level", "hierarchy_id"]
)["base_forecast"]

variance_series = variances.set_index(
    ["horizon", "hierarchy_level", "hierarchy_id"]
)["error_variance"]

if not forecast_series.index.is_unique:
    raise ValueError("Duplicate forecast records detected.")

if not variance_series.index.is_unique:
    raise ValueError("Duplicate variance records detected.")

upper_multiindex = pd.MultiIndex.from_tuples(
    upper_nodes,
    names=["hierarchy_level", "hierarchy_id"]
)

bottom_multiindex = pd.MultiIndex.from_tuples(
    [("item_store", node) for node in bottom_ids],
    names=["hierarchy_level", "hierarchy_id"]
)

# --------------------------------------------------
# DIAGONAL MINT RECONCILIATION
# --------------------------------------------------

print("\nStarting optimized diagonal MinT reconciliation...")

forecast_dates = sorted(forecasts["date"].unique())

output_frames = []

for date in forecast_dates:

    horizon = (
        pd.Timestamp(date) - pd.Timestamp("2016-03-27")
    ).days

    print(f"Reconciling day {horizon}/28...")

    day_forecasts = forecast_series.xs(
        pd.Timestamp(date),
        level="date"
    )

    day_variances = variance_series.xs(
        horizon,
        level="horizon"
    )

    # Independent upper-level forecasts
    y_upper = day_forecasts.reindex(
        upper_multiindex
    ).to_numpy(dtype=np.float64)

    # Bottom-level forecasts
    y_bottom = day_forecasts.reindex(
        bottom_multiindex
    ).to_numpy(dtype=np.float64)

    # Corresponding error variances
    var_upper = day_variances.reindex(
        upper_multiindex
    ).to_numpy(dtype=np.float64)

    var_bottom = day_variances.reindex(
        bottom_multiindex
    ).to_numpy(dtype=np.float64)

    if any(np.isnan(x).any() for x in [
        y_upper, y_bottom, var_upper, var_bottom
    ]):
        raise ValueError(
            f"Missing forecast or variance on day {horizon}"
        )

    if np.any(var_upper <= 0) or np.any(var_bottom <= 0):
        raise ValueError("Non-positive error variance detected.")

    # Woodbury-based diagonal MinT:
    #
    # b = y_bottom + D_bottom A'
    #     (D_upper + A D_bottom A')^-1
    #     (y_upper - A y_bottom)

    middle = (
        np.diag(var_upper)
        + (
            A @ diags(var_bottom) @ A.T
        ).toarray()
    )

    residual = (
        y_upper - np.asarray(A @ y_bottom).ravel()
    )

    solution = np.linalg.solve(
        middle,
        residual
    )

    correction = (
        var_bottom
        * np.asarray(A.T @ solution).ravel()
    )

    reconciled_bottom = y_bottom + correction

    # Reconstruct all upper levels from reconciled bottom values.
    # This guarantees hierarchical coherence.
    reconciled_upper = np.asarray(
        A @ reconciled_bottom
    ).ravel()

    upper_output = pd.DataFrame({
        "hierarchy_level": [x[0] for x in upper_nodes],
        "hierarchy_id": [x[1] for x in upper_nodes],
        "date": date,
        "prediction": reconciled_upper
    })

    bottom_output = pd.DataFrame({
        "hierarchy_level": "item_store",
        "hierarchy_id": bottom_ids,
        "date": date,
        "prediction": reconciled_bottom
    })

    output_frames.extend([
        upper_output,
        bottom_output
    ])

    del middle, residual, solution, correction
    gc.collect()

# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

print("\nSaving reconciled forecasts...")

result = pd.concat(
    output_frames,
    ignore_index=True
)

result.to_parquet(
    OUTPUT_PATH,
    index=False
)

print("\nRECONCILIATION SUMMARY")

print(
    result.groupby("hierarchy_level").size()
)

print("\nTotal reconciled forecasts:", len(result))
print("Negative forecasts:", (result["prediction"] < 0).sum())
print("Saved to:", OUTPUT_PATH)

print("\nOptimized diagonal MinT completed!")

