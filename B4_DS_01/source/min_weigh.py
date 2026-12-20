
import pandas as pd
import numpy as np

input_path = "outputs/hierarchical_error_variances_fixed.parquet"
output_path = "outputs/mint_weights.parquet"

print("Preparing diagonal MinT reconciliation weights...")

df = pd.read_parquet(input_path)

print("Input rows:", len(df))

# Use the actual variance column
df["error_variance"] = pd.to_numeric(
    df["error_variance"], errors="coerce"
)

# Remove invalid variance values
df = df[
    df["error_variance"].notna() &
    (df["error_variance"] > 0)
].copy()

# Calculate inverse variance weights
df["mint_weight"] = 1.0 / df["error_variance"]

# Normalize weights within hierarchy level and horizon
df["mint_weight"] = (
    df["mint_weight"] /
    df.groupby(
        ["hierarchy_level", "horizon"]
    )["mint_weight"].transform("sum")
)

df.to_parquet(output_path, index=False)

print("\nWEIGHT SUMMARY")

print(
    df.groupby("hierarchy_level")["mint_weight"]
    .agg(["count", "min", "max", "sum"])
    .to_string()
)

print("\nTotal weight records:", len(df))
print("Saved to:", output_path)
