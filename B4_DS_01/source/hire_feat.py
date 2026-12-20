
import duckdb
import os

# Connect to DuckDB
con = duckdb.connect()

# Limit resource usage for your laptop
con.execute("SET memory_limit='1GB'")
con.execute("SET threads=1")

# File paths
input_path = "models/aggregated_training_data.parquet"
output_path = "models/hierarchical_features.parquet"

# Check input file
if not os.path.exists(input_path):
    raise FileNotFoundError(f"Input file not found: {input_path}")

# Remove old output if it exists
if os.path.exists(output_path):
    os.remove(output_path)

print("Creating hierarchical lag and rolling features...")
print("Processing data. This may take some time...")

con.execute(f"""
    COPY (
        SELECT
            hierarchy_level,
            hierarchy_id,
            date,
            sales,

            LAG(sales, 1) OVER w AS lag_1,
            LAG(sales, 7) OVER w AS lag_7,
            LAG(sales, 14) OVER w AS lag_14,
            LAG(sales, 28) OVER w AS lag_28,

            AVG(sales) OVER (
                PARTITION BY hierarchy_level, hierarchy_id
                ORDER BY date
                ROWS BETWEEN 7 PRECEDING AND 1 PRECEDING
            ) AS rolling_mean_7,

            AVG(sales) OVER (
                PARTITION BY hierarchy_level, hierarchy_id
                ORDER BY date
                ROWS BETWEEN 14 PRECEDING AND 1 PRECEDING
            ) AS rolling_mean_14,

            AVG(sales) OVER (
                PARTITION BY hierarchy_level, hierarchy_id
                ORDER BY date
                ROWS BETWEEN 28 PRECEDING AND 1 PRECEDING
            ) AS rolling_mean_28

        FROM read_parquet('{input_path}')

        WINDOW w AS (
            PARTITION BY hierarchy_level, hierarchy_id
            ORDER BY date
        )
    )
    TO '{output_path}'
    (FORMAT PARQUET)
""")

print("\nHierarchical features created successfully!")

# Validate output
summary = con.execute(f"""
    SELECT
        COUNT(*) AS total_rows,
        COUNT(*) FILTER (WHERE lag_1 IS NULL) AS missing_lag_1,
        COUNT(*) FILTER (WHERE lag_7 IS NULL) AS missing_lag_7,
        COUNT(*) FILTER (WHERE lag_28 IS NULL) AS missing_lag_28
    FROM read_parquet('{output_path}')
""").fetchdf()

print("\nFEATURE SUMMARY")
print(summary.to_string(index=False))

print("\nOutput saved to:", output_path)

con.close()
