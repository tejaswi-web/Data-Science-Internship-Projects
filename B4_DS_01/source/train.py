
import duckdb
import os

con = duckdb.connect()

con.execute("SET memory_limit='1GB'")
con.execute("SET threads=1")

input_path = "models/hierarchical_features.parquet"
output_path = "models/upper_level_training_data.parquet"

if not os.path.exists(input_path):
    raise FileNotFoundError(input_path)

if os.path.exists(output_path):
    os.remove(output_path)

print("Preparing upper-level training data...")

con.execute(f"""
    COPY (
        SELECT *
        FROM read_parquet('{input_path}')
        WHERE hierarchy_level IN (
            'total',
            'state',
            'store',
            'category',
            'department',
            'state_category'
        )
    )
    TO '{output_path}'
    (FORMAT PARQUET)
""")

summary = con.execute(f"""
    SELECT
        hierarchy_level,
        COUNT(*) AS total_records,
        COUNT(DISTINCT hierarchy_id) AS unique_nodes
    FROM read_parquet('{output_path}')
    GROUP BY hierarchy_level
    ORDER BY hierarchy_level
""").fetchdf()

print("\nUPPER-LEVEL TRAINING DATA SUMMARY")
print(summary.to_string(index=False))

total = con.execute(f"""
    SELECT COUNT(*)
    FROM read_parquet('{output_path}')
""").fetchone()[0]

print("\nTotal records:", total)
print("Saved to:", output_path)

con.close()
