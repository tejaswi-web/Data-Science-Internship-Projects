import duckdb

con = duckdb.connect()

con.execute("SET memory_limit='1GB'")
con.execute("SET threads=1")

input_path = "models/forecasting_dataset.parquet"
output_path = "models/aggregated_training_data.parquet"

print("Preparing aggregated training data...")

con.execute(f"""
    CREATE TEMP VIEW base_data AS
    SELECT
        date,
        item_id,
        store_id,
        dept_id,
        cat_id,
        state_id,
        sales
    FROM read_parquet('{input_path}')
""")

levels = [
    ("total", "'Walmart_Total'"),
    ("state", "state_id"),
    ("store", "store_id"),
    ("category", "cat_id"),
    ("department", "dept_id"),
    ("state_category", "state_id || '_' || cat_id"),
    ("store_category", "store_id || '_' || cat_id"),
    ("state_department", "state_id || '_' || dept_id"),
    ("store_department", "store_id || '_' || dept_id"),
    ("item", "item_id"),
    ("item_store", "item_id || '_' || store_id")
]

for level, grouping in levels:
    print(f"Aggregating {level}...")

    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE level_data AS
        SELECT
            '{level}' AS hierarchy_level,
            CAST({grouping} AS VARCHAR) AS hierarchy_id,
            date,
            SUM(sales) AS sales
        FROM base_data
        GROUP BY date, hierarchy_id
    """)

    if level == "total":
        con.execute(f"""
            COPY level_data TO '{output_path}'
            (FORMAT PARQUET)
        """)
    else:
        con.execute(f"""
            COPY (
                SELECT * FROM read_parquet('{output_path}')
                UNION ALL
                SELECT * FROM level_data
            )
            TO 'models/aggregated_training_temp.parquet'
            (FORMAT PARQUET)
        """)

        import os
        os.replace(
            "models/aggregated_training_temp.parquet",
            output_path
        )

summary = con.execute(f"""
    SELECT
        hierarchy_level,
        COUNT(*) AS records,
        COUNT(DISTINCT hierarchy_id) AS nodes
    FROM read_parquet('{output_path}')
    GROUP BY hierarchy_level
    ORDER BY hierarchy_level
""").fetchdf()

print("\nAGGREGATED TRAINING DATA SUMMARY")
print(summary.to_string(index=False))

con.close()