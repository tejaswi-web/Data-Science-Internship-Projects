import duckdb

con = duckdb.connect()

con.execute("SET memory_limit='1GB'")
con.execute("SET threads=1")

input_path = "outputs/historical_errors/*.parquet"
output_path = "outputs/bottom_level_error_variances.parquet"

print("Calculating forecast error variances...")

con.execute(f"""
    COPY (
        SELECT
            item_id,
            store_id,
            horizon,
            VAR_SAMP(error) AS error_variance,
            STDDEV_SAMP(error) AS error_std
        FROM read_parquet('{input_path}')
        GROUP BY item_id, store_id, horizon
    )
    TO '{output_path}'
    (FORMAT PARQUET)
""")

result = con.execute(f"""
    SELECT
        COUNT(*) AS total_rows,
        COUNT(DISTINCT item_id || '_' || store_id) AS series_count,
        COUNT(DISTINCT horizon) AS horizons,
        COUNT(*) FILTER (WHERE error_variance IS NULL) AS missing_variances,
        AVG(error_variance) AS average_variance,
        MIN(error_variance) AS minimum_variance,
        MAX(error_variance) AS maximum_variance
    FROM read_parquet('{output_path}')
""").fetchdf()

print("\nERROR VARIANCE SUMMARY")
print(result.to_string(index=False))
print(f"\nSaved to: {output_path}")

con.close()