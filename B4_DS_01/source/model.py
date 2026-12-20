
import duckdb
import os
import shutil

print("=" * 55)
print("MEMORY-SAFE LIGHTGBM DATA PREPARATION")
print("=" * 55)

source = "data/processed/forecasting_dataset.parquet"
output_dir = "data/processed"

temp_dir = os.path.join(output_dir, "duckdb_temp")
parts_dir = os.path.join(output_dir, "lgbm_parts")

# Clear only temporary files from previous attempts
for folder in [temp_dir, parts_dir]:
    if os.path.exists(folder):
        shutil.rmtree(folder)
    os.makedirs(folder, exist_ok=True)

con = duckdb.connect()

con.execute("SET memory_limit='2GB'")
con.execute("SET threads=1")
con.execute("SET preserve_insertion_order=false")
con.execute(f"SET temp_directory='{temp_dir}'")
con.execute("SET max_temp_directory_size='8GB'")

# Build one forecast origin at a time
def build_origin(origin, output_file):

    query = f"""
    COPY (
        SELECT
            f.item_id,
            f.dept_id,
            f.cat_id,
            f.store_id,
            f.state_id,

            t.day_num - f.day_num AS horizon,
            t.day_num AS target_day,

            f.sales AS sales_at_origin,

            f.lag_1,
            f.lag_7,
            f.lag_14,
            f.lag_28,

            f.rolling_mean_7,
            f.rolling_mean_14,
            f.rolling_mean_28,

            t.sell_price AS target_sell_price,
            t.previous_price AS target_previous_price,
            t.price_change AS target_price_change,
            t.price_change_pct AS target_price_change_pct,
            t.price_changed AS target_price_changed,

            t.month AS target_month,
            t.year AS target_year,
            t.day AS target_day_of_month,
            t.weekday AS target_weekday,
            t.week_of_year AS target_week_of_year,
            t.quarter AS target_quarter,
            t.is_weekend AS target_is_weekend,

            t.has_event AS target_has_event,
            t.has_event_2 AS target_has_event_2,

            t.snap_CA,
            t.snap_TX,
            t.snap_WI,

            t.days_to_next_event,

            t.sales AS target_sales

        FROM (
            SELECT *,
                CAST(SUBSTRING(d, 3) AS INTEGER) AS day_num
            FROM read_parquet('{source}')
        ) f

        INNER JOIN (
            SELECT *,
                CAST(SUBSTRING(d, 3) AS INTEGER) AS day_num
            FROM read_parquet('{source}')
        ) t

        ON f.id = t.id
        AND t.day_num BETWEEN {origin + 1} AND {origin + 28}

        WHERE f.day_num = {origin}

    )
    TO '{output_file}'
    (FORMAT PARQUET, COMPRESSION ZSTD)
    """

    con.execute(query)


# --------------------------------
# TRAINING DATA: 14 origins
# --------------------------------

print("\nPreparing training data...")

origins = list(range(1760, 1852, 7))

for origin in origins:
    part_file = os.path.join(
        parts_dir, f"train_{origin}.parquet"
    )
    build_origin(origin, part_file)

train_output = os.path.join(
    output_dir, "lightgbm_train.parquet"
)

if os.path.exists(train_output):
    os.remove(train_output)

con.execute(f"""
    COPY (
        SELECT *
        FROM read_parquet('{parts_dir}/train_*.parquet')
    )
    TO '{train_output}'
    (FORMAT PARQUET, COMPRESSION ZSTD)
""")

# --------------------------------
# VALIDATION: fixed origin d_1885
# --------------------------------

print("Preparing validation data...")

validation_part = os.path.join(
    parts_dir, "validation.parquet"
)

build_origin(1885, validation_part)

validation_output = os.path.join(
    output_dir, "lightgbm_validation.parquet"
)

if os.path.exists(validation_output):
    os.remove(validation_output)

con.execute(f"""
    COPY (
        SELECT *
        FROM read_parquet('{validation_part}')
    )
    TO '{validation_output}'
    (FORMAT PARQUET, COMPRESSION ZSTD)
""")

# --------------------------------
# VERIFY
# --------------------------------

for name in ["lightgbm_train", "lightgbm_validation"]:

    path = os.path.join(output_dir, name + ".parquet")

    result = con.execute(f"""
        SELECT
            COUNT(*) AS total_rows,
            COUNT(DISTINCT item_id) AS products,
            COUNT(DISTINCT store_id) AS stores,
            MIN(horizon) AS min_horizon,
            MAX(horizon) AS max_horizon,
            MIN(target_day) AS first_target_day,
            MAX(target_day) AS last_target_day
        FROM read_parquet('{path}')
    """).fetchdf()

    print(f"\n{name.upper()}")
    print(result)

    size = os.path.getsize(path) / (1024 ** 3)
    print("File size (GB):", round(size, 3))

con.close()

# Remove intermediate files after successful preparation
shutil.rmtree(parts_dir)

print("\nBoth datasets prepared successfully!")
