
import pyarrow.parquet as pq

files = {
    "Forecasting Dataset": "models/forecasting_dataset.parquet",
    "Hierarchical Forecasts": "models/hierarchical_forecasts.parquet",
}

for name, path in files.items():
    print("\n" + "=" * 50)
    print(name)
    print("=" * 50)

    pf = pq.ParquetFile(path)

    print("Rows:", pf.metadata.num_rows)
    print("Columns:", pf.schema.names)

    print("\nSample (only 3 rows):")

    table = pf.read_row_group(0).slice(0, 3)
    print(table.to_pandas().to_string(index=False))

    del pf, table
