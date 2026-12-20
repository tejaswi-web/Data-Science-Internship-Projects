
import pandas as pd
import os
import gc

print("=" * 50)
print("PRICE FEATURE ENGINEERING")
print("=" * 50)

os.makedirs("data/processed", exist_ok=True)

print("\nLoading price dataset...")

prices = pd.read_csv("data/processed/prices_cleaned.csv")

# Sort prices by store, product and week
prices = prices.sort_values(
    ["store_id", "item_id", "wm_yr_wk"]
).reset_index(drop=True)

# Previous week's price
grouped = prices.groupby(
    ["store_id", "item_id"],
    sort=False
)["sell_price"]

prices["previous_price"] = grouped.shift(1)

# Difference between current and previous price
prices["price_change"] = (
    prices["sell_price"] - prices["previous_price"]
)

# Percentage price change
prices["price_change_pct"] = grouped.pct_change() * 100

# Identify whether the price changed
prices["price_changed"] = (
    prices["price_change"].fillna(0) != 0
).astype("int8")

# Save the features
output_file = "data/processed/price_features.csv"

prices.to_csv(output_file, index=False)

print("\nPrice features created successfully!")
print("Dataset shape:", prices.shape)
print("\nSample records:")
print(prices.head())

print("\nSaved:", output_file)

del prices
gc.collect()

print("=" * 50)
print("HOLIDAY AND EVENT FEATURE ENGINEERING")
print("=" * 50)

calendar = pd.read_csv("data/processed/calendar_features.csv")

calendar["date"] = pd.to_datetime(calendar["date"])

# Weekend indicator
calendar["is_weekend"] = (
    calendar["weekday"] >= 5
).astype("int8")

# Event indicators
calendar["has_event"] = (
    (calendar["event_name_1"] != "No Event") &
    (calendar["event_name_1"].notna())
).astype("int8") if "event_name_1" in calendar.columns else calendar["has_event"]

# Days remaining until the next event
event_mask = calendar["has_event"].eq(1)
event_dates = calendar.loc[event_mask, "date"]

calendar["days_to_next_event"] = (
    calendar["date"].apply(
        lambda date: (
            (event_dates[event_dates >= date].min() - date).days
            if not event_dates[event_dates >= date].empty
            else -1
        )
    )
)

# Save
output_file = "data/processed/calendar_event_features.csv"

calendar.to_csv(output_file, index=False)

print("\nHoliday and event features created successfully!")
print("Dataset shape:", calendar.shape)
print("\nSample records:")
print(calendar.head())

print("\nSaved:", output_file)
