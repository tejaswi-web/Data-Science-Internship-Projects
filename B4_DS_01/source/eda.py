
# ==========================================
# STEP 6: EXPLORATORY DATA ANALYSIS
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
print("========== EDA STARTED ==========")

# Load cleaned sales data
sales = pd.read_csv("data/processed/sales_cleaned.csv")

# Identify daily sales columns
daily_columns = [
    col for col in sales.columns
    if col.startswith("d_")
]

print("\nDataset Shape:", sales.shape)
print("Total Products:", sales["item_id"].nunique())
print("Total Stores:", sales["store_id"].nunique())
print("Total Categories:", sales["cat_id"].nunique())
print("Total Days:", len(daily_columns))

# Calculate total sales for each product
sales["total_sales"] = sales[daily_columns].sum(axis=1)

# Display overall sales statistics
print("\n========== SALES STATISTICS ==========")

print(sales["total_sales"].describe())

# Total sales by category
print("\n========== SALES BY CATEGORY ==========")

category_sales = sales.groupby("cat_id")["total_sales"].sum()

print(category_sales)

# Total sales by store
print("\n========== SALES BY STORE ==========")

store_sales = sales.groupby("store_id")["total_sales"].sum()

print(store_sales)

print("\n========== EDA STEP 6.1 COMPLETED ==========")


# ==========================================
# STEP 6.2: SALES VISUALIZATIONS
# ==========================================

os.makedirs("reports/figures", exist_ok=True)

# 1. Sales by Category
plt.figure(figsize=(9, 5))

sns.barplot(
    x=category_sales.index,
    y=category_sales.values
)

plt.title("Total Sales by Category")
plt.xlabel("Category")
plt.ylabel("Total Units Sold")
plt.tight_layout()

plt.savefig("reports/figures/sales_by_category.png")
plt.show()


# 2. Sales by Store
plt.figure(figsize=(12, 5))

sns.barplot(
    x=store_sales.index,
    y=store_sales.values
)

plt.title("Total Sales by Store")
plt.xlabel("Store")
plt.ylabel("Total Units Sold")
plt.tight_layout()

plt.savefig("reports/figures/sales_by_store.png")
plt.show()


# 3. Distribution of Product Sales
plt.figure(figsize=(9, 5))

sns.histplot(
    sales["total_sales"],
    bins=50,
    kde=True
)

plt.title("Distribution of Product Sales")
plt.xlabel("Total Sales")
plt.ylabel("Number of Products")
plt.tight_layout()

plt.savefig("reports/figures/product_sales_distribution.png")
plt.show()

print("\nAll EDA visualizations saved successfully!")

# ==========================================
# STEP 6.3: DAILY AND MONTHLY SALES TRENDS
# ==========================================

print("\n========== SALES TREND ANALYSIS ==========")

# Load calendar dataset
calendar = pd.read_csv("data/processed/calendar_cleaned.csv")

calendar["date"] = pd.to_datetime(calendar["date"])

# Calculate total sales across all products for each day
daily_sales = sales[daily_columns].sum(axis=0)

# Create daily sales DataFrame
daily_trend = pd.DataFrame({
    "d": daily_sales.index,
    "total_sales": daily_sales.values
})

# Connect sales with calendar dates
daily_trend = daily_trend.merge(
    calendar[["d", "date", "weekday", "month", "year"]],
    on="d",
    how="left"
)

# Sort by date
daily_trend = daily_trend.sort_values("date")

# Display daily sales information
print("\nFirst 10 days of sales:")
print(daily_trend.head(10))

print("\nHighest sales day:")
print(daily_trend.loc[daily_trend["total_sales"].idxmax()])

print("\nLowest sales day:")
print(daily_trend.loc[daily_trend["total_sales"].idxmin()])


# ==========================================
# MONTHLY SALES ANALYSIS
# ==========================================

monthly_sales = (
    daily_trend.groupby(["year", "month"])["total_sales"]
    .sum()
    .reset_index()
)

print("\nMonthly sales summary:")
print(monthly_sales.head(12))


# ==========================================
# VISUALIZATION 1: DAILY SALES TREND
# ==========================================

plt.figure(figsize=(14, 5))

plt.plot(
    daily_trend["date"],
    daily_trend["total_sales"]
)

plt.title("Daily Walmart Sales Trend")
plt.xlabel("Date")
plt.ylabel("Total Units Sold")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig("reports/figures/daily_sales_trend.png")
plt.show()


# ==========================================
# VISUALIZATION 2: MONTHLY SALES TREND
# ==========================================

monthly_sales["period"] = pd.to_datetime(
    monthly_sales[["year", "month"]].assign(day=1)
)

plt.figure(figsize=(14, 5))

plt.plot(
    monthly_sales["period"],
    monthly_sales["total_sales"],
    marker="o"
)

plt.title("Monthly Walmart Sales Trend")
plt.xlabel("Month")
plt.ylabel("Total Units Sold")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig("reports/figures/monthly_sales_trend.png")
plt.show()

print("\nDaily and monthly sales analysis completed!")

# ==========================================
# STEP 6.4: WEEKDAY AND HOLIDAY ANALYSIS
# ==========================================

print("\n========== WEEKDAY AND HOLIDAY ANALYSIS ==========")

# Add event and SNAP information to daily sales
daily_trend = daily_trend.merge(
    calendar[
        ["d", "event_name_1", "event_type_1",
         "snap_CA", "snap_TX", "snap_WI"]
    ],
    on="d",
    how="left"
)

# 1. Average sales by weekday
weekday_sales = (
    daily_trend.groupby("weekday")["total_sales"]
    .mean()
)

weekday_order = [
    "Monday", "Tuesday", "Wednesday",
    "Thursday", "Friday", "Saturday", "Sunday"
]

weekday_sales = weekday_sales.reindex(weekday_order)

print("\nAverage sales by weekday:")
print(weekday_sales)


# 2. Sales on event days vs normal days
daily_trend["day_type"] = np.where(
    daily_trend["event_name_1"] == "No Event",
    "Normal Day",
    "Event Day"
)

event_sales = (
    daily_trend.groupby("day_type")["total_sales"]
    .mean()
)

print("\nAverage sales on normal and event days:")
print(event_sales)


# 3. SNAP day analysis
for state in ["CA", "TX", "WI"]:
    snap_column = f"snap_{state}"

    snap_sales = daily_trend.groupby(
        snap_column
    )["total_sales"].mean()

    print(f"\nAverage sales by {state} SNAP indicator:")
    print(snap_sales)


# ==========================================
# VISUALIZATION 1: WEEKDAY SALES
# ==========================================

plt.figure(figsize=(10, 5))

sns.barplot(
    x=weekday_sales.index,
    y=weekday_sales.values
)

plt.title("Average Sales by Weekday")
plt.xlabel("Weekday")
plt.ylabel("Average Daily Units Sold")
plt.xticks(rotation=30)
plt.tight_layout()

plt.savefig("reports/figures/weekday_sales.png")
plt.show()


# ==========================================
# VISUALIZATION 2: EVENT VS NORMAL DAYS
# ==========================================

plt.figure(figsize=(8, 5))

sns.barplot(
    x=event_sales.index,
    y=event_sales.values
)

plt.title("Average Sales: Event Days vs Normal Days")
plt.xlabel("Day Type")
plt.ylabel("Average Daily Units Sold")
plt.tight_layout()

plt.savefig("reports/figures/event_sales.png")
plt.show()

print("\nWeekday and holiday analysis completed!")

# ==========================================
# STEP 6.5: CATEGORY AND STORE ANALYSIS
# ==========================================

print("\n========== CATEGORY AND STORE ANALYSIS ==========")

# 1. Total sales by category
category_daily_sales = (
    sales.groupby("cat_id")[daily_columns]
    .sum()
)

print("\nTotal sales by category:")
print(category_daily_sales.sum(axis=1))


# 2. Average daily sales by category
category_average = category_daily_sales.mean(axis=1)

print("\nAverage daily sales by category:")
print(category_average)


# 3. Total sales by state
state_sales = sales.groupby("state_id")[
    "total_sales"
].sum().sort_values(ascending=False)

print("\nTotal sales by state:")
print(state_sales)


# 4. Total sales by store
store_sales = sales.groupby("store_id")[
    "total_sales"
].sum().sort_values(ascending=False)

print("\nTotal sales by store:")
print(store_sales)


# 5. Top 10 best-selling products
top_products = sales.nlargest(
    10, "total_sales"
)[["item_id", "cat_id", "store_id", "total_sales"]]

print("\nTop 10 best-selling products:")
print(top_products)


# ==========================================
# VISUALIZATION 1: CATEGORY SALES
# ==========================================

plt.figure(figsize=(9, 5))

category_average.sort_values(ascending=False).plot(
    kind="bar"
)

plt.title("Average Daily Sales by Category")
plt.xlabel("Product Category")
plt.ylabel("Average Daily Units Sold")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig("reports/figures/category_demand.png")
plt.show()


# ==========================================
# VISUALIZATION 2: STATE SALES
# ==========================================

plt.figure(figsize=(8, 5))

state_sales.plot(kind="bar")

plt.title("Total Sales by State")
plt.xlabel("State")
plt.ylabel("Total Units Sold")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig("reports/figures/state_demand.png")
plt.show()


# ==========================================
# VISUALIZATION 3: TOP 10 PRODUCTS
# ==========================================

plt.figure(figsize=(12, 6))

sns.barplot(
    data=top_products,
    x="total_sales",
    y="item_id"
)

plt.title("Top 10 Best-Selling Products")
plt.xlabel("Total Units Sold")
plt.ylabel("Product ID")
plt.tight_layout()

plt.savefig("reports/figures/top_10_products.png")
plt.show()

print("\nCategory and store analysis completed!")

# ==========================================
# STEP 6.6: PRICE ANALYSIS
# ==========================================

print("\n========== PRICE ANALYSIS ==========")

# Load cleaned price dataset
prices = pd.read_csv("data/processed/prices_cleaned.csv")

# 1. General price statistics
print("\nPrice statistics:")
print(prices["sell_price"].describe())

# 2. Average price by store
store_price = (
    prices.groupby("store_id")["sell_price"]
    .mean()
    .sort_values(ascending=False)
)

print("\nAverage selling price by store:")
print(store_price)

# 3. Average price by product
product_price = (
    prices.groupby("item_id")["sell_price"]
    .mean()
    .sort_values(ascending=False)
)

print("\nTop 10 products by average price:")
print(product_price.head(10))

# 4. Weekly average price
weekly_price = (
    prices.groupby("wm_yr_wk")["sell_price"]
    .mean()
    .reset_index()
)

print("\nWeekly average price:")
print(weekly_price.head(10))


# ==========================================
# VISUALIZATION 1: PRICE DISTRIBUTION
# ==========================================

plt.figure(figsize=(10, 5))

sns.histplot(
    prices["sell_price"],
    bins=50,
    kde=True
)

plt.title("Distribution of Product Selling Prices")
plt.xlabel("Selling Price")
plt.ylabel("Number of Records")
plt.tight_layout()

plt.savefig("reports/figures/price_distribution.png")
plt.show()


# ==========================================
# VISUALIZATION 2: AVERAGE PRICE BY STORE
# ==========================================

plt.figure(figsize=(10, 5))

store_price.plot(kind="bar")

plt.title("Average Selling Price by Store")
plt.xlabel("Store")
plt.ylabel("Average Selling Price")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig("reports/figures/average_price_by_store.png")
plt.show()


# ==========================================
# VISUALIZATION 3: WEEKLY PRICE TREND
# ==========================================

plt.figure(figsize=(14, 5))

plt.plot(
    weekly_price["wm_yr_wk"],
    weekly_price["sell_price"]
)

plt.title("Average Weekly Selling Price Trend")
plt.xlabel("Walmart Year-Week")
plt.ylabel("Average Selling Price")
plt.tight_layout()

plt.savefig("reports/figures/weekly_price_trend.png")
plt.show()

print("\nPrice analysis completed!")

# ==========================================
# STEP 6.7: SALES VARIABILITY ANALYSIS
# ==========================================

print("\n========== SALES VARIABILITY ANALYSIS ==========")

# Select daily sales data
daily_data = sales[daily_columns]

# Calculate zero-sales days for each product-store record
zero_days = (daily_data == 0).sum(axis=1)

# Calculate non-zero sales days
nonzero_days = (daily_data > 0).sum(axis=1)

# Calculate average daily sales
average_sales = daily_data.mean(axis=1)

# Calculate standard deviation
sales_std = daily_data.std(axis=1)

# Calculate coefficient of variation
cv = sales_std / average_sales.replace(0, np.nan)

# Create demand analysis DataFrame
demand_analysis = sales[
    ["item_id", "cat_id", "store_id"]
].copy()

demand_analysis["zero_days"] = zero_days
demand_analysis["nonzero_days"] = nonzero_days

demand_analysis["zero_sales_percentage"] = (
    zero_days / len(daily_columns) * 100
)

demand_analysis["average_sales"] = average_sales
demand_analysis["sales_std"] = sales_std
demand_analysis["coefficient_of_variation"] = cv

# 1. Products with highest zero-sales days
print("\nTop 10 records with most zero-sales days:")

print(
    demand_analysis.nlargest(
        10, "zero_days"
    )[
        ["item_id", "store_id", "zero_days",
         "zero_sales_percentage"]
    ]
)

# 2. Products with lowest zero-sales days
print("\nTop 10 records with least zero-sales days:")

print(
    demand_analysis.nsmallest(
        10, "zero_days"
    )[
        ["item_id", "store_id", "zero_days",
         "zero_sales_percentage"]
    ]
)

# 3. Demand variability
print("\nDemand variability statistics:")

print(
    demand_analysis[
        ["average_sales", "sales_std",
         "coefficient_of_variation"]
    ].describe()
)

# 4. Overall zero-sales percentage
overall_zero_percentage = (
    (daily_data == 0).sum().sum()
    / daily_data.size * 100
)

print("\nOverall zero-sales percentage:")
print(f"{overall_zero_percentage:.2f}%")


# ==========================================
# VISUALIZATION 1: ZERO SALES DISTRIBUTION
# ==========================================

plt.figure(figsize=(10, 5))

sns.histplot(
    demand_analysis["zero_sales_percentage"],
    bins=40,
    kde=True
)

plt.title("Distribution of Zero-Sales Days")
plt.xlabel("Zero-Sales Days (%)")
plt.ylabel("Number of Product-Store Records")
plt.tight_layout()

plt.savefig("reports/figures/zero_sales_distribution.png")
plt.show()


# ==========================================
# VISUALIZATION 2: DEMAND VARIABILITY
# ==========================================

plt.figure(figsize=(10, 5))

sns.histplot(
    demand_analysis["coefficient_of_variation"].dropna(),
    bins=40
)

plt.title("Distribution of Demand Variability")
plt.xlabel("Coefficient of Variation")
plt.ylabel("Number of Product-Store Records")
plt.tight_layout()

plt.savefig("reports/figures/demand_variability.png")
plt.show()

print("\nSales variability analysis completed!")

# ==========================================
# STEP 6.8: SALES, PRICE AND EVENT ANALYSIS
# ==========================================

print("\n========== SALES, PRICE AND EVENT ANALYSIS ==========")

# Load calendar data
calendar = pd.read_csv("data/processed/calendar_cleaned.csv")

# 1. Calculate daily sales for each store
store_daily_wide = (
    sales.groupby("store_id")[daily_columns]
    .sum()
    .reset_index()
)

# Convert daily sales into long format
store_daily = store_daily_wide.melt(
    id_vars="store_id",
    var_name="d",
    value_name="total_sales"
)

# 2. Merge sales with calendar information
store_daily = store_daily.merge(
    calendar[
        ["d", "wm_yr_wk", "event_name_1"]
    ],
    on="d",
    how="left"
)

# 3. Calculate weekly sales for each store
weekly_store_sales = (
    store_daily.groupby(["store_id", "wm_yr_wk"])
    .agg(
        weekly_sales=("total_sales", "sum"),
        event_days=("event_name_1",
                    lambda x: (x != "No Event").sum())
    )
    .reset_index()
)

# 4. Calculate average weekly price for each store
weekly_store_prices = (
    prices.groupby(["store_id", "wm_yr_wk"])["sell_price"]
    .mean()
    .reset_index(name="average_price")
)

# 5. Combine weekly sales and prices
sales_price_analysis = weekly_store_sales.merge(
    weekly_store_prices,
    on=["store_id", "wm_yr_wk"],
    how="inner"
)

print("\nCombined sales and price data:")
print(sales_price_analysis.head())

print("\nCombined dataset shape:")
print(sales_price_analysis.shape)

# 6. Calculate correlation
correlation = sales_price_analysis[
    ["weekly_sales", "average_price", "event_days"]
].corr()

print("\nCorrelation matrix:")
print(correlation)


# ==========================================
# VISUALIZATION 1: SALES VS PRICE
# ==========================================

plt.figure(figsize=(9, 5))

sns.scatterplot(
    data=sales_price_analysis,
    x="average_price",
    y="weekly_sales",
    alpha=0.5
)

plt.title("Weekly Sales vs Average Selling Price")
plt.xlabel("Average Selling Price")
plt.ylabel("Weekly Sales")
plt.tight_layout()

plt.savefig("reports/figures/sales_vs_price.png")
plt.show()


# ==========================================
# VISUALIZATION 2: CORRELATION HEATMAP
# ==========================================

plt.figure(figsize=(8, 5))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Sales, Price and Event Correlation")
plt.tight_layout()

plt.savefig("reports/figures/sales_price_correlation.png")
plt.show()

print("\nSales, price and event analysis completed!")
# STEP 6.9: FINAL EDA SUMMARY

print("\n========== FINAL EDA SUMMARY ==========")

# 1. Dataset overview
print("\n1. DATASET OVERVIEW")
print("Total products:", sales["item_id"].nunique())
print("Total stores:", sales["store_id"].nunique())
print("Total categories:", sales["cat_id"].nunique())
print("Total historical days:", len(daily_columns))

# 2. Category performance
print("\n2. CATEGORY PERFORMANCE")
print(
    sales.groupby("cat_id")["total_sales"]
    .sum()
    .sort_values(ascending=False)
)

# 3. State performance
print("\n3. STATE PERFORMANCE")
print(
    sales.groupby("state_id")["total_sales"]
    .sum()
    .sort_values(ascending=False)
)

# 4. Store performance
print("\n4. TOP 5 STORES")
print(
    sales.groupby("store_id")["total_sales"]
    .sum()
    .sort_values(ascending=False)
    .head(5)
)

# 5. Demand variability
print("\n5. DEMAND VARIABILITY")
print("Average zero-sales percentage:",
      round(demand_analysis["zero_sales_percentage"].mean(), 2), "%")

print("Average coefficient of variation:",
      round(demand_analysis["coefficient_of_variation"].mean(), 2))

# 6. Price overview
print("\n6. PRICE OVERVIEW")
print(prices["sell_price"].describe())

print("\n========== EDA COMPLETED ==========")