
import os
import gc
import numpy as np
import pandas as pd


FORECAST_PATH = "outputs/mint_reconciled_forecasts.parquet"
VARIANCE_PATH = "outputs/hierarchical_error_variances_fixed.parquet"
MAPPING_PATH = "outputs/hierarchy_mapping.parquet"
PRICE_PATH = "data/prices_cleaned.csv"
CAPACITY_PATH = "data/store_capacity.csv"

OUTPUT_PATH = "outputs/demandpulse_inventory_recommendations.csv"
METRICS_PATH = "outputs/demandpulse_inventory_metrics.csv"
SIMULATION_PATH = "outputs/demandpulse_simulation_metrics.csv"

# Procurement and inventory assumptions
PROCUREMENT_COST_RATIO = 0.70
STORE_BUDGET_FACTOR = 0.85
HOLDING_COST_RATIO = 0.05

# Service level
SERVICE_LEVEL = 0.95
SERVICE_LEVEL_Z = 1.645

# Supplier lead-time uncertainty assumptions
AVERAGE_LEAD_TIME_DAYS = 7.0
LEAD_TIME_STD_DAYS = 2.0
LEAD_TIME_DAYS = int(AVERAGE_LEAD_TIME_DAYS)

# Planning period
PLANNING_HORIZON = 28
ANNUALIZATION_DAYS = 365

# Inventory assumptions
OPENING_INVENTORY = 0
ORDERING_COST = 5.00
SHORTAGE_PENALTY_RATIO = 2.50

# Storage assumptions
AVAILABLE_CAPACITY_FACTOR = 0.90
SPACE_PER_UNIT = 1.0

os.makedirs("outputs", exist_ok=True)

print("=" * 65)
print("DEMANDPULSE INVENTORY OPTIMIZATION")
print("LEAD-TIME UNCERTAINTY + STORAGE CAPACITY")
print("=" * 65)



def allocate_orders(group, target_orders, physical_capacity):
    """
    Allocate orders subject to:
    1. Store purchasing budget.
    2. Available physical storage capacity.
    3. Product-level upper-demand limits.

    Uses proportional allocation followed by fractional
    remainder allocation.
    """

    group = group.copy()

    target_orders = (
        pd.Series(target_orders, index=group.index)
        .fillna(0)
        .clip(lower=0)
    )

    target_orders = np.minimum(
        np.ceil(target_orders),
        group["upper_demand"]
    ).astype(int)

    # Purchasing budget
    full_budget = (
        group["upper_demand"] * group["unit_cost"]
    ).sum()

    budget = full_budget * STORE_BUDGET_FACTOR

    # Available physical capacity
    capacity = (
        float(physical_capacity)
        * AVAILABLE_CAPACITY_FACTOR
    )

    # Total requested procurement cost and storage
    target_cost = (
        target_orders * group["unit_cost"]
    ).sum()

    target_space = (
        target_orders * group["space_per_unit"]
    ).sum()

    # Budget restriction
    budget_scale = (
        min(1.0, budget / target_cost)
        if target_cost > 0 else 1.0
    )

    # Storage restriction
    capacity_scale = (
        min(1.0, capacity / target_space)
        if target_space > 0 else 1.0
    )

    scale = min(budget_scale, capacity_scale)

    ideal_orders = target_orders * scale

    allocated = np.floor(ideal_orders).astype(int)

    allocated = np.minimum(
        allocated,
        group["upper_demand"].astype(int)
    )

    remaining_budget = (
        budget - (allocated * group["unit_cost"]).sum()
    )

    remaining_capacity = (
        capacity
        - (allocated * group["space_per_unit"]).sum()
    )

    fractions = ideal_orders - np.floor(ideal_orders)

    priority = fractions.sort_values(
        ascending=False
    ).index

    # Allocate remaining units where both constraints allow
    for idx in priority:

        if remaining_capacity <= 0:
            break

        if allocated.loc[idx] >= target_orders.loc[idx]:
            continue

        unit_cost = float(group.loc[idx, "unit_cost"])
        unit_space = float(group.loc[idx, "space_per_unit"])

        if (
            unit_cost <= remaining_budget
            and unit_space <= remaining_capacity
        ):

            allocated.loc[idx] += 1

            remaining_budget -= unit_cost
            remaining_capacity -= unit_space

    return allocated, budget, capacity


# ==========================================================
# 3. LOAD RECONCILED ITEM-STORE FORECASTS
# ==========================================================

print("\n[1/10] Loading reconciled forecasts...")

forecast = pd.read_parquet(FORECAST_PATH)

forecast = forecast[
    forecast["hierarchy_level"] == "item_store"
].copy()

forecast["date"] = pd.to_datetime(forecast["date"])

forecast = forecast.sort_values(
    ["hierarchy_id", "date"]
)

forecast_summary = (
    forecast.groupby("hierarchy_id")
    .agg(
        forecast_demand=("prediction", "sum"),

        lead_time_demand=(
            "prediction",
            lambda x: x.iloc[:LEAD_TIME_DAYS].sum()
        ),

        average_daily_demand=("prediction", "mean")
    )
    .reset_index()
)

del forecast
gc.collect()


# ==========================================================
# 4. LOAD FORECAST UNCERTAINTY
# ==========================================================

print("\n[2/10] Loading forecast uncertainty...")

variance = pd.read_parquet(VARIANCE_PATH)

variance = variance[
    variance["hierarchy_level"] == "item_store"
].copy()

variance = variance.sort_values(
    ["hierarchy_id", "horizon"]
)

variance_summary = (
    variance.groupby("hierarchy_id")
    .agg(
        total_variance=("error_variance", "sum"),

        lead_time_variance=(
            "error_variance",
            lambda x: x.iloc[:LEAD_TIME_DAYS].sum()
        )
    )
    .reset_index()
)

del variance
gc.collect()

data = forecast_summary.merge(
    variance_summary,
    on="hierarchy_id",
    how="left",
    validate="one_to_one"
)

if data["total_variance"].isna().any():
    raise ValueError("Missing item-store forecast variances.")

if data["lead_time_variance"].isna().any():
    raise ValueError("Missing lead-time forecast variances.")


# ==========================================================
# 5. LOAD PRODUCT HIERARCHY
# ==========================================================

print("\n[3/10] Loading product hierarchy...")

mapping = pd.read_parquet(MAPPING_PATH)

mapping["hierarchy_id"] = (
    mapping["item_id"].astype(str)
    + "_"
    + mapping["store_id"].astype(str)
)

data = data.merge(
    mapping[
        [
            "hierarchy_id",
            "item_id",
            "dept_id",
            "cat_id",
            "store_id",
            "state_id"
        ]
    ],
    on="hierarchy_id",
    how="left",
    validate="one_to_one"
)

if data["item_id"].isna().any():
    raise ValueError("Some forecast nodes have no metadata.")


# ==========================================================
# 6. LOAD PRODUCT SELLING PRICES
# ==========================================================

print("\n[4/10] Loading product prices...")

prices = pd.read_csv(
    PRICE_PATH,
    usecols=[
        "item_id",
        "store_id",
        "wm_yr_wk",
        "sell_price"
    ]
)

prices = prices.dropna(subset=["sell_price"])

prices = prices.sort_values(
    "wm_yr_wk",
    ascending=False
)

prices = prices.drop_duplicates(
    ["item_id", "store_id"],
    keep="first"
)

data = data.merge(
    prices[
        ["item_id", "store_id", "sell_price"]
    ],
    on=["item_id", "store_id"],
    how="left",
    validate="one_to_one"
)

category_median = data.groupby(
    "cat_id"
)["sell_price"].transform("median")

data["sell_price"] = data["sell_price"].fillna(
    category_median
)

if data["sell_price"].isna().any():
    raise ValueError("Missing selling prices remain.")

if (data["sell_price"] <= 0).any():
    raise ValueError("Invalid selling prices detected.")


# ==========================================================
# 7. LOAD STORE-SPECIFIC STORAGE CAPACITY
# ==========================================================

print("\n[5/10] Loading store storage capacities...")

capacity_data = pd.read_csv(CAPACITY_PATH)

required_columns = {
    "store_id",
    "storage_capacity"
}

if not required_columns.issubset(capacity_data.columns):
    raise ValueError(
        "Capacity file must contain store_id and storage_capacity."
    )

if capacity_data["store_id"].duplicated().any():
    raise ValueError("Duplicate store IDs in capacity file.")

capacity_data["storage_capacity"] = pd.to_numeric(
    capacity_data["storage_capacity"],
    errors="coerce"
)

if (
    capacity_data["storage_capacity"].isna().any()
    or (capacity_data["storage_capacity"] <= 0).any()
):
    raise ValueError("Invalid storage capacity values.")

store_capacity_map = dict(
    zip(
        capacity_data["store_id"],
        capacity_data["storage_capacity"]
    )
)

missing_stores = (
    set(data["store_id"].unique())
    - set(store_capacity_map)
)

if missing_stores:
    raise ValueError(
        f"Missing capacity for stores: {missing_stores}"
    )

data["physical_storage_capacity"] = (
    data["store_id"].map(store_capacity_map)
)

# One assumed storage-space unit per product unit
data["space_per_unit"] = SPACE_PER_UNIT


# ==========================================================
# 8. DEMAND, LEAD-TIME UNCERTAINTY, SAFETY STOCK AND EOQ
# ==========================================================

print("\n[6/10] Calculating inventory requirements...")

data["forecast_demand"] = (
    data["forecast_demand"].clip(lower=0)
)

data["lead_time_demand"] = (
    data["lead_time_demand"].clip(lower=0)
)

data["average_daily_demand"] = (
    data["average_daily_demand"].clip(lower=0)
)

data["total_variance"] = (
    data["total_variance"].clip(lower=0)
)

data["lead_time_variance"] = (
    data["lead_time_variance"].clip(lower=0)
)

# Demand standard deviation over the full planning horizon
data["demand_std"] = np.sqrt(
    data["total_variance"]
)

# Demand standard deviation during average lead time
data["lead_time_std"] = np.sqrt(
    data["lead_time_variance"]
)

# Demand uncertainty during average lead time
data["demand_variance_during_lead_time"] = (
    data["lead_time_variance"]
)

# Additional variance due to supplier lead-time variability
data["lead_time_uncertainty_variance"] = (
    data["average_daily_demand"] ** 2
    * LEAD_TIME_STD_DAYS ** 2
)

# Combined variance
data["total_lead_time_demand_variance"] = (
    data["demand_variance_during_lead_time"]
    + data["lead_time_uncertainty_variance"]
)

# Standard deviation of demand during uncertain lead time
data["uncertain_lead_time_demand_std"] = np.sqrt(
    data["total_lead_time_demand_variance"]
)

# Expected demand during average lead time
data["expected_lead_time_demand"] = (
    data["lead_time_demand"]
)

# Safety stock at 95% service-level target
data["safety_stock"] = np.ceil(
    SERVICE_LEVEL_Z
    * data["uncertain_lead_time_demand_std"]
).astype(int)

# Reorder point
data["reorder_point"] = np.ceil(
    data["expected_lead_time_demand"]
    + data["safety_stock"]
).astype(int)

# Conservative 28-day demand estimate
data["upper_demand"] = np.ceil(
    data["forecast_demand"]
    + SERVICE_LEVEL_Z * data["demand_std"]
).astype(int)

# Procurement cost
data["unit_cost"] = (
    data["sell_price"] * PROCUREMENT_COST_RATIO
)

# Annual holding cost per unit
data["holding_cost_per_unit"] = (
    data["unit_cost"] * HOLDING_COST_RATIO
)

# Annualized demand
data["annual_demand"] = (
    data["forecast_demand"]
    * ANNUALIZATION_DAYS
    / PLANNING_HORIZON
)

# EOQ
eoq_denominator = data["holding_cost_per_unit"].replace(
    0, np.nan
)

data["eoq"] = np.sqrt(
    (
        2
        * data["annual_demand"]
        * ORDERING_COST
    ) / eoq_denominator
)

data["eoq"] = (
    data["eoq"]
    .replace([np.inf, -np.inf], np.nan)
    .fillna(0)
    .apply(np.ceil)
    .astype(int)
)

data["opening_inventory"] = OPENING_INVENTORY

# EOQ and reorder-point-based target
data["recommended_target"] = np.minimum(
    data["upper_demand"],
    np.maximum(
        data["eoq"],
        data["reorder_point"] - data["opening_inventory"]
    )
).astype(int)


# ==========================================================
# 9. BASELINE VS OPTIMIZED ORDER ALLOCATION
# ==========================================================

print("\n[7/10] Allocating orders with budget and storage limits...")

data["baseline_order"] = 0
data["recommended_order"] = 0

store_results = []

for store, group in data.groupby("store_id"):

    indices = group.index

    physical_capacity = store_capacity_map[store]

    # Baseline: forecast-demand replenishment
    baseline_target = np.ceil(
        group["forecast_demand"]
    ).astype(int)

    baseline_allocated, baseline_budget, baseline_capacity = (
        allocate_orders(
            group,
            baseline_target,
            physical_capacity
        )
    )

    # Optimized: EOQ and uncertain-lead-time reorder point
    optimized_target = group["recommended_target"]

    optimized_allocated, optimized_budget, optimized_capacity = (
        allocate_orders(
            group,
            optimized_target,
            physical_capacity
        )
    )

    data.loc[indices, "baseline_order"] = (
        baseline_allocated
    )

    data.loc[indices, "recommended_order"] = (
        optimized_allocated
    )

    optimized_space_used = (
        optimized_allocated * group["space_per_unit"]
    ).sum()

    baseline_space_used = (
        baseline_allocated * group["space_per_unit"]
    ).sum()

    optimized_procurement = (
        optimized_allocated * group["unit_cost"]
    ).sum()

    store_results.append({
        "store_id": store,
        "products": len(group),

        "forecast_demand": group["forecast_demand"].sum(),
        "upper_demand": group["upper_demand"].sum(),

        "physical_storage_capacity": physical_capacity,
        "available_storage_capacity": optimized_capacity,

        "baseline_order_units": baseline_allocated.sum(),
        "optimized_order_units": optimized_allocated.sum(),

        "baseline_storage_used": baseline_space_used,
        "optimized_storage_used": optimized_space_used,

        "remaining_storage_capacity": (
            optimized_capacity - optimized_space_used
        ),

        "baseline_capacity_utilization_pct": (
            baseline_space_used / baseline_capacity * 100
            if baseline_capacity > 0 else 0
        ),

        "capacity_utilization_pct": (
            optimized_space_used / optimized_capacity * 100
            if optimized_capacity > 0 else 0
        ),

        "baseline_budget": baseline_budget,
        "optimized_budget": optimized_budget,

        "baseline_procurement_cost": (
            baseline_allocated * group["unit_cost"]
        ).sum(),

        "optimized_procurement_cost": optimized_procurement
    })


# ==========================================================
# 10. BASELINE AND OPTIMIZED SIMULATION
# ==========================================================

print("\n[8/10] Simulating inventory performance...")

data["baseline_available_stock"] = (
    data["opening_inventory"]
    + data["baseline_order"]
)

data["projected_available_stock"] = (
    data["opening_inventory"]
    + data["recommended_order"]
)

# Shortages against conservative demand
data["baseline_shortage"] = np.maximum(
    data["upper_demand"]
    - data["baseline_available_stock"],
    0
)

data["projected_shortage"] = np.maximum(
    data["upper_demand"]
    - data["projected_available_stock"],
    0
)

# Excess inventory against expected demand
data["baseline_excess"] = np.maximum(
    data["baseline_available_stock"]
    - data["forecast_demand"],
    0
)

data["projected_excess"] = np.maximum(
    data["projected_available_stock"]
    - data["forecast_demand"],
    0
)

# Procurement costs
data["baseline_procurement_cost"] = (
    data["baseline_order"] * data["unit_cost"]
)

data["expected_procurement_cost"] = (
    data["recommended_order"] * data["unit_cost"]
)

# Holding cost prorated to the 28-day planning horizon
period_holding_cost = (
    data["holding_cost_per_unit"]
    * PLANNING_HORIZON
    / ANNUALIZATION_DAYS
)

data["baseline_holding_cost"] = (
    data["baseline_excess"] * period_holding_cost
)

data["estimated_holding_cost"] = (
    data["projected_excess"] * period_holding_cost
)

# Shortage penalties
data["baseline_shortage_cost"] = (
    data["baseline_shortage"]
    * data["unit_cost"]
    * SHORTAGE_PENALTY_RATIO
)

data["optimized_shortage_cost"] = (
    data["projected_shortage"]
    * data["unit_cost"]
    * SHORTAGE_PENALTY_RATIO
)

# Total modeled costs
data["baseline_total_cost"] = (
    data["baseline_procurement_cost"]
    + data["baseline_holding_cost"]
    + data["baseline_shortage_cost"]
)

data["optimized_total_cost"] = (
    data["expected_procurement_cost"]
    + data["estimated_holding_cost"]
    + data["optimized_shortage_cost"]
)

# Stockout risk
data["stockout_risk"] = np.where(
    data["projected_shortage"] > 0,
    "High",
    "Covered"
)

data["baseline_stockout_risk"] = np.where(
    data["baseline_shortage"] > 0,
    "High",
    "Covered"
)

# Actual space consumed by recommended orders
data["storage_space_used"] = (
    data["recommended_order"] * data["space_per_unit"]
)


# ==========================================================
# 11. SAVE INVENTORY RECOMMENDATIONS
# ==========================================================

print("\n[9/10] Saving inventory recommendations...")

columns = [
    "hierarchy_id",
    "item_id",
    "dept_id",
    "cat_id",
    "store_id",
    "state_id",

    "sell_price",
    "unit_cost",

    "forecast_demand",
    "demand_std",
    "average_daily_demand",

    "lead_time_demand",
    "lead_time_std",
    "demand_variance_during_lead_time",
    "lead_time_uncertainty_variance",
    "total_lead_time_demand_variance",
    "uncertain_lead_time_demand_std",
    "expected_lead_time_demand",

    "safety_stock",
    "reorder_point",
    "upper_demand",
    "annual_demand",
    "eoq",

    "opening_inventory",

    "baseline_order",
    "baseline_available_stock",
    "baseline_shortage",
    "baseline_excess",
    "baseline_procurement_cost",
    "baseline_holding_cost",
    "baseline_shortage_cost",
    "baseline_total_cost",

    "recommended_target",
    "recommended_order",
    "projected_available_stock",
    "projected_shortage",
    "projected_excess",

    "stockout_risk",
    "baseline_stockout_risk",

    "expected_procurement_cost",
    "estimated_holding_cost",
    "optimized_shortage_cost",
    "optimized_total_cost",

    "physical_storage_capacity",
    "space_per_unit",
    "storage_space_used"
]

data[columns].to_csv(
    OUTPUT_PATH,
    index=False
)


# ==========================================================
# 12. STORE-LEVEL SIMULATION METRICS
# ==========================================================

print("\n[10/10] Generating simulation metrics...")

summary = pd.DataFrame(store_results)

store_aggregates = data.groupby("store_id").agg(
    baseline_shortage_units=("baseline_shortage", "sum"),
    optimized_shortage_units=("projected_shortage", "sum"),

    baseline_holding_cost=("baseline_holding_cost", "sum"),
    optimized_holding_cost=("estimated_holding_cost", "sum"),

    baseline_shortage_cost=("baseline_shortage_cost", "sum"),
    optimized_shortage_cost=("optimized_shortage_cost", "sum"),

    baseline_total_cost=("baseline_total_cost", "sum"),
    optimized_total_cost=("optimized_total_cost", "sum"),

    baseline_stockout_products=(
        "baseline_shortage",
        lambda x: (x > 0).sum()
    ),

    optimized_stockout_products=(
        "projected_shortage",
        lambda x: (x > 0).sum()
    )
).reset_index()

summary = summary.merge(
    store_aggregates,
    on="store_id",
    how="left",
    validate="one_to_one"
)

summary["baseline_fill_rate_pct"] = (
    1
    - summary["baseline_shortage_units"]
    / summary["upper_demand"].replace(0, np.nan)
) * 100

summary["optimized_fill_rate_pct"] = (
    1
    - summary["optimized_shortage_units"]
    / summary["upper_demand"].replace(0, np.nan)
) * 100

summary["stockout_reduction_pct"] = (
    (
        summary["baseline_shortage_units"]
        - summary["optimized_shortage_units"]
    )
    / summary["baseline_shortage_units"].replace(0, np.nan)
) * 100

summary["holding_cost_savings"] = (
    summary["baseline_holding_cost"]
    - summary["optimized_holding_cost"]
)

summary["total_cost_savings"] = (
    summary["baseline_total_cost"]
    - summary["optimized_total_cost"]
)

summary["budget_utilization_pct"] = (
    summary["optimized_procurement_cost"]
    / summary["optimized_budget"].replace(0, np.nan)
) * 100

summary.to_csv(
    METRICS_PATH,
    index=False
)


# ==========================================================
# 13. OVERALL SIMULATION METRICS
# ==========================================================

baseline_shortage = data["baseline_shortage"].sum()
optimized_shortage = data["projected_shortage"].sum()

total_demand = data["upper_demand"].sum()

baseline_total_cost = data["baseline_total_cost"].sum()
optimized_total_cost = data["optimized_total_cost"].sum()

baseline_holding = data["baseline_holding_cost"].sum()
optimized_holding = data["estimated_holding_cost"].sum()

baseline_procurement = data["baseline_procurement_cost"].sum()
optimized_procurement = data["expected_procurement_cost"].sum()

overall_metrics = pd.DataFrame([{
    "simulation_type": (
        "Forecast-based scenario simulation "
        "with lead-time uncertainty and storage constraints"
    ),

    "products": len(data),
    "stores": data["store_id"].nunique(),

    "forecast_demand_units": data["forecast_demand"].sum(),
    "upper_demand_units": total_demand,

    "baseline_order_units": data["baseline_order"].sum(),
    "optimized_order_units": data["recommended_order"].sum(),

    "baseline_shortage_units": baseline_shortage,
    "optimized_shortage_units": optimized_shortage,

    "baseline_fill_rate_pct": (
        (1 - baseline_shortage / total_demand) * 100
        if total_demand > 0 else 0
    ),

    "optimized_fill_rate_pct": (
        (1 - optimized_shortage / total_demand) * 100
        if total_demand > 0 else 0
    ),

    "stockout_reduction_pct": (
        (baseline_shortage - optimized_shortage)
        / baseline_shortage * 100
        if baseline_shortage > 0 else 0
    ),

    "baseline_procurement_cost": baseline_procurement,
    "optimized_procurement_cost": optimized_procurement,

    "baseline_holding_cost": baseline_holding,
    "optimized_holding_cost": optimized_holding,

    "baseline_total_cost": baseline_total_cost,
    "optimized_total_cost": optimized_total_cost,

    "total_cost_savings": (
        baseline_total_cost - optimized_total_cost
    ),

    "holding_cost_savings": (
        baseline_holding - optimized_holding
    ),

    "service_level_target_pct": SERVICE_LEVEL * 100,

    "average_lead_time_days": AVERAGE_LEAD_TIME_DAYS,
    "lead_time_std_days": LEAD_TIME_STD_DAYS,

    "ordering_cost_assumption": ORDERING_COST,

    "available_capacity_factor": AVAILABLE_CAPACITY_FACTOR,
    "space_per_unit_assumption": SPACE_PER_UNIT,
    "budget_factor": STORE_BUDGET_FACTOR,

    "total_physical_storage_capacity": (
        data.groupby("store_id")["physical_storage_capacity"]
        .first()
        .sum()
    ),

    "total_available_storage_capacity": (
        data.groupby("store_id")["physical_storage_capacity"]
        .first()
        .sum() * AVAILABLE_CAPACITY_FACTOR
    ),

    "total_storage_space_used": data["storage_space_used"].sum()
}])

overall_metrics.to_csv(
    SIMULATION_PATH,
    index=False
)


# ==========================================================
# 14. DISPLAY RESULTS
# ==========================================================

print("\n" + "=" * 65)
print("DEMANDPULSE INVENTORY OPTIMIZATION RESULTS")
print("=" * 65)

print("Product-store combinations:", len(data))
print("Stores:", data["store_id"].nunique())

print(
    "Total forecast demand:",
    round(data["forecast_demand"].sum())
)

print(
    "Total upper-demand estimate:",
    int(data["upper_demand"].sum())
)

print(
    "Total recommended order units:",
    int(data["recommended_order"].sum())
)

print(
    "Total procurement cost:",
    round(optimized_procurement, 2)
)

print(
    "Total projected shortage:",
    int(optimized_shortage)
)

print(
    "Total estimated holding cost:",
    round(optimized_holding, 2)
)

print("\nLEAD-TIME ASSUMPTIONS")
print("Average lead time:", AVERAGE_LEAD_TIME_DAYS, "days")
print("Lead-time standard deviation:", LEAD_TIME_STD_DAYS, "days")
print("Service-level target:", SERVICE_LEVEL * 100, "%")

print("\nSTORAGE CAPACITY")
print("Available capacity factor:", AVAILABLE_CAPACITY_FACTOR)
print("Space per unit:", SPACE_PER_UNIT)

print(
    "Total physical capacity:",
    overall_metrics.loc[0, "total_physical_storage_capacity"]
)

print(
    "Total available capacity:",
    overall_metrics.loc[0, "total_available_storage_capacity"]
)

print(
    "Total storage used:",
    overall_metrics.loc[0, "total_storage_space_used"]
)

print("\nBASELINE VS OPTIMIZED")

print("Baseline shortage:", int(baseline_shortage))
print("Optimized shortage:", int(optimized_shortage))

print(
    "Stockout reduction:",
    round(
        overall_metrics.loc[0, "stockout_reduction_pct"],
        2
    ),
    "%"
)

print(
    "Baseline fill rate:",
    round(
        overall_metrics.loc[0, "baseline_fill_rate_pct"],
        2
    ),
    "%"
)

print(
    "Optimized fill rate:",
    round(
        overall_metrics.loc[0, "optimized_fill_rate_pct"],
        2
    ),
    "%"
)

print(
    "Total modeled cost savings:",
    round(
        overall_metrics.loc[0, "total_cost_savings"],
        2
    )
)

print("\nSTORE-LEVEL RESULTS")

print(
    summary[
        [
            "store_id",
            "physical_storage_capacity",
            "available_storage_capacity",
            "optimized_storage_used",
            "remaining_storage_capacity",
            "capacity_utilization_pct",
            "baseline_fill_rate_pct",
            "optimized_fill_rate_pct"
        ]
    ].to_string(index=False)
)

print("\nSAVED FILES")
print(OUTPUT_PATH)
print(METRICS_PATH)
print(SIMULATION_PATH)

print("\nINVENTORY OPTIMIZATION COMPLETED!")

del data, mapping, prices, capacity_data
del summary, overall_metrics

gc.collect()
