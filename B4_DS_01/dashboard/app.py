# DemandPulse: Hierarchical Demand Forecasting and Inventory Replenishment Optimization Platform
# Run from project root:
# streamlit run dashboard/app.py

import os
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="DemandPulse | Retail Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def project_path(path):
    return os.path.join(ROOT, path)


# ==================================================
# 2. DESIGN
# ==================================================

st.markdown("""
<style>
.stApp {
    background-color: #F4F7FB;
}

[data-testid="stSidebar"] {
    background-color: #102B4E;
}

[data-testid="stSidebar"] * {
    color: white;
}

[data-testid="stMetric"] {
    background: white;
    padding: 16px;
    border-radius: 12px;
    border: 1px solid #E5EAF2;
}

[data-testid="stMetricValue"] {
    color: #087EAA;
    font-weight: 700;
}

h1, h2, h3 {
    color: #19365B;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #E5EAF2;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)


# ==================================================
# 3. HELPER FUNCTIONS
# ==================================================

def safe_sum(data, column):
    if data is None or column not in data.columns:
        return 0
    return pd.to_numeric(
        data[column], errors="coerce"
    ).fillna(0).sum()


def safe_number(value, default=0):
    try:
        result = float(value)
        if pd.notna(result):
            return result
    except (TypeError, ValueError):
        pass
    return default


def metric_column(data, possible_names):
    """Find the first available column from a list of alternatives."""
    if data is None:
        return None

    for name in possible_names:
        if name in data.columns:
            return name

    return None


def show_missing_file(message):
    st.warning(message)


# ==================================================
# 4. CACHED DATA LOADING
# ==================================================

@st.cache_data(show_spinner=False)
def load_file(path):

    full_path = project_path(path)

    if not os.path.exists(full_path):
        return None

    try:
        if path.endswith(".parquet"):
            return pd.read_parquet(full_path)

        return pd.read_csv(full_path)

    except Exception as error:
        st.error(f"Could not load {path}: {error}")
        return None


@st.cache_data(show_spinner="Loading DemandPulse data...")
def load_dashboard_data():

    return (
        load_file("outputs/mint_reconciled_forecasts.parquet"),
        load_file("models/hierarchical_forecasts.parquet"),
        load_file("outputs/demandpulse_inventory_recommendations.csv"),
        load_file("outputs/demandpulse_inventory_metrics.csv"),
        load_file("outputs/demandpulse_simulation_metrics.csv"),
        load_file("outputs/upper_level_forecast_metrics.csv")
    )


# ==================================================
# 5. CACHED FORECAST PREPARATION
# ==================================================

@st.cache_data(show_spinner="Preparing forecast data...")
def prepare_forecast_data(reconciled, original):

    if reconciled is None or original is None:
        return None

    required_actual_columns = {
        "hierarchy_level",
        "hierarchy_id",
        "day",
        "actual"
    }

    required_forecast_columns = {
        "hierarchy_level",
        "hierarchy_id",
        "date",
        "prediction"
    }

    if not required_actual_columns.issubset(original.columns):
        return None

    if not required_forecast_columns.issubset(reconciled.columns):
        return None

    actuals = original[
        ["hierarchy_level", "hierarchy_id", "day", "actual"]
    ].copy()

    day_numbers = pd.to_numeric(
        actuals["day"].astype(str).str.replace(
            "d_", "", regex=False
        ),
        errors="coerce"
    )

    actuals["date"] = (
        pd.Timestamp("2011-01-29")
        + pd.to_timedelta(day_numbers - 1, unit="D")
    )

    actuals = actuals.drop(columns=["day"])

    actuals["actual"] = pd.to_numeric(
        actuals["actual"], errors="coerce"
    )

    # Avoid duplicate actual records before merging.
    actuals = actuals.drop_duplicates(
        subset=["hierarchy_level", "hierarchy_id", "date"]
    )

    forecast = reconciled.copy()

    forecast["date"] = pd.to_datetime(
        forecast["date"], errors="coerce"
    )

    forecast["prediction"] = pd.to_numeric(
        forecast["prediction"], errors="coerce"
    )

    forecast = forecast.merge(
        actuals,
        on=["hierarchy_level", "hierarchy_id", "date"],
        how="left"
    )

    return forecast


# ==================================================
# 6. CACHED INVENTORY PREPARATION
# ==================================================

@st.cache_data(show_spinner=False)
def prepare_inventory(inventory):

    if inventory is None:
        return None

    inventory = inventory.copy()

    numeric_columns = [
        "forecast_demand",
        "recommended_order",
        "expected_procurement_cost",
        "upper_demand",
        "projected_shortage",
        "holding_cost",
        "eoq",
        "safety_stock",
        "reorder_point",
        "forecast_lead_time_demand",
        "lead_time_std_days",
        "physical_storage_capacity",
        "available_storage_capacity",
        "storage_space_used",
        "space_per_unit",
        "capacity_utilization_pct",
        "remaining_storage_capacity",
        "budget_utilization_pct"
    ]

    for column in numeric_columns:
        if column in inventory.columns:
            inventory[column] = pd.to_numeric(
                inventory[column], errors="coerce"
            )

    return inventory


# ==================================================
# 7. LOAD DATA
# ==================================================

(
    reconciled,
    original,
    inventory,
    inventory_metrics,
    simulation_metrics,
    upper_metrics
) = load_dashboard_data()

forecast_data = prepare_forecast_data(
    reconciled, original
)

inventory = prepare_inventory(inventory)


# ==================================================
# 8. SIDEBAR NAVIGATION
# ==================================================

pages = [
    "Overview",
    "Model Performance",
    "Demand Forecasting",
    "Hierarchical Forecasting",
    "Inventory Optimization"
]

with st.sidebar:

    st.markdown("# 📊 DemandPulse")

    st.caption("RETAIL DEMAND INTELLIGENCE")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        pages,
        label_visibility="collapsed"
    )

    st.divider()


# ==================================================
# 9. OVERVIEW — EXECUTIVE PROJECT OVERVIEW
# ==================================================

if page == "Overview":

    st.title("DemandPulse")

    st.subheader(
        "Hierarchical Demand Forecasting and "
        "Inventory Replenishment Optimization Platform"
    )

    st.markdown("""
    DemandPulse is a retail intelligence platform designed to help
    businesses understand future product demand across stores and
    regions.

    It combines machine learning, hierarchical forecasting,
    MinT reconciliation and inventory planning to support
    data-driven supply chain decisions.
    """)

    st.divider()

    st.subheader("The Business Challenge")

    challenge_columns = st.columns(3)

    with challenge_columns[0]:
        st.markdown("### 📉")
        st.markdown("**Uncertain Demand**")
        st.write(
            "Retail demand changes across products, stores, "
            "categories and regions."
        )

    with challenge_columns[1]:
        st.markdown("### 🧩")
        st.markdown("**Disconnected Forecasts**")
        st.write(
            "Forecasts at different business levels may not "
            "add up consistently."
        )

    with challenge_columns[2]:
        st.markdown("### 📦")
        st.markdown("**Inventory Challenges**")
        st.write(
            "Poor replenishment planning can lead to stockouts, "
            "excess inventory and unnecessary costs."
        )

    st.divider()

    st.subheader("DemandPulse Solution")

    st.markdown("""
    The platform follows an integrated forecasting and planning
    workflow:

    1. **Data Processing:** Prepare historical retail sales and
       product hierarchy information.
    2. **Demand Forecasting:** Generate forecasts at product-store
       and selected upper hierarchy levels.
    3. **MinT Reconciliation:** Improve consistency between
       forecasts across hierarchy levels.
    4. **Inventory Planning:** Calculate reorder quantities,
       EOQ, safety stock and reorder points.
    5. **Operational Insights:** Evaluate storage capacity,
       purchasing budgets and projected shortages.
    """)

    st.divider()

    st.subheader("Project at a Glance")

    if original is not None:

        historical_records = len(original)

        hierarchy_count = (
            original["hierarchy_id"].nunique()
            if "hierarchy_id" in original.columns else 0
        )

        hierarchy_levels = (
            original["hierarchy_level"].nunique()
            if "hierarchy_level" in original.columns else 0
        )

    else:
        historical_records = 0
        hierarchy_count = 0
        hierarchy_levels = 0

    if inventory is not None:

        product_count = (
            inventory["item_id"].nunique()
            if "item_id" in inventory.columns else 0
        )

        store_count = (
            inventory["store_id"].nunique()
            if "store_id" in inventory.columns else 0
        )

    else:
        product_count = 0
        store_count = 0

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Historical Records",
        f"{historical_records:,}"
    )

    c2.metric(
        "Hierarchy Nodes",
        f"{hierarchy_count:,}"
    )

    c3.metric(
        "Hierarchy Levels",
        f"{hierarchy_levels:,}"
    )

    c4.metric(
        "Products / Stores",
        f"{product_count:,} / {store_count}"
    )

    st.divider()

    st.subheader("Forecasting Architecture")

    architecture = pd.DataFrame({
        "Stage": [
            "Historical Retail Sales",
            "Data Preparation",
            "Machine Learning Forecasts",
            "MinT Reconciliation",
            "Inventory Optimization",
            "Supply Chain Insights"
        ],
        "Description": [
            "Historical product-store sales data",
            "Feature engineering and hierarchy preparation",
            "Bottom-level and selected upper-level forecasts",
            "Coherent forecasts across selected hierarchy levels",
            "EOQ, safety stock, reorder points and constraints",
            "Replenishment recommendations and scenario analysis"
        ]
    })

    st.dataframe(
        architecture,
        width="stretch",
        hide_index=True
    )

    st.divider()

    st.subheader("Forecasting Model Performance")

    if upper_metrics is not None and not upper_metrics.empty:

        metrics = upper_metrics.copy()
        metrics.columns = [
            str(column).strip().lower()
            for column in metrics.columns
        ]

        if {"hierarchy_level", "wape", "rmse"}.issubset(
            metrics.columns
        ):

            metrics["wape"] = pd.to_numeric(
                metrics["wape"], errors="coerce"
            )

            metrics["rmse"] = pd.to_numeric(
                metrics["rmse"], errors="coerce"
            )

            metrics = metrics.dropna(
                subset=["wape", "rmse"]
            )

            if not metrics.empty:

                best = metrics.loc[metrics["wape"].idxmin()]

                a, b, c = st.columns(3)

                a.metric(
                    "Best Upper-Level Model",
                    str(best["hierarchy_level"])
                )

                b.metric(
                    "Lowest WAPE",
                    f"{best['wape']:.2f}%"
                )

                c.metric(
                    "Corresponding RMSE",
                    f"{best['rmse']:,.2f}"
                )

                fig = px.bar(
                    metrics.sort_values("wape"),
                    x="hierarchy_level",
                    y="wape",
                    color="hierarchy_level",
                    text_auto=".2f",
                    title="Upper-Level Forecast Accuracy (WAPE)"
                )

                fig.update_layout(
                    template="plotly_white",
                    showlegend=False,
                    height=380,
                    xaxis_title="Hierarchy Level",
                    yaxis_title="WAPE (%)"
                )

                st.plotly_chart(
                    fig, width="stretch"
                )

    else:
        show_missing_file(
            "Upper-level model metrics are unavailable."
        )

    st.divider()

    st.subheader("Key Platform Capabilities")

    capability_columns = st.columns(2)

    with capability_columns[0]:
        st.markdown("""
        **Forecasting Intelligence**
        - Product-store demand forecasting
        - Selected upper-level forecasting
        - Hierarchical aggregation
        - MinT forecast reconciliation
        """)

    with capability_columns[1]:
        st.markdown("""
        **Supply Chain Planning**
        - Economic Order Quantity
        - Safety stock and reorder points
        - Lead-time uncertainty assumptions
        - Storage and purchasing constraints
        - Inventory scenario comparison
        """)

    st.success(
        "DemandPulse connects demand forecasting with "
        "inventory planning through an integrated analytics platform."
    )


# ==================================================
# 10. MODEL PERFORMANCE
# ==================================================

elif page == "Model Performance":

    st.title("Forecast Model Performance")

    st.caption(
        "Evaluation of independently trained upper-level "
        "forecasting models."
    )

    if upper_metrics is None or upper_metrics.empty:
        st.warning("Upper-level model metrics file is unavailable.")
        st.stop()

    metrics = upper_metrics.copy()

    metrics.columns = [
        str(column).strip().lower()
        for column in metrics.columns
    ]

    required = {"hierarchy_level", "wape", "rmse"}

    if not required.issubset(metrics.columns):
        st.error(
            "Expected columns: hierarchy_level, wape and rmse."
        )
        st.stop()

    metrics["wape"] = pd.to_numeric(
        metrics["wape"], errors="coerce"
    )

    metrics["rmse"] = pd.to_numeric(
        metrics["rmse"], errors="coerce"
    )

    metrics = metrics.dropna(
        subset=["wape", "rmse"]
    )

    if metrics.empty:
        st.warning("No valid model metrics are available.")
        st.stop()

    best = metrics.loc[metrics["wape"].idxmin()]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Best Upper-Level Model",
        str(best["hierarchy_level"])
    )

    c2.metric(
        "Lowest WAPE",
        f"{best['wape']:.2f}%"
    )

    c3.metric(
        "RMSE",
        f"{best['rmse']:,.2f}"
    )

    st.divider()

    left, right = st.columns(2)

    with left:

        fig = px.bar(
            metrics.sort_values("wape"),
            x="hierarchy_level",
            y="wape",
            color="hierarchy_level",
            text_auto=".2f",
            title="WAPE by Hierarchy Level"
        )

        fig.update_layout(
            template="plotly_white",
            showlegend=False,
            yaxis_title="WAPE (%)"
        )

        st.plotly_chart(fig, width="stretch")

    with right:

        fig = px.bar(
            metrics.sort_values("rmse"),
            x="hierarchy_level",
            y="rmse",
            color="hierarchy_level",
            text_auto=".2f",
            title="RMSE by Hierarchy Level"
        )

        fig.update_layout(
            template="plotly_white",
            showlegend=False
        )

        st.plotly_chart(fig, width="stretch")

    st.subheader("Detailed Model Metrics")

    st.dataframe(
        metrics,
        width="stretch",
        hide_index=True
    )

    st.info(
        "These metrics evaluate independently trained upper-level "
        "forecasts. They should not be treated as a direct comparison "
        "with product-store models unless evaluation periods and "
        "methodology are identical."
    )


# ==================================================
# 11. DEMAND FORECASTING
# ==================================================

elif page == "Demand Forecasting":

    st.title("Demand Forecasting Analytics")

    if forecast_data is None or forecast_data.empty:
        st.error(
            "Reconciled forecast or actual data is unavailable."
        )
        st.stop()

    bottom = forecast_data.loc[
        forecast_data["hierarchy_level"] == "item_store"
    ]

    st.subheader("Product-Store Forecast Explorer")

    stores = sorted(
        bottom["hierarchy_id"].dropna().unique()
    )

    if not stores:
        st.warning("No product-store forecasts are available.")
        st.stop()

    selected_series = st.selectbox(
        "Select Product-Store Series",
        stores
    )

    selected = bottom.loc[
        bottom["hierarchy_id"] == selected_series
    ].sort_values("date")

    actual_total = safe_sum(selected, "actual")
    prediction_total = safe_sum(selected, "prediction")

    deviation = (
        abs(actual_total - prediction_total)
        / actual_total * 100
        if actual_total else 0
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Actual Demand", f"{actual_total:,.0f}")
    c2.metric("Forecast Demand", f"{prediction_total:,.0f}")
    c3.metric("Aggregate Deviation", f"{deviation:.2f}%")

    st.divider()

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=selected["date"],
        y=selected["actual"],
        mode="lines+markers",
        name="Actual Demand"
    ))

    fig.add_trace(go.Scatter(
        x=selected["date"],
        y=selected["prediction"],
        mode="lines+markers",
        name="Reconciled Forecast"
    ))

    fig.update_layout(
        title=f"Demand Forecast: {selected_series}",
        xaxis_title="Date",
        yaxis_title="Units",
        template="plotly_white",
        hovermode="x unified",
        height=450
    )

    st.plotly_chart(fig, width="stretch")

    st.subheader("Daily Forecast Details")

    st.dataframe(
        selected[["date", "actual", "prediction"]],
        width="stretch",
        hide_index=True
    )

    st.download_button(
        "Download Forecast",
        selected.to_csv(index=False).encode("utf-8"),
        file_name="demandpulse_forecast.csv",
        mime="text/csv"
    )


# ==================================================
# 12. HIERARCHICAL FORECASTING
# ==================================================

elif page == "Hierarchical Forecasting":

    st.title(
        "Hierarchical Forecasting & MinT Reconciliation"
    )

    st.caption(
        "Explore demand at different levels of the retail hierarchy."
    )

    if forecast_data is None or forecast_data.empty:
        st.error("Reconciled forecast data is unavailable.")
        st.stop()

    levels = sorted(
        forecast_data["hierarchy_level"].dropna().unique()
    )

    level = st.selectbox(
        "Select Hierarchy Level",
        levels
    )

    level_data = forecast_data.loc[
        forecast_data["hierarchy_level"] == level
    ]

    nodes = sorted(
        level_data["hierarchy_id"].dropna().unique()
    )

    if not nodes:
        st.warning("No nodes are available.")
        st.stop()

    node = st.selectbox(
        "Select Hierarchy Node",
        nodes
    )

    selected = level_data.loc[
        level_data["hierarchy_id"] == node
    ].sort_values("date")

    actual_total = safe_sum(selected, "actual")
    forecast_total = safe_sum(selected, "prediction")

    deviation = (
        abs(forecast_total - actual_total)
        / actual_total * 100
        if actual_total else 0
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Actual Demand", f"{actual_total:,.0f}")
    c2.metric("Reconciled Forecast", f"{forecast_total:,.0f}")
    c3.metric("Absolute Deviation", f"{deviation:.2f}%")

    st.divider()

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=selected["date"],
        y=selected["actual"],
        mode="lines+markers",
        name="Actual"
    ))

    fig.add_trace(go.Scatter(
        x=selected["date"],
        y=selected["prediction"],
        mode="lines+markers",
        name="Reconciled Forecast"
    ))

    fig.update_layout(
        title=f"{level}: {node}",
        template="plotly_white",
        hovermode="x unified",
        height=430
    )

    st.plotly_chart(fig, width="stretch")

    st.divider()

    st.subheader("Top 10 Nodes by Forecast Demand")

    group_summary = (
        level_data.groupby("hierarchy_id", as_index=False)
        .agg(
            actual=("actual", "sum"),
            prediction=("prediction", "sum")
        )
        .nlargest(10, "prediction")
    )

    fig = px.bar(
        group_summary.sort_values("prediction"),
        x="prediction",
        y="hierarchy_id",
        orientation="h",
        text_auto=".2s",
        title=f"Top Nodes — {level}"
    )

    fig.update_layout(
        template="plotly_white",
        height=430
    )

    st.plotly_chart(fig, width="stretch")

    st.subheader("Reconciled Forecast Data")

    st.dataframe(
        selected,
        width="stretch",
        hide_index=True
    )

    st.download_button(
        "Download Reconciled Forecast",
        selected.to_csv(index=False).encode("utf-8"),
        file_name="mint_reconciled_forecast.csv",
        mime="text/csv"
    )

    st.success(
        "This page displays forecasts from the MinT reconciliation output."
    )


# ==================================================
# 13. INVENTORY OPTIMIZATION
# ==================================================

elif page == "Inventory Optimization":

    st.title("Inventory & Replenishment Optimization")

    st.caption(
        "Optimize product-store replenishment while considering "
        "demand uncertainty, purchasing budgets and warehouse capacity."
    )

    if inventory is None or inventory.empty:
        st.error(
            "DemandPulse inventory recommendations are unavailable."
        )
        st.stop()

    # ------------------------------
    # FILTERS
    # ------------------------------

    col1, col2 = st.columns(2)

    stores = ["All Stores"] + sorted(
        inventory["store_id"].dropna().unique().tolist()
    )

    categories = ["All Categories"] + sorted(
        inventory["cat_id"].dropna().unique().tolist()
    )

    selected_store = col1.selectbox("Store", stores)
    selected_category = col2.selectbox("Category", categories)

    data = inventory

    if selected_store != "All Stores":
        data = data.loc[data["store_id"] == selected_store]

    if selected_category != "All Categories":
        data = data.loc[data["cat_id"] == selected_category]

    if data.empty:
        st.warning("No records match these filters.")
        st.stop()

    # ------------------------------
    # KPI METRICS
    # ------------------------------

    demand = safe_sum(data, "forecast_demand")
    orders = safe_sum(data, "recommended_order")
    cost = safe_sum(data, "expected_procurement_cost")
    shortage = safe_sum(data, "projected_shortage")
    holding = safe_sum(data, "holding_cost")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Forecast Demand", f"{demand:,.0f}")
    c2.metric("Recommended Orders", f"{orders:,.0f}")
    c3.metric("Procurement Cost", f"${cost:,.2f}")
    c4.metric("Projected Shortage", f"{shortage:,.0f}")

    c5, c6 = st.columns(2)

    c5.metric("Estimated Holding Cost", f"${holding:,.2f}")

    if "upper_demand" in data.columns:
        c6.metric(
            "Upper-Demand Estimate",
            f"{safe_sum(data, 'upper_demand'):,.0f}"
        )

    st.divider()

    # ------------------------------
    # BASELINE VS OPTIMIZED
    # ------------------------------

    st.subheader("Baseline vs Optimized Inventory Performance")

    if (
        selected_store == "All Stores"
        and selected_category == "All Categories"
        and simulation_metrics is not None
        and not simulation_metrics.empty
    ):

        sim = simulation_metrics.copy()

        # Display the complete simulation output so the user
        # can inspect the exact saved metric names and values.
        st.dataframe(
            sim,
            width="stretch",
            hide_index=True
        )

        # Attempt to locate common simulation metric names.
        sim.columns = [
            str(column).strip().lower()
            for column in sim.columns
        ]

        metric_name_col = metric_column(
            sim,
            ["metric", "name", "measure"]
        )

        metric_value_col = metric_column(
            sim,
            ["value", "metric_value", "result"]
        )

        if metric_name_col and metric_value_col:

            sim_values = {}

            for _, row in sim.iterrows():
                sim_values[str(row[metric_name_col]).lower()] = (
                    safe_number(row[metric_value_col])
                )

            def find_metric(keywords):
                for name, value in sim_values.items():
                    if any(word in name for word in keywords):
                        return value
                return None

            baseline_fill = find_metric(
                ["baseline_fill_rate"]
            )

            optimized_fill = find_metric(
                ["optimized_fill_rate"]
            )

            stockout_reduction = find_metric(
                ["stockout_reduction"]
            )

            if baseline_fill is not None:
                st.metric(
                    "Baseline Fill Rate",
                    f"{baseline_fill:.2f}%"
                )

            if optimized_fill is not None:
                st.metric(
                    "Optimized Fill Rate",
                    f"{optimized_fill:.2f}%"
                )

            if stockout_reduction is not None:
                st.metric(
                    "Stockout Reduction",
                    f"{stockout_reduction:.2f}%"
                )

    elif simulation_metrics is None:
        show_missing_file(
            "Simulation metrics file is unavailable. "
            "Run source/invert.py to generate it."
        )

    st.divider()

    # ------------------------------
    # ORDER DISTRIBUTION
    # ------------------------------

    st.subheader("Inventory Distribution")

    category_summary = (
        data.groupby("cat_id", as_index=False)
        .agg(
            recommended_order=("recommended_order", "sum"),
            procurement_cost=("expected_procurement_cost", "sum")
        )
    )

    left, right = st.columns(2)

    with left:

        fig = px.pie(
            category_summary,
            names="cat_id",
            values="recommended_order",
            hole=0.55,
            title="Recommended Orders by Category"
        )

        fig.update_layout(template="plotly_white")

        st.plotly_chart(fig, width="stretch")

    with right:

        fig = px.bar(
            category_summary,
            x="cat_id",
            y="procurement_cost",
            color="cat_id",
            text_auto=".2s",
            title="Procurement Cost by Category"
        )

        fig.update_layout(
            template="plotly_white",
            showlegend=False
        )

        st.plotly_chart(fig, width="stretch")

    st.divider()

    # ------------------------------
    # LEAD-TIME AND REORDER ANALYSIS
    # ------------------------------

    st.subheader("Reorder Planning")

    reorder_columns = [
        column for column in [
            "item_id",
            "store_id",
            "forecast_lead_time_demand",
            "safety_stock",
            "reorder_point",
            "eoq",
            "recommended_order",
            "projected_shortage"
        ]
        if column in data.columns
    ]

    if reorder_columns:

        st.dataframe(
            data[reorder_columns].sort_values(
                "recommended_order",
                ascending=False
            ),
            width="stretch",
            hide_index=True
        )

    else:
        st.info(
            "Reorder planning columns are not available in this CSV."
        )

    # Show assumptions when those fields are present.
    assumption_columns = [
        column for column in [
            "lead_time_std_days",
            "physical_storage_capacity",
            "available_storage_capacity"
        ]
        if column in data.columns
    ]

    if assumption_columns:

        st.caption(
            "Additional planning assumptions and capacity fields "
            "are available in the detailed recommendation data."
        )

    st.divider()

    # ------------------------------
    # STORAGE CAPACITY
    # ------------------------------

    st.subheader("Store-Level Storage Capacity")

    capacity_columns = [
        "store_id",
        "physical_storage_capacity",
        "available_storage_capacity",
        "optimized_storage_used",
        "remaining_storage_capacity",
        "capacity_utilization_pct"
    ]

    if (
        selected_store == "All Stores"
        and selected_category == "All Categories"
        and inventory_metrics is not None
        and not inventory_metrics.empty
    ):

        store_data = inventory_metrics.copy()

        if set(capacity_columns).issubset(store_data.columns):

            store_data["capacity_utilization_pct"] = pd.to_numeric(
                store_data["capacity_utilization_pct"],
                errors="coerce"
            )

            fig = px.bar(
                store_data.sort_values(
                    "capacity_utilization_pct"
                ),
                x="store_id",
                y="capacity_utilization_pct",
                color="capacity_utilization_pct",
                text_auto=".1f",
                title="Storage Capacity Utilization by Store"
            )

            fig.add_hline(
                y=100,
                line_dash="dash",
                line_color="red",
                annotation_text="Available capacity limit"
            )

            fig.update_layout(
                template="plotly_white",
                showlegend=False,
                yaxis_title="Capacity Utilization (%)"
            )

            st.plotly_chart(fig, width="stretch")

            st.dataframe(
                store_data[capacity_columns],
                width="stretch",
                hide_index=True
            )

        else:
            st.warning(
                "Expected storage capacity columns were not found "
                "in the inventory metrics file."
            )

    else:
        st.info(
            "Store-level capacity summary is displayed when "
            "All Stores and All Categories are selected."
        )

    st.divider()

    # ------------------------------
    # TOP REPLENISHMENT REQUIREMENTS
    # ------------------------------

    st.subheader("Top 20 Replenishment Requirements")

    top = data.nlargest(
        20, "recommended_order"
    )

    fig = px.bar(
        top.sort_values("recommended_order"),
        x="recommended_order",
        y="item_id",
        color="cat_id",
        orientation="h",
        text_auto=".2s",
        title="Products with Highest Recommended Orders"
    )

    fig.update_layout(
        template="plotly_white",
        height=550
    )

    st.plotly_chart(fig, width="stretch")

    # ------------------------------
    # STOCKOUT RISK
    # ------------------------------

    st.subheader("Stockout Risk Analysis")

    if "stockout_risk" in data.columns:

        risk_summary = (
            data["stockout_risk"]
            .fillna("Unknown")
            .value_counts()
            .rename_axis("Risk Level")
            .reset_index(name="Product-Store Count")
        )

        fig = px.pie(
            risk_summary,
            names="Risk Level",
            values="Product-Store Count",
            hole=0.55,
            title="Product-Store Stockout Risk Distribution"
        )

        fig.update_layout(template="plotly_white")

        st.plotly_chart(fig, width="stretch")

        high_risk = data.loc[
            data["stockout_risk"].astype(str).str.lower() == "high"
        ]

        if not high_risk.empty:

            st.markdown("**High-Risk Product-Store Combinations**")

            risk_columns = [
                column for column in [
                    "item_id",
                    "store_id",
                    "forecast_demand",
                    "recommended_order",
                    "projected_shortage",
                    "stockout_risk"
                ]
                if column in high_risk.columns
            ]

            st.dataframe(
                high_risk[risk_columns].sort_values(
                    "projected_shortage",
                    ascending=False
                ),
                width="stretch",
                hide_index=True
            )

    else:
        st.info(
            "Stockout risk labels are not available in the "
            "recommendation file."
        )

    st.divider()

    # ------------------------------
    # DOWNLOADS
    # ------------------------------

    st.subheader("Export Inventory Reports")

    download_columns = st.columns(2)

    with download_columns[0]:

        st.download_button(
            "Download Filtered Recommendations",
            data.to_csv(index=False).encode("utf-8"),
            file_name="demandpulse_inventory_recommendations.csv",
            mime="text/csv"
        )

    with download_columns[1]:

        if (
            inventory_metrics is not None
            and not inventory_metrics.empty
        ):

            st.download_button(
                "Download Store Inventory Metrics",
                inventory_metrics.to_csv(index=False).encode("utf-8"),
                file_name="demandpulse_inventory_metrics.csv",
                mime="text/csv"
            )

    st.success(
        "Inventory recommendations and capacity analysis loaded."
    )


# ==================================================
# 14. FOOTER
# ==================================================

st.divider()

st.caption(
    "DemandPulse: Hierarchical Demand Forecasting and "
    "Inventory Replenishment Optimization Platform"
)

