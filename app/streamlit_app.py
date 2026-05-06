"""
Demand Forecasting & Inventory Optimization — Streamlit App
============================================================
Run locally:   streamlit run app/streamlit_app.py
Docker:        see app/README_deploy.md
"""

from __future__ import annotations

import sys
from pathlib import Path

# ── Resolve project root so `src` imports work wherever Streamlit is launched ──
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data_prep import build_dataset
from src.feature_engineering import create_features, get_feature_columns
from src.model import ModelResult, temporal_train_test_split, rmse_score
from src.optimization import optimize_inventory
from src.simulation import simulate_inventory

try:
    from xgboost import XGBRegressor
except ImportError:
    XGBRegressor = None  # type: ignore[assignment,misc]

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Demand Forecasting & Inventory Optimization",
    page_icon="📦",
    layout="wide",
)

RANDOM_STATE = 42

# ─────────────────────────────────────────────────────────────────────────────
# Helper: 30-day future demand forecast  (adapted from notebooks/02_train_model)
# ─────────────────────────────────────────────────────────────────────────────


def _future_row_from_history(
    history_df: pd.DataFrame, item_id: str, next_date, macro_latest: dict
) -> dict:
    item_hist = history_df[history_df["item_id"] == item_id].sort_values("date")
    sales_hist = item_hist["sales"].to_numpy(dtype=float)
    last_row = item_hist.iloc[-1].to_dict()

    def lag(k: int) -> float:
        return float(sales_hist[-k]) if len(sales_hist) >= k else float(sales_hist[-1])

    next_row = dict(last_row)
    next_row.update(
        {
            "item_id": item_id,
            "date": pd.Timestamp(next_date),
            "month": pd.Timestamp(next_date).to_period("M"),
            "sales": np.nan,
            "sell_price": (
                float(item_hist["sell_price"].iloc[-1])
                if "sell_price" in item_hist.columns
                else 0.0
            ),
            "day_of_week": pd.Timestamp(next_date).dayofweek,
            "month_num": pd.Timestamp(next_date).month,
            "week_of_year": int(pd.Timestamp(next_date).isocalendar().week),
            "lag_1": lag(1),
            "lag_7": lag(7),
            "lag_14": lag(14),
            "lag_28": lag(28),
            "rolling_mean_7": float(np.mean(sales_hist[-7:])),
            "rolling_mean_28": float(np.mean(sales_hist[-28:])),
            "rolling_std_7": (
                float(np.std(sales_hist[-7:], ddof=1)) if len(sales_hist[-7:]) > 1 else 0.0
            ),
            "rolling_std_28": (
                float(np.std(sales_hist[-28:], ddof=1))
                if len(sales_hist[-28:]) > 1
                else 0.0
            ),
            "price_change": 0.0,
            "price_rolling_mean": (
                float(item_hist["sell_price"].tail(7).mean())
                if "sell_price" in item_hist.columns
                else 0.0
            ),
        }
    )
    next_row.update(macro_latest)
    return next_row


def forecast_future_demand(
    xgb_result: ModelResult,
    feature_columns: list,
    history_df: pd.DataFrame,
    horizon_days: int = 30,
) -> pd.DataFrame:
    """Iteratively build feature rows one day at a time and predict demand."""
    history = history_df.copy().sort_values(["item_id", "date"])
    item_ids = history["item_id"].drop_duplicates().to_list()
    last_date = pd.to_datetime(history["date"]).max()

    macro_cols = [
        c
        for c in [
            "cpi",
            "retail_sales_total",
            "disposable_income",
            "inflation_rate",
            "retail_growth",
            "income_growth",
        ]
        if c in history.columns
    ]
    macro_latest = (
        history[macro_cols].ffill().bfill().iloc[-1].to_dict() if macro_cols else {}
    )

    forecasts: list = []
    for step in range(1, horizon_days + 1):
        next_date = last_date + pd.Timedelta(days=step)
        step_rows = [
            _future_row_from_history(history, iid, next_date, macro_latest)
            for iid in item_ids
        ]
        step_df = pd.DataFrame(step_rows)
        step_df["predicted_sales"] = np.maximum(
            0,
            xgb_result.model.predict(
                step_df[feature_columns].to_numpy(dtype=np.float32)
            ),
        )
        step_df["sales"] = step_df["predicted_sales"]
        history = pd.concat(
            [history, step_df.reindex(columns=history.columns)], ignore_index=True
        )
        forecasts.append(step_df[["item_id", "date", "predicted_sales"]])

    return pd.concat(forecasts, ignore_index=True)


# ─────────────────────────────────────────────────────────────────────────────
# Cached XGBoost-only training pipeline
# ─────────────────────────────────────────────────────────────────────────────


@st.cache_resource(show_spinner=False)
def run_pipeline(n_items: int, cpi_override) -> tuple:
    """Build dataset, engineer features, train XGBoost. Cached by (n_items, cpi_override)."""
    if XGBRegressor is None:
        raise RuntimeError("xgboost is not installed. Run: pip install xgboost")

    df = build_dataset(max_items=n_items)

    # Inject CPI override before feature engineering so the model sees updated inflation
    if cpi_override is not None:
        df["cpi"] = float(cpi_override)

    features = create_features(df)
    feature_columns = get_feature_columns(features)

    train_df, test_df = temporal_train_test_split(features)
    X_train = train_df[feature_columns].to_numpy(dtype=np.float32)
    y_train = train_df["sales"].to_numpy(dtype=np.float32)
    X_test = test_df[feature_columns].to_numpy(dtype=np.float32)
    y_test = test_df["sales"].to_numpy(dtype=np.float32)

    model = XGBRegressor(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="reg:squarederror",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    xgb_result = ModelResult(
        name="xgboost",
        model=model,
        rmse=rmse_score(y_test, predictions),
        predictions=predictions,
        actual=y_test,
        test_index=test_df.index.to_numpy(),
    )

    return features, feature_columns, xgb_result


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────

st.sidebar.title("⚙️ Controls")
st.sidebar.markdown("---")

n_items = st.sidebar.slider(
    "Number of items", min_value=10, max_value=300, value=100, step=10
)
service_level_pct = st.sidebar.slider(
    "Service level target (%)", min_value=80, max_value=99, value=95
)
service_level = service_level_pct / 100.0
lead_time = st.sidebar.slider("Lead time (days)", min_value=1, max_value=30, value=7)

st.sidebar.markdown("---")
st.sidebar.markdown("**CPI Override** *(optional — simulates inflation scenarios)*")
cpi_raw = st.sidebar.number_input(
    "CPI value (leave 0 to use actual data)",
    min_value=0.0,
    max_value=500.0,
    value=0.0,
    step=0.5,
    format="%.2f",
)
cpi_override = float(cpi_raw) if cpi_raw > 0 else None

if cpi_override:
    st.sidebar.info(f"CPI override active: **{cpi_override:.2f}**")

st.sidebar.markdown("---")
run_button = st.sidebar.button(
    "🚀 Run Forecast", type="primary", use_container_width=True
)

# ─────────────────────────────────────────────────────────────────────────────
# Main header
# ─────────────────────────────────────────────────────────────────────────────

st.title("📦 Demand Forecasting & Inventory Optimization")
st.markdown(
    "XGBoost trained on M5-style Walmart sales data merged with "
    "macroeconomic indicators — CPI, retail sales, and disposable income."
)

# ─────────────────────────────────────────────────────────────────────────────
# Landing message
# ─────────────────────────────────────────────────────────────────────────────

_pipeline_cache = st.session_state.get("_pipeline_ran", False)

if not run_button and not _pipeline_cache:
    st.info(
        "👈 Configure parameters in the sidebar, then click **Run Forecast** to "
        "train the model and generate inventory recommendations."
    )
    st.stop()

# ─────────────────────────────────────────────────────────────────────────────
# Training (cached by Streamlit's cache_resource)
# ─────────────────────────────────────────────────────────────────────────────

with st.spinner("🔄 Building dataset & training XGBoost — this may take a minute…"):
    features, feature_columns, xgb_result = run_pipeline(n_items, cpi_override)

st.session_state["_pipeline_ran"] = True

# ─────────────────────────────────────────────────────────────────────────────
# App explanation block
# ─────────────────────────────────────────────────────────────────────────────

st.info(
    """
**What this app does**

This system predicts future product demand using **XGBoost** — a machine learning model \
trained on historical Walmart sales data plus macroeconomic signals — and converts those \
predictions into **inventory decisions** that minimize cost while keeping products in stock.

**What the model predicts:** daily sales per item. Those predictions flow directly into \
reorder point and safety stock calculations, and into a simulated inventory run to estimate \
total cost and service level.

**How to use it:**
- **Items** — how many product SKUs to include in training (more = slower, more representative)
- **Service level** — the % of customer demand you can fulfill without running out of stock. \
At 95%, you'd expect to meet demand on 95 out of 100 days.
- **Lead time** — days between placing a reorder and receiving stock. Longer lead times require \
more safety stock.
- **CPI override** — manually set the Consumer Price Index to simulate how inflation changes \
purchasing patterns and demand. Leave at 0 to use actual historical CPI.

Adjust the sidebar and click **Run Forecast** to update all results.
"""
)

# ─────────────────────────────────────────────────────────────────────────────
# Inventory optimization & simulation (fast; re-runs when sliders change)
# ─────────────────────────────────────────────────────────────────────────────

inventory = optimize_inventory(
    xgb_result.predictions,
    lead_time=lead_time,
    service_level=service_level,
    rmse_forecast=xgb_result.rmse,
)
simulation = simulate_inventory(
    xgb_result.actual,
    xgb_result.predictions,
    reorder_point=inventory["reorder_point"],
    lead_time=lead_time,
)

# ─────────────────────────────────────────────────────────────────────────────
# Tabs
# ─────────────────────────────────────────────────────────────────────────────

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "📈 Predictions vs Actual",
        "🔍 Feature Importance",
        "🏭 Inventory Decisions",
        "💰 Cost Analysis",
        "🔮 30-Day Forecast",
    ]
)

# ── Tab 1: Predictions vs Actual ──────────────────────────────────────────────
with tab1:
    st.subheader("XGBoost — Predictions vs Actual (holdout period)")

    actual_vals = xgb_result.actual
    pred_vals = xgb_result.predictions
    n_pts = len(actual_vals)
    x_axis = np.arange(n_pts)

    pred_df = pd.DataFrame(
        {"Period": x_axis, "Actual": actual_vals, "Predicted": pred_vals}
    )

    # Sub-sample for display performance when data is very large
    DISPLAY_LIMIT = 600
    if len(pred_df) > DISPLAY_LIMIT:
        step = max(1, len(pred_df) // DISPLAY_LIMIT)
        pred_df = pred_df.iloc[::step].reset_index(drop=True)
        st.caption(
            f"Displaying a {len(pred_df)}-point sample of {n_pts:,} holdout observations."
        )

    fig1 = go.Figure()
    fig1.add_trace(
        go.Scatter(
            x=pred_df["Period"],
            y=pred_df["Actual"],
            mode="lines",
            name="Actual",
            line=dict(color="#2980b9", width=1.5),
        )
    )
    fig1.add_trace(
        go.Scatter(
            x=pred_df["Period"],
            y=pred_df["Predicted"],
            mode="lines",
            name="Predicted",
            line=dict(color="#e74c3c", width=1.5, dash="dot"),
        )
    )
    fig1.update_layout(
        title="Actual vs Predicted Sales — XGBoost",
        xaxis_title="Observation Index",
        yaxis_title="Sales",
        template="plotly_white",
        height=420,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig1, use_container_width=True)

    residuals = xgb_result.actual - xgb_result.predictions
    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Mean Error (Bias)", f"{float(np.mean(residuals)):+.4f}")
    col_b.metric("RMSE", f"{xgb_result.rmse:.4f}")
    col_c.metric("MAE", f"{float(np.mean(np.abs(residuals))):.4f}")

# ── Tab 2: Feature Importance ─────────────────────────────────────────────────
with tab2:
    st.subheader("Feature Importance — Top 15 Features")

    if hasattr(xgb_result.model, "feature_importances_") and feature_columns:
        imp_df = (
            pd.DataFrame(
                {"Feature": feature_columns, "Importance": xgb_result.model.feature_importances_}
            )
            .sort_values("Importance", ascending=False)
            .head(15)
            .sort_values("Importance")  # ascending so highest bar is at the top
        )
        fig2 = px.bar(
            imp_df,
            x="Importance",
            y="Feature",
            orientation="h",
            color="Importance",
            color_continuous_scale="Blues",
            title="XGBoost Feature Importance (gain)",
        )
        fig2.update_layout(
            template="plotly_white", height=480, coloraxis_showscale=False
        )
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("Feature importances not available — retrain the model to populate this chart.")

# ── Tab 3: Inventory Decisions ────────────────────────────────────────────────
with tab3:
    st.subheader("Inventory Decisions")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Reorder Point", f"{inventory['reorder_point']:.1f} units")
    c2.metric("Safety Stock", f"{inventory['safety_stock']:.1f} units")
    c3.metric("Demand During Lead Time", f"{inventory['demand_during_lead']:.1f} units")
    c4.metric("Lead Time", f"{lead_time} day{'s' if lead_time != 1 else ''}")

    st.markdown(
        f"**Service Level Target:** {service_level_pct}% &nbsp;|&nbsp; "
        f"**Forecast RMSE (used for safety stock):** {inventory['forecast_rmse']:.4f}"
    )
    st.markdown("---")
    st.subheader("How Inventory Moves Over Time")

    # ── Build the annotated inventory trace chart ────────────────────────────
    trace_arr = np.array(simulation["inventory_trace"], dtype=float)
    n_days = len(trace_arr)
    rop = inventory["reorder_point"]

    # Limit display to 200 days for readability (patterns repeat after that)
    TRACE_DISPLAY = 200
    if n_days > TRACE_DISPLAY:
        display_arr = trace_arr[:TRACE_DISPLAY]
        display_note = f" (first {TRACE_DISPLAY} of {n_days:,} simulated days shown)"
    else:
        display_arr = trace_arr
        display_note = ""
    display_days = np.arange(len(display_arr))

    # Detect reorder trigger days: first crossing below reorder point from above
    reorder_days = [
        i for i in range(1, len(display_arr))
        if display_arr[i] < rop and display_arr[i - 1] >= rop
    ]

    # Detect stockout days: inventory at or near zero
    stockout_days = [i for i in range(len(display_arr)) if display_arr[i] < 0.01]

    fig3 = go.Figure()

    # 1 — Filled inventory area
    fig3.add_trace(
        go.Scatter(
            x=display_days,
            y=display_arr,
            mode="lines",
            name="Inventory on Hand",
            line=dict(color="#27ae60", width=2),
            fill="tozeroy",
            fillcolor="rgba(39,174,96,0.13)",
        )
    )

    # 2 — Reorder point line
    fig3.add_hline(
        y=rop,
        line=dict(color="#e74c3c", dash="dash", width=2),
        annotation_text=f"Reorder Point = {rop:.0f} units",
        annotation_position="top right",
        annotation_font=dict(color="#c0392b", size=12),
    )

    # 3 — Reorder trigger markers (orange triangles ▼)
    #     First one gets a label; remaining ones get smaller silent markers.
    if reorder_days:
        fig3.add_trace(
            go.Scatter(
                x=[reorder_days[0]],
                y=[display_arr[reorder_days[0]]],
                mode="markers+text",
                name="Order Placed",
                marker=dict(symbol="triangle-down", size=15, color="#e67e22"),
                text=["Order placed"],
                textposition="top center",
                textfont=dict(color="#e67e22", size=11),
            )
        )
        if len(reorder_days) > 1:
            fig3.add_trace(
                go.Scatter(
                    x=reorder_days[1:],
                    y=[display_arr[d] for d in reorder_days[1:]],
                    mode="markers",
                    name="",
                    showlegend=False,
                    marker=dict(symbol="triangle-down", size=10, color="#e67e22", opacity=0.7),
                )
            )

    # 4 — Stockout markers (red ✕) — only annotate the first
    if stockout_days:
        fig3.add_trace(
            go.Scatter(
                x=[stockout_days[0]],
                y=[max(rop * 0.05, 0.5)],  # just above zero so it's visible
                mode="markers+text",
                name="Stockout",
                marker=dict(
                    symbol="x", size=16, color="#c0392b", line=dict(width=3, color="#c0392b")
                ),
                text=["⚠️ Stockout"],
                textposition="top center",
                textfont=dict(color="#c0392b", size=11),
            )
        )
        if len(stockout_days) > 1:
            fig3.add_trace(
                go.Scatter(
                    x=stockout_days[1:],
                    y=[max(rop * 0.05, 0.5)] * (len(stockout_days) - 1),
                    mode="markers",
                    name="",
                    showlegend=False,
                    marker=dict(
                        symbol="x", size=11, color="#c0392b",
                        line=dict(width=2, color="#c0392b"), opacity=0.7
                    ),
                )
            )

    fig3.update_layout(
        title=f"Inventory Level Over Time{display_note}",
        xaxis_title="Day",
        yaxis_title="Units on Hand",
        template="plotly_white",
        height=430,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        yaxis=dict(rangemode="tozero"),
    )
    st.plotly_chart(fig3, use_container_width=True)

    # Plain-English chart explanation
    st.markdown(
        "> 📖 **How to read this chart:** The green area shows how many units are in stock "
        "each day. The red dashed line is the **reorder point** — when inventory falls below "
        "this level, a new order is automatically placed (shown by the 🔶 orange triangles). "
        "The order arrives after the lead time you set. If inventory hits zero before the "
        "order arrives, a **stockout** occurs (shown by the ✕ red markers) — meaning some "
        "customer demand goes unfulfilled that day."
    )

    sc1, sc2 = st.columns(2)
    sc1.metric("Stockout Events", simulation["stockouts"])
    sc2.metric("Service Level Achieved", f"{simulation['service_level']:.2%}")

# ── Tab 4: Cost Analysis ──────────────────────────────────────────────────────
with tab4:
    st.subheader("Cost Analysis")

    # Estimate component costs (simulation returns only the total)
    holding_rate = 1.0   # $ per unit per period
    stockout_rate = 5.0  # $ per unit short

    holding_raw = float(np.sum(simulation["inventory_trace"])) * holding_rate
    stockout_raw = (
        simulation["stockouts"]
        * stockout_rate
        * max(float(np.mean(xgb_result.actual)), 1.0)
    )
    total_sim = simulation["total_cost"]

    component_sum = holding_raw + stockout_raw
    if component_sum > 0:
        scale = total_sim / component_sum
        holding_est = holding_raw * scale
        stockout_est = stockout_raw * scale
    else:
        holding_est = total_sim * 0.7
        stockout_est = total_sim * 0.3

    m1, m2, m3 = st.columns(3)
    m1.metric("Total Simulation Cost", f"${total_sim:,.2f}")
    m2.metric("Holding Cost (est.)", f"${holding_est:,.2f}")
    m3.metric("Stockout Cost (est.)", f"${stockout_est:,.2f}")

    col_pie, col_bar = st.columns(2)

    with col_pie:
        fig4a = go.Figure(
            go.Pie(
                labels=["Holding Cost", "Stockout Cost"],
                values=[max(holding_est, 0.01), max(stockout_est, 0.01)],
                marker=dict(colors=["#3498db", "#e74c3c"]),
                hole=0.4,
                textinfo="label+percent",
            )
        )
        fig4a.update_layout(
            title="Cost Breakdown", template="plotly_white", height=360
        )
        st.plotly_chart(fig4a, use_container_width=True)

    with col_bar:
        cost_df = pd.DataFrame(
            {
                "Category": ["Holding Cost", "Stockout Cost", "Total Cost"],
                "Amount ($)": [holding_est, stockout_est, total_sim],
            }
        )
        fig4b = px.bar(
            cost_df,
            x="Category",
            y="Amount ($)",
            color="Category",
            color_discrete_map={
                "Holding Cost": "#3498db",
                "Stockout Cost": "#e74c3c",
                "Total Cost": "#f39c12",
            },
            text_auto="$.2f",
            title="Cost Components",
        )
        fig4b.update_layout(
            template="plotly_white", height=360, showlegend=False
        )
        st.plotly_chart(fig4b, use_container_width=True)

    delta_pct = simulation["service_level"] - service_level
    st.metric(
        "Service Level Achieved",
        f"{simulation['service_level']:.2%}",
        delta=f"{delta_pct:+.2%} vs {service_level_pct}% target",
        delta_color="normal",
    )

# ── Tab 5: 30-Day Forecast ────────────────────────────────────────────────────
with tab5:
    st.subheader("30-Day Future Demand Forecast")
    st.markdown(
        "Aggregate predicted daily demand across all items over the next 30 days, "
        "generated by iteratively feeding predictions back as lag features."
    )

    with st.spinner("Generating 30-day rolling forecast…"):
        future_demand = forecast_future_demand(
            xgb_result=xgb_result,
            feature_columns=feature_columns,
            history_df=features,
            horizon_days=30,
        )

    future_summary = (
        future_demand.groupby("date", as_index=False)["predicted_sales"]
        .sum()
        .sort_values("date")
    )
    future_summary["date"] = pd.to_datetime(future_summary["date"])

    rolling7 = future_summary["predicted_sales"].rolling(7, min_periods=1).mean()

    fig5 = go.Figure()
    fig5.add_trace(
        go.Scatter(
            x=future_summary["date"],
            y=future_summary["predicted_sales"],
            mode="lines+markers",
            name="Daily Forecast",
            line=dict(color="#8e44ad", width=2),
            marker=dict(size=5),
            fill="tozeroy",
            fillcolor="rgba(142,68,173,0.10)",
        )
    )
    fig5.add_trace(
        go.Scatter(
            x=future_summary["date"],
            y=rolling7,
            mode="lines",
            name="7-Day Rolling Avg",
            line=dict(color="#e67e22", width=2, dash="dash"),
        )
    )
    fig5.update_layout(
        title="Aggregate Predicted Demand — Next 30 Days",
        xaxis_title="Date",
        yaxis_title="Predicted Units Sold",
        template="plotly_white",
        height=440,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig5, use_container_width=True)

    col_tbl, col_kpi = st.columns([2, 1])

    with col_tbl:
        st.dataframe(
            future_summary.rename(
                columns={"date": "Date", "predicted_sales": "Predicted Sales"}
            )
            .assign(**{"Predicted Sales": lambda d: d["Predicted Sales"].round(2)})
            .reset_index(drop=True),
            use_container_width=True,
            hide_index=True,
        )

    with col_kpi:
        total_30 = future_summary["predicted_sales"].sum()
        avg_daily = future_summary["predicted_sales"].mean()
        peak_day = future_summary.loc[
            future_summary["predicted_sales"].idxmax(), "date"
        ]
        st.metric("Total Demand (30 days)", f"{total_30:,.0f} units")
        st.metric("Avg Daily Demand", f"{avg_daily:,.1f} units")
        st.metric("Peak Demand Date", str(peak_day.date()))
