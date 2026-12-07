"""Management Decision-Support Web Application for E-Commerce Profitability."""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from analytics import (
    REQUIRED_COLUMNS,
    DatasetValidationError,
    ScenarioInputs,
    compute_kpis,
    generate_management_insights,
    load_and_clean_csv,
    simulate_scenario,
    solve_goal_seek,
    summarize_by_dimension,
)

st.set_page_config(
    page_title="Profitability Studio",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

IOS_BLUE = "#007AFF"
IOS_GREEN = "#34C759"
IOS_RED = "#FF3B30"
IOS_ORANGE = "#FF9500"
IOS_INDIGO = "#5856D6"
IOS_TEAL = "#30B0C7"
IOS_INK = "#1D1D1F"
IOS_MUTED = "#6E6E73"


def _inject_ios_styles() -> None:
    """Inject clean Apple / iOS-inspired CSS styling."""
    st.markdown(
        """
        <style>
        :root {
            --ios-bg: #F5F5F7;
            --ios-card: #FFFFFF;
            --ios-ink: #1D1D1F;
            --ios-muted: #6E6E73;
            --ios-blue: #007AFF;
            --ios-border: rgba(0, 0, 0, 0.06);
        }

        html, body, [class*="css"], .stApp {
            font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", "Helvetica Neue", Arial, sans-serif;
            color: var(--ios-ink);
            background-color: var(--ios-bg);
            -webkit-font-smoothing: antialiased;
        }

        /* Hide Streamlit's top colored bar for a clean iOS header */
        div[data-testid="stDecoration"] {
            display: none;
        }

        .block-container {
            padding-top: 1.8rem;
            padding-bottom: 3rem;
            max-width: 1280px;
        }

        /* Sidebar */
        section[data-testid="stSidebar"] {
            background-color: rgba(255, 255, 255, 0.88);
            backdrop-filter: blur(20px);
            border-right: 1px solid var(--ios-border);
        }

        /* Headings */
        h1 {
            font-weight: 700 !important;
            letter-spacing: -0.028em !important;
            color: var(--ios-ink) !important;
            font-size: 2.05rem !important;
        }
        h2, h3 {
            font-weight: 600 !important;
            letter-spacing: -0.02em !important;
            color: var(--ios-ink) !important;
        }

        /* iOS Card look for metrics */
        div[data-testid="stMetric"] {
            background-color: var(--ios-card);
            border: 1px solid var(--ios-border);
            border-radius: 18px;
            padding: 16px 18px;
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.035);
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }
        div[data-testid="stMetric"]:hover {
            transform: translateY(-1px);
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.06);
        }
        div[data-testid="stMetricLabel"] {
            font-size: 0.78rem !important;
            font-weight: 600 !important;
            color: var(--ios-muted) !important;
            text-transform: uppercase;
            letter-spacing: 0.03em;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.55rem !important;
            font-weight: 700 !important;
            color: var(--ios-ink) !important;
            font-variant-numeric: tabular-nums;
            letter-spacing: -0.02em;
        }

        /* iOS Segmented Control style for tabs */
        div[data-baseweb="tab-list"] {
            background-color: rgba(118, 118, 128, 0.12);
            padding: 4px;
            border-radius: 14px;
            gap: 4px;
            border-bottom: none !important;
        }
        button[data-baseweb="tab"] {
            border-radius: 10px !important;
            padding: 8px 16px !important;
            font-weight: 600 !important;
            font-size: 0.9rem !important;
            color: var(--ios-muted) !important;
            border: none !important;
            background: transparent !important;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            background-color: #FFFFFF !important;
            color: var(--ios-ink) !important;
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.08) !important;
        }
        div[data-baseweb="tab-highlight"] {
            display: none !important;
        }

        /* Alerts, Expanders, Dataframes, Charts */
        div[data-testid="stAlert"] {
            border-radius: 16px !important;
            border: 1px solid var(--ios-border) !important;
            box-shadow: 0 2px 12px rgba(0, 0, 0, 0.03);
        }
        details[data-testid="stExpander"] {
            background-color: var(--ios-card);
            border: 1px solid var(--ios-border) !important;
            border-radius: 16px !important;
            box-shadow: 0 2px 12px rgba(0, 0, 0, 0.025);
        }
        div[data-testid="stPlotlyChart"], div[data-testid="stDataFrame"] {
            background-color: var(--ios-card);
            border: 1px solid var(--ios-border);
            border-radius: 18px;
            padding: 12px;
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.03);
        }

        /* Insight cards */
        .ios-card {
            background: #FFFFFF;
            border: 1px solid rgba(0, 0, 0, 0.06);
            border-radius: 18px;
            padding: 18px 20px;
            margin-bottom: 12px;
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.035);
        }
        .ios-card-title {
            font-size: 1.0rem;
            font-weight: 600;
            color: #1D1D1F;
            margin-bottom: 6px;
            letter-spacing: -0.01em;
        }
        .ios-card-body {
            font-size: 0.92rem;
            color: #48484A;
            line-height: 1.5;
        }
        .ios-pill {
            display: inline-block;
            background: rgba(0, 122, 255, 0.1);
            color: #007AFF;
            font-size: 0.78rem;
            font-weight: 600;
            padding: 4px 10px;
            border-radius: 999px;
            margin-bottom: 10px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _style_plotly(fig: go.Figure, height: int = 380) -> go.Figure:
    """Apply clean Apple-inspired layout defaults to Plotly figures."""
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="-apple-system, BlinkMacSystemFont, SF Pro Text, Helvetica Neue, sans-serif",
            color=IOS_INK,
            size=12,
        ),
        title_font=dict(size=15, color=IOS_INK),
        margin=dict(l=12, r=12, t=42, b=12),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            title_text="",
        ),
    )
    fig.update_xaxes(showgrid=False, linecolor="rgba(0,0,0,0.08)", tickfont=dict(color=IOS_MUTED))
    fig.update_yaxes(
        gridcolor="rgba(0,0,0,0.05)",
        zerolinecolor="rgba(0,0,0,0.12)",
        tickfont=dict(color=IOS_MUTED),
    )
    return fig


def _clear_session_data() -> None:
    """Remove uploaded dataset and derived state from the current session."""
    for key in ("dataset", "dq_report", "file_sig"):
        st.session_state.pop(key, None)


def _format_inr(value: float) -> str:
    return f"₹{value:,.0f}"


def _render_upload_screen() -> None:
    st.markdown('<span class="ios-pill">Session-Only • In-Memory Analytics</span>', unsafe_allow_html=True)
    st.title("Profitability Studio")
    st.markdown(
        '<p style="color:#6E6E73;font-size:1.05rem;margin-top:-8px;margin-bottom:20px;">'
        "Executive decision-support for e-commerce margins, returns, delivery performance, and scenario planning."
        "</p>",
        unsafe_allow_html=True,
    )
    st.warning(
        "Privacy Notice: This is a public classroom application. "
        "Do not upload confidential, proprietary, or personal customer data."
    )
    st.markdown(
        """
        <div class="ios-card">
            <div class="ios-card-title">Upload an Orders CSV to Begin</div>
            <div class="ios-card-body">
                Use <strong>Upload Orders CSV</strong> in the left sidebar to analyze any compatible dataset.
                Your file is processed strictly in server memory for this session only and is never written to disk,
                logged, or shared across users.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    with st.expander("Expected CSV Columns", expanded=False):
        st.write(", ".join(f"`{col}`" for col in REQUIRED_COLUMNS))


def _handle_upload(uploaded_file) -> tuple[pd.DataFrame, object] | None:
    if uploaded_file is None:
        _clear_session_data()
        return None

    raw_bytes = uploaded_file.getvalue()
    file_sig = (
        uploaded_file.name,
        len(raw_bytes),
        hashlib.sha256(raw_bytes).hexdigest(),
    )

    if st.session_state.get("file_sig") != file_sig:
        _clear_session_data()
        try:
            df, report = load_and_clean_csv(raw_bytes)
        except DatasetValidationError as exc:
            st.error(f"Invalid dataset: {exc}")
            return None
        st.session_state["dataset"] = df
        st.session_state["dq_report"] = report
        st.session_state["file_sig"] = file_sig

    return st.session_state["dataset"], st.session_state["dq_report"]


def _apply_sidebar_filters(df: pd.DataFrame) -> pd.DataFrame:
    st.sidebar.markdown("---")
    st.sidebar.subheader("Segment Filters")

    min_date = df["Order_Date"].min().date()
    max_date = df["Order_Date"].max().date()
    date_sel = st.sidebar.date_input(
        "Order Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )
    if isinstance(date_sel, tuple) and len(date_sel) == 2:
        start_d, end_d = date_sel
    else:
        start_d = end_d = date_sel

    cities = sorted(df["City"].unique().tolist())
    sel_cities = st.sidebar.multiselect("City", options=cities, default=cities)

    categories = sorted(df["Category"].unique().tolist())
    sel_categories = st.sidebar.multiselect("Category", options=categories, default=categories)

    products = sorted(df["Product"].unique().tolist())
    sel_products = st.sidebar.multiselect("Product", options=products, default=products)

    channels = sorted(df["Sales_Channel"].unique().tolist())
    sel_channels = st.sidebar.multiselect("Sales Channel", options=channels, default=channels)

    campaigns = sorted(df["Campaign"].unique().tolist())
    sel_campaigns = st.sidebar.multiselect("Campaign", options=campaigns, default=campaigns)

    ret_filter = st.sidebar.radio(
        "Return Status",
        options=["All Orders", "Kept (Not Returned)", "Returned Only"],
        index=0,
    )

    mask = (
        (df["Order_Date"].dt.date >= start_d)
        & (df["Order_Date"].dt.date <= end_d)
        & (df["City"].isin(sel_cities))
        & (df["Category"].isin(sel_categories))
        & (df["Product"].isin(sel_products))
        & (df["Sales_Channel"].isin(sel_channels))
        & (df["Campaign"].isin(sel_campaigns))
    )
    if ret_filter == "Kept (Not Returned)":
        mask &= ~df["Is_Returned"]
    elif ret_filter == "Returned Only":
        mask &= df["Is_Returned"]

    return df.loc[mask].copy()


def _render_overview_tab(df: pd.DataFrame) -> None:
    kpis = compute_kpis(df)

    r1c1, r1c2, r1c3 = st.columns(3)
    r1c1.metric("Gross Sales", _format_inr(kpis["gross_sales"]))
    r1c2.metric("Realized Net Revenue", _format_inr(kpis["realized_revenue"]))
    r1c3.metric("Contribution Profit", _format_inr(kpis["contribution_profit"]))

    r2c1, r2c2, r2c3 = st.columns(3)
    r2c1.metric("Profit Margin (Realized)", f"{kpis['profit_margin_realized_pct']:.2f}%")
    r2c2.metric("Return Rate", f"{kpis['return_rate_pct']:.2f}%")
    rating_str = f"{kpis['avg_rating']:.2f} / 5" if pd.notna(kpis["avg_rating"]) else "N/A"
    r2c3.metric("Customer Rating", rating_str, f"{kpis['late_delivery_rate_pct']:.1f}% late")

    with st.expander("Financial Definitions & Mathematical Reconciliation", expanded=False):
        st.markdown(
            f"""
            - **Gross Sales**: `Units × List_Price_INR` = **{_format_inr(kpis['gross_sales'])}**
            - **Billed Net Sales**: Gross Sales after discounts (`Gross_Sales_INR − Discount_Amount`) = **{_format_inr(kpis['billed_net_sales'])}**
            - **Realized Net Revenue**: Billed Net Sales on **non-returned** orders (returned orders are refunded) = **{_format_inr(kpis['realized_revenue'])}**
            - **COGS**: `Units × Unit_Cost_INR` across all shipped orders = **{_format_inr(kpis['cogs'])}**
            - **Delivery Cost**: Outbound logistics across all orders = **{_format_inr(kpis['delivery_cost'])}**
            - **Return Handling Cost**: Reverse logistics/restocking on returned orders = **{_format_inr(kpis['return_handling_cost'])}**
            - **Contribution Profit**: `Realized Net Revenue − COGS − Delivery Cost − Return Handling Cost` = **{_format_inr(kpis['contribution_profit'])}**
            - **Primary Profit Margin Denominator**: **Realized Net Revenue** ({kpis['profit_margin_realized_pct']:.2f}%). On Billed Net Sales, margin is {kpis['profit_margin_billed_pct']:.2f}%.
            """
        )

    col_left, col_right = st.columns([1.15, 1.0])
    with col_left:
        wf = go.Figure(
            go.Waterfall(
                orientation="v",
                measure=[
                    "absolute",
                    "relative",
                    "total",
                    "relative",
                    "total",
                    "relative",
                    "relative",
                    "relative",
                    "total",
                ],
                x=[
                    "Gross Sales",
                    "Discounts",
                    "Billed Net",
                    "Refunded",
                    "Realized Rev",
                    "COGS",
                    "Delivery",
                    "Return Cost",
                    "Profit",
                ],
                y=[
                    kpis["gross_sales"],
                    -kpis["discount_amount"],
                    0,
                    -kpis["refunded_sales"],
                    0,
                    -kpis["cogs"],
                    -kpis["delivery_cost"],
                    -kpis["return_handling_cost"],
                    0,
                ],
                increasing={"marker": {"color": IOS_GREEN}},
                decreasing={"marker": {"color": IOS_RED}},
                totals={"marker": {"color": IOS_BLUE}},
                connector={"line": {"color": "rgba(0,0,0,0.15)"}},
            )
        )
        wf.update_layout(title="Profitability Reconciliation Waterfall")
        st.plotly_chart(_style_plotly(wf, height=400), use_container_width=True, config={"displayModeBar": False})

    with col_right:
        daily = (
            df.groupby(df["Order_Date"].dt.date)
            .agg(
                Realized_Revenue_INR=("Realized_Revenue_INR", "sum"),
                Contribution_Profit_INR=("Contribution_Profit_INR", "sum"),
            )
            .reset_index()
            .rename(columns={"Order_Date": "Date"})
        )
        fig_daily = px.line(
            daily,
            x="Date",
            y=["Realized_Revenue_INR", "Contribution_Profit_INR"],
            color_discrete_sequence=[IOS_BLUE, IOS_GREEN],
            title="Daily Realized Revenue vs Contribution Profit",
            labels={"value": "INR (₹)", "variable": ""},
        )
        st.plotly_chart(_style_plotly(fig_daily, height=400), use_container_width=True, config={"displayModeBar": False})

    st.subheader("Management Insights")
    insights = generate_management_insights(df)
    cols = st.columns(2)
    for idx, item in enumerate(insights):
        with cols[idx % 2]:
            st.markdown(
                f"""
                <div class="ios-card">
                    <div class="ios-card-title">{item['title']}</div>
                    <div class="ios-card-body">{item['detail']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _render_diagnostics_tab(df: pd.DataFrame) -> None:
    dim = st.selectbox(
        "Breakdown Dimension",
        options=["Campaign", "Category", "Product", "Sales_Channel", "City"],
        index=0,
    )
    summary = summarize_by_dimension(df, dim)

    c1, c2 = st.columns(2)
    with c1:
        fig_bar = px.bar(
            summary,
            x=dim,
            y="Contribution_Profit_INR",
            color="Profit_Margin_Pct",
            color_continuous_scale=[[0, IOS_RED], [0.5, IOS_ORANGE], [1, IOS_GREEN]],
            title=f"Contribution Profit & Margin by {dim}",
            labels={"Contribution_Profit_INR": "Contribution Profit (₹)", "Profit_Margin_Pct": "Margin (%)"},
        )
        st.plotly_chart(_style_plotly(fig_bar, height=380), use_container_width=True, config={"displayModeBar": False})

    with c2:
        fig_scat = px.scatter(
            summary,
            x="Return_Rate_Pct",
            y="Profit_Margin_Pct",
            size="Realized_Revenue_INR",
            color="Avg_Discount_Pct",
            text=dim,
            color_continuous_scale=[[0, IOS_BLUE], [0.5, IOS_ORANGE], [1, IOS_RED]],
            title=f"Margin vs Return Rate by {dim}",
            labels={
                "Return_Rate_Pct": "Return Rate (%)",
                "Profit_Margin_Pct": "Profit Margin (%)",
                "Avg_Discount_Pct": "Avg Discount (%)",
            },
        )
        fig_scat.update_traces(textposition="top center")
        st.plotly_chart(_style_plotly(fig_scat, height=380), use_container_width=True, config={"displayModeBar": False})

    st.dataframe(
        summary.style.format(
            {
                "Orders": "{:,}",
                "Units": "{:,}",
                "Gross_Sales_INR": "₹{:,.0f}",
                "Billed_Net_Sales_INR": "₹{:,.0f}",
                "Realized_Revenue_INR": "₹{:,.0f}",
                "Contribution_Profit_INR": "₹{:,.0f}",
                "Profit_Margin_Pct": "{:.2f}%",
                "Avg_Discount_Pct": "{:.1f}%",
                "Return_Rate_Pct": "{:.2f}%",
                "Late_Delivery_Pct": "{:.1f}%",
                "Avg_Rating": "{:.2f}",
            }
        ),
        use_container_width=True,
    )

    d1, d2 = st.columns(2)
    with d1:
        bins = [-0.01, 10, 20, 30, 40, 100]
        labels = ["0–10%", "10–20%", "20–30%", "30–40%", ">40%"]
        temp = df.copy()
        temp["Discount_Tier"] = pd.cut(temp["Discount_Pct"], bins=bins, labels=labels)
        tier_df = (
            temp.groupby("Discount_Tier", observed=False)
            .agg(
                Orders=("Order_ID", "count"),
                Realized_Revenue=("Realized_Revenue_INR", "sum"),
                Profit=("Contribution_Profit_INR", "sum"),
                Return_Rate_Pct=("Is_Returned", lambda s: s.mean() * 100.0),
            )
            .reset_index()
        )
        tier_df["Margin_Pct"] = np.where(
            tier_df["Realized_Revenue"] > 0,
            tier_df["Profit"] / tier_df["Realized_Revenue"] * 100.0,
            0.0,
        )
        fig_tier = px.bar(
            tier_df,
            x="Discount_Tier",
            y="Margin_Pct",
            color="Return_Rate_Pct",
            color_continuous_scale=[[0, IOS_BLUE], [1, IOS_RED]],
            title="Discount Tier vs Profit Margin",
            labels={"Margin_Pct": "Profit Margin (%)", "Discount_Tier": "Discount Tier"},
        )
        st.plotly_chart(_style_plotly(fig_tier, height=340), use_container_width=True, config={"displayModeBar": False})

    with d2:
        sla_df = (
            df.assign(Delivery_Status=np.where(df["Is_Late"], "Late", "On-Time"))
            .groupby("Delivery_Status")
            .agg(
                Orders=("Order_ID", "count"),
                Return_Rate_Pct=("Is_Returned", lambda s: s.mean() * 100.0),
                Avg_Rating=("Customer_Rating", "mean"),
            )
            .reset_index()
        )
        fig_sla = px.bar(
            sla_df,
            x="Delivery_Status",
            y="Return_Rate_Pct",
            text=sla_df["Return_Rate_Pct"].map(lambda v: f"{v:.1f}%"),
            color="Delivery_Status",
            color_discrete_map={"Late": IOS_RED, "On-Time": IOS_GREEN},
            title="Delivery SLA vs Return Rate",
            labels={"Return_Rate_Pct": "Return Rate (%)"},
        )
        fig_sla.update_layout(showlegend=False)
        st.plotly_chart(_style_plotly(fig_sla, height=340), use_container_width=True, config={"displayModeBar": False})


def _render_scenario_tab(df: pd.DataFrame) -> None:
    st.info(
        "Scenario & Goal-Seeking Disclaimer: Projections below are hypothetical estimates "
        "computed from your selected levers without double-counting. Historical associations "
        "are not assumed to be causal, and projected gains are not guaranteed."
    )

    s1, s2 = st.columns(2)
    target_camp = s1.selectbox(
        "Target Campaign Scope",
        options=["All"] + sorted(df["Campaign"].unique().tolist()),
        index=0,
    )
    target_cat = s2.selectbox(
        "Target Category Scope",
        options=["All"] + sorted(df["Category"].unique().tolist()),
        index=0,
    )

    c1, c2, c3 = st.columns(3)
    disc_delta = c1.slider("Discount Adjustment (percentage points)", -25.0, 10.0, 0.0, 0.5)
    ret_red = c2.slider("Return Rate Reduction (%)", 0.0, 75.0, 0.0, 1.0)
    unit_cost_chg = c3.slider("Unit Cost (COGS) Change (%)", -25.0, 15.0, 0.0, 0.5)

    c4, c5, c6 = st.columns(3)
    del_cost_chg = c4.slider("Delivery Cost Change (%)", -35.0, 20.0, 0.0, 0.5)
    ret_hand_chg = c5.slider("Return Handling Cost Change (%)", -50.0, 20.0, 0.0, 1.0)
    vol_elas = c6.slider(
        "Demand Elasticity to Discount Change (0 = fixed volume)",
        -1.5,
        0.0,
        0.0,
        0.1,
    )

    inputs = ScenarioInputs(
        discount_delta_pp=disc_delta,
        return_reduction_pct=ret_red,
        unit_cost_change_pct=unit_cost_chg,
        delivery_cost_change_pct=del_cost_chg,
        return_handling_change_pct=ret_hand_chg,
        volume_elasticity=vol_elas,
        target_campaign=target_camp,
        target_category=target_cat,
    )
    res = simulate_scenario(df, inputs)
    base, scen, delta = res["baseline"], res["scenario"], res["delta"]

    st.subheader("Actual Baseline vs Hypothetical Scenario")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Contribution Profit",
        _format_inr(scen["contribution_profit"]),
        f"{delta['contribution_profit']:+,.0f} INR",
    )
    m2.metric(
        "Profit Margin (Realized)",
        f"{scen['profit_margin_realized_pct']:.2f}%",
        f"{delta['profit_margin_realized_pct']:+.2f} pp",
    )
    m3.metric(
        "Realized Net Revenue",
        _format_inr(scen["realized_revenue"]),
        f"{delta['realized_revenue']:+,.0f} INR",
    )
    m4.metric(
        "Return Rate",
        f"{scen['return_rate_pct']:.2f}%",
        f"{delta['return_rate_pct']:+.2f} pp",
        delta_color="inverse",
    )

    comp_df = pd.DataFrame(
        {
            "Metric": ["Realized Revenue", "COGS", "Delivery + Return Handling", "Contribution Profit"],
            "Actual Baseline": [
                base["realized_revenue"],
                base["cogs"],
                base["delivery_cost"] + base["return_handling_cost"],
                base["contribution_profit"],
            ],
            "Hypothetical Scenario": [
                scen["realized_revenue"],
                scen["cogs"],
                scen["delivery_cost"] + scen["return_handling_cost"],
                scen["contribution_profit"],
            ],
        }
    )
    fig_comp = px.bar(
        comp_df.melt(id_vars="Metric", var_name="Case", value_name="INR"),
        x="Metric",
        y="INR",
        color="Case",
        barmode="group",
        color_discrete_map={"Actual Baseline": "#AEAEB2", "Hypothetical Scenario": IOS_BLUE},
        title="Baseline vs Scenario Financial Comparison",
    )
    st.plotly_chart(_style_plotly(fig_comp, height=340), use_container_width=True, config={"displayModeBar": False})

    st.subheader("Goal-Seeking Analysis")
    g1, g2 = st.columns(2)
    goal_metric_label = g1.radio(
        "Target Metric",
        options=["Contribution Profit (INR)", "Profit Margin on Realized Revenue (%)"],
        horizontal=True,
    )
    goal_metric = "profit" if "INR" in goal_metric_label else "margin"
    default_target = (
        round(base["contribution_profit"] * 1.25, -3)
        if goal_metric == "profit"
        else round(base["profit_margin_realized_pct"] + 5.0, 1)
    )
    target_val = g2.number_input(
        "Target Value",
        value=float(default_target),
        step=1000.0 if goal_metric == "profit" else 0.5,
    )

    with st.expander("Intervention Limits for Goal-Seeking", expanded=False):
        b1, b2, b3, b4, b5 = st.columns(5)
        max_disc = b1.number_input("Max Discount Cut (pp)", 0.0, 50.0, 15.0, 1.0)
        max_ret = b2.number_input("Max Return Cut (%)", 0.0, 90.0, 50.0, 5.0)
        max_cogs = b3.number_input("Max Unit Cost Cut (%)", 0.0, 40.0, 15.0, 1.0)
        max_del = b4.number_input("Max Delivery Cut (%)", 0.0, 50.0, 20.0, 1.0)
        max_rh = b5.number_input("Max Return Handling Cut (%)", 0.0, 80.0, 30.0, 5.0)

    bounds = {
        "max_discount_cut_pp": max_disc,
        "max_return_cut_pct": max_ret,
        "max_unit_cost_cut_pct": max_cogs,
        "max_delivery_cut_pct": max_del,
        "max_return_handling_cut_pct": max_rh,
    }
    goal_res = solve_goal_seek(
        df,
        metric=goal_metric,
        target_value=target_val,
        bounds=bounds,
        volume_elasticity=vol_elas,
        target_campaign=target_camp,
        target_category=target_cat,
    )

    status = goal_res["status"]
    if status == "already_achieved":
        st.success(goal_res["message"])
    elif status == "proven_unattainable":
        st.error(
            f"{goal_res['message']} Maximum achievable within these limits: "
            f"{goal_res['max_achievable']:,.2f}."
        )
    elif status == "search_not_found":
        st.warning(
            f"{goal_res['message']} Best boundary value observed: {goal_res['max_achievable']:,.2f}."
        )
    elif status == "achievable":
        bal: ScenarioInputs = goal_res["balanced_inputs"]
        bal_scen = goal_res["balanced_result"]["scenario"]
        st.success(
            f"Target achievable! A balanced multi-lever plan reaches "
            f"{bal_scen['contribution_profit']:,.0f} INR ({bal_scen['profit_margin_realized_pct']:.2f}% margin)."
        )
        st.markdown(
            f"- **Discount Cut**: `{bal.discount_delta_pp:+.2f} pp` | "
            f"**Return Rate Reduction**: `{bal.return_reduction_pct:.1f}%` | "
            f"**Unit Cost Change**: `{bal.unit_cost_change_pct:+.2f}%` | "
            f"**Delivery Cost Change**: `{bal.delivery_cost_change_pct:+.2f}%` | "
            f"**Return Handling Change**: `{bal.return_handling_change_pct:+.2f}%`"
        )
        st.markdown("**Single-Lever Feasibility (if acting on one lever alone):**")
        st.dataframe(pd.DataFrame(goal_res["single_levers"]), use_container_width=True)


def _render_actions_tab(df: pd.DataFrame, report) -> None:
    st.subheader("Prioritized Managerial Action Plan")
    actions: list[dict[str, str]] = []

    camp = summarize_by_dimension(df, "Campaign")
    if not camp.empty:
        worst_c = camp.iloc[0]
        actions.append(
            {
                "Priority": "1 (High)",
                "Focus Area": f"Campaign: {worst_c['Campaign']}",
                "Current Issue": (
                    f"Profit ₹{worst_c['Contribution_Profit_INR']:,.0f} ({worst_c['Profit_Margin_Pct']:.1f}% margin), "
                    f"{worst_c['Avg_Discount_Pct']:.1f}% avg discount, {worst_c['Late_Delivery_Pct']:.1f}% late"
                ),
                "Recommended Intervention": "Cap deep discounting on low-margin SKUs and align campaign volume with fulfillment capacity.",
            }
        )

    cat = summarize_by_dimension(df, "Category").sort_values("Return_Rate_Pct", ascending=False)
    if not cat.empty:
        worst_cat = cat.iloc[0]
        actions.append(
            {
                "Priority": "2 (High)",
                "Focus Area": f"Category: {worst_cat['Category']}",
                "Current Issue": f"{worst_cat['Return_Rate_Pct']:.1f}% return rate, {worst_cat['Profit_Margin_Pct']:.1f}% margin",
                "Recommended Intervention": "Address top return reasons (e.g., sizing/fit guides, product expectations, quality checks).",
            }
        )

    chan = summarize_by_dimension(df, "Sales_Channel")
    if not chan.empty:
        worst_ch = chan.iloc[0]
        actions.append(
            {
                "Priority": "3 (Medium)",
                "Focus Area": f"Channel: {worst_ch['Sales_Channel']}",
                "Current Issue": f"{worst_ch['Profit_Margin_Pct']:.1f}% margin, {worst_ch['Return_Rate_Pct']:.1f}% returns",
                "Recommended Intervention": "Review channel-specific promotional subsidies and return policies.",
            }
        )

    st.dataframe(pd.DataFrame(actions), use_container_width=True)

    st.subheader("Data Quality & Reconciliation Audit")
    st.markdown(
        f"""
        <div class="ios-card">
            <div class="ios-card-body">
                <strong>Rows Loaded:</strong> {report.raw_rows:,} &nbsp;|&nbsp;
                <strong>Clean Rows Analyzed:</strong> {report.clean_rows:,}<br>
                <strong>Duplicates Removed:</strong> {report.duplicates_removed:,} &nbsp;|&nbsp;
                <strong>Invalid Dates Dropped:</strong> {report.invalid_dates_dropped:,}<br>
                <strong>City Aliases Normalized:</strong> {report.city_aliases_normalized:,} &nbsp;|&nbsp;
                <strong>Missing Ratings:</strong> {report.missing_ratings:,}<br>
                <strong>Max Profit Reconciliation Diff:</strong> ₹{report.max_profit_reconciliation_diff:.6f}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    _inject_ios_styles()

    st.sidebar.title("Profitability Studio")
    st.sidebar.caption(
        "Public classroom app: do not upload confidential or personal data."
    )
    uploaded_file = st.sidebar.file_uploader(
        "Upload Orders CSV",
        type=["csv"],
        help="Upload any compatible e-commerce orders CSV.",
    )

    loaded = _handle_upload(uploaded_file)
    if loaded is None:
        _render_upload_screen()
        return

    df, report = loaded
    filtered_df = _apply_sidebar_filters(df)

    st.title("Profitability Studio")
    st.caption(
        f"Showing **{len(filtered_df):,}** of **{len(df):,}** cleaned orders "
        f"({df['Order_Date'].min().date()} to {df['Order_Date'].max().date()})."
    )

    if filtered_df.empty:
        st.warning("No orders match the current filter selection. Please adjust your sidebar filters.")
        return

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Overview & Insights",
            "Segment Diagnostics",
            "What-If & Goal-Seek",
            "Action Plan & Audit",
        ]
    )
    with tab1:
        _render_overview_tab(filtered_df)
    with tab2:
        _render_diagnostics_tab(filtered_df)
    with tab3:
        _render_scenario_tab(filtered_df)
    with tab4:
        _render_actions_tab(filtered_df, report)


if __name__ == "__main__":
    main()
