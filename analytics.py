"""Core data preparation, financial reconciliation, analytics, and scenario modeling."""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

REQUIRED_COLUMNS: tuple[str, ...] = (
    "Order_ID",
    "Order_Date",
    "City",
    "Category",
    "Product",
    "Sales_Channel",
    "Campaign",
    "Units",
    "List_Price_INR",
    "Discount_Pct",
    "Gross_Sales_INR",
    "Net_Sales_INR",
    "Unit_Cost_INR",
    "Delivery_Cost_INR",
    "Return_Handling_Cost_INR",
    "Promised_Delivery_Hours",
    "Actual_Delivery_Hours",
    "Returned",
    "Customer_Rating",
    "Contribution_Profit_INR",
)

NUMERIC_COLUMNS: tuple[str, ...] = (
    "Units",
    "List_Price_INR",
    "Discount_Pct",
    "Gross_Sales_INR",
    "Net_Sales_INR",
    "Unit_Cost_INR",
    "Delivery_Cost_INR",
    "Return_Handling_Cost_INR",
    "Promised_Delivery_Hours",
    "Actual_Delivery_Hours",
    "Customer_Rating",
    "Contribution_Profit_INR",
)

CITY_ALIASES: dict[str, str] = {
    "bangalore": "Bengaluru",
    "bombay": "Mumbai",
    "madras": "Chennai",
    "calcutta": "Kolkata",
}


class DatasetValidationError(ValueError):
    """Raised when an uploaded CSV fails schema or content validation."""


@dataclass(frozen=True)
class DataQualityReport:
    """Summary of cleaning and validation checks performed in memory."""

    raw_rows: int
    clean_rows: int
    duplicates_removed: int
    invalid_dates_dropped: int
    city_aliases_normalized: int
    missing_ratings: int
    max_profit_reconciliation_diff: float


@dataclass(frozen=True)
class ScenarioInputs:
    """Decision-variable adjustments for what-if sensitivity analysis."""

    discount_delta_pp: float = 0.0
    return_reduction_pct: float = 0.0
    unit_cost_change_pct: float = 0.0
    delivery_cost_change_pct: float = 0.0
    return_handling_change_pct: float = 0.0
    volume_elasticity: float = 0.0
    target_campaign: str = "All"
    target_category: str = "All"


def _normalize_city(series: pd.Series) -> tuple[pd.Series, int]:
    cleaned = series.fillna("Unknown").astype(str).str.strip()
    lowered = cleaned.str.lower()
    alias_mask = lowered.isin(CITY_ALIASES)
    normalized = cleaned.copy()
    normalized.loc[alias_mask] = lowered.loc[alias_mask].map(CITY_ALIASES)
    return normalized, int(alias_mask.sum())


def load_and_clean_csv(raw_bytes: bytes) -> tuple[pd.DataFrame, DataQualityReport]:
    """Parse, validate, and clean an uploaded CSV entirely in memory."""
    if not raw_bytes:
        raise DatasetValidationError("The uploaded file is empty.")

    try:
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise DatasetValidationError(f"Could not parse CSV file: {exc}") from exc

    if df.empty:
        raise DatasetValidationError("The CSV file contains headers but no data rows.")

    df.columns = [str(col).strip() for col in df.columns]
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise DatasetValidationError(
            "Missing required column(s): " + ", ".join(missing_cols)
        )

    raw_rows = len(df)
    df = df.copy()

    # Deduplicate exact rows and duplicate Order_IDs if present
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["Order_ID"], keep="first")
    duplicates_removed = before_dedup - len(df)

    # Parse dates
    df["Order_Date"] = pd.to_datetime(df["Order_Date"], errors="coerce")
    invalid_dates_dropped = int(df["Order_Date"].isna().sum())
    df = df.dropna(subset=["Order_Date"]).copy()
    if df.empty:
        raise DatasetValidationError(
            "No valid rows remain after parsing 'Order_Date'."
        )

    # Numeric coercion
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    essential_numeric = [c for c in NUMERIC_COLUMNS if c != "Customer_Rating"]
    invalid_num_mask = df[essential_numeric].isna().any(axis=1)
    if invalid_num_mask.all():
        raise DatasetValidationError(
            "Required numeric columns contain no valid numeric rows."
        )
    df = df.loc[~invalid_num_mask].copy()

    # Clean string dimensions
    for col in ("Category", "Product", "Sales_Channel", "Campaign"):
        df[col] = df[col].fillna("Unknown").astype(str).str.strip()

    df["City"], city_aliases_normalized = _normalize_city(df["City"])

    if "Return_Reason" in df.columns:
        df["Return_Reason"] = df["Return_Reason"].fillna("Not Specified").astype(str).str.strip()
    else:
        df["Return_Reason"] = "Not Specified"

    # Normalize Returned flag
    ret_norm = df["Returned"].fillna("No").astype(str).str.strip().str.lower()
    df["Is_Returned"] = ret_norm.isin({"yes", "true", "1", "y"})

    # Derived financial & operational columns
    df["COGS_INR"] = df["Units"] * df["Unit_Cost_INR"]
    df["Discount_Amount_INR"] = df["Gross_Sales_INR"] - df["Net_Sales_INR"]
    df["Refunded_Sales_INR"] = np.where(df["Is_Returned"], df["Net_Sales_INR"], 0.0)
    df["Realized_Revenue_INR"] = np.where(df["Is_Returned"], 0.0, df["Net_Sales_INR"])

    df["Reconciled_Profit_INR"] = np.where(
        df["Is_Returned"],
        -(df["COGS_INR"] + df["Delivery_Cost_INR"] + df["Return_Handling_Cost_INR"]),
        df["Net_Sales_INR"] - df["COGS_INR"] - df["Delivery_Cost_INR"] - df["Return_Handling_Cost_INR"],
    )
    max_diff = float((df["Contribution_Profit_INR"] - df["Reconciled_Profit_INR"]).abs().max())

    df["Delivery_Delay_Hours"] = (
        df["Actual_Delivery_Hours"] - df["Promised_Delivery_Hours"]
    )
    df["Is_Late"] = df["Delivery_Delay_Hours"] > 0

    missing_ratings = int(df["Customer_Rating"].isna().sum())

    report = DataQualityReport(
        raw_rows=raw_rows,
        clean_rows=len(df),
        duplicates_removed=duplicates_removed,
        invalid_dates_dropped=invalid_dates_dropped,
        city_aliases_normalized=city_aliases_normalized,
        missing_ratings=missing_ratings,
        max_profit_reconciliation_diff=max_diff,
    )
    return df, report


def compute_kpis(df: pd.DataFrame) -> dict[str, float]:
    """Compute core financial and operational KPIs for a dataframe slice."""
    if df.empty:
        return {
            "orders": 0,
            "units": 0,
            "gross_sales": 0.0,
            "discount_amount": 0.0,
            "billed_net_sales": 0.0,
            "refunded_sales": 0.0,
            "realized_revenue": 0.0,
            "cogs": 0.0,
            "delivery_cost": 0.0,
            "return_handling_cost": 0.0,
            "contribution_profit": 0.0,
            "profit_margin_realized_pct": 0.0,
            "profit_margin_billed_pct": 0.0,
            "return_rate_pct": 0.0,
            "late_delivery_rate_pct": 0.0,
            "avg_discount_pct": 0.0,
            "avg_rating": np.nan,
            "rating_coverage_pct": 0.0,
            "returned_profit_impact": 0.0,
        }

    realized_rev = float(df["Realized_Revenue_INR"].sum())
    billed_net = float(df["Net_Sales_INR"].sum())
    profit = float(df["Contribution_Profit_INR"].sum())
    rating_count = int(df["Customer_Rating"].notna().sum())

    return {
        "orders": int(len(df)),
        "units": int(df["Units"].sum()),
        "gross_sales": float(df["Gross_Sales_INR"].sum()),
        "discount_amount": float(df["Discount_Amount_INR"].sum()),
        "billed_net_sales": billed_net,
        "refunded_sales": float(df["Refunded_Sales_INR"].sum()),
        "realized_revenue": realized_rev,
        "cogs": float(df["COGS_INR"].sum()),
        "delivery_cost": float(df["Delivery_Cost_INR"].sum()),
        "return_handling_cost": float(df["Return_Handling_Cost_INR"].sum()),
        "contribution_profit": profit,
        "profit_margin_realized_pct": (profit / realized_rev * 100.0) if realized_rev > 0 else 0.0,
        "profit_margin_billed_pct": (profit / billed_net * 100.0) if billed_net > 0 else 0.0,
        "return_rate_pct": float(df["Is_Returned"].mean() * 100.0),
        "late_delivery_rate_pct": float(df["Is_Late"].mean() * 100.0),
        "avg_discount_pct": float(df["Discount_Pct"].mean()),
        "avg_rating": float(df["Customer_Rating"].mean()) if rating_count > 0 else np.nan,
        "rating_coverage_pct": rating_count / len(df) * 100.0,
        "returned_profit_impact": float(df.loc[df["Is_Returned"], "Contribution_Profit_INR"].sum()),
    }


def summarize_by_dimension(df: pd.DataFrame, dimension: str) -> pd.DataFrame:
    """Aggregate financial and operational metrics by a categorical dimension."""
    if df.empty:
        return pd.DataFrame()

    grouped = (
        df.groupby(dimension, dropna=False)
        .agg(
            Orders=("Order_ID", "count"),
            Units=("Units", "sum"),
            Gross_Sales_INR=("Gross_Sales_INR", "sum"),
            Billed_Net_Sales_INR=("Net_Sales_INR", "sum"),
            Realized_Revenue_INR=("Realized_Revenue_INR", "sum"),
            Contribution_Profit_INR=("Contribution_Profit_INR", "sum"),
            Avg_Discount_Pct=("Discount_Pct", "mean"),
            Return_Rate_Pct=("Is_Returned", lambda s: s.mean() * 100.0),
            Late_Delivery_Pct=("Is_Late", lambda s: s.mean() * 100.0),
            Avg_Rating=("Customer_Rating", "mean"),
        )
        .reset_index()
    )
    grouped["Profit_Margin_Pct"] = np.where(
        grouped["Realized_Revenue_INR"] > 0,
        grouped["Contribution_Profit_INR"] / grouped["Realized_Revenue_INR"] * 100.0,
        0.0,
    )
    return grouped.sort_values("Contribution_Profit_INR", ascending=True)


def generate_management_insights(df: pd.DataFrame) -> list[dict[str, str]]:
    """Derive dynamic, data-backed management insights from the active dataset."""
    if df.empty:
        return []

    insights: list[dict[str, str]] = []
    kpis = compute_kpis(df)

    # 1. Campaign profitability drag
    camp = summarize_by_dimension(df, "Campaign")
    if not camp.empty:
        worst_camp = camp.iloc[0]
        best_camp = camp.iloc[-1]
        insights.append(
            {
                "title": f"Campaign Profitability Gap: {worst_camp['Campaign']} vs {best_camp['Campaign']}",
                "detail": (
                    f"{worst_camp['Campaign']} generated ₹{worst_camp['Contribution_Profit_INR']:,.0f} "
                    f"({worst_camp['Profit_Margin_Pct']:.1f}% margin) across {int(worst_camp['Orders']):,} orders "
                    f"with {worst_camp['Avg_Discount_Pct']:.1f}% avg discount, {worst_camp['Return_Rate_Pct']:.1f}% returns, "
                    f"and {worst_camp['Late_Delivery_Pct']:.1f}% late deliveries. By contrast, "
                    f"{best_camp['Campaign']} delivered ₹{best_camp['Contribution_Profit_INR']:,.0f} "
                    f"({best_camp['Profit_Margin_Pct']:.1f}% margin)."
                ),
            }
        )

    # 2. Return cost drag & top return category/reason
    ret_df = df[df["Is_Returned"]]
    if not ret_df.empty:
        cat_ret = summarize_by_dimension(df, "Category").sort_values("Return_Rate_Pct", ascending=False)
        top_ret_cat = cat_ret.iloc[0]
        top_reason = ret_df["Return_Reason"].value_counts().index[0]
        top_reason_share = ret_df["Return_Reason"].value_counts().iloc[0] / len(ret_df) * 100.0
        insights.append(
            {
                "title": f"Returns Erasing Profit (₹{abs(kpis['returned_profit_impact']):,.0f} Lost)",
                "detail": (
                    f"{len(ret_df):,} returned orders ({kpis['return_rate_pct']:.1f}% return rate) produced "
                    f"₹{kpis['returned_profit_impact']:,.0f} in contribution losses (avg ₹{kpis['returned_profit_impact'] / len(ret_df):,.0f}/order). "
                    f"{top_ret_cat['Category']} has the highest return rate at {top_ret_cat['Return_Rate_Pct']:.1f}%, "
                    f"and '{top_reason}' is the leading return reason ({top_reason_share:.1f}% of returns)."
                ),
            }
        )

    # 3. Late delivery association with returns and ratings
    late_df = df[df["Is_Late"]]
    ontime_df = df[~df["Is_Late"]]
    if not late_df.empty and not ontime_df.empty:
        late_ret = late_df["Is_Returned"].mean() * 100.0
        ontime_ret = ontime_df["Is_Returned"].mean() * 100.0
        late_rat = late_df["Customer_Rating"].mean()
        ontime_rat = ontime_df["Customer_Rating"].mean()
        rating_note = (
            f" and lower avg rating ({late_rat:.2f} vs {ontime_rat:.2f})"
            if pd.notna(late_rat) and pd.notna(ontime_rat)
            else ""
        )
        insights.append(
            {
                "title": f"Delivery SLA Misses ({kpis['late_delivery_rate_pct']:.1f}% Late Orders)",
                "detail": (
                    f"Late deliveries show a {late_ret:.1f}% return rate vs {ontime_ret:.1f}% for on-time orders"
                    f"{rating_note} (observed historical association, not proof of sole causation)."
                ),
            }
        )

    # 4. Channel & Product extremes
    chan = summarize_by_dimension(df, "Sales_Channel")
    prod = summarize_by_dimension(df, "Product")
    if len(chan) > 1 and not prod.empty:
        worst_chan = chan.iloc[0]
        best_chan = chan.iloc[-1]
        worst_prod = prod.sort_values("Profit_Margin_Pct").iloc[0]
        best_prod = prod.sort_values("Profit_Margin_Pct").iloc[-1]
        insights.append(
            {
                "title": "Channel & Product Margin Spread",
                "detail": (
                    f"Channel margins range from {worst_chan['Sales_Channel']} ({worst_chan['Profit_Margin_Pct']:.1f}%) "
                    f"to {best_chan['Sales_Channel']} ({best_chan['Profit_Margin_Pct']:.1f}%). "
                    f"Across products, {worst_prod['Product']} has the lowest margin ({worst_prod['Profit_Margin_Pct']:.1f}%), "
                    f"while {best_prod['Product']} leads at {best_prod['Profit_Margin_Pct']:.1f}%."
                ),
            }
        )

    return insights


def simulate_scenario(df: pd.DataFrame, inputs: ScenarioInputs) -> dict[str, Any]:
    """Evaluate a what-if scenario without double-counting interactions.

    When all scenario adjustments are 0, reproduces the exact baseline metrics.
    """
    if df.empty:
        empty = compute_kpis(df)
        return {"baseline": empty, "scenario": empty, "delta": {k: 0.0 for k in empty}}

    baseline = compute_kpis(df)

    # Scope mask for targeted interventions (defaults to all rows)
    mask = pd.Series(True, index=df.index)
    if inputs.target_campaign != "All":
        mask &= df["Campaign"] == inputs.target_campaign
    if inputs.target_category != "All":
        mask &= df["Category"] == inputs.target_category

    # Exact baseline arrays
    disc_orig = df["Discount_Pct"].to_numpy(dtype=float)
    gross = df["Gross_Sales_INR"].to_numpy(dtype=float)
    net_orig = df["Net_Sales_INR"].to_numpy(dtype=float)
    cogs_orig = df["COGS_INR"].to_numpy(dtype=float)
    del_orig = df["Delivery_Cost_INR"].to_numpy(dtype=float)
    ret_hand_orig = df["Return_Handling_Cost_INR"].to_numpy(dtype=float)
    is_ret = df["Is_Returned"].to_numpy(dtype=bool)
    scope = mask.to_numpy(dtype=bool)

    # Apply discount delta (preserve exact Net_Sales_INR when delta is 0)
    if inputs.discount_delta_pp == 0.0:
        new_disc = disc_orig.copy()
        new_net = net_orig.copy()
    else:
        new_disc = np.where(
            scope,
            np.clip(disc_orig + inputs.discount_delta_pp, 0.0, 95.0),
            disc_orig,
        )
        new_net = np.where(
            scope,
            gross * (1.0 - new_disc / 100.0),
            net_orig,
        )

    # Volume multiplier from price elasticity when discount changes
    if inputs.volume_elasticity == 0.0 or inputs.discount_delta_pp == 0.0:
        vol_mult = np.ones(len(df), dtype=float)
    else:
        # Lower discount -> higher effective price -> volume scales by 1 + elasticity * (new_disc - orig_disc)/100
        vol_mult = np.where(
            scope,
            np.maximum(0.0, 1.0 + inputs.volume_elasticity * ((new_disc - disc_orig) / 100.0)),
            1.0,
        )

    # Cost adjustments
    new_cogs = np.where(scope, cogs_orig * (1.0 + inputs.unit_cost_change_pct / 100.0), cogs_orig)
    new_del = np.where(scope, del_orig * (1.0 + inputs.delivery_cost_change_pct / 100.0), del_orig)
    new_ret_hand = np.where(
        scope,
        ret_hand_orig * (1.0 + inputs.return_handling_change_pct / 100.0),
        ret_hand_orig,
    )

    # Return probability adjustment (only applies to historically returned orders)
    ret_factor = np.where(scope, 1.0 - np.clip(inputs.return_reduction_pct / 100.0, 0.0, 1.0), 1.0)
    ret_prob = np.where(is_ret, ret_factor, 0.0)

    exp_orders = float(vol_mult.sum())
    exp_returned_orders = float((vol_mult * ret_prob).sum())
    exp_gross = float((vol_mult * gross).sum())
    exp_billed_net = float((vol_mult * new_net).sum())
    exp_realized_rev = float((vol_mult * (1.0 - ret_prob) * new_net).sum())
    exp_cogs = float((vol_mult * new_cogs).sum())
    exp_del = float((vol_mult * new_del).sum())
    exp_ret_hand = float((vol_mult * ret_prob * new_ret_hand).sum())

    # Unified expected contribution profit (exact when all deltas are 0)
    if (
        inputs.discount_delta_pp == 0.0
        and inputs.return_reduction_pct == 0.0
        and inputs.unit_cost_change_pct == 0.0
        and inputs.delivery_cost_change_pct == 0.0
        and inputs.return_handling_change_pct == 0.0
    ):
        exp_profit = float(df["Contribution_Profit_INR"].sum())
    else:
        exp_profit = exp_realized_rev - exp_cogs - exp_del - exp_ret_hand

    scenario = {
        "orders": exp_orders,
        "units": float((vol_mult * df["Units"].to_numpy(dtype=float)).sum()),
        "gross_sales": exp_gross,
        "discount_amount": exp_gross - exp_billed_net,
        "billed_net_sales": exp_billed_net,
        "refunded_sales": exp_billed_net - exp_realized_rev,
        "realized_revenue": exp_realized_rev,
        "cogs": exp_cogs,
        "delivery_cost": exp_del,
        "return_handling_cost": exp_ret_hand,
        "contribution_profit": exp_profit,
        "profit_margin_realized_pct": (exp_profit / exp_realized_rev * 100.0) if exp_realized_rev > 0 else 0.0,
        "profit_margin_billed_pct": (exp_profit / exp_billed_net * 100.0) if exp_billed_net > 0 else 0.0,
        "return_rate_pct": (exp_returned_orders / exp_orders * 100.0) if exp_orders > 0 else 0.0,
        "avg_discount_pct": float((vol_mult * new_disc).sum() / exp_orders) if exp_orders > 0 else 0.0,
    }

    delta = {k: scenario.get(k, 0.0) - baseline.get(k, 0.0) for k in scenario}
    return {"baseline": baseline, "scenario": scenario, "delta": delta}


def _evaluate_metric(df: pd.DataFrame, inputs: ScenarioInputs, metric: str) -> float:
    res = simulate_scenario(df, inputs)["scenario"]
    return float(res["contribution_profit"] if metric == "profit" else res["profit_margin_realized_pct"])


def solve_goal_seek(
    df: pd.DataFrame,
    metric: str,
    target_value: float,
    bounds: dict[str, float],
    volume_elasticity: float = 0.0,
    target_campaign: str = "All",
    target_category: str = "All",
) -> dict[str, Any]:
    """Find single-lever and balanced multi-lever changes to reach a target profit or margin.

    Distinguishes:
    - already_achieved: baseline >= target_value
    - achievable: feasible balanced solution found
    - proven_unattainable: max possible within bounds (when elasticity == 0) is < target_value
    - search_not_found: elasticity != 0 and search did not find a solution
    """
    if df.empty:
        return {"status": "empty", "message": "No data available for goal seeking."}

    baseline_val = _evaluate_metric(
        df,
        ScenarioInputs(
            volume_elasticity=volume_elasticity,
            target_campaign=target_campaign,
            target_category=target_category,
        ),
        metric,
    )
    if baseline_val >= target_value:
        return {
            "status": "already_achieved",
            "baseline_value": baseline_val,
            "target_value": target_value,
            "message": "The current baseline already meets or exceeds your target.",
        }

    max_inputs = ScenarioInputs(
        discount_delta_pp=-abs(bounds.get("max_discount_cut_pp", 20.0)),
        return_reduction_pct=abs(bounds.get("max_return_cut_pct", 60.0)),
        unit_cost_change_pct=-abs(bounds.get("max_unit_cost_cut_pct", 20.0)),
        delivery_cost_change_pct=-abs(bounds.get("max_delivery_cut_pct", 25.0)),
        return_handling_change_pct=-abs(bounds.get("max_return_handling_cut_pct", 40.0)),
        volume_elasticity=volume_elasticity,
        target_campaign=target_campaign,
        target_category=target_category,
    )
    max_achievable = _evaluate_metric(df, max_inputs, metric)

    if max_achievable < target_value:
        if volume_elasticity == 0.0:
            return {
                "status": "proven_unattainable",
                "baseline_value": baseline_val,
                "target_value": target_value,
                "max_achievable": max_achievable,
                "message": (
                    "Target is proven unattainable within the selected intervention bounds "
                    "(with zero volume elasticity, all levers act monotonically and their combined maximum "
                    "still falls short of the target)."
                ),
            }
        return {
            "status": "search_not_found",
            "baseline_value": baseline_val,
            "target_value": target_value,
            "max_achievable": max_achievable,
            "message": (
                "The proportional search did not find a solution within the current bounds under non-zero "
                "volume elasticity. Try relaxing intervention limits or adjusting elasticity."
            ),
        }

    # Binary search on a proportional blend alpha in [0, 1] of max_inputs
    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = (lo + hi) / 2.0
        cand = ScenarioInputs(
            discount_delta_pp=max_inputs.discount_delta_pp * mid,
            return_reduction_pct=max_inputs.return_reduction_pct * mid,
            unit_cost_change_pct=max_inputs.unit_cost_change_pct * mid,
            delivery_cost_change_pct=max_inputs.delivery_cost_change_pct * mid,
            return_handling_change_pct=max_inputs.return_handling_change_pct * mid,
            volume_elasticity=volume_elasticity,
            target_campaign=target_campaign,
            target_category=target_category,
        )
        if _evaluate_metric(df, cand, metric) >= target_value:
            hi = mid
        else:
            lo = mid

    balanced = ScenarioInputs(
        discount_delta_pp=round(max_inputs.discount_delta_pp * hi, 2),
        return_reduction_pct=round(max_inputs.return_reduction_pct * hi, 2),
        unit_cost_change_pct=round(max_inputs.unit_cost_change_pct * hi, 2),
        delivery_cost_change_pct=round(max_inputs.delivery_cost_change_pct * hi, 2),
        return_handling_change_pct=round(max_inputs.return_handling_change_pct * hi, 2),
        volume_elasticity=volume_elasticity,
        target_campaign=target_campaign,
        target_category=target_category,
    )
    balanced_result = simulate_scenario(df, balanced)

    # Single-lever feasibility check
    single_levers: list[dict[str, str]] = []
    lever_specs = [
        ("Discount Cut (pp)", "discount_delta_pp", max_inputs.discount_delta_pp),
        ("Return Rate Reduction (%)", "return_reduction_pct", max_inputs.return_reduction_pct),
        ("Unit Cost Reduction (%)", "unit_cost_change_pct", max_inputs.unit_cost_change_pct),
        ("Delivery Cost Reduction (%)", "delivery_cost_change_pct", max_inputs.delivery_cost_change_pct),
        ("Return Handling Cost Cut (%)", "return_handling_change_pct", max_inputs.return_handling_change_pct),
    ]
    for label, field_name, max_val in lever_specs:
        if max_val == 0:
            continue
        test_max = ScenarioInputs(
            **{
                field_name: max_val,
                "volume_elasticity": volume_elasticity,
                "target_campaign": target_campaign,
                "target_category": target_category,
            }
        )
        val_at_max = _evaluate_metric(df, test_max, metric)
        if val_at_max < target_value:
            single_levers.append(
                {
                    "Lever": label,
                    "Feasible_Alone": "No",
                    "Required_Change": f"Exceeds limit ({max_val:+.1f} gives {val_at_max:,.2f})",
                }
            )
        else:
            s_lo, s_hi = 0.0, 1.0
            for _ in range(35):
                s_mid = (s_lo + s_hi) / 2.0
                cand = ScenarioInputs(
                    **{
                        field_name: max_val * s_mid,
                        "volume_elasticity": volume_elasticity,
                        "target_campaign": target_campaign,
                        "target_category": target_category,
                    }
                )
                if _evaluate_metric(df, cand, metric) >= target_value:
                    s_hi = s_mid
                else:
                    s_lo = s_mid
            req = max_val * s_hi
            single_levers.append(
                {
                    "Lever": label,
                    "Feasible_Alone": "Yes",
                    "Required_Change": f"{req:+.2f}",
                }
            )

    return {
        "status": "achievable",
        "baseline_value": baseline_val,
        "target_value": target_value,
        "max_achievable": max_achievable,
        "balanced_inputs": balanced,
        "balanced_result": balanced_result,
        "single_levers": single_levers,
    }
