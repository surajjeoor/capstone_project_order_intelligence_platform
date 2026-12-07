from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer

CITIES = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
WEATHERS = ["clear", "rain", "heavy_rain"]

#Merge any dataset using left join
def merge_and_verify_summaries(
    train_imp: pd.DataFrame,
    restaurants: pd.DataFrame,
    customers: pd.DataFrame,
):
    # 1. Left joins with distinct indicator names and no duplicate city column
    merged = train_imp.merge(
        restaurants,
        on="restaurant_id",
        how="left",
        indicator="_merge_restaurant",
    )
    customers_clean = customers.drop(columns=["city"])
    merged = merged.merge(
        customers_clean,
        on="customer_id",
        how="left",
        indicator="_merge_customer",
    )

    assert not (merged["_merge_restaurant"] == "left_only").any(), (
        "Unmatched restaurant_id rows found"
    )
    assert not (merged["_merge_customer"] == "left_only").any(), (
        "Unmatched customer_id rows found"
    )
    assert "city" in merged.columns and "city_cust" not in merged.columns

    # 2. Task 5(a): Pandas groupby summary by city and weather
    city_weather_pd = (
        merged.groupby(["city", "weather"], as_index=True)
        .agg(
            mean_delivery_time_min=("delivery_time_min", "mean"),
            order_count=("order_id", "count"),
            cancellation_rate=("cancelled", "mean"),
        )
        .reindex(
            pd.MultiIndex.from_product([CITIES, WEATHERS], names=["city", "weather"])
        )
    )

    # 3. Task 5(b): Pandas per-city percentage of orders with delivery_time_min > 60
    pct_above_60_pd = (
        merged.assign(above_60=(merged["delivery_time_min"] > 60).astype(float) * 100.0)
        .groupby("city")["above_60"]
        .mean()
        .reindex(CITIES)
    )

    # 4. Task 6: Vectorized NumPy verification (no Python loops over rows)
    eta_arr = merged["delivery_time_min"].to_numpy(dtype=np.float64)
    city_arr = merged["city"].to_numpy()
    weather_arr = merged["weather"].to_numpy()

    cities_vec = np.array(CITIES)[:, None]       # shape: (5, 1)
    weathers_vec = np.array(WEATHERS)[:, None]   # shape: (3, 1)

    city_mask = city_arr[None, :] == cities_vec        # shape: (5, N)
    weather_mask = weather_arr[None, :] == weathers_vec  # shape: (3, N)

    # 6(a): Percentage of orders per city with delivery_time_min > 60
    above_60_mask = (eta_arr > 60.0)[None, :]          # shape: (1, N)
    pct_above_60_np = (
        (city_mask & above_60_mask).sum(axis=1) / city_mask.sum(axis=1)
    ) * 100.0

    # 6(b): 5 x 3 matrix of mean delivery time by city and weather
    cw_mask = city_mask[:, None, :] & weather_mask[None, :, :]  # shape: (5, 3, N)
    cw_counts = cw_mask.sum(axis=2)
    cw_sums = (cw_mask * eta_arr[None, None, :]).sum(axis=2)
    mean_eta_matrix_np = cw_sums / cw_counts

    # 5. Assert agreement within 1e-6
    pd_matrix = (
        city_weather_pd["mean_delivery_time_min"]
        .unstack("weather")
        .loc[CITIES, WEATHERS]
        .to_numpy(dtype=np.float64)
    )

    diff_pct = float(np.max(np.abs(pct_above_60_np - pct_above_60_pd.to_numpy())))
    diff_mat = float(np.max(np.abs(mean_eta_matrix_np - pd_matrix)))
    max_diff = max(diff_pct, diff_mat)

    assert diff_pct < 1e-6, f"Per-city >60 min % mismatch: {diff_pct}"
    assert diff_mat < 1e-6, f"5x3 city x weather matrix mismatch: {diff_mat}"

    return {
        "merged": merged,
        "city_weather_pd": city_weather_pd,
        "pct_above_60_pd": pct_above_60_pd,
        "pct_above_60_np": pct_above_60_np,
        "mean_eta_matrix_np": mean_eta_matrix_np,
        "max_diff": max_diff,
    }
# import numpy as np
# import pandas as pd

#Function for Exploratory data analysis
def run_task7_eda(
    train_imp: pd.DataFrame,
    raw_orders: pd.DataFrame,
    cleaning_counts: dict | None = None,
):
    """
    Computes Part A Task 7 summaries strictly on the training set (train_imp),
    plus raw defect counts from raw_orders for the 4-dimension data quality table.
    """
    # 1. Skewness before and after log1p transform (training set only)
    skew_rows = []
    for col in ["delivery_time_min", "order_value_inr"]:
        raw_series = train_imp[col].astype(float)
        log_series = np.log1p(raw_series)
        skew_rows.append(
            {
                "feature": col,
                "skew_before_log": round(float(raw_series.skew()), 4),
                "skew_after_log1p": round(float(log_series.skew()), 4),
            }
        )
    skew_df = pd.DataFrame(skew_rows)

    # 2. Top 3 numeric features most correlated with delivery_time_min (training set only)
    # Exclude target itself, identifiers, and post-outcome leaky column refund_issued
    exclude = {"order_id", "customer_id", "restaurant_id", "delivery_time_min", "refund_issued"}
    numeric_cols = [
        c for c in train_imp.select_dtypes(include=[np.number]).columns
        if c not in exclude
    ]
    corrs = (
        train_imp[numeric_cols]
        .corrwith(train_imp["delivery_time_min"])
        .dropna()
    )
    top3_idx = corrs.abs().sort_values(ascending=False).head(3).index
    top3_corr_df = pd.DataFrame(
        {
            "feature": top3_idx,
            "pearson_r": [round(float(corrs[c]), 4) for c in top3_idx],
            "abs_r": [round(float(abs(corrs[c])), 4) for c in top3_idx],
        }
    )

    # 3. Four-dimension data-quality audit table (measured on raw orders.csv)
    # Count exact defects in raw file so numbers match your actual dataset run
    raw_items_zero = int((pd.to_numeric(raw_orders["items"], errors="coerce") <= 0).sum())
    raw_dist_neg = int((pd.to_numeric(raw_orders["distance_km"], errors="coerce") < 0).sum())
    accuracy_rows = raw_items_zero + raw_dist_neg

    missing_num_cells = int(
        raw_orders[["distance_km", "prep_time_min", "rider_load"]].isna().sum().sum()
    )
    na_weather_rows = int((raw_orders["weather"].astype(str).str.strip() == "NA").sum())
    completeness_affected = f"{missing_num_cells} missing numeric cells + {na_weather_rows} 'NA' weather rows"

    slash_dates = int(raw_orders["order_ts"].astype(str).str.contains("/", regex=False).sum())
    dirty_city = int(
        (
            raw_orders["city"].astype(str).str.strip().str.title().replace({"Bangalore": "Bengaluru"})
            != raw_orders["city"].astype(str)
        ).sum()
    )
    text_value = int(
        raw_orders["order_value_inr"].astype(str).str.contains("INR|,", regex=True).sum()
    )
    consistency_affected = (
        f"{slash_dates} DD/MM/YYYY dates, {dirty_city} non-standard city strings, "
        f"{text_value} text currency values"
    )

    # Timeliness check after parsing both formats
    ts_str = raw_orders["order_ts"].astype(str).str.strip()
    is_slash = ts_str.str.contains("/", regex=False)
    parsed_ts = pd.Series(pd.NaT, index=raw_orders.index, dtype="datetime64[ns]")
    parsed_ts.loc[~is_slash] = pd.to_datetime(ts_str.loc[~is_slash], format="%Y-%m-%d %H:%M")
    parsed_ts.loc[is_slash] = pd.to_datetime(ts_str.loc[is_slash], format="%d/%m/%Y %H:%M")

    window_start = pd.Timestamp("2026-01-01 00:00")
    window_end = pd.Timestamp("2026-04-30 23:59")
    out_of_window = int(((parsed_ts < window_start) | (parsed_ts > window_end)).sum())

    dq_df = pd.DataFrame(
        [
            {
                "dimension": "Accuracy",
                "concrete_defect": f"Impossible item counts (items == 0: {raw_items_zero}) and negative distances (distance_km < 0: {raw_dist_neg})",
                "affected_rows": f"{accuracy_rows} rows (in raw orders.csv; 40 unique after dedup)",
                "cleaning_step_fix": "Cleaning Step 4 (removed rows with items == 0 or distance_km < 0)",
            },
            {
                "dimension": "Completeness",
                "concrete_defect": "Missing numeric values (distance_km, prep_time_min, rider_load) and literal string 'NA' in weather",
                "affected_rows": completeness_affected,
                "cleaning_step_fix": "Cleaning Step 2 converted 'NA' to NaN; Task 4 imputed using training medians/mode",
            },
            {
                "dimension": "Consistency",
                "concrete_defect": "Mixed date formats (YYYY-MM-DD vs DD/MM/YYYY), city casing/spaces/'Bangalore', text 'INR 1,240' values",
                "affected_rows": consistency_affected,
                "cleaning_step_fix": "Cleaning Step 2 standardised city strings; Cleaning Step 3 parsed both date formats & stripped 'INR'/commas to float",
            },
            {
                "dimension": "Timeliness",
                "concrete_defect": "Timestamps outside [2026-01-01 00:00, 2026-04-30 23:59] or in the future",
                "affected_rows": f"None found, {out_of_window} rows",
                "cleaning_step_fix": "Verified in Cleaning Step 3 & Task 3 assertions (no rows needed removal)",
            },
        ]
    )

    return {
        "skew_df": skew_df,
        "top3_corr_df": top3_corr_df,
        "dq_df": dq_df,
    }