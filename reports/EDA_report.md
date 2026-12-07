# Exploratory Data Analysis Report

## Skewness Before and After `log1p` Transform

| feature           |   skew_before_log |   skew_after_log1p |
|:------------------|------------------:|-------------------:|
| delivery_time_min |             0.747 |            -0.0865 |
| order_value_inr   |            10.393 |             0.6943 |

## Top 3 Features Most Correlated with `delivery_time_min`

| feature       |   pearson_r |   abs_r |
|:--------------|------------:|--------:|
| distance_km   |      0.8007 |  0.8007 |
| prep_time_min |      0.3707 |  0.3707 |
| rider_load    |      0.1846 |  0.1846 |

## Four-Dimension Data Quality Audit

| dimension    | concrete_defect                                                                                        | affected_rows                                                                    | cleaning_step_fix                                                                                                    |
|:-------------|:-------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------|
| Accuracy     | Impossible item counts (items == 0: 25) and negative distances (distance_km < 0: 15)                   | 40 rows (in raw orders.csv; 40 unique after dedup)                               | Cleaning Step 4 (removed rows with items == 0 or distance_km < 0)                                                    |
| Completeness | Missing numeric values (distance_km, prep_time_min, rider_load) and literal string 'NA' in weather     | 1245 missing numeric cells + 0 'NA' weather rows                                 | Cleaning Step 2 converted 'NA' to NaN; Task 4 imputed using training medians/mode                                    |
| Consistency  | Mixed date formats (YYYY-MM-DD vs DD/MM/YYYY), city casing/spaces/'Bangalore', text 'INR 1,240' values | 2484 DD/MM/YYYY dates, 1481 non-standard city strings, 1254 text currency values | Cleaning Step 2 standardised city strings; Cleaning Step 3 parsed both date formats & stripped 'INR'/commas to float |
| Timeliness   | Timestamps outside [2026-01-01 00:00, 2026-04-30 23:59] or in the future                               | None found, 0 rows                                                               | Verified in Cleaning Step 3 & Task 3 assertions (no rows needed removal)                                             |
