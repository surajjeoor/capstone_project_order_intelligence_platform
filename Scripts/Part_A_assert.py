from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_PATH = PROJECT_ROOT / "data" / "data_sources" / "orders.csv"

DEFAULT_OUTPUT_PATH = DEFAULT_INPUT_PATH.parent / "cleaned_orders.csv"

cleaned_df = pd.read_csv(DEFAULT_OUTPUT_PATH)
cleaned_df["order_ts"] = pd.to_datetime(cleaned_df["order_ts"])

# 1. No duplicate rows
assert cleaned_df.duplicated().sum() == 0, "Assertion Failed: Duplicate rows found in the cleaned dataset."

# 2. City has exactly the five specified values
expected_cities = {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}
actual_cities = set(cleaned_df["city"].unique())
assert actual_cities == expected_cities, f"Assertion Failed: City values do not match expected set. Found: {actual_cities}"

# 3. Items at least 1 and distance_km positive wherever present
assert (cleaned_df["items"] >= 1).all(), "Assertion Failed: Found items less than 1."
assert (cleaned_df["distance_km"].dropna() > 0).all(), "Assertion Failed: Found non-positive distance_km values."

# 4. Every order_ts parsed and between 2026-01-01 00:00 and 2026-04-30 23:59 inclusive
assert cleaned_df["order_ts"].isna().sum() == 0, "Assertion Failed: Missing order timestamps found."
min_ts = pd.Timestamp("2026-01-01 00:00")
max_ts = pd.Timestamp("2026-04-30 23:59")
assert cleaned_df["order_ts"].between(min_ts, max_ts).all(), "Assertion Failed: Timestamps fall outside the allowed 2026 range."

# 5. order_value_inr numeric
assert pd.api.types.is_numeric_dtype(cleaned_df["order_value_inr"]), "Assertion Failed: order_value_inr is not numeric."

print("All assertions passed successfully!")
print(f"Cleaned row count: {len(cleaned_df)}")