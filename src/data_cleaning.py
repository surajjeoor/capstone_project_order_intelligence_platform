from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table

AUDIT_COLUMNS = ["distance_km", "prep_time_min", "rider_load", "weather"]
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_PATH = PROJECT_ROOT / "data" / "data_sources" / "orders.csv"
DEFAULT_AUDIT_PATH = PROJECT_ROOT / "reports" / "partA_data_audit.md"


def print_df(df: pd.DataFrame, n: int = 10, title: str = "Data Preview") -> None:
    """Render the top `n` rows of a DataFrame as a Rich terminal table."""
    table = Table(title=title, show_header=True, header_style="bold cyan")
    for col in df.columns:
        table.add_column(str(col), overflow="fold")
    for row in df.head(n).itertuples(index=False):
        table.add_row(*[str(v) for v in row])
    Console().print(table)


def _count_audit_missing(df: pd.DataFrame) -> int:
    """Return total missing cells across the four audited feature columns."""
    return int(df[AUDIT_COLUMNS].isna().sum().sum())


def _record_audit_step(
    audit_rows: List[Dict[str, object]], step: str, df: pd.DataFrame
) -> None:
    """Capture row count and missing-value counts after a cleaning step."""
    col_missing = df[AUDIT_COLUMNS].isna().sum()
    audit_rows.append(
        {
            "Step": step,
            "Row Count": len(df),
            "Missing Cells (Total)": int(col_missing.sum()),
            "distance_km NA": int(col_missing["distance_km"]),
            "prep_time_min NA": int(col_missing["prep_time_min"]),
            "rider_load NA": int(col_missing["rider_load"]),
            "weather NA": int(col_missing["weather"]),
        }
    )


def write_audit_report(
    audit_rows: List[Dict[str, object]], output_path: Path = DEFAULT_AUDIT_PATH
) -> Path:
    """Write the cleaning audit log as a Markdown table to `output_path`."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    audit_df = pd.DataFrame(audit_rows)
    content = (
        "# Part A: Orders Data Cleaning Audit\n\n"
        f"Tracked missing cells across: `{', '.join(AUDIT_COLUMNS)}`.\n\n"
        f"{audit_df.to_markdown(index=False)}\n"
    )
    output_path.write_text(content, encoding="utf-8")
    return output_path


def _parse_mixed_timestamps(series: pd.Series) -> pd.Series:
    """Parse ISO (`%Y-%m-%d %H:%M`) and day-first (`%d/%m/%Y %H:%M`) timestamps safely."""
    iso_ts = pd.to_datetime(series, format="%Y-%m-%d %H:%M", errors="coerce")
    dmy_ts = pd.to_datetime(series, format="%d/%m/%Y %H:%M", errors="coerce")
    return iso_ts.fillna(dmy_ts)


def _parse_inr_values(series: pd.Series) -> pd.Series:
    """Convert formatted INR strings (e.g., `'INR 1,234'`) to numeric floats."""
    cleaned = (
        series.astype(str)
        .str.replace("INR", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    return pd.to_numeric(cleaned, errors="coerce")


def clean_orders(
    df: pd.DataFrame, audit_path: Optional[Path] = DEFAULT_AUDIT_PATH
) -> pd.DataFrame:
    """Clean raw `orders.csv` data and log row/missing counts after each step.

    Steps:
    1. Normalize string `'NA'` / empty values in `weather` to missing (`NaN`).
    2. Remove exact duplicate rows.
    3. Standardize `city` formatting and map `'Bangalore'` -> `'Bengaluru'`.
    4. Parse mixed-format `order_ts` strings into `datetime64`.
    5. Convert `order_value_inr` strings (e.g., `'INR 1,234'`) to numeric floats.
    6. Mark impossible values (`items <= 0`, `distance_km <= 0`) as `NaN`.
    7. Impute missing numeric values with column medians and `weather` with mode.

    Args:
        df: Raw orders DataFrame.
        audit_path: Destination Markdown file for the step-by-step audit table.
            Pass `None` to skip writing the audit file.

    Returns:
        Cleaned orders DataFrame.
    """
    cleaned = df.copy()
    audit_rows: List[Dict[str, object]] = []
    _record_audit_step(audit_rows, "0. Raw loaded data", cleaned)

    # 1. Normalize literal 'NA' / blank strings in weather to NaN
    cleaned["weather"] = (
        cleaned["weather"]
        .replace(r"^\s*(NA|N/A|null|none)?\s*$", np.nan, regex=True)
    )
    _record_audit_step(audit_rows, "1. Normalize 'NA' strings in weather", cleaned)

    # 2. Remove exact duplicate rows
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    _record_audit_step(audit_rows, "2. Drop exact duplicate rows", cleaned)

    # 3. Standardize city names
    cleaned["city"] = (
        cleaned["city"]
        .astype(str)
        .str.strip()
        .str.title()
        .replace({"Bangalore": "Bengaluru"})
    )
    _record_audit_step(audit_rows, "3. Standardize city names", cleaned)

    # 4. Parse mixed-format timestamps
    cleaned["order_ts"] = _parse_mixed_timestamps(cleaned["order_ts"])
    _record_audit_step(audit_rows, "4. Parse order_ts timestamps", cleaned)

    # 5. Parse order_value_inr strings to numeric
    cleaned["order_value_inr"] = _parse_inr_values(cleaned["order_value_inr"])
    _record_audit_step(audit_rows, "5. Parse order_value_inr to numeric", cleaned)

    # 6. Mark impossible values as NaN before imputation
    cleaned.loc[cleaned["items"] <= 0, "items"] = np.nan
    cleaned.loc[cleaned["distance_km"] <= 0, "distance_km"] = np.nan
    _record_audit_step(
        audit_rows, "6. Flag impossible values (items <= 0, distance_km <= 0)", cleaned
    )

    # 7. Impute missing values (median for numeric, mode for categorical weather)
    for col in ["distance_km", "prep_time_min", "rider_load", "items"]:
        if cleaned[col].isna().any():
            cleaned[col] = cleaned[col].fillna(cleaned[col].median())
    if cleaned["weather"].isna().any():
        cleaned["weather"] = cleaned["weather"].fillna(cleaned["weather"].mode()[0])
    cleaned["items"] = cleaned["items"].astype(int)
    _record_audit_step(audit_rows, "7. Impute missing values (median/mode)", cleaned)

    if audit_path is not None:
        write_audit_report(audit_rows, audit_path)

    return cleaned


if __name__ == "__main__":
    raw_data = pd.read_csv(DEFAULT_INPUT_PATH)
    cleaned_data = clean_orders(raw_data, audit_path=DEFAULT_AUDIT_PATH)

    audit_preview = pd.DataFrame(
        [
            {"Metric": "Cleaned shape", "Value": f"{cleaned_data.shape[0]} rows x {cleaned_data.shape[1]} cols"},
            {"Metric": "Audited missing cells remaining", "Value": _count_audit_missing(cleaned_data)},
            {"Metric": "order_ts range", "Value": f"{cleaned_data['order_ts'].min()} -> {cleaned_data['order_ts'].max()}"},
        ]
    )
    print_df(audit_preview, n=5, title="Cleaning Summary")
    print(f"Audit report saved to: {DEFAULT_AUDIT_PATH}")
    #save the cleaned data to a csv file called "cleaned_orders.csv" in the data/data_sources directory
    cleaned_data.to_csv(DEFAULT_INPUT_PATH.parent / "cleaned_orders.csv", index=False)
    print(f"Cleaned data saved to: {DEFAULT_INPUT_PATH.parent / 'cleaned_orders.csv'}")
