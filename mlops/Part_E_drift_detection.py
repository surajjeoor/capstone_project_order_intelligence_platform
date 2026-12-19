from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

NUMERIC_INPUTS = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
]

WEATHER_CATEGORIES = ["clear", "rain", "heavy_rain", "missing"]
EPS = 1e-4

PROJECT_ROOT=Path(__file__).resolve().parent.parent
TEST_PATH = PROJECT_ROOT / "data" / "data_sources" / "test.csv"
TRAIN_PATH = PROJECT_ROOT / "data" / "data_sources" / "train.csv"


def drift_flag(psi: float) -> str:
    if psi < 0.1:
        return "no drift"
    if psi <= 0.2:
        return "monitor"
    return "significant drift"


def compute_numeric_psi(ref: np.ndarray, cur: np.ndarray, n_bins: int = 10) -> tuple[float, int]:
    """Computes PSI using reference quantile bins, dropping duplicate edges and reporting actual bin count."""
    ref_clean = ref[~np.isnan(ref)]
    cur_clean = cur[~np.isnan(cur)]

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(ref_clean, quantiles))

    # Collapse to 1 bin if feature is effectively constant / binary-degenerate quantile edges
    if len(edges) <= 2:
        return 0.0, 1

    actual_bins = len(edges) - 1
    ref_counts, _ = np.histogram(ref_clean, bins=edges)
    cur_counts, _ = np.histogram(cur_clean, bins=edges)

    ref_share = ref_counts / max(len(ref_clean), 1)
    cur_share = cur_counts / max(len(cur_clean), 1)

    ref_share = np.where(ref_share == 0, EPS, ref_share)
    cur_share = np.where(cur_share == 0, EPS, cur_share)

    psi = float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))
    return psi, actual_bins


def compute_weather_psi(ref_s: pd.Series, cur_s: pd.Series) -> tuple[float, int]:
    ref_norm = ref_s.fillna("missing").astype(str)
    cur_norm = cur_s.fillna("missing").astype(str)

    psi = 0.0
    for cat in WEATHER_CATEGORIES:
        e = float((ref_norm == cat).mean())
        a = float((cur_norm == cat).mean())
        e = EPS if e == 0 else e
        a = EPS if a == 0 else a
        psi += (a - e) * np.log(a / e)
    return float(psi), len(WEATHER_CATEGORIES)


def make_shifted_test(test_df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Adds +4 to distance_km and relabels non-heavy_rain rows (including missing) to heavy_rain until exactly 25%."""
    shifted = test_df.copy()
    shifted["distance_km"] = shifted["distance_km"] + 4.0

    n_rows = len(shifted)
    target_count = int(round(0.25 * n_rows))
    is_heavy = shifted["weather"].fillna("missing") == "heavy_rain"
    current_heavy = int(is_heavy.sum())
    to_relabel = max(0, target_count - current_heavy)

    rng = np.random.default_rng(seed)
    candidate_idx = shifted.index[~is_heavy].to_numpy()
    chosen_idx = rng.choice(candidate_idx, size=to_relabel, replace=False)
    shifted.loc[chosen_idx, "weather"] = "heavy_rain"

    print(
        f"[Shifted Test Constructed] heavy_rain: {current_heavy}/{n_rows} -> "
        f"{int((shifted['weather'] == 'heavy_rain').sum())}/{n_rows} "
        f"(relabelled {to_relabel} rows, seed={seed})"
    )
    return shifted


def run_drift_report(ref_df: pd.DataFrame, cur_df: pd.DataFrame, title: str) -> None:
    print(f"\n=== {title} ===")
    print("| Feature | Type | Bins Used | KS Statistic | KS p-value | PSI | Flag |")
    print("| :--- | :--- | :---: | :---: | :---: | :---: | :--- |")

    for col in NUMERIC_INPUTS:
        ref_vals = pd.to_numeric(ref_df[col], errors="coerce").to_numpy(dtype=float)
        cur_vals = pd.to_numeric(cur_df[col], errors="coerce").to_numpy(dtype=float)
        ks_stat, ks_p = ks_2samp(
            ref_vals[~np.isnan(ref_vals)],
            cur_vals[~np.isnan(cur_vals)],
        )
        psi, bins_used = compute_numeric_psi(ref_vals, cur_vals, n_bins=10)
        print(
            f"| `{col}` | numeric | {bins_used} | {ks_stat:.4f} | {ks_p:.4g} | {psi:.4f} | {drift_flag(psi)} |"
        )

    w_psi, w_bins = compute_weather_psi(ref_df["weather"], cur_df["weather"])
    print(
        f"| `weather` | categorical | {w_bins} | — | — | {w_psi:.4f} | {drift_flag(w_psi)} |"
    )


def main() -> None:
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)
    shifted_test_df = make_shifted_test(test_df, seed=42)

    run_drift_report(train_df, test_df, "Drift Report A: Reference (train.csv) vs. Unshifted Test (test.csv)")
    run_drift_report(train_df, shifted_test_df, "Drift Report B: Reference (train.csv) vs. Shifted Test")


if __name__ == "__main__":
    main()