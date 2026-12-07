from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats

from src.data_cleaning import print_df

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TRAIN_PATH = PROJECT_ROOT / "data" / "data_sources" / "train.csv"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "reports" / "hypothesis_testing_report.md"
ALPHA = 0.05


def _decision_text(p_value: float, alpha: float = ALPHA) -> str:
    return "Reject H0" if p_value < alpha else "Fail to reject H0"


def test_weather_delivery_time(
    train_imp: pd.DataFrame,
    sample_size: int = 500,
    seed: int = 42,
    alpha: float = ALPHA,
) -> Dict[str, Any]:
    """Check normality on 500-row clear/rain samples, then run t-test or Mann-Whitney U."""
    clear_all = train_imp.loc[train_imp["weather"] == "clear", "delivery_time_min"].astype(float)
    rain_all = train_imp.loc[train_imp["weather"] == "rain", "delivery_time_min"].astype(float)

    clear_sample = clear_all.sample(n=min(sample_size, len(clear_all)), random_state=seed)
    rain_sample = rain_all.sample(n=min(sample_size, len(rain_all)), random_state=seed)

    sw_clear_stat, sw_clear_p = stats.shapiro(clear_sample)
    sw_rain_stat, sw_rain_p = stats.shapiro(rain_sample)

    both_normal = (sw_clear_p >= alpha) and (sw_rain_p >= alpha)

    if both_normal:
        chosen_test = "Independent Two-Sample t-test (Welch)"
        stat_name = "t"
        test_stat, test_p = stats.ttest_ind(clear_all, rain_all, equal_var=False)
        justification = (
            f"Both Shapiro-Wilk tests failed to reject normality "
            f"(clear p={sw_clear_p:.4g}, rain p={sw_rain_p:.4g} >= {alpha}), "
            "so the parametric independent two-sample t-test is appropriate."
        )
    else:
        chosen_test = "Mann-Whitney U test"
        stat_name = "U"
        test_stat, test_p = stats.mannwhitneyu(clear_all, rain_all, alternative="two-sided")
        justification = (
            f"At least one weather sample departs significantly from normality under Shapiro-Wilk "
            f"(clear p={sw_clear_p:.4g}, rain p={sw_rain_p:.4g}; alpha={alpha}), "
            "so the non-parametric Mann-Whitney U test is used instead of a t-test."
        )

    if test_p < alpha:
        business_decision = (
            f"Reject H0 (p={test_p:.4e} < {alpha}): rain weather significantly changes delivery times "
            f"(clear mean={clear_all.mean():.2f} min vs rain mean={rain_all.mean():.2f} min), "
            "so ETA models and customer promises should add a weather delay buffer during rain."
        )
    else:
        business_decision = (
            f"Fail to reject H0 (p={test_p:.4g} >= {alpha}): there is insufficient evidence that "
            "delivery times differ between clear and rain weather, so separate rain ETA buffers are not justified."
        )

    normality_df = pd.DataFrame(
        [
            {
                "Group": "weather == 'clear' (n=500)",
                "H0": "delivery_time_min is normally distributed",
                "H1": "delivery_time_min is not normally distributed",
                "Test": "Shapiro-Wilk",
                "Statistic (W)": round(float(sw_clear_stat), 4),
                "p-value": f"{sw_clear_p:.4e}",
                "alpha": alpha,
                "Result": _decision_text(float(sw_clear_p), alpha),
            },
            {
                "Group": "weather == 'rain' (n=500)",
                "H0": "delivery_time_min is normally distributed",
                "H1": "delivery_time_min is not normally distributed",
                "Test": "Shapiro-Wilk",
                "Statistic (W)": round(float(sw_rain_stat), 4),
                "p-value": f"{sw_rain_p:.4e}",
                "alpha": alpha,
                "Result": _decision_text(float(sw_rain_p), alpha),
            },
        ]
    )

    return {
        "both_normal": both_normal,
        "normality_df": normality_df,
        "chosen_test": chosen_test,
        "stat_name": stat_name,
        "statistic": float(test_stat),
        "p_value": float(test_p),
        "alpha": alpha,
        "h0": "Clear and rain weather orders have the same delivery_time_min distribution (equal mean/location).",
        "h1": "Clear and rain weather orders differ in delivery_time_min distribution (unequal mean/location).",
        "justification": justification,
        "business_decision": business_decision,
        "clear_mean": float(clear_all.mean()),
        "rain_mean": float(rain_all.mean()),
        "clear_n": int(len(clear_all)),
        "rain_n": int(len(rain_all)),
    }


def test_city_delivery_time(
    train_imp: pd.DataFrame,
    both_normal_from_step1: bool,
    alpha: float = ALPHA,
) -> Dict[str, Any]:
    """Compare delivery_time_min across the five cities with ANOVA or Kruskal-Wallis."""
    cities = sorted(train_imp["city"].unique())
    groups = [
        train_imp.loc[train_imp["city"] == c, "delivery_time_min"].astype(float).to_numpy()
        for c in cities
    ]

    if both_normal_from_step1:
        chosen_test = "One-way ANOVA"
        stat_name = "F"
        stat_val, p_val = stats.f_oneway(*groups)
        justification = "Step 1 normality checks passed, supporting parametric one-way ANOVA."
    else:
        chosen_test = "Kruskal-Wallis test"
        stat_name = "H"
        stat_val, p_val = stats.kruskal(*groups)
        justification = (
            "Step 1 Shapiro-Wilk normality checks argued against normality, "
            "so the non-parametric Kruskal-Wallis test is used instead of one-way ANOVA."
        )

    city_summary_df = (
        train_imp.groupby("city")["delivery_time_min"]
        .agg(count="count", mean="mean", std="std", median="median")
        .round(2)
        .reset_index()
    )

    if p_val < alpha:
        business_decision = (
            f"Reject H0 (p={p_val:.4e} < {alpha}): delivery times differ significantly across at least one city, "
            "meaning operations should tailor rider staffing, dispatch routing, or SLA buffers by city rather than using a single uniform policy."
        )
    else:
        business_decision = (
            f"Fail to reject H0 (p={p_val:.4g} >= {alpha}): delivery times do not differ significantly across the five cities, "
            "meaning a single standardized national ETA and dispatch SLA policy is sufficient across markets."
        )

    business_implication = (
        "A significant result indicates city-level operational differences (traffic, zone density, or fleet supply) "
        "requiring localized SLA targets and rider allocation, whereas a non-significant result indicates uniform "
        "delivery performance across cities so a single platform-wide SLA policy is appropriate."
    )

    return {
        "chosen_test": chosen_test,
        "stat_name": stat_name,
        "statistic": float(stat_val),
        "p_value": float(p_val),
        "alpha": alpha,
        "h0": "Delivery time distribution (mean/median) is equal across all five cities.",
        "h1": "At least one city has a different delivery time distribution (mean/median).",
        "justification": justification,
        "business_decision": business_decision,
        "business_implication": business_implication,
        "city_summary_df": city_summary_df,
    }


def test_payment_cancellation_independence(
    train_imp: pd.DataFrame,
    alpha: float = ALPHA,
) -> Dict[str, Any]:
    """Run chi-square test of independence between payment_mode and cancelled."""
    observed = pd.crosstab(train_imp["payment_mode"], train_imp["cancelled"])
    observed.columns = [f"cancelled={c}" for c in observed.columns]

    chi2, p_val, dof, expected_arr = stats.chi2_contingency(observed)
    expected = pd.DataFrame(
        np.round(expected_arr, 2),
        index=observed.index,
        columns=observed.columns,
    )

    if p_val < alpha:
        business_decision = (
            f"Reject H0 (p={p_val:.4e} < {alpha}): payment mode and order cancellation are statistically associated, "
            "so risk checks and cancellation-prevention nudges should account for payment method (especially high-cancel modes like COD)."
        )
    else:
        business_decision = (
            f"Fail to reject H0 (p={p_val:.4g} >= {alpha}): cancellation rates do not differ significantly across payment modes, "
            "so payment-mode-specific cancellation interventions are unnecessary."
        )

    causation_note = (
        "A significant chi-square association does not prove payment mode causes cancellations because confounding factors "
        "(such as order value, delivery distance, rider load, or customer intent) can influence both the chosen payment method and cancellation likelihood."
    )

    return {
        "chosen_test": f"Chi-square test of independence (dof={dof})",
        "stat_name": "chi2",
        "statistic": float(chi2),
        "dof": int(dof),
        "p_value": float(p_val),
        "alpha": alpha,
        "h0": "payment_mode and cancelled are statistically independent.",
        "h1": "payment_mode and cancelled are associated (not independent).",
        "observed_df": observed.reset_index(),
        "expected_df": expected.reset_index(),
        "business_decision": business_decision,
        "causation_note": causation_note,
    }


def compute_delivery_time_ci(
    train_imp: pd.DataFrame,
    z_value: float = 1.96,
) -> Dict[str, Any]:
    """Compute the 95% confidence interval of mean delivery_time_min via xbar +/- 1.96 * s / sqrt(n)."""
    series = train_imp["delivery_time_min"].astype(float)
    n = int(len(series))
    mean_val = float(series.mean())
    std_val = float(series.std(ddof=1))
    se = std_val / np.sqrt(n)
    margin = z_value * se
    ci_low = mean_val - margin
    ci_high = mean_val + margin

    ci_interpretation = (
        "A 95% confidence interval means that if we repeated the same sampling and interval-estimation procedure many times, "
        "about 95% of the resulting intervals would contain the true population mean delivery time."
    )
    type1_error = (
        "For Test 1, a Type I error (false positive) occurs if we conclude clear and rain delivery times differ when they actually do not, "
        "causing operations to unnecessarily pad ETAs or over-allocate riders during rain."
    )
    type2_error = (
        "For Test 1, a Type II error (false negative) occurs if we fail to detect a real delivery-time difference during rain, "
        "leaving customer ETAs overly optimistic and leading to missed SLAs and higher cancellations."
    )

    return {
        "n": n,
        "mean": mean_val,
        "std": std_val,
        "se": float(se),
        "margin_of_error": float(margin),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "ci_interpretation": ci_interpretation,
        "type1_error": type1_error,
        "type2_error": type2_error,
    }


def run_hypothesis_tests(
    train_imp: pd.DataFrame,
    report_path: Optional[Path] = DEFAULT_REPORT_PATH,
    alpha: float = ALPHA,
) -> Dict[str, Any]:
    """Run all Part A hypothesis tests and optionally write the Markdown report."""
    assert train_imp.isna().sum().sum() == 0, "Expected imputed training set with zero missing values."

    test1 = test_weather_delivery_time(train_imp, sample_size=500, seed=42, alpha=alpha)
    test2 = test_city_delivery_time(train_imp, both_normal_from_step1=test1["both_normal"], alpha=alpha)
    test3 = test_payment_cancellation_independence(train_imp, alpha=alpha)
    ci_res = compute_delivery_time_ci(train_imp)

    summary_rows: List[Dict[str, Any]] = [
        {
            "Test": f"Test 1: Weather (clear vs rain) — {test1['chosen_test']}",
            "H0": test1["h0"],
            "H1": test1["h1"],
            "Statistic": f"{test1['stat_name']} = {test1['statistic']:.4f}",
            "p-value": f"{test1['p_value']:.4e}",
            "alpha": alpha,
            "Decision": _decision_text(test1["p_value"], alpha),
            "Business Decision": test1["business_decision"],
        },
        {
            "Test": f"Test 2: Five Cities — {test2['chosen_test']}",
            "H0": test2["h0"],
            "H1": test2["h1"],
            "Statistic": f"{test2['stat_name']} = {test2['statistic']:.4f}",
            "p-value": f"{test2['p_value']:.4e}",
            "alpha": alpha,
            "Decision": _decision_text(test2["p_value"], alpha),
            "Business Decision": test2["business_decision"],
        },
        {
            "Test": f"Test 3: payment_mode vs cancelled — {test3['chosen_test']}",
            "H0": test3["h0"],
            "H1": test3["h1"],
            "Statistic": f"{test3['stat_name']} = {test3['statistic']:.4f}",
            "p-value": f"{test3['p_value']:.4e}",
            "alpha": alpha,
            "Decision": _decision_text(test3["p_value"], alpha),
            "Business Decision": test3["business_decision"],
        },
    ]
    summary_df = pd.DataFrame(summary_rows)

    ci_df = pd.DataFrame(
        [
            {
                "n": ci_res["n"],
                "Mean (x-bar)": round(ci_res["mean"], 4),
                "Std Dev (s)": round(ci_res["std"], 4),
                "Std Error (s/sqrt(n))": round(ci_res["se"], 4),
                "Margin of Error": round(ci_res["margin_of_error"], 4),
                "95% CI Lower": round(ci_res["ci_low"], 4),
                "95% CI Upper": round(ci_res["ci_high"], 4),
            }
        ]
    )

    if report_path is not None:
        write_hypothesis_report(
            summary_df=summary_df,
            test1=test1,
            test2=test2,
            test3=test3,
            ci_df=ci_df,
            ci_res=ci_res,
            output_path=report_path,
        )

    return {
        "summary_df": summary_df,
        "test1": test1,
        "test2": test2,
        "test3": test3,
        "ci_df": ci_df,
        "ci_res": ci_res,
    }


def write_hypothesis_report(
    summary_df: pd.DataFrame,
    test1: Dict[str, Any],
    test2: Dict[str, Any],
    test3: Dict[str, Any],
    ci_df: pd.DataFrame,
    ci_res: Dict[str, Any],
    output_path: Path = DEFAULT_REPORT_PATH,
) -> Path:
    """Write all hypothesis tests, contingency tables, CI, and interpretations to Markdown."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sections = [
        "# Part A: Hypothesis Testing & Confidence Interval Report\n",
        f"Evaluated on the imputed training set (`n = {ci_res['n']}` rows) at significance level `alpha = {ALPHA}`.\n",
        "## Summary of Hypothesis Tests\n",
        summary_df.to_markdown(index=False),
        "\n## Test 1: Normality Check (n=500 each) & Clear vs Rain Delivery Time\n",
        f"**Normality Check (Shapiro-Wilk on 500-row random samples):**\n\n{test1['normality_df'].to_markdown(index=False)}\n",
        f"**Test Choice Justification:** {test1['justification']}\n",
        f"- **Selected Test:** {test1['chosen_test']} (clear n={test1['clear_n']}, mean={test1['clear_mean']:.2f} min; rain n={test1['rain_n']}, mean={test1['rain_mean']:.2f} min)\n"
        f"- **H0:** {test1['h0']}\n"
        f"- **H1:** {test1['h1']}\n"
        f"- **Test Statistic:** `{test1['stat_name']} = {test1['statistic']:.4f}` | **p-value:** `{test1['p_value']:.4e}` | **alpha:** `{test1['alpha']}`\n"
        f"- **Business Decision:** {test1['business_decision']}\n",
        "## Test 2: Delivery Time Across the Five Cities\n",
        f"**Test Choice Justification:** {test2['justification']}\n",
        f"- **Selected Test:** {test2['chosen_test']}\n"
        f"- **H0:** {test2['h0']}\n"
        f"- **H1:** {test2['h1']}\n"
        f"- **Test Statistic:** `{test2['stat_name']} = {test2['statistic']:.4f}` | **p-value:** `{test2['p_value']:.4e}` | **alpha:** `{test2['alpha']}`\n"
        f"- **Business Decision:** {test2['business_decision']}\n"
        f"- **Business Meaning:** {test2['business_implication']}\n",
        f"### City-Level Delivery Time Summary\n\n{test2['city_summary_df'].to_markdown(index=False)}\n",
        "## Test 3: Independence of `payment_mode` and `cancelled`\n",
        f"- **Test:** {test3['chosen_test']}\n"
        f"- **H0:** {test3['h0']}\n"
        f"- **H1:** {test3['h1']}\n"
        f"- **Test Statistic:** `chi2 = {test3['statistic']:.4f}` (dof={test3['dof']}) | **p-value:** `{test3['p_value']:.4e}` | **alpha:** `{test3['alpha']}`\n"
        f"- **Business Decision:** {test3['business_decision']}\n"
        f"- **Association vs. Causation:** {test3['causation_note']}\n",
        f"### Observed Frequencies\n\n{test3['observed_df'].to_markdown(index=False)}\n",
        f"### Expected Frequencies\n\n{test3['expected_df'].to_markdown(index=False)}\n",
        "## Test 4: 95% Confidence Interval & Type I / Type II Errors\n",
        "Formula: $\\bar{x} \\pm 1.96 \\times \\frac{s}{\\sqrt{n}}$\n",
        ci_df.to_markdown(index=False),
        f"\n- **95% CI Interpretation:** {ci_res['ci_interpretation']}\n"
        f"- **Type I Error (Test 1):** {ci_res['type1_error']}\n"
        f"- **Type II Error (Test 1):** {ci_res['type2_error']}\n",
    ]
    output_path.write_text("\n".join(sections), encoding="utf-8")
    return output_path


if __name__ == "__main__":
    train_df = pd.read_csv(DEFAULT_TRAIN_PATH)
    results = run_hypothesis_tests(train_df, report_path=DEFAULT_REPORT_PATH)
    print_df(results["summary_df"], n=10, title="Hypothesis Testing Summary")
    print_df(results["ci_df"], n=5, title="95% CI of Mean delivery_time_min")
    print(f"Hypothesis testing report saved to: {DEFAULT_REPORT_PATH}")
