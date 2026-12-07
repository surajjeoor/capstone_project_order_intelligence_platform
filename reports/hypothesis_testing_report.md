# Part A: Hypothesis Testing & Confidence Interval Report

Evaluated on the imputed training set (`n = 9184` rows) at significance level `alpha = 0.05`.

## Summary of Hypothesis Tests

| Test                                                                        | H0                                                                                                | H1                                                                                              | Statistic        |    p-value |   alpha | Decision          | Business Decision                                                                                                                                                                                                               |
|:----------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------|:-----------------|-----------:|--------:|:------------------|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Test 1: Weather (clear vs rain) — Mann-Whitney U test                       | Clear and rain weather orders have the same delivery_time_min distribution (equal mean/location). | Clear and rain weather orders differ in delivery_time_min distribution (unequal mean/location). | U = 4824494.0000 | 4.6978e-58 |    0.05 | Reject H0         | Reject H0 (p=4.6978e-58 < 0.05): rain weather significantly changes delivery times (clear mean=51.70 min vs rain mean=57.30 min), so ETA models and customer promises should add a weather delay buffer during rain.            |
| Test 2: Five Cities — Kruskal-Wallis test                                   | Delivery time distribution (mean/median) is equal across all five cities.                         | At least one city has a different delivery time distribution (mean/median).                     | H = 3.3126       | 0.50694    |    0.05 | Fail to reject H0 | Fail to reject H0 (p=0.5069 >= 0.05): delivery times do not differ significantly across the five cities, meaning a single standardized national ETA and dispatch SLA policy is sufficient across markets.                       |
| Test 3: payment_mode vs cancelled — Chi-square test of independence (dof=3) | payment_mode and cancelled are statistically independent.                                         | payment_mode and cancelled are associated (not independent).                                    | chi2 = 209.7949  | 3.2249e-45 |    0.05 | Reject H0         | Reject H0 (p=3.2249e-45 < 0.05): payment mode and order cancellation are statistically associated, so risk checks and cancellation-prevention nudges should account for payment method (especially high-cancel modes like COD). |

## Test 1: Normality Check (n=500 each) & Clear vs Rain Delivery Time

**Normality Check (Shapiro-Wilk on 500-row random samples):**

| Group                      | H0                                        | H1                                            | Test         |   Statistic (W) |    p-value |   alpha | Result    |
|:---------------------------|:------------------------------------------|:----------------------------------------------|:-------------|----------------:|-----------:|--------:|:----------|
| weather == 'clear' (n=500) | delivery_time_min is normally distributed | delivery_time_min is not normally distributed | Shapiro-Wilk |          0.9564 | 5.2986e-11 |    0.05 | Reject H0 |
| weather == 'rain' (n=500)  | delivery_time_min is normally distributed | delivery_time_min is not normally distributed | Shapiro-Wilk |          0.9779 | 7.2314e-07 |    0.05 | Reject H0 |

**Test Choice Justification:** At least one weather sample departs significantly from normality under Shapiro-Wilk (clear p=5.299e-11, rain p=7.231e-07; alpha=0.05), so the non-parametric Mann-Whitney U test is used instead of a t-test.

- **Selected Test:** Mann-Whitney U test (clear n=6524, mean=51.70 min; rain n=1945, mean=57.30 min)
- **H0:** Clear and rain weather orders have the same delivery_time_min distribution (equal mean/location).
- **H1:** Clear and rain weather orders differ in delivery_time_min distribution (unequal mean/location).
- **Test Statistic:** `U = 4824494.0000` | **p-value:** `4.6978e-58` | **alpha:** `0.05`
- **Business Decision:** Reject H0 (p=4.6978e-58 < 0.05): rain weather significantly changes delivery times (clear mean=51.70 min vs rain mean=57.30 min), so ETA models and customer promises should add a weather delay buffer during rain.

## Test 2: Delivery Time Across the Five Cities

**Test Choice Justification:** Step 1 Shapiro-Wilk normality checks argued against normality, so the non-parametric Kruskal-Wallis test is used instead of one-way ANOVA.

- **Selected Test:** Kruskal-Wallis test
- **H0:** Delivery time distribution (mean/median) is equal across all five cities.
- **H1:** At least one city has a different delivery time distribution (mean/median).
- **Test Statistic:** `H = 3.3126` | **p-value:** `5.0694e-01` | **alpha:** `0.05`
- **Business Decision:** Fail to reject H0 (p=0.5069 >= 0.05): delivery times do not differ significantly across the five cities, meaning a single standardized national ETA and dispatch SLA policy is sufficient across markets.
- **Business Meaning:** A significant result indicates city-level operational differences (traffic, zone density, or fleet supply) requiring localized SLA targets and rider allocation, whereas a non-significant result indicates uniform delivery performance across cities so a single platform-wide SLA policy is appropriate.

### City-Level Delivery Time Summary

| city      |   count |   mean |   std |   median |
|:----------|--------:|-------:|------:|---------:|
| Bengaluru |    1848 |  54.03 | 14.12 |    52.6  |
| Delhi     |    1771 |  53.78 | 14.44 |    52.1  |
| Hyderabad |    1660 |  53.62 | 14.77 |    51.55 |
| Mumbai    |    2036 |  53.98 | 14.72 |    52    |
| Pune      |    1869 |  54.37 | 14.92 |    52.6  |

## Test 3: Independence of `payment_mode` and `cancelled`

- **Test:** Chi-square test of independence (dof=3)
- **H0:** payment_mode and cancelled are statistically independent.
- **H1:** payment_mode and cancelled are associated (not independent).
- **Test Statistic:** `chi2 = 209.7949` (dof=3) | **p-value:** `3.2249e-45` | **alpha:** `0.05`
- **Business Decision:** Reject H0 (p=3.2249e-45 < 0.05): payment mode and order cancellation are statistically associated, so risk checks and cancellation-prevention nudges should account for payment method (especially high-cancel modes like COD).
- **Association vs. Causation:** A significant chi-square association does not prove payment mode causes cancellations because confounding factors (such as order value, delivery distance, rider load, or customer intent) can influence both the chosen payment method and cancellation likelihood.

### Observed Frequencies

| payment_mode   |   cancelled=0 |   cancelled=1 |
|:---------------|--------------:|--------------:|
| card           |          1754 |            91 |
| cod            |          1492 |           250 |
| upi            |          4477 |           224 |
| wallet         |           855 |            41 |

### Expected Frequencies

| payment_mode   |   cancelled=0 |   cancelled=1 |
|:---------------|--------------:|--------------:|
| card           |       1723.26 |        121.74 |
| cod            |       1627.06 |        114.94 |
| upi            |       4390.81 |        310.19 |
| wallet         |        836.88 |         59.12 |

## Test 4: 95% Confidence Interval & Type I / Type II Errors

Formula: $\bar{x} \pm 1.96 \times \frac{s}{\sqrt{n}}$

|    n |   Mean (x-bar) |   Std Dev (s) |   Std Error (s/sqrt(n)) |   Margin of Error |   95% CI Lower |   95% CI Upper |
|-----:|---------------:|--------------:|------------------------:|------------------:|---------------:|---------------:|
| 9184 |        53.9671 |       14.5969 |                  0.1523 |            0.2985 |        53.6685 |        54.2656 |

- **95% CI Interpretation:** A 95% confidence interval means that if we repeated the same sampling and interval-estimation procedure many times, about 95% of the resulting intervals would contain the true population mean delivery time.
- **Type I Error (Test 1):** For Test 1, a Type I error (false positive) occurs if we conclude clear and rain delivery times differ when they actually do not, causing operations to unnecessarily pad ETAs or over-allocate riders during rain.
- **Type II Error (Test 1):** For Test 1, a Type II error (false negative) occurs if we fail to detect a real delivery-time difference during rain, leaving customer ETAs overly optimistic and leading to missed SLAs and higher cancellations.
