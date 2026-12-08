# Capstone Project  Zomato Order Intelligence Platform: Delivery-Time, Cancellation-Risk and Support-Assistant System
This repository is dedicated to create a zomato like order intelligence platform where there are different intelligent component interconnected with one another.The order intelligence platform takes the decision in tough scenarios like: how long the food will take to reach the custome, whether the order will be cancelled or not, how was the experience for the customer, which restaurants available nearby. Besides I am building the chabot using the RAG technique to answer the customer queries.

The whole project is divided into 5 parts/ stages

## Part A: Data foundation and Statistical Audit


1. In this section I ran generate_data.py which contains synthetic data to be processed which resulted in 9 CSV files and 2 json scripts
2. As we are about the predict Estimated Time of Arrival (ETA) the main columns like distance_km, prep_time_min, rider_load and weather are the most impactful columns, and they are the ones that contained lots of impurities, data cleaning is essential.
3. For cleaning, 4 steps were suggested but by keeping the complexity in consideration, I have broke it down further to 7 statements as follows:
	    1. Normalize string `'NA'` / empty values in `weather` to missing (`NaN`).
    	    2. Remove exact duplicate rows.
            3. Standardize `city` formatting and map `'Bangalore'` -> `'Bengaluru'`.
            4. Parse mixed-format `order_ts` strings into `datetime64`.
    	    5. Convert `order_value_inr` strings (e.g., `'INR 1,234'`) to numeric floats.
    	    6. Mark impossible values (`items <= 0`, `distance_km <= 0`) and drop it.
    	    7. Impute missing numeric values with column medians and `weather` with mode.

4. All of those tasks performs under the one function which returns cleaned orders dataframe
5. The data has be splitted further in 80% and 20% for training and testing respectively which is saved as train.csv and test.csv.
6. As a part of outlier finding, only one column i.e. the value_in_inr has been analysed. After calculating quartiles Q1, Q3 and Interquartile range, I have checked whether the value is Below Q1 or Above Q3 and here is the report of the same.
{Show Outlier report}
7. Further couple of tasks has been wrapped up under the function merge_and_verify_summaries from Audit.py library where the tables of restaurant and customer has joined to orders table on restaurant id and customer id. Further, this merge is tested over there using assert function. After that further group summary by city and weather has been calculated and presented over there.

8. The following os the things I have done in Exploratory data analysis

### Exploratory Data Analysis (`run_task7_eda`)

To prevent data leakage from the test split, exploratory analysis is computed strictly on the imputed training dataset (`train_imp`):

1. **Skewness Check (Before & After `log1p` Transformation)**
   - Evaluates the distribution asymmetry (skewness) of `delivery_time_min` and `order_value_inr`.
   - Applies a `log1p` ($\ln(1 + x)$) transformation to compress large right-tail values (such as high-value party orders) while safely handling zero values.
   - Compares skewness before and after the transformation in a summary table (`skew_df`) to assess whether log-scaling stabilizes the distribution for downstream modeling.

2. **Top 3 Numeric Drivers of Delivery Time**
   - Filters numeric features to exclude non-predictive identifiers (`order_id`, `customer_id`, `restaurant_id`), the target itself (`delivery_time_min`), and post-outcome leaky columns (`refund_issued`).
   - Computes the Pearson correlation (`r`) between each remaining numeric feature and `delivery_time_min`.
   - Ranks features by absolute correlation (`|r|`) and extracts the top 3 strongest predictors along with their signed `pearson_r` and magnitude `abs_r` into `top3_corr_df`.

9. This is the following for the task 8:
### Hypothesis Testing & Confidence Intervals (`src/hypothesis_testing.py`)

Evaluates statistical assumptions and operational hypotheses strictly on the imputed training set (`data/data_sources/train.csv`) at significance level $\alpha = 0.05$, and exports a structured Markdown report to `reports/hypothesis_testing_report.md`:

1. **Weather Impact on Delivery Time (`test_weather_delivery_time`)**
   - Draws random samples of 500 orders each from `clear` and `rain` weather and checks normality of `delivery_time_min` using the **Shapiro-Wilk test**.
   - Automatically selects Welch's **independent two-sample t-test** if both samples pass normality ($p \ge 0.05$), or falls back to the non-parametric **Mann-Whitney U test** otherwise, justifying the choice from the normality results.

2. **Cross-City Delivery Time Comparison (`test_city_delivery_time`)**
   - Compares `delivery_time_min` across all five cities (`Bengaluru`, `Delhi`, `Hyderabad`, `Mumbai`, `Pune`) using **one-way ANOVA** when Step 1 supports normality, or the **Kruskal-Wallis test** otherwise.
   - Reports city-level summary statistics (`count`, `mean`, `std`, `median`) and interprets whether localized vs. uniform city SLAs are warranted.

3. **Payment Mode & Cancellation Independence (`test_payment_cancellation_independence`)**
   - Runs a **Chi-square test of independence** between `payment_mode` and `cancelled`.
   - Outputs both observed and expected frequency contingency tables and notes why statistical association does not establish causation due to potential confounding variables.

4. **95% Confidence Interval & Error Definitions (`compute_delivery_time_ci`)**
   - Computes the 95% confidence interval for mean `delivery_time_min` using $\bar{x} \pm 1.96 \times \frac{s}{\sqrt{n}}$.
   - Documents the frequentist interpretation of the 95% interval along with business definitions of **Type I** (false positive) and **Type II** (false negative) errors for Test 1.

**Run standalone:**
```bash
python -m src.hypothesis_testing
```
