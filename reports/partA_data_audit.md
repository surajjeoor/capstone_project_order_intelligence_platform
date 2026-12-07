# Part A: Orders Data Cleaning Audit

Tracked missing cells across: `distance_km, prep_time_min, rider_load, weather`.

| Step                                                     |   Row Count |   Missing Cells (Total) |   distance_km NA |   prep_time_min NA |   rider_load NA |   weather NA |
|:---------------------------------------------------------|------------:|------------------------:|-----------------:|-------------------:|----------------:|-------------:|
| 0. Raw loaded data                                       |       12400 |                    1491 |              493 |                376 |             376 |          246 |
| 1. Normalize 'NA' strings in weather                     |       12400 |                    1491 |              493 |                376 |             376 |          246 |
| 2. Drop exact duplicate rows                             |       12000 |                    1440 |              480 |                360 |             360 |          240 |
| 3. Standardize city names                                |       12000 |                    1440 |              480 |                360 |             360 |          240 |
| 4. Parse order_ts timestamps                             |       12000 |                    1440 |              480 |                360 |             360 |          240 |
| 5. Parse order_value_inr to numeric                      |       12000 |                    1440 |              480 |                360 |             360 |          240 |
| 6. Drop impossible values (items <= 0, distance_km <= 0) |       11481 |                     922 |                0 |                343 |             347 |          232 |
| 7. Impute missing values (median/mode)                   |       11481 |                       0 |                0 |                  0 |               0 |            0 |
