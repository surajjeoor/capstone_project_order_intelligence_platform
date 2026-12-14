# Part B — Neural Network Challenger Report

## 1. Training Configuration & Early Stopping

- **Split:** 80/20 stratified validation hold-out from `train.csv` (`random_state=42`).
- **DataLoader:** `batch_size=256`, `shuffle=True` on training split, `shuffle=False` on validation/test.
- **Loss & Optimizer:** `BCEWithLogitsLoss`, `Adam(lr=1e-3, weight_decay=1e-4)` with `ReduceLROnPlateau(mode="max", factor=0.5, patience=3)` monitoring validation PR-AUC.
- **Early Stopping:** Monitoring validation PR-AUC (`patience=8`, `max_epochs=60`). Stopped after best epoch **`22`** (best validation PR-AUC = **`0.2814`**).

## 2. Per-Epoch Training Log

|   Epoch |   Train Loss |   Val Loss |   Val PR-AUC |   Learning Rate |
|--------:|-------------:|-----------:|-------------:|----------------:|
|       1 |       0.7888 |     0.6089 |       0.104  |          0.001  |
|       2 |       0.5487 |     0.464  |       0.1228 |          0.001  |
|       3 |       0.4328 |     0.3671 |       0.1327 |          0.001  |
|       4 |       0.36   |     0.3125 |       0.1471 |          0.001  |
|       5 |       0.3165 |     0.2779 |       0.1671 |          0.001  |
|       6 |       0.2842 |     0.2535 |       0.1867 |          0.001  |
|       7 |       0.2677 |     0.2391 |       0.2004 |          0.001  |
|       8 |       0.2519 |     0.2318 |       0.2027 |          0.001  |
|       9 |       0.2476 |     0.2222 |       0.2163 |          0.001  |
|      10 |       0.2411 |     0.2174 |       0.2265 |          0.001  |
|      11 |       0.2367 |     0.2139 |       0.2429 |          0.001  |
|      12 |       0.2306 |     0.21   |       0.2483 |          0.001  |
|      13 |       0.2337 |     0.2077 |       0.2533 |          0.001  |
|      14 |       0.2243 |     0.2061 |       0.2629 |          0.001  |
|      15 |       0.2239 |     0.2051 |       0.2674 |          0.001  |
|      16 |       0.224  |     0.2046 |       0.2704 |          0.001  |
|      17 |       0.2211 |     0.2025 |       0.2681 |          0.001  |
|      18 |       0.223  |     0.202  |       0.2773 |          0.001  |
|      19 |       0.2198 |     0.2023 |       0.2744 |          0.001  |
|      20 |       0.2152 |     0.2012 |       0.2765 |          0.001  |
|      21 |       0.2164 |     0.2008 |       0.2696 |          0.001  |
|      22 |       0.2154 |     0.1999 |       0.2814 |          0.001  |
|      23 |       0.2183 |     0.2006 |       0.2744 |          0.001  |
|      24 |       0.2105 |     0.1992 |       0.2746 |          0.001  |
|      25 |       0.209  |     0.1987 |       0.2727 |          0.001  |
|      26 |       0.2129 |     0.199  |       0.2741 |          0.001  |
|      27 |       0.2142 |     0.199  |       0.2736 |          0.0005 |
|      28 |       0.207  |     0.1995 |       0.2722 |          0.0005 |
|      29 |       0.2104 |     0.199  |       0.2715 |          0.0005 |
|      30 |       0.2117 |     0.1992 |       0.2727 |          0.0005 |

## 3. Weight Serialization & Reload Verification

- **Saved Weights:** `models/cancel_mlp.pt`
- **Reload Verification:** Reloaded `state_dict` into a freshly constructed `neural_net_challenger` instance and asserted validation logits match within `1e-6`.
- **Max Absolute Logit Difference on Validation Set:** `0.00e+00` (`<= 1e-6` PASS)

## 4. Test-Set Comparison vs. Best Stage 2 Model (Stage 2 Cost Rule)

Cost rule: `FN = INR 250`, `FP = INR 25` (thresholds selected strictly on validation / training OOF predictions, never on the test set, by sweeping `0.05` to `0.95`).

| Model                                                                   |   Threshold |   Test PR-AUC |   Test Recall |   Test Precision |   Cost (INR / 1,000 orders) |
|:------------------------------------------------------------------------|------------:|--------------:|--------------:|-----------------:|----------------------------:|
| Neural Net Challenger (MLP, threshold @ val min-cost)                   |        0.16 |        0.22   |        0.4539 |           0.215  |                     11776.2 |
| Best Stage 2: Logistic Regression (balanced) (threshold @ OOF min-cost) |        0.58 |        0.1956 |        0.5395 |           0.1687 |                     12015.7 |

## 5. Serving Recommendation (91 words)

Serve **Logistic Regression (balanced)** in production for now despite the neural challenger's slightly higher test PR-AUC (`0.2200` vs. `0.1956`) and lower test cost (`INR 11776.23` vs. `INR 12015.67` per 1,000 orders; recall `0.4539`/`0.5395`, precision `0.2150`/`0.1687`), unless operating-cost savings outweigh explainability. Concretely, Logistic Regression (balanced) provides immediate feature-level interpretability for operations teams and simpler CPU serving via joblib, whereas the MLP is a black-box requiring PyTorch dependencies and SHAP Kernel/Deep approximations. If minimizing cancellation loss (`INR 239.44` per 1,000 orders) is the top priority, promote the calibrated MLP behind an API wrapper.
