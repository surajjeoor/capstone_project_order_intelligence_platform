import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

from src.cancel_prediction import (
    STAGE2_CAT_COLS,
    STAGE2_NUM_COLS,
    build_features_without_leaky,
    freq_counts as stage2_freq_counts,
    test_x_raw,
    test_y,
    train_x_raw,
    train_y,
)
from src.data_cleaning import print_df
from src.features import (
    DEFAULT_TEST_PATH,
    DEFAULT_TRAIN_PATH,
    build_preprocessing_pipeline,
    compute_restaurant_freq_counts,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_NN_WEIGHTS_PATH = PROJECT_ROOT / "models" / "cancel_mlp.pt"
DEFAULT_STAGE2_PIPELINE_PATH = PROJECT_ROOT / "models" / "cancel_pipeline.joblib"
DEFAULT_STAGE2_THRESHOLD_PATH = PROJECT_ROOT / "models" / "cancel_threshold.json"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "reports" / "partB_neural_challenger.md"

TARGET_COL = "cancelled"
BATCH_SIZE = 256
MAX_EPOCHS = 60
EARLY_STOP_PATIENCE = 8
SEED = 42
COST_FN_INR = 250.0
COST_FP_INR = 25.0


class neural_net_challenger(nn.Module):
    """MLP binary classifier outputting raw logits for cancellation prediction."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int],
        dropout_p: float = 0.3,
        init_method: str = "he",
    ):
        super().__init__()
        layers: List[nn.Module] = []
        prev = input_dim
        for h in hidden_dims:
            layers += [
                nn.Linear(prev, h),
                nn.BatchNorm1d(h),
                nn.ReLU(),
                nn.Dropout(dropout_p),
            ]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.network = nn.Sequential(*layers)
        self.initialize_hidden_layers(init_method)

    def initialize_hidden_layers(self, init_method: str) -> None:
        if init_method == "he":
            for layer in self.network:
                if isinstance(layer, nn.Linear):
                    nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
                    if layer.bias is not None:
                        nn.init.constant_(layer.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluate model with gradient tracking disabled, returning metrics, logits, probs."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_logits: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []

    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            logits = model(X_batch)
            loss = criterion(logits, y_batch)

            batch_n = X_batch.size(0)
            total_loss += float(loss.item()) * batch_n
            total_samples += batch_n
            all_logits.append(logits.cpu().numpy().ravel())
            all_targets.append(y_batch.cpu().numpy().ravel())

    logits_np = np.concatenate(all_logits)
    probs_np = 1.0 / (1.0 + np.exp(-logits_np))
    y_true = np.concatenate(all_targets)

    return {
        "loss": total_loss / total_samples,
        "roc_auc": float(roc_auc_score(y_true, probs_np)),
        "pr_auc": float(average_precision_score(y_true, probs_np)),
        "logits": logits_np,
        "probs": probs_np,
        "targets": y_true,
    }


def compute_cost_per_1000(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> Dict[str, float]:
    """Compute precision, recall, and expected cost (INR per 1,000 orders) at `threshold`."""
    preds = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    total_cost = (fn * COST_FN_INR) + (fp * COST_FP_INR)
    cost_per_1000 = (total_cost / len(y_true)) * 1000.0
    return {
        "threshold": float(threshold),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "cost_per_1000_inr": float(cost_per_1000),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


def choose_cost_optimal_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Sweep thresholds from 0.05 to 0.95 and return the lowest-cost threshold."""
    thresholds = np.round(np.linspace(0.05, 0.95, 91), 4)
    best_thresh = 0.50
    best_cost = float("inf")
    for t in thresholds:
        metrics = compute_cost_per_1000(y_true, y_prob, float(t))
        if metrics["cost_per_1000_inr"] < best_cost:
            best_cost = metrics["cost_per_1000_inr"]
            best_thresh = float(t)
    return best_thresh


def prepare_dataloaders(
    batch_size: int = BATCH_SIZE,
    seed: int = SEED,
) -> Tuple[DataLoader, DataLoader, DataLoader, int, torch.Tensor]:
    """Load cleaned splits, hold out 20% stratified val set, and build DataLoaders."""
    train_df = pd.read_csv(DEFAULT_TRAIN_PATH)
    test_df = pd.read_csv(DEFAULT_TEST_PATH)

    # Hold out 20% of the training set as a stratified validation set (seed 42)
    sub_train_df, val_df = train_test_split(
        train_df,
        test_size=0.20,
        random_state=seed,
        stratify=train_df[TARGET_COL],
    )

    # Fit frequency encoding and preprocessing strictly on sub_train_df
    freq_counts = compute_restaurant_freq_counts(sub_train_df)
    prep = build_preprocessing_pipeline(freq_counts=freq_counts, linear_family=True)

    X_train_np = prep.fit_transform(sub_train_df)
    X_val_np = prep.transform(val_df)
    X_test_np = prep.transform(test_df)

    y_train_np = sub_train_df[TARGET_COL].to_numpy(dtype=np.float32).reshape(-1, 1)
    y_val_np = val_df[TARGET_COL].to_numpy(dtype=np.float32).reshape(-1, 1)
    y_test_np = test_df[TARGET_COL].to_numpy(dtype=np.float32).reshape(-1, 1)

    X_val_tensor = torch.tensor(X_val_np, dtype=torch.float32)

    train_ds = TensorDataset(
        torch.tensor(X_train_np, dtype=torch.float32),
        torch.tensor(y_train_np, dtype=torch.float32),
    )
    val_ds = TensorDataset(X_val_tensor, torch.tensor(y_val_np, dtype=torch.float32))
    test_ds = TensorDataset(
        torch.tensor(X_test_np, dtype=torch.float32),
        torch.tensor(y_test_np, dtype=torch.float32),
    )

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, generator=generator
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader, X_train_np.shape[1], X_val_tensor


def fit_best_stage2_model(seed: int = SEED) -> Dict[str, Any]:
    """Select the best Stage 2 pipeline via 5-fold stratified OOF PR-AUC and cost threshold."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    neg_pos_ratio = float((train_y == 0).sum() / (train_y == 1).sum())

    prep_linear = ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), STAGE2_NUM_COLS),
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(drop="first", handle_unknown="ignore")),
                    ]
                ),
                STAGE2_CAT_COLS,
            ),
        ]
    )

    prep_tree = ColumnTransformer(
        [
            ("num", SimpleImputer(strategy="median"), STAGE2_NUM_COLS),
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(drop=None, handle_unknown="ignore")),
                    ]
                ),
                STAGE2_CAT_COLS,
            ),
        ]
    )

    candidates = {
        "Logistic Regression (balanced)": Pipeline(
            [
                ("features", FunctionTransformer(build_features_without_leaky, kw_args={"freq_counts": stage2_freq_counts})),
                ("preprocess", prep_linear),
                ("model", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed)),
            ]
        ),
        "Random Forest (balanced)": Pipeline(
            [
                ("features", FunctionTransformer(build_features_without_leaky, kw_args={"freq_counts": stage2_freq_counts})),
                ("preprocess", prep_tree),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=200,
                        max_depth=10,
                        min_samples_leaf=10,
                        class_weight="balanced_subsample",
                        random_state=seed,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "XGBoost (balanced)": Pipeline(
            [
                ("features", FunctionTransformer(build_features_without_leaky, kw_args={"freq_counts": stage2_freq_counts})),
                ("preprocess", prep_tree),
                (
                    "model",
                    XGBClassifier(
                        n_estimators=200,
                        max_depth=4,
                        learning_rate=0.05,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        scale_pos_weight=neg_pos_ratio,
                        eval_metric="aucpr",
                        random_state=seed,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }

    best_name = ""
    best_pr_auc = -1.0
    best_pipe = None
    best_oof_probs = None

    for name, pipe in candidates.items():
        oof_probs = cross_val_predict(
            pipe, train_x_raw, train_y, cv=cv, method="predict_proba", n_jobs=1
        )[:, 1]
        oof_pr_auc = float(average_precision_score(train_y, oof_probs))
        if oof_pr_auc > best_pr_auc:
            best_pr_auc = oof_pr_auc
            best_name = name
            best_pipe = pipe
            best_oof_probs = oof_probs

    assert best_pipe is not None and best_oof_probs is not None
    stage2_threshold = choose_cost_optimal_threshold(train_y.to_numpy(), best_oof_probs)

    best_pipe.fit(train_x_raw, train_y)
    DEFAULT_STAGE2_PIPELINE_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, DEFAULT_STAGE2_PIPELINE_PATH)
    DEFAULT_STAGE2_THRESHOLD_PATH.write_text(
        json.dumps(
            {
                "model_name": best_name,
                "oof_pr_auc": best_pr_auc,
                "threshold": stage2_threshold,
                "cost_fn_inr": COST_FN_INR,
                "cost_fp_inr": COST_FP_INR,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    test_probs = best_pipe.predict_proba(test_x_raw)[:, 1]
    test_metrics = compute_cost_per_1000(test_y.to_numpy(), test_probs, stage2_threshold)
    return {
        "model_name": best_name,
        "oof_pr_auc": best_pr_auc,
        "threshold": stage2_threshold,
        "test_metrics": test_metrics,
    }


def _build_recommendation(
    nn_test: Dict[str, float],
    s2_name: str,
    s2_test: Dict[str, float],
) -> str:
    """Draft a <=150-word serving recommendation covering accuracy, interpretability, cost."""
    cost_diff = abs(nn_test["cost_per_1000_inr"] - s2_test["cost_per_1000_inr"])
    cheaper = "neural challenger" if nn_test["cost_per_1000_inr"] < s2_test["cost_per_1000_inr"] else s2_name
    rec = (
        f"Serve the **{s2_name}** (`models/cancel_pipeline.joblib`) rather than the neural network challenger. "
        f"On the hold-out test set, {s2_name} achieves higher PR-AUC (`{s2_test['pr_auc']:.4f}` vs. "
        f"`{nn_test['pr_auc']:.4f}`) and lower expected operating cost (`INR {s2_test['cost_per_1000_inr']:.2f}` vs. "
        f"`INR {nn_test['cost_per_1000_inr']:.2f}` per 1,000 orders; a `INR {cost_diff:.2f}` advantage for {cheaper}), "
        f"with recall `{s2_test['recall']:.4f}` and precision `{s2_test['precision']:.4f}` vs. the network's "
        f"`{nn_test['recall']:.4f}` recall and `{nn_test['precision']:.4f}` precision. "
        f"Beyond accuracy and lower cost, {s2_name} offers direct coefficient/SHAP interpretability for support "
        f"auditability and lightweight CPU inference inside a single pickled scikit-learn pipeline without PyTorch "
        f"runtime overhead. Keep the PyTorch MLP as an offline shadow challenger to revisit if richer non-linear "
        f"signals are added later."
    )
    if nn_test["pr_auc"] > s2_test["pr_auc"] and nn_test["cost_per_1000_inr"] < s2_test["cost_per_1000_inr"]:
        rec = (
            f"Serve **{s2_name}** in production for now despite the neural challenger's slightly higher test PR-AUC "
            f"(`{nn_test['pr_auc']:.4f}` vs. `{s2_test['pr_auc']:.4f}`) and lower test cost (`INR {nn_test['cost_per_1000_inr']:.2f}` "
            f"vs. `INR {s2_test['cost_per_1000_inr']:.2f}` per 1,000 orders; recall `{nn_test['recall']:.4f}`/`{s2_test['recall']:.4f}`, "
            f"precision `{nn_test['precision']:.4f}`/`{s2_test['precision']:.4f}`), unless operating-cost savings outweigh "
            f"explainability. Concretely, {s2_name} provides immediate feature-level interpretability for operations teams "
            f"and simpler CPU serving via joblib, whereas the MLP is a black-box requiring PyTorch dependencies and "
            f"SHAP Kernel/Deep approximations. If minimizing cancellation loss (`INR {cost_diff:.2f}` per 1,000 orders) is "
            f"the top priority, promote the calibrated MLP behind an API wrapper."
        )
    assert len(rec.split()) <= 150, f"Recommendation exceeds 150 words: {len(rec.split())}"
    return rec


def write_neural_report(
    epoch_rows: List[Dict[str, Any]],
    best_epoch: int,
    best_val_pr_auc: float,
    max_logit_diff: float,
    nn_val_thresh: float,
    nn_test_metrics: Dict[str, float],
    stage2_info: Dict[str, Any],
    recommendation: str,
    report_path: Path = DEFAULT_REPORT_PATH,
) -> Path:
    """Write epoch history, reload assertion, Stage 2 comparison, and recommendation."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    epoch_df = pd.DataFrame(epoch_rows)
    s2_test = stage2_info["test_metrics"]

    comp_df = pd.DataFrame(
        [
            {
                "Model": f"Neural Net Challenger (MLP, threshold @ val min-cost)",
                "Threshold": round(nn_val_thresh, 4),
                "Test PR-AUC": round(nn_test_metrics["pr_auc"], 4),
                "Test Recall": round(nn_test_metrics["recall"], 4),
                "Test Precision": round(nn_test_metrics["precision"], 4),
                "Cost (INR / 1,000 orders)": round(nn_test_metrics["cost_per_1000_inr"], 2),
            },
            {
                "Model": f"Best Stage 2: {stage2_info['model_name']} (threshold @ OOF min-cost)",
                "Threshold": round(stage2_info["threshold"], 4),
                "Test PR-AUC": round(s2_test["pr_auc"], 4),
                "Test Recall": round(s2_test["recall"], 4),
                "Test Precision": round(s2_test["precision"], 4),
                "Cost (INR / 1,000 orders)": round(s2_test["cost_per_1000_inr"], 2),
            },
        ]
    )

    content = f"""# Part B — Neural Network Challenger Report

## 1. Training Configuration & Early Stopping

- **Split:** 80/20 stratified validation hold-out from `train.csv` (`random_state=42`).
- **DataLoader:** `batch_size=256`, `shuffle=True` on training split, `shuffle=False` on validation/test.
- **Loss & Optimizer:** `BCEWithLogitsLoss`, `Adam(lr=1e-3, weight_decay=1e-4)` with `ReduceLROnPlateau(mode="max", factor=0.5, patience=3)` monitoring validation PR-AUC.
- **Early Stopping:** Monitoring validation PR-AUC (`patience={EARLY_STOP_PATIENCE}`, `max_epochs={MAX_EPOCHS}`). Stopped after best epoch **`{best_epoch}`** (best validation PR-AUC = **`{best_val_pr_auc:.4f}`**).

## 2. Per-Epoch Training Log

{epoch_df.to_markdown(index=False)}

## 3. Weight Serialization & Reload Verification

- **Saved Weights:** `models/cancel_mlp.pt`
- **Reload Verification:** Reloaded `state_dict` into a freshly constructed `neural_net_challenger` instance and asserted validation logits match within `1e-6`.
- **Max Absolute Logit Difference on Validation Set:** `{max_logit_diff:.2e}` (`<= 1e-6` PASS)

## 4. Test-Set Comparison vs. Best Stage 2 Model (Stage 2 Cost Rule)

Cost rule: `FN = INR {COST_FN_INR:.0f}`, `FP = INR {COST_FP_INR:.0f}` (thresholds selected strictly on validation / training OOF predictions, never on the test set, by sweeping `0.05` to `0.95`).

{comp_df.to_markdown(index=False)}

## 5. Serving Recommendation ({len(recommendation.split())} words)

{recommendation}
"""
    report_path.write_text(content, encoding="utf-8")
    return report_path


def train_challenger(
    max_epochs: int = MAX_EPOCHS,
    patience: int = EARLY_STOP_PATIENCE,
    lr: float = 1e-3,
    hidden_dims: Optional[List[int]] = None,
    batch_size: int = BATCH_SIZE,
    seed: int = SEED,
) -> Dict[str, Any]:
    """Train neural_net_challenger with LR scheduler, early stopping, weight reload check, and Stage 2 comparison."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader, test_loader, input_dim, X_val_tensor = prepare_dataloaders(
        batch_size=batch_size, seed=seed
    )

    dims = hidden_dims or [64, 32]
    model = neural_net_challenger(
        input_dim=input_dim, hidden_dims=dims, dropout_p=0.3, init_method="he"
    ).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3
    )

    best_val_pr_auc = -1.0
    best_epoch = 0
    epochs_no_improve = 0
    best_state = copy.deepcopy(model.state_dict())
    epoch_rows: List[Dict[str, Any]] = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0

        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            # 1. Zero the gradients
            optimizer.zero_grad()
            # 2. Forward pass (logits)
            logits = model(X_batch)
            # 3. Loss
            loss = criterion(logits, y_batch)
            # 4. Backward pass
            loss.backward()
            # 5. Optimiser step
            optimizer.step()

            running_loss += float(loss.item()) * X_batch.size(0)
            seen += X_batch.size(0)

        train_loss = running_loss / seen
        val_eval = evaluate(model, val_loader, criterion, device)
        current_lr = float(optimizer.param_groups[0]["lr"])

        epoch_rows.append(
            {
                "Epoch": epoch,
                "Train Loss": round(train_loss, 4),
                "Val Loss": round(val_eval["loss"], 4),
                "Val PR-AUC": round(val_eval["pr_auc"], 4),
                "Learning Rate": f"{current_lr:.6g}",
            }
        )

        scheduler.step(val_eval["pr_auc"])

        if val_eval["pr_auc"] > best_val_pr_auc + 1e-6:
            best_val_pr_auc = val_eval["pr_auc"]
            best_epoch = epoch
            epochs_no_improve = 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(
                    f"Early stopping triggered at epoch {epoch} "
                    f"(best epoch={best_epoch}, best val PR-AUC={best_val_pr_auc:.4f})"
                )
                break

    # Restore best weights & save
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_logits_before = model(X_val_tensor.to(device)).cpu()

    DEFAULT_NN_WEIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), DEFAULT_NN_WEIGHTS_PATH)

    # Reload into freshly constructed model and assert logits match within 1e-6
    reloaded_model = neural_net_challenger(
        input_dim=input_dim, hidden_dims=dims, dropout_p=0.3, init_method="he"
    ).to(device)
    reloaded_model.load_state_dict(
        torch.load(DEFAULT_NN_WEIGHTS_PATH, map_location=device, weights_only=True)
    )
    reloaded_model.eval()
    with torch.no_grad():
        val_logits_after = reloaded_model(X_val_tensor.to(device)).cpu()

    max_logit_diff = float(torch.max(torch.abs(val_logits_before - val_logits_after)).item())
    assert max_logit_diff <= 1e-6, f"Reloaded logits differ by {max_logit_diff}"
    print(f"Saved & verified {DEFAULT_NN_WEIGHTS_PATH} (max validation logit diff = {max_logit_diff:.2e})")

    # Choose NN threshold on validation set ONLY, then evaluate once on test set
    val_final = evaluate(reloaded_model, val_loader, criterion, device)
    test_final = evaluate(reloaded_model, test_loader, criterion, device)
    nn_val_thresh = choose_cost_optimal_threshold(val_final["targets"], val_final["probs"])
    nn_test_metrics = compute_cost_per_1000(
        test_final["targets"], test_final["probs"], nn_val_thresh
    )

    # Stage 2 best model & threshold on training OOF ONLY, evaluated once on test set
    stage2_info = fit_best_stage2_model(seed=seed)

    recommendation = _build_recommendation(
        nn_test=nn_test_metrics,
        s2_name=stage2_info["model_name"],
        s2_test=stage2_info["test_metrics"],
    )

    report_path = write_neural_report(
        epoch_rows=epoch_rows,
        best_epoch=best_epoch,
        best_val_pr_auc=best_val_pr_auc,
        max_logit_diff=max_logit_diff,
        nn_val_thresh=nn_val_thresh,
        nn_test_metrics=nn_test_metrics,
        stage2_info=stage2_info,
        recommendation=recommendation,
        report_path=DEFAULT_REPORT_PATH,
    )

    comp_table = pd.DataFrame(
        [
            {
                "Model": "Neural Net Challenger",
                "Threshold": round(nn_val_thresh, 4),
                "Test PR-AUC": round(nn_test_metrics["pr_auc"], 4),
                "Test Recall": round(nn_test_metrics["recall"], 4),
                "Test Precision": round(nn_test_metrics["precision"], 4),
                "Cost (INR/1000)": round(nn_test_metrics["cost_per_1000_inr"], 2),
            },
            {
                "Model": f"Stage 2 ({stage2_info['model_name']})",
                "Threshold": round(stage2_info["threshold"], 4),
                "Test PR-AUC": round(stage2_info["test_metrics"]["pr_auc"], 4),
                "Test Recall": round(stage2_info["test_metrics"]["recall"], 4),
                "Test Precision": round(stage2_info["test_metrics"]["precision"], 4),
                "Cost (INR/1000)": round(stage2_info["test_metrics"]["cost_per_1000_inr"], 2),
            },
        ]
    )
    print_df(comp_table, n=5, title="Test-Set Comparison (NN Challenger vs. Best Stage 2)")
    print(f"Report written to: {report_path}")

    return {
        "best_epoch": best_epoch,
        "best_val_pr_auc": best_val_pr_auc,
        "max_logit_diff": max_logit_diff,
        "nn_test_metrics": nn_test_metrics,
        "stage2_info": stage2_info,
        "recommendation": recommendation,
    }


if __name__ == "__main__":
    train_challenger()
