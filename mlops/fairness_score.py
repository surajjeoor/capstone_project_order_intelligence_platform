from __future__ import annotations

import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

CITIES = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]

PROJECT_ROOT= Path(__file__).parent.parent
TEST_PATH= PROJECT_ROOT/"data"/ "data_sources" /"test.csv"
MODEL_PATH=PROJECT_ROOT/"models"/"cancel_pipeline.joblib"
MODEL_PATH_JSON=PROJECT_ROOT/"models"/"cancel_threshold.jso"


def load_threshold(threshold_path: Path) -> float:
    if not threshold_path.exists():
        return 0.5
    raw = threshold_path.read_text(encoding="utf-8").strip()
    try:
        data = json.loads(raw)
        if isinstance(data, (int, float)):
            return float(data)
        if isinstance(data, dict):
            for key in ("threshold", "cancel_threshold", "best_threshold"):
                if key in data:
                    return float(data[key])
    except json.JSONDecodeError:
        pass
    return float(raw)


def safe_div(num: float, den: float) -> float:
    return float(num / den) if den else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=TEST_PATH)
    parser.add_argument("--model", default=MODEL_PATH)
    parser.add_argument("--threshold-file", default=MODEL_PATH_JSON)
    parser.add_argument("--city-col", default="city")
    parser.add_argument("--target-col", default="cancelled")
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    model = joblib.load(args.model)
    threshold = load_threshold(Path(args.threshold_file))

    y_true = df[args.target_col].astype(int).to_numpy()
    probs = model.predict_proba(df)[:, 1]
    y_pred = (probs >= threshold).astype(int)

    rows = []
    city_series = df[args.city_col].astype(str)

    for city in CITIES:
        mask = (city_series == city).to_numpy()
        n = int(mask.sum())
        if n == 0:
            rows.append((city, 0, 0, 0.0, 0.0, 0.0, 0.0))
            continue

        yt = y_true[mask]
        yp = y_pred[mask]

        positives = int((yt == 1).sum())
        tp = int(((yt == 1) & (yp == 1)).sum())
        fp = int(((yt == 0) & (yp == 1)).sum())
        tn = int(((yt == 0) & (yp == 0)).sum())
        fn = int(((yt == 1) & (yp == 0)).sum())

        sel_rate = safe_div(tp + fp, n)
        tpr = safe_div(tp, tp + fn)
        fpr = safe_div(fp, fp + tn)
        precision = safe_div(tp, tp + fp)
        rows.append((city, n, positives, sel_rate, tpr, fpr, precision))

    metrics_df = pd.DataFrame(
        rows,
        columns=["City", "Orders", "Positives", "Selection Rate", "TPR", "FPR", "Precision"],
    )
    active = metrics_df[metrics_df["Orders"] > 0]

    sel_rates = active["Selection Rate"].to_numpy()
    tprs = active["TPR"].to_numpy()

    dp_diff = float(sel_rates.max() - sel_rates.min()) if len(sel_rates) else 0.0
    eo_diff = float(tprs.max() - tprs.min()) if len(tprs) else 0.0
    sel_ratio = safe_div(float(sel_rates.min()), float(sel_rates.max())) if len(sel_rates) else 0.0
    status = "PASS >= 0.80" if sel_ratio >= 0.80 else "FLAG < 0.80"

    lines = [
        f"Evaluated on `{args.data}` at the saved cancel-risk threshold `{threshold:.2f}`:",
        "",
        "| City | Orders | Positives | Selection Rate | TPR | FPR | Precision |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, r in metrics_df.iterrows():
        lines.append(
            f"| {r['City']} | {int(r['Orders'])} | {int(r['Positives'])} | "
            f"{r['Selection Rate']:.2f} | {r['TPR']:.2f} | {r['FPR']:.2f} | {r['Precision']:.2f} |"
        )

    lines.extend([
        "",
        f"- **Demographic Parity Difference** (`max(selection_rate) - min(selection_rate)`): `{dp_diff:.4f}`",
        f"- **Equal-Opportunity Difference** (`max(TPR) - min(TPR)`): `{eo_diff:.4f}`",
        f"- **Selection Ratio** (`min(selection_rate) / max(selection_rate)`): `{sel_ratio:.4f}` (`{status}`)",
    ])

    report = "\n".join(lines)
    print(report)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()