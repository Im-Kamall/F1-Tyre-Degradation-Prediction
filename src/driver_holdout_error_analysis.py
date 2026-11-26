
from pathlib import Path

import joblib
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GroupShuffleSplit


ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = ROOT / "data" / "processed" / "bahrain_2024_features.csv"
MODEL_FILE = ROOT / "models" / "best_driver_holdout_model.joblib"
REPORT_FILE = ROOT / "reports" / "unseen_driver_errors.csv"

FEATURES = [
    "tyre_age",
    "tyre_age_squared",
    "lap_number",
    "stint_lap_number",
    "compound",
    "driver_number",
]

TARGET = "lap_time_delta"


def main():

    print("=" * 75)
    print("UNSEEN DRIVER - INDIVIDUAL ERROR ANALYSIS")
    print("=" * 75)

    df = pd.read_csv(DATA_FILE)

    X = df[FEATURES].copy()
    y = df[TARGET].copy()

    groups = df["driver_number"]

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42,
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups=groups)
    )

    X_test = X.iloc[test_idx]
    y_test = y.iloc[test_idx]

    test_data = df.iloc[test_idx].copy()

    model = joblib.load(MODEL_FILE)

    predictions = model.predict(X_test)

    test_data["actual_delta"] = y_test.to_numpy()
    test_data["predicted_delta"] = predictions

    test_data["residual"] = (
        test_data["actual_delta"]
        - test_data["predicted_delta"]
    )

    test_data["absolute_error"] = (
        test_data["residual"].abs()
    )

    # Individual driver performance
    driver_results = []

    for driver, group in test_data.groupby("driver_number"):

        driver_results.append({
            "driver_number": driver,
            "records": len(group),
            "stints": group[
                ["driver_number", "stint_number"]
            ].drop_duplicates().shape[0],
            "mean_actual": group["actual_delta"].mean(),
            "mean_predicted": group["predicted_delta"].mean(),
            "MAE": mean_absolute_error(
                group["actual_delta"],
                group["predicted_delta"],
            ),
            "RMSE": mean_squared_error(
                group["actual_delta"],
                group["predicted_delta"],
            ) ** 0.5,
            "R2": r2_score(
                group["actual_delta"],
                group["predicted_delta"],
            ),
        })

    results = pd.DataFrame(driver_results)

    print("\n1. PERFORMANCE BY UNSEEN DRIVER")

    print(
        results.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\n2. LARGEST ERRORS")

    print(
        test_data.sort_values(
            "absolute_error",
            ascending=False,
        )[
            [
                "driver_number",
                "stint_number",
                "compound",
                "tyre_age",
                "lap_number",
                "actual_delta",
                "predicted_delta",
                "absolute_error",
            ]
        ].head(15).to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}",
        )
    )

    test_data.to_csv(REPORT_FILE, index=False)

    print("\nSaved:", REPORT_FILE)

    print("\n" + "=" * 75)
    print("INDIVIDUAL DRIVER ERROR ANALYSIS COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
