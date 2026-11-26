
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    ROOT / "data" / "processed" / "bahrain_2024_cleaned.csv"
)

DETAIL_FILE = (
    ROOT / "reports" / "post_baseline_model_comparison.csv"
)

SUMMARY_FILE = (
    ROOT / "reports" / "post_baseline_model_summary.csv"
)

BASELINE_WINDOW = 7

NUMERIC_FEATURES = [
    "tyre_age",
    "tyre_age_squared",
    "lap_number",
    "stint_lap_number",
]

CATEGORICAL_FEATURES = [
    "compound",
    "driver_number",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_model(model_type):

    if model_type == "Ridge":

        numeric_transformer = StandardScaler()

        estimator = Ridge(alpha=10)

    elif model_type == "Random Forest":

        numeric_transformer = "passthrough"

        estimator = RandomForestRegressor(
            n_estimators=300,
            max_depth=10,
            min_samples_leaf=5,
            max_features=0.8,
            random_state=42,
            n_jobs=-1,
        )

    else:
        raise ValueError("Unknown model type")

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                numeric_transformer,
                NUMERIC_FEATURES,
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
        ]
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", estimator),
    ])


def calculate_metrics(actual, predicted):

    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": mean_squared_error(actual, predicted) ** 0.5,
        "R2": (
            r2_score(actual, predicted)
            if len(actual) > 1
            else np.nan
        ),
    }


def main():

    print("=" * 90)
    print("POST-BASELINE MODEL COMPARISON")
    print("=" * 90)

    df = pd.read_csv(DATA_FILE)

    df["tyre_age_squared"] = df["tyre_age"] ** 2

    df["stint_lap_number"] = (
        df["lap_number"] - df["lap_start"] + 1
    )

    group_columns = [
        "driver_number",
        "stint_number",
    ]

    df = df.sort_values(
        group_columns + ["lap_number"]
    ).reset_index(drop=True)

    df["available_lap_position"] = (
        df.groupby(group_columns).cumcount() + 1
    )

    # Calculate baseline from first seven available clean laps
    df["baseline"] = (
        df.groupby(group_columns)["lap_duration"]
        .transform(
            lambda values: values.head(BASELINE_WINDOW).median()
        )
    )

    # Exclude stints with seven or fewer observations
    stint_sizes = df.groupby(group_columns).size()

    valid_stints = stint_sizes[
        stint_sizes > BASELINE_WINDOW
    ].index

    valid_index = pd.MultiIndex.from_frame(
        df[group_columns]
    )

    df = df[
        valid_index.isin(valid_stints)
    ].copy()

    df["target"] = (
        df["lap_duration"] - df["baseline"]
    )

    # Only evaluate laps after baseline establishment
    data = df[
        df["available_lap_position"] > BASELINE_WINDOW
    ].copy()

    drivers = sorted(data["driver_number"].unique())

    model_names = [
        "Zero Baseline",
        "Ridge",
        "Random Forest",
    ]

    all_results = []

    pooled_predictions = {
        name: {
            "actual": [],
            "predicted": [],
        }
        for name in model_names
    }

    print("\nPrediction records:", len(data))
    print("Drivers:", len(drivers))
    print("Baseline window:", BASELINE_WINDOW)

    for driver_position, held_out_driver in enumerate(
        drivers,
        start=1,
    ):

        train = data[
            data["driver_number"] != held_out_driver
        ].copy()

        test = data[
            data["driver_number"] == held_out_driver
        ].copy()

        X_train = train[FEATURES]
        y_train = train["target"]

        X_test = test[FEATURES]
        y_test = test["target"]

        predictions_by_model = {}

        # Model 1: Assume no change from baseline
        predictions_by_model["Zero Baseline"] = np.zeros(
            len(test)
        )

        # Models 2 and 3
        for model_name in ["Ridge", "Random Forest"]:

            model = build_model(model_name)

            model.fit(
                X_train,
                y_train,
            )

            predictions_by_model[model_name] = (
                model.predict(X_test)
            )

        print(
            f"\nDriver {held_out_driver} "
            f"({driver_position}/{len(drivers)})"
        )

        for model_name, predictions in predictions_by_model.items():

            metrics = calculate_metrics(
                y_test,
                predictions,
            )

            all_results.append({
                "driver_number": held_out_driver,
                "model": model_name,
                "test_records": len(test),
                "test_stints": test[
                    group_columns
                ].drop_duplicates().shape[0],
                **metrics,
            })

            pooled_predictions[model_name]["actual"].extend(
                y_test.tolist()
            )

            pooled_predictions[model_name]["predicted"].extend(
                predictions.tolist()
            )

            print(
                f"{model_name:16s} "
                f"MAE={metrics['MAE']:.4f}  "
                f"RMSE={metrics['RMSE']:.4f}  "
                f"R2={metrics['R2']:.4f}"
            )

    results = pd.DataFrame(all_results)

    results.to_csv(
        DETAIL_FILE,
        index=False,
    )

    # Driver-level macro averages and pooled metrics
    summary_rows = []

    for model_name in model_names:

        subset = results[
            results["model"] == model_name
        ]

        actual = np.array(
            pooled_predictions[model_name]["actual"]
        )

        predicted = np.array(
            pooled_predictions[model_name]["predicted"]
        )

        pooled_metrics = calculate_metrics(
            actual,
            predicted,
        )

        summary_rows.append({
            "model": model_name,
            "drivers": len(subset),
            "test_records": len(actual),
            "mean_driver_MAE": subset["MAE"].mean(),
            "median_driver_MAE": subset["MAE"].median(),
            "std_driver_MAE": subset["MAE"].std(),
            "mean_driver_RMSE": subset["RMSE"].mean(),
            "mean_driver_R2": subset["R2"].mean(),
            "positive_R2_drivers": (
                subset["R2"] > 0
            ).sum(),
            "pooled_MAE": pooled_metrics["MAE"],
            "pooled_RMSE": pooled_metrics["RMSE"],
            "pooled_R2": pooled_metrics["R2"],
        })

    summary = pd.DataFrame(summary_rows)

    summary.to_csv(
        SUMMARY_FILE,
        index=False,
    )

    print("\n" + "=" * 90)
    print("OVERALL MODEL COMPARISON")
    print("=" * 90)

    print(
        summary.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\nSaved:", DETAIL_FILE)
    print("Saved:", SUMMARY_FILE)

    print("\n" + "=" * 90)
    print("MODEL COMPARISON COMPLETED")
    print("=" * 90)


if __name__ == "__main__":
    main()
