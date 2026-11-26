
from pathlib import Path

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    ROOT / "data" / "processed" / "bahrain_2024_cleaned.csv"
)

DETAIL_FILE = (
    ROOT / "reports" / "post_baseline_driver_results.csv"
)

SUMMARY_FILE = (
    ROOT / "reports" / "post_baseline_validation_summary.csv"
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


def build_model():

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                "passthrough",
                NUMERIC_FEATURES,
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
        ]
    )

    random_forest = RandomForestRegressor(
        n_estimators=300,
        max_depth=10,
        min_samples_leaf=5,
        max_features=0.8,
        random_state=42,
        n_jobs=-1,
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", random_forest),
    ])


def main():

    print("=" * 85)
    print("POST-BASELINE FUTURE LAP PREDICTION VALIDATION")
    print("=" * 85)

    df = pd.read_csv(DATA_FILE)

    df["tyre_age_squared"] = df["tyre_age"] ** 2

    df["stint_lap_number"] = (
        df["lap_number"] - df["lap_start"] + 1
    )

    group_columns = [
        "driver_number",
        "stint_number",
    ]

    # Ensure correct lap order within each stint
    df = df.sort_values(
        group_columns + ["lap_number"]
    ).reset_index(drop=True)

    # Position among available cleaned laps
    df["available_lap_position"] = (
        df.groupby(group_columns).cumcount() + 1
    )

    # Baseline calculated only from the first seven
    # available cleaned laps in each stint
    df["baseline"] = (
        df.groupby(group_columns)["lap_duration"]
        .transform(
            lambda values: values.head(BASELINE_WINDOW).median()
        )
    )

    # Retain stints with enough observations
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

    # Target: lap time relative to the seven-lap baseline
    df["target"] = (
        df["lap_duration"] - df["baseline"]
    )

    # Only use laps AFTER the baseline-establishment period
    prediction_data = df[
        df["available_lap_position"] > BASELINE_WINDOW
    ].copy()

    print("\nOriginal cleaned records:", len(df))
    print("Post-baseline prediction records:", len(prediction_data))
    print(
        "Available drivers:",
        prediction_data["driver_number"].nunique(),
    )

    drivers = sorted(
        prediction_data["driver_number"].unique()
    )

    results = []

    for position, held_out_driver in enumerate(
        drivers,
        start=1,
    ):

        train = prediction_data[
            prediction_data["driver_number"] != held_out_driver
        ].copy()

        test = prediction_data[
            prediction_data["driver_number"] == held_out_driver
        ].copy()

        if train.empty or test.empty:
            continue

        X_train = train[
            NUMERIC_FEATURES + CATEGORICAL_FEATURES
        ]

        y_train = train["target"]

        X_test = test[
            NUMERIC_FEATURES + CATEGORICAL_FEATURES
        ]

        y_test = test["target"]

        model = build_model()

        model.fit(
            X_train,
            y_train,
        )

        predictions = model.predict(X_test)

        mae = mean_absolute_error(
            y_test,
            predictions,
        )

        rmse = mean_squared_error(
            y_test,
            predictions,
        ) ** 0.5

        r2 = (
            r2_score(y_test, predictions)
            if len(test) > 1
            else float("nan")
        )

        result = {
            "driver_number": held_out_driver,
            "train_drivers": train["driver_number"].nunique(),
            "test_records": len(test),
            "test_stints": test[
                group_columns
            ].drop_duplicates().shape[0],
            "actual_mean": y_test.mean(),
            "predicted_mean": predictions.mean(),
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2,
        }

        results.append(result)

        print(
            f"\nDriver {held_out_driver} "
            f"({position}/{len(drivers)})"
        )

        print("Test records:", len(test))
        print("Test stints:", result["test_stints"])
        print(f"MAE:  {mae:.4f}")
        print(f"RMSE: {rmse:.4f}")
        print(f"R²:   {r2:.4f}")

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        DETAIL_FILE,
        index=False,
    )

    summary = pd.DataFrame([{
        "baseline_window": BASELINE_WINDOW,
        "drivers_evaluated": len(results_df),
        "total_test_records": results_df["test_records"].sum(),
        "mean_MAE": results_df["MAE"].mean(),
        "median_MAE": results_df["MAE"].median(),
        "std_MAE": results_df["MAE"].std(),
        "mean_RMSE": results_df["RMSE"].mean(),
        "mean_R2": results_df["R2"].mean(),
        "positive_R2_drivers": (
            results_df["R2"] > 0
        ).sum(),
        "negative_R2_drivers": (
            results_df["R2"] < 0
        ).sum(),
    }])

    summary.to_csv(
        SUMMARY_FILE,
        index=False,
    )

    print("\n" + "=" * 85)
    print("POST-BASELINE VALIDATION SUMMARY")
    print("=" * 85)

    print(
        summary.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\nDriver-level results:")
    print(
        results_df.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\nSaved:", DETAIL_FILE)
    print("Saved:", SUMMARY_FILE)

    print("\n" + "=" * 85)
    print("POST-BASELINE VALIDATION COMPLETED")
    print("=" * 85)


if __name__ == "__main__":
    main()
