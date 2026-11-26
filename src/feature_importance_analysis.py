
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT / "data" / "processed" / "bahrain_2024_cleaned.csv"
OUTPUT_FILE = ROOT / "reports" / "feature_importance_analysis.csv"
SUMMARY_FILE = ROOT / "reports" / "feature_importance_summary.csv"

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

RANDOM_STATE = 42
N_REPEATS = 5


def prepare_dataset():

    df = pd.read_csv(INPUT_FILE)

    df["tyre_age_squared"] = df["tyre_age"] ** 2
    df["stint_lap_number"] = (
        df["lap_number"] - df["lap_start"] + 1
    )

    df = df.sort_values(
        ["driver_number", "stint_number", "lap_number"]
    ).copy()

    df["available_lap_position"] = (
        df.groupby(["driver_number", "stint_number"])
        .cumcount() + 1
    )

    baseline_rows = (
        df[df["available_lap_position"] <= 7]
        .groupby(["driver_number", "stint_number"])["lap_duration"]
        .median()
        .rename("baseline")
    )

    df = df.merge(
        baseline_rows,
        on=["driver_number", "stint_number"],
        how="left",
    )

    stint_sizes = (
        df.groupby(["driver_number", "stint_number"])
        .size()
        .rename("stint_size")
    )

    df = df.merge(
        stint_sizes,
        on=["driver_number", "stint_number"],
        how="left",
    )

    df = df[
        (df["stint_size"] > 7)
        & (df["available_lap_position"] > 7)
    ].copy()

    df["target"] = df["lap_duration"] - df["baseline"]

    return df


def build_model():

    preprocessing = ColumnTransformer(
        transformers=[
            (
                "numeric",
                "passthrough",
                NUMERIC_FEATURES,
            ),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessing),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=300,
                    max_depth=10,
                    min_samples_leaf=5,
                    max_features=0.8,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    return model


def main():

    print("=" * 90)
    print("F1 TYRE DEGRADATION - PERMUTATION FEATURE IMPORTANCE")
    print("=" * 90)

    df = prepare_dataset()

    drivers = sorted(df["driver_number"].unique())

    print("Future lap records:", len(df))
    print("Drivers:", len(drivers))
    print("Validation: Leave-One-Driver-Out")
    print("Permutation repeats:", N_REPEATS)

    results = []

    for held_out_driver in drivers:

        train = df[df["driver_number"] != held_out_driver]
        test = df[df["driver_number"] == held_out_driver]

        X_train = train[FEATURES]
        y_train = train["target"]

        X_test = test[FEATURES].copy()
        y_test = test["target"]

        model = build_model()
        model.fit(X_train, y_train)

        baseline_predictions = model.predict(X_test)

        baseline_mae = mean_absolute_error(
            y_test,
            baseline_predictions,
        )

        print(
            f"\nDriver {held_out_driver}: "
            f"Baseline MAE = {baseline_mae:.4f}"
        )

        for feature in FEATURES:

            increases = []

            for repeat in range(N_REPEATS):

                X_permuted = X_test.copy()

                rng = np.random.default_rng(
                    RANDOM_STATE + repeat
                )

                shuffled_values = rng.permutation(
                    X_permuted[feature].values
                )

                X_permuted[feature] = shuffled_values

                permuted_predictions = model.predict(
                    X_permuted
                )

                permuted_mae = mean_absolute_error(
                    y_test,
                    permuted_predictions,
                )

                mae_increase = (
                    permuted_mae - baseline_mae
                )

                increases.append(mae_increase)

            results.append(
                {
                    "driver_number": held_out_driver,
                    "feature": feature,
                    "baseline_MAE": baseline_mae,
                    "mean_MAE_increase": np.mean(increases),
                    "std_MAE_increase": np.std(increases),
                }
            )

    results_df = pd.DataFrame(results)

    summary = (
        results_df.groupby("feature")
        .agg(
            mean_MAE_increase=("mean_MAE_increase", "mean"),
            std_across_drivers=("mean_MAE_increase", "std"),
            median_MAE_increase=("mean_MAE_increase", "median"),
            positive_driver_count=(
                "mean_MAE_increase",
                lambda x: int((x > 0).sum()),
            ),
            driver_count=("driver_number", "nunique"),
        )
        .reset_index()
    )

    summary = summary.sort_values(
        "mean_MAE_increase",
        ascending=False,
    )

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_df.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    summary.to_csv(
        SUMMARY_FILE,
        index=False,
    )

    print("\n" + "=" * 90)
    print("FEATURE IMPORTANCE SUMMARY")
    print("=" * 90)

    print(
        summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\nSaved:", OUTPUT_FILE)
    print("Saved:", SUMMARY_FILE)

    print("\nFEATURE IMPORTANCE ANALYSIS COMPLETED")


if __name__ == "__main__":
    main()
