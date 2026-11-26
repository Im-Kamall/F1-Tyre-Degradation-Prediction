
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT / "data" / "processed" / "bahrain_2024_cleaned.csv"

OUTPUT_FILE = ROOT / "reports" / "feature_ablation_importance_results.csv"
SUMMARY_FILE = ROOT / "reports" / "feature_ablation_importance_summary.csv"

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

CONFIGURATIONS = {
    "Full Model": FEATURES.copy(),
    "Without lap_number": [
        f for f in FEATURES if f != "lap_number"
    ],
    "Without stint_lap_number": [
        f for f in FEATURES if f != "stint_lap_number"
    ],
    "Without tyre_age": [
        f for f in FEATURES if f != "tyre_age"
    ],
    "Without tyre_age_squared": [
        f for f in FEATURES if f != "tyre_age_squared"
    ],
    "Without compound": [
        f for f in FEATURES if f != "compound"
    ],
}

RANDOM_STATE = 42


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


def build_model(selected_features):

    numeric = [
        feature
        for feature in NUMERIC_FEATURES
        if feature in selected_features
    ]

    categorical = [
        feature
        for feature in CATEGORICAL_FEATURES
        if feature in selected_features
    ]

    preprocessing = ColumnTransformer(
        transformers=[
            ("numeric", "passthrough", numeric),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical,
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
    print("F1 TYRE DEGRADATION - RETRAINED FEATURE ABLATION")
    print("=" * 90)

    df = prepare_dataset()

    drivers = sorted(df["driver_number"].unique())

    print("Future lap records:", len(df))
    print("Drivers:", len(drivers))
    print("Validation: Leave-One-Driver-Out")
    print("Configurations:", len(CONFIGURATIONS))

    all_results = []

    for configuration_name, selected_features in CONFIGURATIONS.items():

        print("\n" + "=" * 90)
        print(configuration_name)
        print("=" * 90)

        driver_results = []

        for held_out_driver in drivers:

            train = df[
                df["driver_number"] != held_out_driver
            ]

            test = df[
                df["driver_number"] == held_out_driver
            ]

            X_train = train[selected_features]
            y_train = train["target"]

            X_test = test[selected_features]
            y_test = test["target"]

            model = build_model(selected_features)

            model.fit(X_train, y_train)

            predictions = model.predict(X_test)

            mae = mean_absolute_error(
                y_test,
                predictions,
            )

            rmse = np.sqrt(
                mean_squared_error(
                    y_test,
                    predictions,
                )
            )

            r2 = r2_score(
                y_test,
                predictions,
            )

            driver_results.append(
                {
                    "configuration": configuration_name,
                    "driver_number": held_out_driver,
                    "records": len(test),
                    "MAE": mae,
                    "RMSE": rmse,
                    "R2": r2,
                }
            )

            print(
                f"Driver {held_out_driver:>2} | "
                f"MAE: {mae:.4f} | "
                f"RMSE: {rmse:.4f} | "
                f"R2: {r2:.4f}"
            )

        all_results.extend(driver_results)

        current = pd.DataFrame(driver_results)

        print("\nConfiguration summary:")
        print(
            f"Mean driver MAE: {current['MAE'].mean():.4f}"
        )
        print(
            f"Mean driver RMSE: {current['RMSE'].mean():.4f}"
        )
        print(
            f"Mean driver R2: {current['R2'].mean():.4f}"
        )

    results_df = pd.DataFrame(all_results)

    summary = (
        results_df.groupby("configuration")
        .agg(
            mean_driver_MAE=("MAE", "mean"),
            median_driver_MAE=("MAE", "median"),
            std_driver_MAE=("MAE", "std"),
            mean_driver_RMSE=("RMSE", "mean"),
            mean_driver_R2=("R2", "mean"),
            positive_R2_drivers=(
                "R2",
                lambda x: int((x > 0).sum()),
            ),
            driver_count=("driver_number", "nunique"),
        )
        .reset_index()
    )

    summary = summary.sort_values(
        "mean_driver_MAE",
        ascending=True,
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
    print("FINAL FEATURE ABLATION SUMMARY")
    print("=" * 90)

    print(
        summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\nSaved:", OUTPUT_FILE)
    print("Saved:", SUMMARY_FILE)

    print("\nRETRAINED FEATURE ABLATION COMPLETED")


if __name__ == "__main__":
    main()
