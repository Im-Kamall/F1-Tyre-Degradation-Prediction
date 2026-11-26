
from pathlib import Path

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    ROOT / "data" / "processed" / "bahrain_2024_cleaned.csv"
)

LAP_OUTPUT = (
    ROOT / "reports" / "leave_one_driver_lap_errors.csv"
)

STINT_OUTPUT = (
    ROOT / "reports" / "leave_one_driver_stint_errors.csv"
)

DRIVERS_TO_INSPECT = [2, 14, 1, 77]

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

    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=10,
        min_samples_leaf=5,
        max_features=0.8,
        random_state=42,
        n_jobs=-1,
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])


def main():

    print("=" * 85)
    print("LEAVE-ONE-DRIVER-OUT ERROR INVESTIGATION")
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

    df["baseline"] = (
        df.groupby(group_columns)["lap_duration"]
        .transform(
            lambda values: values.head(BASELINE_WINDOW).median()
        )
    )

    stint_sizes = df.groupby(group_columns).size()

    valid_stints = stint_sizes[
        stint_sizes >= BASELINE_WINDOW
    ].index

    valid_index = pd.MultiIndex.from_frame(
        df[group_columns]
    )

    df = df[
        valid_index.isin(valid_stints)
    ].copy()

    df["actual"] = (
        df["lap_duration"] - df["baseline"]
    )

    lap_results = []

    for driver in DRIVERS_TO_INSPECT:

        print("\n" + "=" * 65)
        print(f"INVESTIGATING DRIVER {driver}")
        print("=" * 65)

        train = df[
            df["driver_number"] != driver
        ].copy()

        test = df[
            df["driver_number"] == driver
        ].copy()

        X_train = train[
            NUMERIC_FEATURES + CATEGORICAL_FEATURES
        ]

        y_train = train["actual"]

        X_test = test[
            NUMERIC_FEATURES + CATEGORICAL_FEATURES
        ]

        model = build_model()

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        test = test.copy()

        test["predicted"] = predictions

        test["residual"] = (
            test["actual"] - test["predicted"]
        )

        test["absolute_error"] = (
            test["residual"].abs()
        )

        lap_results.append(test)

        print("Test records:", len(test))
        print(
            "Stints:",
            test[group_columns].drop_duplicates().shape[0],
        )

        print(
            "\nLargest 5 lap prediction errors:"
        )

        print(
            test.nlargest(5, "absolute_error")[
                [
                    "driver_number",
                    "stint_number",
                    "compound",
                    "lap_number",
                    "tyre_age",
                    "lap_duration",
                    "baseline",
                    "actual",
                    "predicted",
                    "absolute_error",
                ]
            ].to_string(
                index=False,
                float_format=lambda value: f"{value:.3f}",
            )
        )

    all_laps = pd.concat(
        lap_results,
        ignore_index=True,
    )

    all_laps.to_csv(
        LAP_OUTPUT,
        index=False,
    )

    # Summarize error by driver and stint
    stint_summary = (
        all_laps.groupby(
            ["driver_number", "stint_number", "compound"]
        )
        .agg(
            records=("actual", "size"),
            first_tyre_age=("tyre_age", "min"),
            last_tyre_age=("tyre_age", "max"),
            mean_actual=("actual", "mean"),
            mean_predicted=("predicted", "mean"),
            MAE=("absolute_error", "mean"),
            RMSE=(
                "residual",
                lambda values: (values.pow(2).mean()) ** 0.5,
            ),
            max_absolute_error=("absolute_error", "max"),
        )
        .reset_index()
    )

    stint_summary = stint_summary.sort_values(
        "MAE",
        ascending=False,
    )

    stint_summary.to_csv(
        STINT_OUTPUT,
        index=False,
    )

    print("\n" + "=" * 85)
    print("STINT-LEVEL ERROR SUMMARY")
    print("=" * 85)

    print(
        stint_summary.to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}",
        )
    )

    print("\nSaved lap errors:", LAP_OUTPUT)
    print("Saved stint errors:", STINT_OUTPUT)

    print("\n" + "=" * 85)
    print("ERROR INVESTIGATION COMPLETED")
    print("=" * 85)


if __name__ == "__main__":
    main()
