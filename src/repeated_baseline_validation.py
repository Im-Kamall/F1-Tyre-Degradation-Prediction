
from pathlib import Path

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    ROOT / "data" / "processed" / "bahrain_2024_cleaned.csv"
)

DETAIL_FILE = (
    ROOT / "reports" / "baseline_repeated_validation.csv"
)

SUMMARY_FILE = (
    ROOT / "reports" / "baseline_repeated_validation_summary.csv"
)

WINDOWS = [3, 5, 7]

N_SPLITS = 10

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
    print("REPEATED DRIVER-HOLDOUT BASELINE VALIDATION")
    print("=" * 85)

    df = pd.read_csv(DATA_FILE)

    # Reconstruct engineered features
    df["tyre_age_squared"] = df["tyre_age"] ** 2

    df["stint_lap_number"] = (
        df["lap_number"] - df["lap_start"] + 1
    )

    print("\nDataset records:", len(df))
    print("Unique drivers:", df["driver_number"].nunique())

    # Generate identical driver splits for every baseline window
    splitter = GroupShuffleSplit(
        n_splits=N_SPLITS,
        test_size=0.20,
        random_state=42,
    )

    splits = list(
        splitter.split(
            df,
            groups=df["driver_number"],
        )
    )

    results = []

    for split_number, (train_idx, test_idx) in enumerate(
        splits,
        start=1,
    ):

        train_drivers = set(
            df.iloc[train_idx]["driver_number"]
        )

        test_drivers = set(
            df.iloc[test_idx]["driver_number"]
        )

        if train_drivers & test_drivers:
            raise ValueError(
                f"Driver leakage detected in split {split_number}"
            )

        print("\n" + "=" * 85)
        print(f"VALIDATION SPLIT {split_number}/{N_SPLITS}")
        print("=" * 85)

        print("Training drivers:", sorted(train_drivers))
        print("Testing drivers:", sorted(test_drivers))

        for window in WINDOWS:

            experiment = df.copy()

            # Calculate baseline separately for each driver-stint
            experiment["baseline"] = (
                experiment.groupby(
                    ["driver_number", "stint_number"]
                )["lap_duration"]
                .transform(
                    lambda values: values.head(window).median()
                )
            )

            # Exclude stints with insufficient observations
            stint_sizes = experiment.groupby(
                ["driver_number", "stint_number"]
            ).size()

            valid_stints = stint_sizes[
                stint_sizes >= window
            ].index

            valid_index = pd.MultiIndex.from_frame(
                experiment[
                    ["driver_number", "stint_number"]
                ]
            )

            experiment = experiment[
                valid_index.isin(valid_stints)
            ].copy()

            # Relative lap-time target
            experiment["target"] = (
                experiment["lap_duration"]
                - experiment["baseline"]
            )

            # Preserve original split membership
            train = experiment.loc[
                experiment.index.isin(train_idx)
            ].copy()

            test = experiment.loc[
                experiment.index.isin(test_idx)
            ].copy()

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

            r2 = r2_score(
                y_test,
                predictions,
            )

            result = {
                "split": split_number,
                "baseline_window": window,
                "train_drivers": len(train_drivers),
                "test_drivers": len(test_drivers),
                "train_records": len(train),
                "test_records": len(test),
                "test_stints": test[
                    ["driver_number", "stint_number"]
                ].drop_duplicates().shape[0],
                "MAE": mae,
                "RMSE": rmse,
                "R2": r2,
            }

            results.append(result)

            print(
                f"\nBaseline {window} laps | "
                f"MAE: {mae:.4f} | "
                f"RMSE: {rmse:.4f} | "
                f"R²: {r2:.4f}"
            )

    # Save all individual experiment results
    results_df = pd.DataFrame(results)

    results_df.to_csv(
        DETAIL_FILE,
        index=False,
    )

    # Aggregate performance across the 10 splits
    summary = (
        results_df.groupby("baseline_window")
        .agg(
            experiments=("split", "count"),
            mean_MAE=("MAE", "mean"),
            std_MAE=("MAE", "std"),
            mean_RMSE=("RMSE", "mean"),
            std_RMSE=("RMSE", "std"),
            mean_R2=("R2", "mean"),
            std_R2=("R2", "std"),
            positive_R2_splits=(
                "R2",
                lambda values: (values > 0).sum(),
            ),
        )
        .reset_index()
    )

    summary.to_csv(
        SUMMARY_FILE,
        index=False,
    )

    print("\n" + "=" * 85)
    print("FINAL REPEATED VALIDATION SUMMARY")
    print("=" * 85)

    print(
        summary.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\nIndividual results saved:", DETAIL_FILE)
    print("Summary saved:", SUMMARY_FILE)

    print("\n" + "=" * 85)
    print("REPEATED VALIDATION COMPLETED")
    print("=" * 85)


if __name__ == "__main__":
    main()
