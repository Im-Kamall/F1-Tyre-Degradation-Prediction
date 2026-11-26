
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

OUTPUT_FILE = (
    ROOT / "reports" / "baseline_model_comparison.csv"
)

WINDOWS = [3, 5, 7]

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
    print("BASELINE WINDOW - DRIVER HOLDOUT MODEL COMPARISON")
    print("=" * 85)

    # Load cleaned data
    df = pd.read_csv(DATA_FILE)

    # Reconstruct the same engineered features
    df["tyre_age_squared"] = df["tyre_age"] ** 2

    df["stint_lap_number"] = (
        df["lap_number"] - df["lap_start"] + 1
    )

    print("\nDataset shape:", df.shape)

    # Create one fixed unseen-driver split
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42,
    )

    train_idx, test_idx = next(
        splitter.split(
            df,
            groups=df["driver_number"],
        )
    )

    train_drivers = set(
        df.iloc[train_idx]["driver_number"]
    )

    test_drivers = set(
        df.iloc[test_idx]["driver_number"]
    )

    print("\nTraining drivers:", sorted(train_drivers))
    print("Testing drivers:", sorted(test_drivers))
    print("Driver overlap:", train_drivers & test_drivers)

    if train_drivers & test_drivers:
        raise ValueError("Driver leakage detected!")

    group_columns = [
        "driver_number",
        "stint_number",
    ]

    results = []

    # Test each baseline definition
    for window in WINDOWS:

        print("\n" + "=" * 65)
        print(f"BASELINE WINDOW: FIRST {window} AVAILABLE LAPS")
        print("=" * 65)

        experiment = df.copy()

        # Calculate median baseline from first N available laps
        experiment["baseline"] = (
            experiment.groupby(group_columns)["lap_duration"]
            .transform(
                lambda values: values.head(window).median()
            )
        )

        # Retain stints with at least N available observations
        stint_sizes = (
            experiment.groupby(group_columns).size()
        )

        valid_stints = stint_sizes[
            stint_sizes >= window
        ].index

        valid_index = pd.MultiIndex.from_frame(
            experiment[group_columns]
        )

        experiment = experiment[
            valid_index.isin(valid_stints)
        ].copy()

        # Recalculate relative lap-time target
        experiment["target"] = (
            experiment["lap_duration"]
            - experiment["baseline"]
        )

        # Preserve original train/test membership
        experiment["split"] = "TRAIN"

        experiment.loc[
            experiment.index.isin(test_idx),
            "split",
        ] = "TEST"

        train = experiment[
            experiment["split"] == "TRAIN"
        ].copy()

        test = experiment[
            experiment["split"] == "TEST"
        ].copy()

        if train.empty or test.empty:
            raise ValueError(
                f"Empty training or testing dataset for window {window}"
            )

        X_train = train[
            NUMERIC_FEATURES + CATEGORICAL_FEATURES
        ]

        y_train = train["target"]

        X_test = test[
            NUMERIC_FEATURES + CATEGORICAL_FEATURES
        ]

        y_test = test["target"]

        # Train model
        model = build_model()

        model.fit(
            X_train,
            y_train,
        )

        # Predict unseen drivers
        predictions = model.predict(X_test)

        # Evaluate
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

        train_stints = train[
            group_columns
        ].drop_duplicates().shape[0]

        test_stints = test[
            group_columns
        ].drop_duplicates().shape[0]

        result = {
            "baseline_window": window,
            "train_records": len(train),
            "test_records": len(test),
            "train_drivers": train["driver_number"].nunique(),
            "test_drivers": test["driver_number"].nunique(),
            "train_stints": train_stints,
            "test_stints": test_stints,
            "train_target_mean": y_train.mean(),
            "test_target_mean": y_test.mean(),
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2,
        }

        results.append(result)

        print("\nTraining records:", len(train))
        print("Testing records:", len(test))
        print("Training stints:", train_stints)
        print("Testing stints:", test_stints)

        print(f"Training target mean: {y_train.mean():.4f}")
        print(f"Testing target mean: {y_test.mean():.4f}")

        print(f"\nMAE:  {mae:.4f}")
        print(f"RMSE: {rmse:.4f}")
        print(f"R²:   {r2:.4f}")

    # Save comparison report
    results_df = pd.DataFrame(results)

    results_df.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print("\n" + "=" * 85)
    print("FINAL BASELINE MODEL COMPARISON")
    print("=" * 85)

    print(
        results_df.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\nSaved:", OUTPUT_FILE)

    print("\n" + "=" * 85)
    print("BASELINE MODEL COMPARISON COMPLETED")
    print("=" * 85)


if __name__ == "__main__":
    main()
