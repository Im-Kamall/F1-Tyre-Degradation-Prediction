
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]

ORIGINAL_FILE = (
    ROOT / "data" / "processed"
    / "2024_multi_race_modeling.csv"
)

NORMAL_FILE = (
    ROOT / "data" / "processed"
    / "2024_multi_race_normal_calibration.csv"
)

REPORT_DIR = ROOT / "reports"

NUMERIC_FEATURES = [
    "tyre_age",
    "tyre_age_squared",
    "lap_number",
    "stint_lap_number",
]

CATEGORICAL_FEATURES = [
    "compound",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "lap_time_delta"

KEYS = [
    "race_name",
    "driver_number",
    "stint_number",
    "lap_number",
]


def build_preprocessor():
    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                StandardScaler(),
                NUMERIC_FEATURES,
            ),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


def build_models():
    return {
        "Dummy": DummyRegressor(strategy="median"),

        "Ridge": Ridge(alpha=1.0),

        "Random Forest": RandomForestRegressor(
            n_estimators=300,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1,
        ),
    }


def evaluate_dataset(dataset_name, data):
    fold_results = []
    prediction_results = []

    races = sorted(data["race_name"].dropna().unique())

    print("\n" + "=" * 90)
    print(f"DATASET: {dataset_name}")
    print("=" * 90)
    print("Records:", len(data))
    print("Races:", races)

    for held_out_race in races:
        train = data[
            data["race_name"] != held_out_race
        ].copy()

        test = data[
            data["race_name"] == held_out_race
        ].copy()

        X_train = train[FEATURES]
        y_train = train[TARGET]

        X_test = test[FEATURES]
        y_test = test[TARGET]

        print(
            f"\nTesting: {held_out_race} | "
            f"Train: {len(train)} | Test: {len(test)}"
        )

        for model_name, estimator in build_models().items():
            pipeline = Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor()),
                    ("model", estimator),
                ]
            )

            pipeline.fit(X_train, y_train)
            predictions = pipeline.predict(X_test)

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

            fold_results.append({
                "dataset": dataset_name,
                "held_out_race": held_out_race,
                "model": model_name,
                "train_records": len(train),
                "test_records": len(test),
                "MAE": mae,
                "RMSE": rmse,
                "R2": r2,
            })

            for actual, predicted, row in zip(
                y_test.to_numpy(),
                predictions,
                test[KEYS].to_dict("records"),
            ):
                prediction_results.append({
                    **row,
                    "dataset": dataset_name,
                    "model": model_name,
                    "actual": actual,
                    "predicted": predicted,
                    "absolute_error": abs(
                        actual - predicted
                    ),
                })

            print(
                f"  {model_name:15s} "
                f"MAE={mae:.4f} | "
                f"RMSE={rmse:.4f} | "
                f"R2={r2:.4f}"
            )

    return fold_results, prediction_results


def main():
    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    original = pd.read_csv(ORIGINAL_FILE)
    normal = pd.read_csv(NORMAL_FILE)

    # Use only laps evaluated by BOTH calibration methods.
    common_keys = original[KEYS].merge(
        normal[KEYS],
        on=KEYS,
        how="inner",
        validate="one_to_one",
    )

    original_common = original.merge(
        common_keys,
        on=KEYS,
        how="inner",
        validate="one_to_one",
    )

    normal_common = normal.merge(
        common_keys,
        on=KEYS,
        how="inner",
        validate="one_to_one",
    )

    datasets = {
        "Original calibration": original_common,
        "Normal calibration": normal_common,
    }

    all_folds = []
    all_predictions = []

    print("=" * 90)
    print("FIVE-RACE LEAVE-ONE-RACE-OUT VALIDATION")
    print("=" * 90)

    print("Common evaluated laps:", len(common_keys))
    print("Original-only laps excluded:", len(original) - len(common_keys))
    print("Normal-only laps excluded:", len(normal) - len(common_keys))

    for dataset_name, data in datasets.items():
        folds, predictions = evaluate_dataset(
            dataset_name,
            data,
        )

        all_folds.extend(folds)
        all_predictions.extend(predictions)

    fold_df = pd.DataFrame(all_folds)
    prediction_df = pd.DataFrame(all_predictions)

    fold_path = REPORT_DIR / (
        "multi_race_calibration_fold_metrics.csv"
    )

    prediction_path = REPORT_DIR / (
        "multi_race_calibration_predictions.csv"
    )

    summary_path = REPORT_DIR / (
        "multi_race_calibration_model_summary.csv"
    )

    fold_df.to_csv(fold_path, index=False)
    prediction_df.to_csv(prediction_path, index=False)

    pooled_rows = []

    for (dataset_name, model_name), group in prediction_df.groupby(
        ["dataset", "model"]
    ):
        pooled_rows.append({
            "dataset": dataset_name,
            "model": model_name,
            "records": len(group),
            "pooled_MAE": group["absolute_error"].mean(),
            "pooled_RMSE": np.sqrt(
                np.mean(
                    (
                        group["actual"]
                        - group["predicted"]
                    ) ** 2
                )
            ),
            "pooled_R2": r2_score(
                group["actual"],
                group["predicted"],
            ),
        })

    pooled_df = pd.DataFrame(pooled_rows)

    fold_summary = fold_df.groupby(
        ["dataset", "model"]
    ).agg(
        mean_race_MAE=("MAE", "mean"),
        median_race_MAE=("MAE", "median"),
        std_race_MAE=("MAE", "std"),
        mean_race_RMSE=("RMSE", "mean"),
        mean_race_R2=("R2", "mean"),
        positive_R2_folds=(
            "R2",
            lambda values: int((values > 0).sum()),
        ),
    ).reset_index()

    summary = fold_summary.merge(
        pooled_df,
        on=["dataset", "model"],
        how="inner",
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    print("\n" + "=" * 90)
    print("FINAL MODEL COMPARISON")
    print("=" * 90)

    print(
        summary.sort_values(
            ["dataset", "pooled_MAE"]
        ).to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\nSaved reports:")
    print(fold_path)
    print(prediction_path)
    print(summary_path)

    print("\nFIVE-RACE VALIDATION COMPLETED")


if __name__ == "__main__":
    main()
