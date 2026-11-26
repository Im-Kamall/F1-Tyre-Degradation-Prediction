from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parent.parent

DATA_FILE = (
    ROOT
    / "data"
    / "processed"
    / "2024_multi_race_timestamp_calibration.csv"
)

REPORT_DIR = ROOT / "reports"

PREDICTIONS_FILE = (
    REPORT_DIR / "timestamp_loro_predictions.csv"
)

FOLD_REPORT_FILE = (
    REPORT_DIR / "timestamp_loro_fold_metrics.csv"
)

SUMMARY_FILE = (
    REPORT_DIR / "timestamp_loro_model_summary.csv"
)

EVENT_REPORT_FILE = (
    REPORT_DIR / "timestamp_loro_event_metrics.csv"
)

FEATURES_NUMERIC = [
    "tyre_age",
    "tyre_age_squared",
    "lap_number",
    "stint_lap_number",
]

FEATURES_CATEGORICAL = [
    "compound",
]

TARGET = "lap_time_delta"
RACE_COLUMN = "race_name"

MODELS = [
    "Dummy",
    "Ridge",
    "RandomForest",
]


def build_preprocessor():

    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median"),
            ),
            (
                "scaler",
                StandardScaler(),
            ),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent"
                ),
            ),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore"
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                FEATURES_NUMERIC,
            ),
            (
                "categorical",
                categorical_pipeline,
                FEATURES_CATEGORICAL,
            ),
        ]
    )

    return preprocessor


def build_model(model_name):

    if model_name == "Dummy":

        return DummyRegressor(
            strategy="median"
        )

    if model_name == "Ridge":

        return Pipeline(
            steps=[
                (
                    "preprocessor",
                    build_preprocessor(),
                ),
                (
                    "model",
                    Ridge(
                        alpha=10.0
                    ),
                ),
            ]
        )

    if model_name == "RandomForest":

        return Pipeline(
            steps=[
                (
                    "preprocessor",
                    build_preprocessor(),
                ),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=300,
                        max_depth=8,
                        min_samples_leaf=5,
                        max_features=0.8,
                        random_state=42,
                                        n_jobs=-1,
                    ),
                ),
            ]
        )

    raise ValueError(
        f"Unknown model: {model_name}"
    )


def calculate_metrics(y_true, y_pred):

    return {
        "records": len(y_true),
        "MAE": mean_absolute_error(
            y_true,
            y_pred,
        ),
        "RMSE": np.sqrt(
            mean_squared_error(
                y_true,
                y_pred,
            )
        ),
        "R2": r2_score(
            y_true,
            y_pred,
        ),
        "mean_error": np.mean(
            y_pred - y_true
        ),
        "within_0_5s_pct": (
            np.mean(
                np.abs(
                    y_pred - y_true
                ) <= 0.5
            )
            * 100
        ),
        "within_1s_pct": (
            np.mean(
                np.abs(
                    y_pred - y_true
                ) <= 1.0
            )
            * 100
        ),
    }


def main():

    print("=" * 110)
    print("FINAL MULTI-RACE LEAVE-ONE-RACE-OUT EVALUATION")
    print("=" * 110)

    df = pd.read_csv(
        DATA_FILE
    )

    df["race_name"] = (
        df["race_name"]
        .astype(str)
    )

    df["compound"] = (
        df["compound"]
        .fillna("UNKNOWN")
        .astype(str)
    )

    df["event_overlap_fraction"] = (
        pd.to_numeric(
            df["event_overlap_fraction"],
            errors="coerce",
        )
        .fillna(0)
    )

    df["event_exposure"] = (
        df["event_exposure"]
        .fillna("NO_EVENT")
    )

    required_columns = (
        FEATURES_NUMERIC
        + FEATURES_CATEGORICAL
        + [
            TARGET,
            RACE_COLUMN,
            "event_overlap_fraction",
            "event_exposure",
        ]
    )

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    df = df.dropna(
        subset=[
            TARGET,
            RACE_COLUMN,
        ]
    ).copy()

    races = sorted(
        df[RACE_COLUMN].unique()
    )

    print("\nDATASET")
    print("-" * 110)

    print(
        f"Records: {len(df)}"
    )

    print(
        f"Races: {len(races)}"
    )

    print(
        f"Races: {races}"
    )

    print(
        f"Features: "
        f"{FEATURES_NUMERIC + FEATURES_CATEGORICAL}"
    )

    # ------------------------------------------------------------------
    # 1. Leave-one-race-out evaluation
    # ------------------------------------------------------------------

    predictions = []
    fold_metrics = []

    for test_race in races:

        train = df[
            df[RACE_COLUMN] != test_race
        ].copy()

        test = df[
            df[RACE_COLUMN] == test_race
        ].copy()

        print("\n" + "=" * 110)
        print(
            f"TEST RACE: {test_race}"
        )
        print("=" * 110)

        print(
            f"Train records: {len(train)} | "
            f"Test records: {len(test)}"
        )

        X_train = train[
            FEATURES_NUMERIC
            + FEATURES_CATEGORICAL
        ]

        y_train = train[
            TARGET
        ]

        X_test = test[
            FEATURES_NUMERIC
            + FEATURES_CATEGORICAL
        ]

        y_test = test[
            TARGET
        ]

        for model_name in MODELS:

            model = build_model(
                model_name
            )

            model.fit(
                X_train,
                y_train,
            )

            y_pred = model.predict(
                X_test
            )

            metrics = calculate_metrics(
                y_test,
                y_pred,
            )

            metrics["race_name"] = test_race
            metrics["model"] = model_name

            fold_metrics.append(
                metrics
            )

            fold_prediction = test[
                [
                    "race_name",
                    "meeting_key",
                    "session_key",
                    "driver_number",
                    "stint_number",
                    "compound",
                    "lap_number",
                    "date_start",
                    "lap_duration",
                    "baseline_lap_time",
                    "lap_time_delta",
                    "event_overlap_seconds",
                    "event_overlap_fraction",
                    "event_types",
                    "event_exposure",
                ]
            ].copy()

            fold_prediction["model"] = (
                model_name
            )

            fold_prediction["prediction"] = (
                y_pred
            )

            fold_prediction["prediction_error"] = (
                y_pred - y_test.to_numpy()
            )

            fold_prediction["absolute_error"] = (
                np.abs(
                    y_pred - y_test.to_numpy()
                )
            )

            predictions.append(
                fold_prediction
            )

            print(
                f"\n{model_name}"
            )

            print(
                f"MAE: {metrics['MAE']:.4f} | "
                f"RMSE: {metrics['RMSE']:.4f} | "
                f"R2: {metrics['R2']:.4f} | "
                f"Within 0.5s: "
                f"{metrics['within_0_5s_pct']:.2f}% | "
                f"Within 1s: "
                f"{metrics['within_1s_pct']:.2f}%"
            )

    predictions_df = pd.concat(
        predictions,
        ignore_index=True,
    )

    fold_df = pd.DataFrame(
        fold_metrics
    )

    # ------------------------------------------------------------------
    # 2. Pooled out-of-fold model metrics
    # ------------------------------------------------------------------

    summary_records = []

    for model_name in MODELS:

        model_predictions = predictions_df[
            predictions_df["model"] == model_name
        ]

        metrics = calculate_metrics(
            model_predictions["lap_time_delta"],
            model_predictions["prediction"],
        )

        metrics["model"] = model_name

        summary_records.append(
            metrics
        )

    summary_df = pd.DataFrame(
        summary_records
    )

    # ------------------------------------------------------------------
    # 3. Average fold performance
    # ------------------------------------------------------------------

    mean_fold_metrics = (
        fold_df.groupby("model")
        .agg(
            mean_race_MAE=("MAE", "mean"),
            mean_race_RMSE=("RMSE", "mean"),
            mean_race_R2=("R2", "mean"),
            positive_r2_races=(
                "R2",
                lambda x: int(
                    (x > 0).sum()
                ),
            ),
            mean_race_within_0_5s=(
                "within_0_5s_pct",
                "mean",
            ),
            mean_race_within_1s=(
                "within_1s_pct",
                "mean",
            ),
        )
        .reset_index()
    )

    summary_df = summary_df.merge(
        mean_fold_metrics,
        on="model",
        how="left",
    )

    # ------------------------------------------------------------------
    # 4. Event-stratified evaluation
    # ------------------------------------------------------------------

    event_records = []

    exposure_groups = [
        (
            "NO_EVENT",
            predictions_df[
                predictions_df[
                    "event_overlap_fraction"
                ] == 0
            ],
        ),
        (
            "PARTIAL_EVENT",
            predictions_df[
                (
                    predictions_df[
                        "event_overlap_fraction"
                    ] > 0
                )
                & (
                    predictions_df[
                        "event_overlap_fraction"
                    ] < 0.50
                )
            ],
        ),
        (
            "MAJORITY_EVENT",
            predictions_df[
                predictions_df[
                    "event_overlap_fraction"
                ] >= 0.50
            ],
        ),
    ]

    for exposure_name, exposure_data in exposure_groups:

        for model_name in MODELS:

            subset = exposure_data[
                exposure_data["model"] == model_name
            ]

            if subset.empty:
                continue

            metrics = calculate_metrics(
                subset["lap_time_delta"],
                subset["prediction"],
            )

            metrics["event_exposure"] = (
                exposure_name
            )

            metrics["model"] = (
                model_name
            )

            event_records.append(
                metrics
            )

    event_df = pd.DataFrame(
        event_records
    )

    # ------------------------------------------------------------------
    # 5. Save reports
    # ------------------------------------------------------------------

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    predictions_df.to_csv(
        PREDICTIONS_FILE,
        index=False,
    )

    fold_df.to_csv(
        FOLD_REPORT_FILE,
        index=False,
    )

    summary_df.to_csv(
        SUMMARY_FILE,
        index=False,
    )

    event_df.to_csv(
        EVENT_REPORT_FILE,
        index=False,
    )

    # ------------------------------------------------------------------
    # 6. Display results
    # ------------------------------------------------------------------

    print("\n" + "=" * 110)
    print("POOLED OUT-OF-FOLD RESULTS")
    print("=" * 110)

    print(
        summary_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\n" + "=" * 110)
    print("FOLD RESULTS")
    print("=" * 110)

    print(
        fold_df[
            [
                "race_name",
                "model",
                "records",
                "MAE",
                "RMSE",
                "R2",
                "within_0_5s_pct",
                "within_1s_pct",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\n" + "=" * 110)
    print("EVENT-STRATIFIED RESULTS")
    print("=" * 110)

    if not event_df.empty:

        print(
            event_df[
                [
                    "event_exposure",
                    "model",
                    "records",
                    "MAE",
                    "RMSE",
                    "R2",
                    "within_0_5s_pct",
                    "within_1s_pct",
                ]
            ].to_string(
                index=False,
                float_format=lambda x: f"{x:.4f}",
            )
        )

    print("\n" + "=" * 110)
    print("SAVED REPORTS")
    print("=" * 110)

    print(
        PREDICTIONS_FILE
    )

    print(
        FOLD_REPORT_FILE
    )

    print(
        SUMMARY_FILE
    )

    print(
        EVENT_REPORT_FILE
    )

    print("\nEvaluation completed.")


if __name__ == "__main__":
    main()