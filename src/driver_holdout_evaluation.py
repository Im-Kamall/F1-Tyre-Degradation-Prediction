
from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = ROOT / "data" / "processed" / "bahrain_2024_features.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

NUMERICAL_FEATURES = [
    "tyre_age",
    "tyre_age_squared",
    "lap_number",
    "stint_lap_number",
]

CATEGORICAL_FEATURES = [
    "compound",
    "driver_number",
]

FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
TARGET = "lap_time_delta"


def main():

    print("=" * 75)
    print("F1 TYRE DEGRADATION - UNSEEN DRIVER VALIDATION")
    print("=" * 75)

    df = pd.read_csv(DATA_FILE)

    X = df[FEATURES].copy()
    y = df[TARGET].copy()

    # Group by driver, not driver-stint.
    groups = df["driver_number"]

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42,
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups=groups)
    )

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    train_drivers = set(groups.iloc[train_idx])
    test_drivers = set(groups.iloc[test_idx])

    print("\n1. DRIVER-LEVEL SPLIT")

    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))
    print("Training drivers:", sorted(train_drivers))
    print("Testing drivers:", sorted(test_drivers))
    print(
        "Overlapping drivers:",
        len(train_drivers.intersection(test_drivers)),
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), NUMERICAL_FEATURES),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
        ]
    )

    models = {
        "Dummy Baseline": DummyRegressor(strategy="mean"),
        "Ridge Regression": Ridge(alpha=10.0),
        "Random Forest": RandomForestRegressor(
            n_estimators=300,
            max_depth=10,
            min_samples_leaf=5,
            max_features=0.8,
            random_state=42,
            n_jobs=-1,
        ),
    }

    results = []
    trained_models = {}

    print("\n2. UNSEEN DRIVER MODEL PERFORMANCE")

    for name, estimator in models.items():

        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", estimator),
            ]
        )

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        mae = mean_absolute_error(y_test, predictions)
        rmse = mean_squared_error(y_test, predictions) ** 0.5
        r2 = r2_score(y_test, predictions)

        results.append({
            "model": name,
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2,
        })

        trained_models[name] = pipeline

        print(f"\n{name}")
        print(f"MAE:  {mae:.4f} seconds")
        print(f"RMSE: {rmse:.4f} seconds")
        print(f"R2:   {r2:.4f}")

    results_df = (
        pd.DataFrame(results)
        .sort_values("MAE")
        .reset_index(drop=True)
    )

    print("\n3. DRIVER-LEVEL MODEL COMPARISON")
    print(results_df.to_string(index=False))

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    results_df.to_csv(
        REPORT_DIR / "driver_holdout_comparison.csv",
        index=False,
    )

    best_name = results_df.iloc[0]["model"]

    joblib.dump(
        trained_models[best_name],
        MODEL_DIR / "best_driver_holdout_model.joblib",
    )

    print("\n4. SAVED OUTPUTS")
    print("Metrics:", REPORT_DIR / "driver_holdout_comparison.csv")
    print("Best model:", best_name)
    print("Model file:", MODEL_DIR / "best_driver_holdout_model.joblib")

    print("\n" + "=" * 75)
    print("UNSEEN DRIVER EVALUATION COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
