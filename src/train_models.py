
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

MODEL_DIR.mkdir(parents=True, exist_ok=True)


def main():

    print("=" * 70)
    print("F1 TYRE DEGRADATION - MODEL TRAINING")
    print("=" * 70)

    df = pd.read_csv(DATA_FILE)

    # --------------------------------------------------------
    # 1. SELECT FEATURES AND TARGET
    # --------------------------------------------------------

    numerical_features = [
        "tyre_age",
        "tyre_age_squared",
        "lap_number",
        "stint_lap_number",
    ]

    categorical_features = [
        "compound",
        "driver_number",
    ]

    features = numerical_features + categorical_features
    target = "lap_time_delta"

    X = df[features].copy()
    y = df[target].copy()

    # Each complete driver-stint belongs to one group.
    groups = (
        df["driver_number"].astype(str)
        + "_"
        + df["stint_number"].astype(str)
    )

    # --------------------------------------------------------
    # 2. GROUP-BASED TRAIN / TEST SPLIT
    # --------------------------------------------------------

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

    train_groups = set(groups.iloc[train_idx])
    test_groups = set(groups.iloc[test_idx])

    print("\n1. TRAIN / TEST SPLIT")

    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))
    print("Training stints:", len(train_groups))
    print("Testing stints:", len(test_groups))

    print(
        "Overlapping stints:",
        len(train_groups.intersection(test_groups)),
    )

    # --------------------------------------------------------
    # 3. PREPROCESSING
    # --------------------------------------------------------

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                StandardScaler(),
                numerical_features,
            ),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features,
            ),
        ]
    )

    # --------------------------------------------------------
    # 4. DEFINE MODELS
    # --------------------------------------------------------

    models = {

        "Dummy Baseline": DummyRegressor(
            strategy="mean"
        ),

        "Ridge Regression": Ridge(
            alpha=10.0
        ),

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

    # --------------------------------------------------------
    # 5. TRAIN AND EVALUATE
    # --------------------------------------------------------

    print("\n2. MODEL PERFORMANCE")

    for name, estimator in models.items():

        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", estimator),
            ]
        )

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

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

    # --------------------------------------------------------
    # 6. COMPARE MODELS
    # --------------------------------------------------------

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "MAE"
    ).reset_index(drop=True)

    print("\n3. MODEL COMPARISON")
    print(results_df.to_string(index=False))

    # --------------------------------------------------------
    # 7. SAVE BEST MODEL
    # --------------------------------------------------------

    best_model_name = results_df.iloc[0]["model"]

    best_model = trained_models[best_model_name]

    model_path = MODEL_DIR / "best_tyre_degradation_model.joblib"

    joblib.dump(best_model, model_path)

    results_df.to_csv(
        REPORT_DIR / "model_comparison.csv",
        index=False,
    )

    print("\n4. BEST MODEL")
    print("Selected:", best_model_name)
    print("Saved model:", model_path)
    print("Saved metrics:", REPORT_DIR / "model_comparison.csv")

    print("\n" + "=" * 70)
    print("MODEL TRAINING COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
