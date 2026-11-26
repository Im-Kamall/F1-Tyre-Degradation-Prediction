
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = ROOT / "data" / "processed" / "bahrain_2024_cleaned.csv"
DETAIL_FILE = ROOT / "reports" / "driver_feature_ablation_results.csv"
SUMMARY_FILE = ROOT / "reports" / "driver_feature_ablation_summary.csv"

NUMERIC = [
    "tyre_age",
    "tyre_age_squared",
    "lap_number",
    "stint_lap_number",
]

CATEGORICAL = ["compound"]
BASELINE_WINDOW = 7


def build_model(model_name, use_driver_number):

    categorical = CATEGORICAL.copy()

    if use_driver_number:
        categorical.append("driver_number")

    numeric_transformer = (
        StandardScaler() if model_name == "Ridge"
        else "passthrough"
    )

    estimator = (
        Ridge(alpha=10)
        if model_name == "Ridge"
        else RandomForestRegressor(
            n_estimators=300,
            max_depth=10,
            min_samples_leaf=5,
            max_features=0.8,
            random_state=42,
            n_jobs=-1,
        )
    )

    preprocessor = ColumnTransformer([
        ("num", numeric_transformer, NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", estimator),
    ])


def main():

    print("=" * 85)
    print("DRIVER IDENTITY FEATURE ABLATION")
    print("=" * 85)

    df = pd.read_csv(DATA_FILE)

    df["tyre_age_squared"] = df["tyre_age"] ** 2
    df["stint_lap_number"] = df["lap_number"] - df["lap_start"] + 1

    groups = ["driver_number", "stint_number"]

    df = df.sort_values(groups + ["lap_number"]).reset_index(drop=True)

    df["available_lap_position"] = df.groupby(groups).cumcount() + 1

    df["baseline"] = df.groupby(groups)["lap_duration"].transform(
        lambda values: values.head(BASELINE_WINDOW).median()
    )

    sizes = df.groupby(groups).size()
    valid_stints = sizes[sizes > BASELINE_WINDOW].index

    index = pd.MultiIndex.from_frame(df[groups])
    df = df[index.isin(valid_stints)].copy()

    df["target"] = df["lap_duration"] - df["baseline"]

    data = df[
        df["available_lap_position"] > BASELINE_WINDOW
    ].copy()

    configurations = [
        ("Ridge", True),
        ("Ridge", False),
        ("Random Forest", True),
        ("Random Forest", False),
    ]

    results = []

    pooled = {
        (name, driver): {"actual": [], "predicted": []}
        for name, driver in configurations
    }

    drivers = sorted(data["driver_number"].unique())

    for driver in drivers:

        train = data[data["driver_number"] != driver]
        test = data[data["driver_number"] == driver]

        y_train = train["target"]
        y_test = test["target"]

        for model_name, use_driver in configurations:

            categorical = CATEGORICAL.copy()

            if use_driver:
                categorical.append("driver_number")

            features = NUMERIC + categorical

            model = build_model(model_name, use_driver)

            model.fit(train[features], y_train)
            predictions = model.predict(test[features])

            results.append({
                "driver_number": driver,
                "model": model_name,
                "driver_identity_feature": use_driver,
                "test_records": len(test),
                "MAE": mean_absolute_error(y_test, predictions),
                "RMSE": mean_squared_error(y_test, predictions) ** 0.5,
                "R2": r2_score(y_test, predictions),
            })

            pooled[(model_name, use_driver)]["actual"].extend(
                y_test.tolist()
            )
            pooled[(model_name, use_driver)]["predicted"].extend(
                predictions.tolist()
            )

    result_df = pd.DataFrame(results)
    result_df.to_csv(DETAIL_FILE, index=False)

    summary_rows = []

    for model_name, use_driver in configurations:

        subset = result_df[
            (result_df["model"] == model_name)
            & (result_df["driver_identity_feature"] == use_driver)
        ]

        actual = np.array(pooled[(model_name, use_driver)]["actual"])
        predicted = np.array(pooled[(model_name, use_driver)]["predicted"])

        summary_rows.append({
            "model": model_name,
            "driver_identity_feature": use_driver,
            "mean_driver_MAE": subset["MAE"].mean(),
            "median_driver_MAE": subset["MAE"].median(),
            "mean_driver_RMSE": subset["RMSE"].mean(),
            "mean_driver_R2": subset["R2"].mean(),
            "positive_R2_drivers": (subset["R2"] > 0).sum(),
            "pooled_MAE": mean_absolute_error(actual, predicted),
            "pooled_RMSE": mean_squared_error(actual, predicted) ** 0.5,
            "pooled_R2": r2_score(actual, predicted),
        })

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(SUMMARY_FILE, index=False)

    print("\nFEATURE ABLATION SUMMARY")
    print(summary.to_string(
        index=False,
        float_format=lambda value: f"{value:.4f}",
    ))

    print("\nSaved:", DETAIL_FILE)
    print("Saved:", SUMMARY_FILE)

    print("\nDRIVER FEATURE ABLATION COMPLETED")


if __name__ == "__main__":
    main()
