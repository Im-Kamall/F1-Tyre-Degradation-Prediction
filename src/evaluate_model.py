
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GroupShuffleSplit


ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = ROOT / "data" / "processed" / "bahrain_2024_features.csv"
MODEL_FILE = ROOT / "models" / "best_tyre_degradation_model.joblib"
REPORT_DIR = ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

PREDICTIONS_FILE = REPORT_DIR / "test_predictions.csv"
METRICS_FILE = REPORT_DIR / "evaluation_metrics.csv"

FEATURES = [
    "tyre_age",
    "tyre_age_squared",
    "lap_number",
    "stint_lap_number",
    "compound",
    "driver_number",
]

TARGET = "lap_time_delta"


def main():

    print("=" * 70)
    print("F1 TYRE DEGRADATION - MODEL EVALUATION")
    print("=" * 70)

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load data and saved model
    df = pd.read_csv(DATA_FILE)
    model = joblib.load(MODEL_FILE)

    X = df[FEATURES].copy()
    y = df[TARGET].copy()

    groups = (
        df["driver_number"].astype(str)
        + "_"
        + df["stint_number"].astype(str)
    )

    # 2. Recreate the original test split
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42,
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups=groups)
    )

    X_test = X.iloc[test_idx]
    y_test = y.iloc[test_idx]

    test_metadata = df.iloc[test_idx][
        [
            "driver_number",
            "stint_number",
            "compound",
            "tyre_age",
            "lap_number",
            "stint_lap_number",
        ]
    ].copy()

    # 3. Generate predictions
    predictions = model.predict(X_test)

    results = test_metadata.copy()
    results["actual_delta"] = y_test.to_numpy()
    results["predicted_delta"] = predictions
    results["residual"] = (
        results["actual_delta"] - results["predicted_delta"]
    )
    results["absolute_error"] = results["residual"].abs()

    results.to_csv(PREDICTIONS_FILE, index=False)

    # 4. Overall evaluation
    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5
    r2 = r2_score(y_test, predictions)

    print("\n1. TEST SET SUMMARY")
    print("Training records:", len(train_idx))
    print("Testing records:", len(test_idx))
    print("Test stints:", groups.iloc[test_idx].nunique())

    print("\n2. RANDOM FOREST PERFORMANCE")
    print(f"MAE:  {mae:.4f} seconds")
    print(f"RMSE: {rmse:.4f} seconds")
    print(f"R2:   {r2:.4f}")

    print("\n3. RESIDUAL ANALYSIS")
    print(f"Mean residual: {results['residual'].mean():.4f} seconds")
    print(f"Median absolute error: {results['absolute_error'].median():.4f} seconds")
    print(f"Maximum absolute error: {results['absolute_error'].max():.4f} seconds")

    within_0_5 = (
        results["absolute_error"] <= 0.5
    ).mean() * 100

    within_1_0 = (
        results["absolute_error"] <= 1.0
    ).mean() * 100

    print(f"Predictions within 0.5 seconds: {within_0_5:.2f}%")
    print(f"Predictions within 1.0 seconds: {within_1_0:.2f}%")

    # 5. Performance by compound
    print("\n4. PERFORMANCE BY COMPOUND")

    compound_metrics = []

    for compound, group in results.groupby("compound"):

        compound_mae = mean_absolute_error(
            group["actual_delta"],
            group["predicted_delta"],
        )

        compound_rmse = (
            mean_squared_error(
                group["actual_delta"],
                group["predicted_delta"],
            ) ** 0.5
        )

        compound_r2 = r2_score(
            group["actual_delta"],
            group["predicted_delta"],
        )

        compound_metrics.append({
            "compound": compound,
            "records": len(group),
            "MAE": compound_mae,
            "RMSE": compound_rmse,
            "R2": compound_r2,
        })

        print(
            f"{compound}: "
            f"records={len(group)}, "
            f"MAE={compound_mae:.4f}, "
            f"RMSE={compound_rmse:.4f}, "
            f"R2={compound_r2:.4f}"
        )

    # 6. Save metrics
    metrics = pd.DataFrame([
        {
            "group": "Overall",
            "records": len(results),
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2,
        },
        *[
            {
                "group": row["compound"],
                "records": row["records"],
                "MAE": row["MAE"],
                "RMSE": row["RMSE"],
                "R2": row["R2"],
            }
            for row in compound_metrics
        ],
    ])

    metrics.to_csv(METRICS_FILE, index=False)

    # 7. Actual vs predicted plot
    plt.figure(figsize=(9, 6))

    plt.scatter(
        results["actual_delta"],
        results["predicted_delta"],
        alpha=0.65,
    )

    lower = min(
        results["actual_delta"].min(),
        results["predicted_delta"].min(),
    )

    upper = max(
        results["actual_delta"].max(),
        results["predicted_delta"].max(),
    )

    plt.plot(
        [lower, upper],
        [lower, upper],
        linestyle="--",
        label="Perfect predictions",
    )

    plt.xlabel("Actual lap-time delta (seconds)")
    plt.ylabel("Predicted lap-time delta (seconds)")
    plt.title("Random Forest: Actual vs Predicted")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "07_actual_vs_predicted.png",
        dpi=150,
    )
    plt.close()

    # 8. Residual plot
    plt.figure(figsize=(9, 6))

    plt.scatter(
        results["predicted_delta"],
        results["residual"],
        alpha=0.65,
    )

    plt.axhline(0, linestyle="--")

    plt.xlabel("Predicted lap-time delta (seconds)")
    plt.ylabel("Residual (actual - predicted)")
    plt.title("Random Forest: Residual Analysis")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "08_residual_analysis.png",
        dpi=150,
    )
    plt.close()

    # 9. Residual distribution
    plt.figure(figsize=(9, 6))

    plt.hist(
        results["residual"],
        bins=25,
        edgecolor="black",
    )

    plt.axvline(0, linestyle="--")

    plt.xlabel("Residual (seconds)")
    plt.ylabel("Number of laps")
    plt.title("Distribution of Prediction Errors")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "09_residual_distribution.png",
        dpi=150,
    )
    plt.close()

    print("\n5. SAVED OUTPUTS")
    print("Predictions:", PREDICTIONS_FILE)
    print("Metrics:", METRICS_FILE)
    print("Actual vs predicted:", FIGURE_DIR / "07_actual_vs_predicted.png")
    print("Residual analysis:", FIGURE_DIR / "08_residual_analysis.png")
    print("Residual distribution:", FIGURE_DIR / "09_residual_distribution.png")

    print("\n" + "=" * 70)
    print("MODEL EVALUATION COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
