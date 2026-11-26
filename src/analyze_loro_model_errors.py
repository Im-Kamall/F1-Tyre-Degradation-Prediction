
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score


ROOT = Path(__file__).resolve().parents[1]

PREDICTIONS_FILE = (
    ROOT / "reports"
    / "multi_race_calibration_predictions.csv"
)

NORMAL_DATA_FILE = (
    ROOT / "data" / "processed"
    / "2024_multi_race_normal_calibration.csv"
)

REPORT_DIR = ROOT / "reports"

KEYS = [
    "race_name",
    "driver_number",
    "stint_number",
    "lap_number",
]


def calculate_metrics(group):
    actual = group["actual"]
    predicted = group["predicted"]

    errors = actual - predicted

    return pd.Series({
        "records": len(group),
        "MAE": errors.abs().mean(),
        "RMSE": np.sqrt(np.mean(errors ** 2)),
        "mean_error": errors.mean(),
        "R2": (
            r2_score(actual, predicted)
            if len(group) > 1 and actual.nunique() > 1
            else np.nan
        ),
    })


def main():
    predictions = pd.read_csv(PREDICTIONS_FILE)
    normal = pd.read_csv(NORMAL_DATA_FILE)

    metadata_columns = KEYS + [
        "compound",
        "tyre_age",
        "event_type",
        "is_neutralised_lap",
    ]

    metadata = normal[metadata_columns].copy()

    results = predictions.merge(
        metadata,
        on=KEYS,
        how="left",
        validate="many_to_one",
    )

    if results["is_neutralised_lap"].isna().any():
        raise ValueError(
            "Some prediction rows could not be matched "
            "to normal-calibration metadata."
        )

    results["event_status"] = np.where(
        results["is_neutralised_lap"].astype(str).str.lower().isin(
            ["true", "1"]
        ),
        "Neutralisation",
        "Normal conditions",
    )

    results["signed_error"] = (
        results["actual"] - results["predicted"]
    )

    # --------------------------------------------------
    # 1. Overall performance by event status
    # --------------------------------------------------

    print("=" * 90)
    print("MODEL PERFORMANCE: NORMAL CONDITIONS VS EVENTS")
    print("=" * 90)

    event_summary = (
        results.groupby(
            ["dataset", "model", "event_status"]
        )
        .apply(calculate_metrics, include_groups=False)
        .reset_index()
    )

    print(
        event_summary.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    # --------------------------------------------------
    # 2. Normal calibration: race-wise performance
    # --------------------------------------------------

    normal_results = results[
        results["dataset"] == "Normal calibration"
    ].copy()

    print("\n" + "=" * 90)
    print("NORMAL CALIBRATION: PERFORMANCE BY RACE")
    print("=" * 90)

    race_summary = (
        normal_results.groupby(
            ["race_name", "model", "event_status"]
        )
        .apply(calculate_metrics, include_groups=False)
        .reset_index()
    )

    print(
        race_summary.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    # --------------------------------------------------
    # 3. Largest prediction errors
    # --------------------------------------------------

    print("\n" + "=" * 90)
    print("LARGEST NORMAL-CALIBRATION PREDICTION ERRORS")
    print("=" * 90)

    for model_name in [
        "Dummy",
        "Ridge",
        "Random Forest",
    ]:
        subset = normal_results[
            normal_results["model"] == model_name
        ]

        print(f"\n{model_name}")

        largest = subset.nlargest(
            10,
            "absolute_error",
        )

        print(
            largest[
                KEYS
                + [
                    "compound",
                    "tyre_age",
                    "event_status",
                    "event_type",
                    "actual",
                    "predicted",
                    "absolute_error",
                ]
            ].to_string(
                index=False,
                float_format=lambda value: f"{value:.3f}",
            )
        )

    # --------------------------------------------------
    # 4. Large target values and their event status
    # --------------------------------------------------

    print("\n" + "=" * 90)
    print("NORMAL-CALIBRATION TARGETS WITH ABSOLUTE DELTA > 5s")
    print("=" * 90)

    target_outliers = (
        normal_results[
            (normal_results["model"] == "Dummy")
            & (normal_results["actual"].abs() > 5)
        ]
        .drop_duplicates(KEYS)
        .sort_values(
            "actual",
            key=lambda values: values.abs(),
            ascending=False,
        )
    )

    print("Unique outlier laps:", len(target_outliers))

    if not target_outliers.empty:
        print(
            target_outliers[
                KEYS
                + [
                    "compound",
                    "tyre_age",
                    "event_status",
                    "event_type",
                    "actual",
                ]
            ].to_string(
                index=False,
                float_format=lambda value: f"{value:.3f}",
            )
        )

    # --------------------------------------------------
    # 5. Save reports
    # --------------------------------------------------

    event_summary.to_csv(
        REPORT_DIR / "model_event_error_summary.csv",
        index=False,
    )

    race_summary.to_csv(
        REPORT_DIR / "model_race_error_summary.csv",
        index=False,
    )

    normal_results.to_csv(
        REPORT_DIR / "model_predictions_with_event_context.csv",
        index=False,
    )

    print("\nSaved reports:")
    print(REPORT_DIR / "model_event_error_summary.csv")
    print(REPORT_DIR / "model_race_error_summary.csv")
    print(REPORT_DIR / "model_predictions_with_event_context.csv")

    print("\nERROR INVESTIGATION COMPLETED")


if __name__ == "__main__":
    main()
