
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

CALIBRATION_FILE = ROOT / "reports" / "timestamp_calibration_laps.csv"
PREDICTION_FILE = ROOT / "data" / "processed" / "2024_multi_race_timestamp_calibration.csv"


def main():
    calibration = pd.read_csv(CALIBRATION_FILE)
    predictions = pd.read_csv(PREDICTION_FILE)

    print("=" * 100)
    print("SAUDI ARABIA — CALIBRATION BASELINE SHIFT INVESTIGATION")
    print("=" * 100)

    print("\nCALIBRATION FILE COLUMNS")
    print(list(calibration.columns))

    print("\nPREDICTION FILE COLUMNS")
    print(list(predictions.columns))

    calibration["dataset_stage"] = "CALIBRATION"
    predictions["dataset_stage"] = "PREDICTION"

    combined = pd.concat(
        [calibration, predictions],
        ignore_index=True,
        sort=False,
    )

    saudi = combined[
        (combined["race_name"] == "Saudi Arabia")
        & (combined["compound"] == "HARD")
    ].copy()

    saudi["lap_number"] = pd.to_numeric(
        saudi["lap_number"], errors="coerce"
    )
    saudi["lap_duration"] = pd.to_numeric(
        saudi["lap_duration"], errors="coerce"
    )
    saudi["tyre_age"] = pd.to_numeric(
        saudi["tyre_age"], errors="coerce"
    )

    print("\n1. CALIBRATION VS PREDICTION SUMMARY")
    print("-" * 100)

    summary = (
        saudi.groupby("dataset_stage")
        .agg(
            records=("lap_duration", "count"),
            drivers=("driver_number", "nunique"),
            mean_lap_time=("lap_duration", "mean"),
            median_lap_time=("lap_duration", "median"),
            mean_tyre_age=("tyre_age", "mean"),
        )
    )

    print(summary.to_string(float_format=lambda x: f"{x:.3f}"))

    print("\n2. LAP-BY-LAP HARD TYRE PACE")
    print("-" * 100)

    lap_summary = (
        saudi.groupby(["dataset_stage", "lap_number"])
        .agg(
            drivers=("driver_number", "nunique"),
            mean_lap_time=("lap_duration", "mean"),
            median_lap_time=("lap_duration", "median"),
            mean_tyre_age=("tyre_age", "mean"),
        )
        .reset_index()
        .sort_values(["dataset_stage", "lap_number"])
    )

    print(
        lap_summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.3f}",
        )
    )

    print("\n3. DRIVER-STINT BASELINE COMPARISON")
    print("-" * 100)

    group_columns = [
        "driver_number",
        "stint_number",
        "compound",
    ]

    records = []

    for keys, group in saudi.groupby(group_columns):
        calibration_rows = group[
            group["dataset_stage"] == "CALIBRATION"
        ]
        prediction_rows = group[
            group["dataset_stage"] == "PREDICTION"
        ]

        if calibration_rows.empty or prediction_rows.empty:
            continue

        records.append(
            {
                "driver_number": keys[0],
                "stint_number": keys[1],
                "compound": keys[2],
                "calibration_laps": len(calibration_rows),
                "calibration_median": calibration_rows[
                    "lap_duration"
                ].median(),
                "prediction_laps": len(prediction_rows),
                "prediction_median": prediction_rows[
                    "lap_duration"
                ].median(),
                "median_pace_shift": (
                    prediction_rows["lap_duration"].median()
                    - calibration_rows["lap_duration"].median()
                ),
                "first_prediction_lap": prediction_rows[
                    "lap_number"
                ].min(),
                "last_prediction_lap": prediction_rows[
                    "lap_number"
                ].max(),
            }
        )

    comparison = pd.DataFrame(records)

    if comparison.empty:
        print("No matching calibration/prediction stints found.")
    else:
        print(
            comparison.sort_values("driver_number").to_string(
                index=False,
                float_format=lambda x: f"{x:.3f}",
            )
        )

        print("\nOverall median pace shift:")
        print(
            f"{comparison['median_pace_shift'].median():.3f} seconds"
        )

    print("\n4. LAP 35–50 HARD TYRE PACE")
    print("-" * 100)

    window = saudi[
        saudi["lap_number"].between(35, 50)
    ]

    window_summary = (
        window.groupby("lap_number")
        .agg(
            drivers=("driver_number", "nunique"),
            mean_lap_time=("lap_duration", "mean"),
            median_lap_time=("lap_duration", "median"),
            mean_tyre_age=("tyre_age", "mean"),
        )
        .reset_index()
    )

    print(
        window_summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.3f}",
        )
    )

    print("\nInvestigation completed.")


if __name__ == "__main__":
    main()
