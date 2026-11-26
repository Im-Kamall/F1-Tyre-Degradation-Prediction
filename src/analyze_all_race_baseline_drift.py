
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

CALIBRATION_FILE = ROOT / "reports" / "timestamp_calibration_laps.csv"
PREDICTION_FILE = (
    ROOT / "data" / "processed"
    / "2024_multi_race_timestamp_calibration.csv"
)

GROUPS = ["race_name", "compound"]


def main():
    calibration = pd.read_csv(CALIBRATION_FILE)
    prediction = pd.read_csv(PREDICTION_FILE)

    calibration["dataset_stage"] = "CALIBRATION"
    prediction["dataset_stage"] = "PREDICTION"

    data = pd.concat(
        [calibration, prediction],
        ignore_index=True,
        sort=False,
    )

    data["lap_duration"] = pd.to_numeric(
        data["lap_duration"], errors="coerce"
    )

    print("=" * 100)
    print("MULTI-RACE CALIBRATION BASELINE DRIFT ANALYSIS")
    print("=" * 100)

    print("\n1. RACE AND COMPOUND SUMMARY")
    print("-" * 100)

    summary = (
        data.groupby(GROUPS + ["dataset_stage"])
        .agg(
            records=("lap_duration", "count"),
            drivers=("driver_number", "nunique"),
            mean_lap_time=("lap_duration", "mean"),
            median_lap_time=("lap_duration", "median"),
        )
        .reset_index()
    )

    wide = summary.pivot(
        index=GROUPS,
        columns="dataset_stage",
        values=[
            "records",
            "drivers",
            "median_lap_time",
        ],
    )

    wide.columns = [
        f"{metric}_{stage.lower()}"
        for metric, stage in wide.columns
    ]

    wide = wide.reset_index()

    wide["median_pace_shift"] = (
        wide["median_lap_time_prediction"]
        - wide["median_lap_time_calibration"]
    )

    print(
        wide.to_string(
            index=False,
            float_format=lambda x: f"{x:.3f}",
        )
    )

    print("\n2. DRIVER-STINT PACE SHIFT")
    print("-" * 100)

    keys = [
        "race_name",
        "driver_number",
        "stint_number",
        "compound",
    ]

    records = []

    for group_keys, group in data.groupby(keys):
        cal = group[
            group["dataset_stage"] == "CALIBRATION"
        ]["lap_duration"].dropna()

        pred = group[
            group["dataset_stage"] == "PREDICTION"
        ]["lap_duration"].dropna()

        if cal.empty or pred.empty:
            continue

        records.append(
            {
                "race_name": group_keys[0],
                "driver_number": group_keys[1],
                "stint_number": group_keys[2],
                "compound": group_keys[3],
                "calibration_laps": len(cal),
                "prediction_laps": len(pred),
                "calibration_median": cal.median(),
                "prediction_median": pred.median(),
                "pace_shift": pred.median() - cal.median(),
            }
        )

    stint = pd.DataFrame(records)

    if stint.empty:
        print("No matching driver-stints found.")
        return

    print(
        stint.to_string(
            index=False,
            float_format=lambda x: f"{x:.3f}",
        )
    )

    print("\n3. RACE-LEVEL DRIFT SUMMARY")
    print("-" * 100)

    race_summary = (
        stint.groupby("race_name")
        .agg(
            driver_stints=("pace_shift", "count"),
            median_shift=("pace_shift", "median"),
            mean_shift=("pace_shift", "mean"),
            faster_stints=("pace_shift", lambda x: (x < 0).sum()),
            slower_stints=("pace_shift", lambda x: (x > 0).sum()),
        )
        .reset_index()
    )

    print(
        race_summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.3f}",
        )
    )

    output = ROOT / "reports" / "all_race_baseline_drift.csv"
    stint.to_csv(output, index=False)

    print(f"\nSaved: {output}")
    print("\nAnalysis completed.")


if __name__ == "__main__":
    main()
