
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

CALIBRATION_FILE = ROOT / "reports" / "timestamp_calibration_laps.csv"
PREDICTION_FILE = (
    ROOT / "data" / "processed"
    / "2024_multi_race_timestamp_calibration.csv"
)

OUTPUT_FILE = ROOT / "reports" / "final_dataset_validation.csv"

GROUPS = [
    "meeting_key",
    "session_key",
    "race_name",
    "driver_number",
    "stint_number",
    "compound",
]


def main():
    calibration = pd.read_csv(CALIBRATION_FILE)
    prediction = pd.read_csv(PREDICTION_FILE)

    checks = []

    def record(name, passed, details):
        checks.append({
            "check": name,
            "status": "PASS" if passed else "FAIL",
            "details": str(details),
        })

    print("=" * 90)
    print("FINAL DATASET VALIDATION")
    print("=" * 90)

    # 1. Dataset sizes
    print("\n1. DATASET SIZES")
    print("-" * 90)

    print("Calibration records:", len(calibration))
    print("Prediction records:", len(prediction))
    print("Calibration stints:", calibration.groupby(GROUPS).ngroups)
    print("Prediction stints:", prediction.groupby(GROUPS).ngroups)

    record(
        "Calibration dataset not empty",
        not calibration.empty,
        len(calibration),
    )
    record(
        "Prediction dataset not empty",
        not prediction.empty,
        len(prediction),
    )

    # 2. Calibration rules
    print("\n2. CALIBRATION VALIDATION")
    print("-" * 90)

    calibration_counts = calibration.groupby(GROUPS).size()

    print("Calibration laps per stint:")
    print(calibration_counts.value_counts().sort_index())

    exactly_seven = bool((calibration_counts == 7).all())

    record(
        "Exactly seven calibration laps per usable stint",
        exactly_seven,
        f"Stints checked: {len(calibration_counts)}",
    )

    event_free = (
        pd.to_numeric(
            calibration["event_overlap_fraction"],
            errors="coerce",
        ).fillna(0) == 0
    )

    record(
        "All calibration laps event-free",
        bool(event_free.all()),
        f"Event-exposed calibration laps: {(~event_free).sum()}",
    )

    # 3. Prediction target arithmetic
    print("\n3. TARGET VALIDATION")
    print("-" * 90)

    actual_delta = (
        pd.to_numeric(prediction["lap_duration"], errors="coerce")
        - pd.to_numeric(
            prediction["baseline_lap_time"],
            errors="coerce",
        )
    )

    stored_delta = pd.to_numeric(
        prediction["lap_time_delta"],
        errors="coerce",
    )

    difference = (actual_delta - stored_delta).abs()
    max_difference = difference.max()

    print("Maximum target calculation difference:", max_difference)

    record(
        "Target equals lap duration minus baseline",
        bool(difference.le(1e-8).all()),
        f"Maximum difference: {max_difference}",
    )

    # 4. Prediction event exposure retained
    print("\n4. EVENT EXPOSURE VALIDATION")
    print("-" * 90)

    exposure_counts = prediction["event_exposure"].value_counts(
        dropna=False
    )

    print(exposure_counts)

    exposed = (
        pd.to_numeric(
            prediction["event_overlap_fraction"],
            errors="coerce",
        ).fillna(0) > 0
    )

    record(
        "Event-exposed prediction laps retained",
        bool(exposed.any()),
        f"Event-exposed predictions: {exposed.sum()}",
    )

    # 5. Missing values
    print("\n5. REQUIRED FIELD VALIDATION")
    print("-" * 90)

    required = [
        "race_name",
        "driver_number",
        "stint_number",
        "compound",
        "lap_number",
        "lap_duration",
        "baseline_lap_time",
        "lap_time_delta",
        "tyre_age",
        "stint_lap_number",
    ]

    missing_summary = prediction[required].isna().sum()

    print(missing_summary.to_string())

    no_missing = bool(missing_summary.sum() == 0)

    record(
        "No missing required prediction fields",
        no_missing,
        f"Missing values: {missing_summary.sum()}",
    )

    # 6. Feature leakage review
    print("\n6. FEATURE LEAKAGE REVIEW")
    print("-" * 90)

    forbidden = [
        "lap_duration",
        "baseline_lap_time",
        "lap_time_delta",
        "race_name",
        "driver_number",
        "stint_number",
        "duration_sector_1",
        "duration_sector_2",
        "duration_sector_3",
    ]

    approved_features = [
        "tyre_age",
        "tyre_age_squared",
        "lap_number",
        "stint_lap_number",
        "compound",
    ]

    print("Approved model features:", approved_features)
    print("Forbidden direct predictors:", forbidden)

    record(
        "Approved feature list excludes forbidden predictors",
        not set(approved_features).intersection(forbidden),
        approved_features,
    )

    # 7. Duplicate prediction records
    duplicate_count = prediction.duplicated(
        GROUPS + ["lap_number"]
    ).sum()

    print("\n7. DUPLICATE VALIDATION")
    print("-" * 90)
    print("Duplicate prediction keys:", duplicate_count)

    record(
        "No duplicate driver-stint-lap prediction records",
        duplicate_count == 0,
        duplicate_count,
    )

    # Save report
    report = pd.DataFrame(checks)
    report.to_csv(OUTPUT_FILE, index=False)

    print("\n" + "=" * 90)
    print("VALIDATION RESULTS")
    print("=" * 90)

    print(report.to_string(index=False))

    failures = report[report["status"] == "FAIL"]

    print("\nPassed:", (report["status"] == "PASS").sum())
    print("Failed:", len(failures))
    print("Report saved:", OUTPUT_FILE)

    if not failures.empty:
        print("\nWARNING: Resolve failed checks before finalizing the dataset.")
    else:
        print("\nAll validation checks passed.")


if __name__ == "__main__":
    main()
