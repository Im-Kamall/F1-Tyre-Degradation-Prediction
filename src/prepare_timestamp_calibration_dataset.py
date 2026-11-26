from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

LAPS_FILE = ROOT / "data" / "processed" / "2024_multi_race_flagged.csv"
EVENT_FILE = ROOT / "reports" / "event_timestamp_overlap_audit.csv"

OUTPUT_FILE = ROOT / "data" / "processed" / "2024_multi_race_timestamp_calibration.csv"
REPORT_FILE = ROOT / "reports" / "timestamp_calibration_summary.csv"

CALIBRATION_LAPS = 7


def to_bool(series):
    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "yes"])
    )


def main():

    print("=" * 100)
    print("TIMESTAMP-BASED CALIBRATION DATASET")
    print("=" * 100)

    laps = pd.read_csv(LAPS_FILE)
    event_audit = pd.read_csv(EVENT_FILE)

    # ------------------------------------------------------------------
    # 1. Parse and validate columns
    # ------------------------------------------------------------------

    laps["date_start"] = pd.to_datetime(
        laps["date_start"],
        utc=True,
        errors="coerce"
    )

    laps["lap_duration"] = pd.to_numeric(
        laps["lap_duration"],
        errors="coerce"
    )

    event_audit["date_start"] = pd.to_datetime(
        event_audit["date_start"],
        utc=True,
        errors="coerce"
    )

    event_audit["event_overlap_fraction"] = pd.to_numeric(
        event_audit["event_overlap_fraction"],
        errors="coerce"
    ).fillna(0)

    event_audit["event_overlap_seconds"] = pd.to_numeric(
        event_audit["event_overlap_seconds"],
        errors="coerce"
    ).fillna(0)

    merge_keys = [
        "race_name",
        "driver_number",
        "lap_number",
    ]

    # ------------------------------------------------------------------
    # 2. Validate event audit keys
    # ------------------------------------------------------------------

    duplicate_audit_keys = event_audit.duplicated(
        subset=merge_keys,
        keep=False
    )

    if duplicate_audit_keys.any():

        print("\nDuplicate event audit keys detected:")
        print(
            event_audit.loc[
                duplicate_audit_keys,
                merge_keys
            ].to_string(index=False)
        )

        raise ValueError(
            "Event audit contains duplicate merge keys."
        )

    # ------------------------------------------------------------------
    # 3. Merge event overlap data
    # ------------------------------------------------------------------

    laps = laps.merge(
        event_audit[
            merge_keys
            + [
                "event_overlap_seconds",
                "event_overlap_fraction",
                "event_types",
                "event_exposure",
            ]
        ],
        on=merge_keys,
        how="left",
        validate="many_to_one"
    )

    laps["event_overlap_seconds"] = (
        laps["event_overlap_seconds"]
        .fillna(0)
    )

    laps["event_overlap_fraction"] = (
        laps["event_overlap_fraction"]
        .fillna(0)
    )

    laps["event_types"] = (
        laps["event_types"]
        .fillna("")
    )

    laps["event_exposure"] = (
        laps["event_exposure"]
        .fillna("NO_EVENT")
    )

    # ------------------------------------------------------------------
    # 4. Identify eligible laps
    # ------------------------------------------------------------------

    excluded = to_bool(
        laps["exclude_from_model"]
    )

    valid = to_bool(
        laps["has_valid_lap_time"]
    )

    laps["eligible_for_calibration"] = (
        (~excluded)
        & valid
        & laps["lap_duration"].notna()
        & laps["date_start"].notna()
    )

    eligible = laps[
        laps["eligible_for_calibration"]
    ].copy()

    eligible = eligible.sort_values(
        [
            "race_name",
            "driver_number",
            "stint_number",
            "date_start",
            "lap_number",
        ]
    ).reset_index(drop=True)

    # ------------------------------------------------------------------
    # 5. Group stints
    # ------------------------------------------------------------------

    group_keys = [
        "meeting_key",
        "session_key",
        "race_name",
        "driver_number",
        "stint_number",
        "compound",
    ]

    prediction_records = []
    calibration_records = []
    stint_reports = []

    total_stints = eligible.groupby(
        group_keys,
        dropna=False
    ).ngroups

    processed_stints = 0
    usable_stints = 0

    for group_values, stint in eligible.groupby(
        group_keys,
        dropna=False,
        sort=False
    ):

        processed_stints += 1

        stint = stint.sort_values(
            ["date_start", "lap_number"]
        ).reset_index(drop=True)

        # Strictly event-free calibration laps:
        # no timestamp overlap of any amount.
        clean_calibration_candidates = stint[
            stint["event_overlap_fraction"] == 0
        ]

        if len(clean_calibration_candidates) < CALIBRATION_LAPS:

            stint_reports.append(
                {
                    "race_name": group_values[2],
                    "driver_number": group_values[3],
                    "stint_number": group_values[4],
                    "compound": group_values[5],
                    "eligible_laps": len(stint),
                    "clean_candidate_laps": len(
                        clean_calibration_candidates
                    ),
                    "calibration_laps_used": 0,
                    "prediction_laps": 0,
                    "status": "INSUFFICIENT_CLEAN_CALIBRATION",
                }
            )

            continue

        # First 7 event-free laps chronologically.
        calibration = clean_calibration_candidates.head(
            CALIBRATION_LAPS
        ).copy()

        calibration_indices = calibration.index.tolist()

        seventh_clean_index = calibration_indices[-1]

        # All eligible laps after the seventh clean calibration lap
        # remain in prediction dataset, including event-exposed laps.
        prediction = stint.iloc[
            seventh_clean_index + 1:
        ].copy()

        if prediction.empty:

            stint_reports.append(
                {
                    "race_name": group_values[2],
                    "driver_number": group_values[3],
                    "stint_number": group_values[4],
                    "compound": group_values[5],
                    "eligible_laps": len(stint),
                    "clean_candidate_laps": len(
                        clean_calibration_candidates
                    ),
                    "calibration_laps_used": CALIBRATION_LAPS,
                    "prediction_laps": 0,
                    "status": "NO_POST_CALIBRATION_LAPS",
                }
            )

            continue

        baseline = calibration[
            "lap_duration"
        ].median()

        if pd.isna(baseline) or baseline <= 0:

            stint_reports.append(
                {
                    "race_name": group_values[2],
                    "driver_number": group_values[3],
                    "stint_number": group_values[4],
                    "compound": group_values[5],
                    "eligible_laps": len(stint),
                    "clean_candidate_laps": len(
                        clean_calibration_candidates
                    ),
                    "calibration_laps_used": CALIBRATION_LAPS,
                    "prediction_laps": 0,
                    "status": "INVALID_BASELINE",
                }
            )

            continue

        usable_stints += 1

        # ------------------------------------------------------------------
        # 6. Save calibration observations
        # ------------------------------------------------------------------

        calibration["baseline_lap_time"] = baseline
        calibration["calibration_laps_used"] = CALIBRATION_LAPS

        calibration_records.append(
            calibration
        )

        # ------------------------------------------------------------------
        # 7. Prepare prediction dataset
        # ------------------------------------------------------------------

        prediction["baseline_lap_time"] = baseline

        prediction["lap_time_delta"] = (
            prediction["lap_duration"] - baseline
        )

        prediction["calibration_laps_used"] = (
            CALIBRATION_LAPS
        )

        prediction["stint_lap_number"] = (
            prediction["tyre_age"] + 1
        )

        prediction["tyre_age_squared"] = (
            prediction["tyre_age"] ** 2
        )

        prediction_records.append(
            prediction
        )

        stint_reports.append(
            {
                "race_name": group_values[2],
                "driver_number": group_values[3],
                "stint_number": group_values[4],
                "compound": group_values[5],
                "eligible_laps": len(stint),
                "clean_candidate_laps": len(
                    clean_calibration_candidates
                ),
                "calibration_laps_used": CALIBRATION_LAPS,
                "prediction_laps": len(prediction),
                "baseline_lap_time": baseline,
                "status": "SUCCESS",
            }
        )

    # ------------------------------------------------------------------
    # 8. Combine outputs
    # ------------------------------------------------------------------

    if not prediction_records:

        raise ValueError(
            "No usable prediction stints found."
        )

    modeling = pd.concat(
        prediction_records,
        ignore_index=True
    )

    calibration_df = pd.concat(
        calibration_records,
        ignore_index=True
    )

    stint_report = pd.DataFrame(
        stint_reports
    )

    modeling = modeling.sort_values(
        [
            "race_name",
            "driver_number",
            "stint_number",
            "date_start",
        ]
    ).reset_index(drop=True)

    # ------------------------------------------------------------------
    # 9. Save files
    # ------------------------------------------------------------------

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    modeling.to_csv(
        OUTPUT_FILE,
        index=False
    )

    stint_report.to_csv(
        REPORT_FILE,
        index=False
    )

    calibration_df.to_csv(
        ROOT / "reports" / "timestamp_calibration_laps.csv",
        index=False
    )

    # ------------------------------------------------------------------
    # 10. Results
    # ------------------------------------------------------------------

    print("\nDATASET SUMMARY")
    print("-" * 100)

    print(f"Original records: {len(laps)}")
    print(f"Eligible laps: {len(eligible)}")
    print(f"Total eligible stints: {total_stints}")
    print(f"Usable calibrated stints: {usable_stints}")
    print(f"Prediction records: {len(modeling)}")
    print(f"Calibration records: {len(calibration_df)}")

    print("\nEVENT EXPOSURE IN PREDICTION DATA")
    print("-" * 100)

    print(
        modeling["event_exposure"]
        .value_counts()
        .to_string()
    )

    print("\nEVENT-EXPOSED PREDICTION RECORDS")
    print("-" * 100)

    event_records = modeling[
        modeling["event_overlap_fraction"] > 0
    ]

    print(
        f"Records with event exposure: {len(event_records)}"
    )

    print(
        f"Records with >=50% exposure: "
        f"{(modeling['event_overlap_fraction'] >= 0.50).sum()}"
    )

    print(
        f"Records with 100% exposure: "
        f"{(modeling['event_overlap_fraction'] >= 1.0).sum()}"
    )

    print("\nRACE-WISE PREDICTION RECORDS")
    print("-" * 100)

    print(
        modeling.groupby("race_name")
        .agg(
            prediction_records=("lap_number", "count"),
            drivers=("driver_number", "nunique"),
            stints=("stint_number", "nunique"),
            mean_delta=("lap_time_delta", "mean"),
            median_delta=("lap_time_delta", "median"),
        )
        .to_string()
    )

    print("\nSTINT STATUS")
    print("-" * 100)

    print(
        stint_report["status"]
        .value_counts()
        .to_string()
    )

    print("\nTARGET DISTRIBUTION")
    print("-" * 100)

    print(
        modeling["lap_time_delta"]
        .describe()
        .to_string()
    )

    print("\nOUTPUT FILES")
    print("-" * 100)

    print(OUTPUT_FILE)
    print(REPORT_FILE)
    print(
        ROOT / "reports" / "timestamp_calibration_laps.csv"
    )

    print("\nTimestamp-based calibration dataset completed.")


if __name__ == "__main__":
    main()