
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT / "data" / "processed"
    / "2024_multi_race_flagged.csv"
)

OUTPUT_FILE = (
    ROOT / "data" / "processed"
    / "2024_multi_race_normal_calibration.csv"
)

BASELINE_FILE = (
    ROOT / "reports"
    / "multi_race_normal_calibration_baselines.csv"
)

CALIBRATION_LAPS = 7

EVENT_WINDOWS = {
    "Australia": [
        (17, 18, "VSC"),
        (58, 58, "VSC"),
    ],
    "Miami": [
        (23, 23, "VSC"),
        (28, 32, "SAFETY_CAR"),
    ],
    "Saudi Arabia": [
        (7, 9, "SAFETY_CAR"),
    ],
}


def get_event_type(race_name, lap_number):
    for start, end, event_type in EVENT_WINDOWS.get(
        race_name, []
    ):
        if start <= lap_number <= end:
            return event_type

    return None


def main():
    df = pd.read_csv(INPUT_FILE)

    df["event_type"] = df.apply(
        lambda row: get_event_type(
            row["race_name"],
            int(row["lap_number"]),
        ),
        axis=1,
    )

    df["is_neutralised_lap"] = df["event_type"].notna()

    eligible = df[
        ~df["exclude_from_model"].astype(bool)
    ].copy()

    group_columns = [
        "race_name",
        "driver_number",
        "stint_number",
    ]

    prediction_frames = []
    baseline_records = []

    insufficient_stints = 0
    total_calibration_rows = 0
    total_event_rows_before_calibration = 0

    for group_key, group in eligible.groupby(
        group_columns,
        sort=True,
    ):
        group = group.sort_values("lap_number").copy()

        normal_laps = group[
            ~group["is_neutralised_lap"]
        ].copy()

        if len(normal_laps) < CALIBRATION_LAPS:
            insufficient_stints += 1
            continue

        calibration = normal_laps.head(
            CALIBRATION_LAPS
        )

        last_calibration_lap = calibration[
            "lap_number"
        ].max()

        baseline = calibration[
            "lap_duration"
        ].median()

        # Only predict after the seventh normal
        # calibration observation has occurred.
        predictions = group[
            group["lap_number"] > last_calibration_lap
        ].copy()

        if predictions.empty:
            continue

        predictions["baseline_lap_time"] = baseline

        predictions["lap_time_delta"] = (
            predictions["lap_duration"] - baseline
        )

        predictions["calibration_laps_used"] = (
            CALIBRATION_LAPS
        )

        predictions["stint_lap_number"] = (
            predictions["lap_number"]
            - group["lap_number"].min()
            + 1
        )

        predictions["tyre_age_squared"] = (
            predictions["tyre_age"] ** 2
        )

        prediction_frames.append(predictions)

        event_before_calibration = group[
            (group["lap_number"] <= last_calibration_lap)
            & group["is_neutralised_lap"]
        ]

        total_calibration_rows += len(calibration)

        total_event_rows_before_calibration += len(
            event_before_calibration
        )

        baseline_records.append({
            "race_name": group_key[0],
            "driver_number": group_key[1],
            "stint_number": group_key[2],
            "calibration_laps": ",".join(
                calibration["lap_number"]
                .astype(int)
                .astype(str)
            ),
            "last_calibration_lap": int(
                last_calibration_lap
            ),
            "baseline_lap_time": baseline,
            "normal_calibration_count": len(calibration),
            "event_laps_before_calibration": ",".join(
                event_before_calibration["lap_number"]
                .astype(int)
                .astype(str)
            ),
            "event_observations_before_calibration": len(
                event_before_calibration
            ),
            "prediction_records": len(predictions),
        })

    if not prediction_frames:
        raise RuntimeError(
            "No prediction records were generated."
        )

    modeling = pd.concat(
        prediction_frames,
        ignore_index=True,
    )

    baselines = pd.DataFrame(baseline_records)

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    BASELINE_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    modeling.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    baselines.to_csv(
        BASELINE_FILE,
        index=False,
    )

    print("=" * 85)
    print("NORMAL-CONDITION CALIBRATION DATASET")
    print("=" * 85)

    print(f"Original eligible laps: {len(eligible)}")
    print(f"Usable calibrated stints: {len(baselines)}")
    print(f"Insufficient normal calibration stints: {insufficient_stints}")
    print(f"Calibration observations: {total_calibration_rows}")
    print(
        "Event observations before calibration completed:",
        total_event_rows_before_calibration,
    )
    print(f"Future prediction records: {len(modeling)}")

    print("\nPrediction records by race:")
    print(
        modeling.groupby("race_name")
        .size()
        .to_string()
    )

    print("\nPrediction records by compound:")
    print(
        modeling.groupby("compound")
        .size()
        .to_string()
    )

    print("\nEvent-affected prediction records:")
    print(
        modeling[
            modeling["is_neutralised_lap"]
        ].groupby(
            ["race_name", "event_type"]
        ).size().to_string()
    )

    print("\nTarget distribution:")
    print(
        modeling["lap_time_delta"].describe().to_string()
    )

    print("\nMiami driver 63 — stint 2:")
    target = modeling[
        (modeling["race_name"] == "Miami")
        & (modeling["driver_number"] == 63)
        & (modeling["stint_number"] == 2)
    ]

    if target.empty:
        print("No prediction records found.")
    else:
        print(
            target[
                [
                    "lap_number",
                    "lap_duration",
                    "baseline_lap_time",
                    "lap_time_delta",
                    "event_type",
                ]
            ].head(10).to_string(index=False)
        )

    print("\nSaved files:")
    print(OUTPUT_FILE)
    print(BASELINE_FILE)

    print("\nAUDIT COMPLETED")


if __name__ == "__main__":
    main()
