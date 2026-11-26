
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT
    / "data"
    / "processed"
    / "2024_multi_race_flagged.csv"
)

# Conservative event windows based on the retrieved
# OpenF1 race-control messages.
#
# Deployment lap through ending / "in this lap" inclusive.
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

    required_columns = [
        "race_name",
        "driver_number",
        "stint_number",
        "lap_number",
        "lap_duration",
        "exclude_from_model",
    ]

    missing = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    df["event_type"] = df.apply(
        lambda row: get_event_type(
            row["race_name"],
            int(row["lap_number"]),
        ),
        axis=1,
    )

    df["is_neutralised_lap"] = (
        df["event_type"].notna()
    )

    eligible = df[
        ~df["exclude_from_model"].astype(bool)
    ].copy()

    print("=" * 90)
    print("RACE NEUTRALISATION LAP AUDIT")
    print("=" * 90)

    print("\nEvent windows:")
    for race, windows in EVENT_WINDOWS.items():
        for start, end, event_type in windows:
            print(
                f"{race:15} laps {start:2}-{end:2} "
                f"{event_type}"
            )

    print("\n" + "=" * 90)
    print("ELIGIBLE RECORDS IN EVENT WINDOWS")
    print("=" * 90)

    event_rows = eligible[
        eligible["is_neutralised_lap"]
    ].copy()

    if event_rows.empty:
        print("No eligible records found in event windows.")
    else:
        event_summary = (
            event_rows.groupby(
                ["race_name", "lap_number", "event_type"]
            )
            .agg(
                drivers=("driver_number", "nunique"),
                records=("lap_duration", "count"),
                median_lap_time=("lap_duration", "median"),
                minimum_lap_time=("lap_duration", "min"),
                maximum_lap_time=("lap_duration", "max"),
            )
            .reset_index()
            .sort_values(["race_name", "lap_number"])
        )

        print(
            event_summary.to_string(
                index=False,
                float_format=lambda value: f"{value:.3f}",
            )
        )

    print("\n" + "=" * 90)
    print("CALIBRATION CONTAMINATION CHECK")
    print("=" * 90)

    affected_stints = []

    group_columns = [
        "race_name",
        "driver_number",
        "stint_number",
    ]

    for group_key, group in eligible.groupby(
        group_columns,
        sort=True,
    ):
        group = group.sort_values("lap_number")

        calibration = group.head(7)

        if len(calibration) < 7:
            continue

        contaminated = calibration[
            calibration["is_neutralised_lap"]
        ]

        if contaminated.empty:
            continue

        baseline = calibration["lap_duration"].median()

        affected_stints.append({
            "race_name": group_key[0],
            "driver_number": group_key[1],
            "stint_number": group_key[2],
            "calibration_laps": ",".join(
                calibration["lap_number"].astype(int).astype(str)
            ),
            "event_laps": ",".join(
                contaminated["lap_number"].astype(int).astype(str)
            ),
            "event_types": ",".join(
                contaminated["event_type"].astype(str)
            ),
            "event_count": len(contaminated),
            "baseline": baseline,
        })

    if affected_stints:
        affected_df = pd.DataFrame(affected_stints)

        print(
            affected_df.to_string(
                index=False,
                float_format=lambda value: f"{value:.3f}",
            )
        )

        print(
            f"\nAffected calibration stints: "
            f"{len(affected_df)}"
        )

        print(
            f"Total event-affected calibration observations: "
            f"{affected_df['event_count'].sum()}"
        )

    else:
        print(
            "No calibration stints contain laps "
            "from the defined event windows."
        )

    print("\n" + "=" * 90)
    print("MIAMI DRIVER 63 — STINT 2 DETAIL")
    print("=" * 90)

    target = eligible[
        (eligible["race_name"] == "Miami")
        & (eligible["driver_number"] == 63)
        & (eligible["stint_number"] == 2)
    ].sort_values("lap_number")

    if target.empty:
        print("Target stint not found.")
    else:
        calibration = target.head(7).copy()

        print(
            calibration[
                [
                    "lap_number",
                    "lap_duration",
                    "event_type",
                    "is_neutralised_lap",
                ]
            ].to_string(
                index=False,
                float_format=lambda value: f"{value:.3f}",
            )
        )

        print(
            "\nOriginal seven-lap baseline:",
            round(
                calibration["lap_duration"].median(),
                3,
            ),
        )

    print("\n" + "=" * 90)
    print("AUDIT COMPLETED")
    print("=" * 90)


if __name__ == "__main__":
    main()
