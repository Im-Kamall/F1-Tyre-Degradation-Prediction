
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    ROOT / "data" / "processed"
    / "2024_multi_race_normal_calibration.csv"
)

MESSAGES_FILE = (
    ROOT / "data" / "raw"
    / "2024_multi_race_race_control.csv"
)

KEYS = [
    "race_name",
    "driver_number",
    "stint_number",
    "lap_number",
]


def main():
    data = pd.read_csv(DATA_FILE)
    messages = pd.read_csv(MESSAGES_FILE)

    # Find extreme prediction targets not currently event-flagged.
    unflagged = data[
        (data["lap_time_delta"].abs() > 5)
        & (~data["is_neutralised_lap"].astype(bool))
    ].copy()

    print("=" * 90)
    print("UNFLAGGED EXTREME LAP INVESTIGATION")
    print("=" * 90)

    print("Unflagged extreme records:", len(unflagged))
    print(
        "Unique race/driver/stint/lap combinations:",
        len(unflagged.drop_duplicates(KEYS)),
    )

    if unflagged.empty:
        print("No unflagged extreme laps found.")
        return

    print("\n" + "=" * 90)
    print("UNFLAGGED EXTREME LAP DETAILS")
    print("=" * 90)

    columns = [
        "race_name",
        "driver_number",
        "stint_number",
        "lap_number",
        "compound",
        "tyre_age",
        "lap_duration",
        "baseline_lap_time",
        "lap_time_delta",
        "event_type",
    ]

    print(
        unflagged[columns]
        .sort_values(
            ["race_name", "lap_number", "driver_number"]
        )
        .to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}",
        )
    )

    # Summarise affected race laps.
    print("\n" + "=" * 90)
    print("EXTREME RECORDS GROUPED BY RACE AND LAP")
    print("=" * 90)

    lap_summary = unflagged.groupby(
        ["race_name", "lap_number"]
    ).agg(
        affected_drivers=("driver_number", "nunique"),
        records=("lap_time_delta", "size"),
        median_delta=("lap_time_delta", "median"),
        maximum_delta=("lap_time_delta", "max"),
        minimum_delta=("lap_time_delta", "min"),
        median_lap_time=("lap_duration", "median"),
    ).reset_index()

    print(
        lap_summary.sort_values(
            ["race_name", "lap_number"]
        ).to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}",
        )
    )

    # Inspect race-control message schema before matching.
    print("\n" + "=" * 90)
    print("RACE-CONTROL FILE SCHEMA")
    print("=" * 90)

    print(messages.columns.tolist())

    required = {"race_name", "lap_number"}

    if not required.issubset(messages.columns):
        print(
            "\nCould not automatically match race-control messages. "
            "Please inspect the column names above."
        )
        return

    # Find race-control messages within two laps of each extreme lap.
    print("\n" + "=" * 90)
    print("RACE-CONTROL MESSAGES NEAR UNFLAGGED EXTREME LAPS")
    print("=" * 90)

    message_laps = (
        lap_summary[["race_name", "lap_number"]]
        .drop_duplicates()
    )

    relevant = []

    for row in message_laps.itertuples(index=False):
        race = row.race_name
        lap = row.lap_number

        nearby = messages[
            (messages["race_name"] == race)
            & (
                messages["lap_number"].between(
                    lap - 2,
                    lap + 2,
                )
            )
        ]

        if not nearby.empty:
            relevant.append(nearby)

    if relevant:
        nearby_messages = (
            pd.concat(relevant)
            .drop_duplicates()
            .sort_values(
                ["race_name", "lap_number"]
            )
        )

        print(
            nearby_messages.to_string(index=False)
        )
    else:
        print("No nearby race-control messages found.")

    print("\nUNFLAGGED EXTREME LAP AUDIT COMPLETED")


if __name__ == "__main__":
    main()
