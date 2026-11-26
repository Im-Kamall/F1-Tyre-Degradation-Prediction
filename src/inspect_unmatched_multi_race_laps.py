
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

LAPS_FILE = ROOT / "data" / "raw" / "2024_multi_race_laps.csv"
STINTS_FILE = ROOT / "data" / "raw" / "2024_multi_race_stints.csv"
MERGED_FILE = ROOT / "data" / "processed" / "2024_multi_race_merged.csv"


UNMATCHED_LAPS = [
    ("Australia", 1, 4),
    ("Australia", 44, 16),
    ("Australia", 63, 57),
    ("Japan", 24, 13),
    ("Miami", 2, 28),
    ("Miami", 4, 58),
    ("Saudi Arabia", 10, 2),
    ("Saudi Arabia", 18, 6),
]


def main():

    laps = pd.read_csv(LAPS_FILE)
    stints = pd.read_csv(STINTS_FILE)
    merged = pd.read_csv(MERGED_FILE)

    print("=" * 90)
    print("UNMATCHED MULTI-RACE LAP INVESTIGATION")
    print("=" * 90)

    for race, driver, lap_number in UNMATCHED_LAPS:

        print("\n" + "=" * 80)
        print(f"RACE: {race} | DRIVER: {driver} | LAP: {lap_number}")
        print("=" * 80)

        lap_record = laps[
            (laps["race_name"] == race)
            & (laps["driver_number"] == driver)
            & (laps["lap_number"] == lap_number)
        ]

        print("\nRAW LAP RECORD")

        if lap_record.empty:
            print("Lap record not found.")
        else:
            print(lap_record.to_string(index=False))

        driver_stints = stints[
            (stints["race_name"] == race)
            & (stints["driver_number"] == driver)
        ].sort_values("stint_number")

        print("\nALL STINTS FOR THIS DRIVER")

        if driver_stints.empty:
            print("No stints found.")
        else:
            print(
                driver_stints[
                    [
                        "stint_number",
                        "lap_start",
                        "lap_end",
                        "compound",
                        "tyre_age_at_start",
                    ]
                ].to_string(index=False)
            )

        containing = driver_stints[
            (driver_stints["lap_start"] <= lap_number)
            & (driver_stints["lap_end"] >= lap_number)
        ]

        print("\nSTINTS CONTAINING THIS LAP:", len(containing))

        if not containing.empty:
            print(containing.to_string(index=False))

        previous = driver_stints[
            driver_stints["lap_end"] < lap_number
        ]

        following = driver_stints[
            driver_stints["lap_start"] > lap_number
        ]

        if not previous.empty:
            print("\nPREVIOUS STINT")
            print(previous.iloc[-1].to_string())

        if not following.empty:
            print("\nNEXT STINT")
            print(following.iloc[0].to_string())

    print("\n" + "=" * 90)
    print("MISSING LAP-DURATION RECORDS IN MERGED DATASET")
    print("=" * 90)

    missing_duration = merged[
        merged["lap_duration"].isna()
    ]

    columns = [
        "race_name",
        "driver_number",
        "lap_number",
        "stint_number",
        "compound",
        "tyre_age",
        "is_pit_out_lap",
        "lap_duration",
    ]

    print(
        missing_duration[columns]
        .sort_values(["race_name", "driver_number", "lap_number"])
        .to_string(index=False)
    )

    print("\n" + "=" * 90)
    print("INVESTIGATION COMPLETED")
    print("=" * 90)


if __name__ == "__main__":
    main()
