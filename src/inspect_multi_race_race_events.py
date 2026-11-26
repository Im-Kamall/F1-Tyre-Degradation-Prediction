
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

FLAGGED_FILE = ROOT / "data" / "processed" / "2024_multi_race_flagged.csv"
MODELING_FILE = ROOT / "data" / "processed" / "2024_multi_race_modeling.csv"


def show_records(df, race, first_lap, last_lap, title):
    subset = df[
        (df["race_name"] == race)
        & df["lap_number"].between(first_lap, last_lap)
    ].copy()

    print(f"\n{title}")
    print("-" * 110)

    preferred = [
        "race_name",
        "driver_number",
        "lap_number",
        "date_start",
        "lap_duration",
        "sector_1_duration",
        "sector_2_duration",
        "sector_3_duration",
        "compound",
        "stint_number",
        "lap_start",
        "lap_end",
        "tyre_age",
        "is_pit_out_lap",
        "is_pit_in_lap",
        "exclude_from_model",
    ]

    columns = [column for column in preferred if column in subset.columns]

    if subset.empty:
        print("No records found.")
        return

    print(
        subset[columns]
        .sort_values(["lap_number", "driver_number"])
        .to_string(index=False)
    )


def main():
    flagged = pd.read_csv(FLAGGED_FILE)
    modeling = pd.read_csv(MODELING_FILE)

    print("=" * 110)
    print("MULTI-RACE RACE EVENT AND BASELINE INVESTIGATION")
    print("=" * 110)

    print("\nAVAILABLE SOURCE COLUMNS")
    print("-" * 110)
    print(flagged.columns.tolist())

    show_records(
        flagged,
        "Saudi Arabia",
        7,
        11,
        "SAUDI ARABIAN GP: ALL DRIVERS, LAPS 7–11",
    )

    show_records(
        flagged,
        "Miami",
        27,
        33,
        "MIAMI GP: ALL DRIVERS, LAPS 27–33",
    )

    show_records(
        flagged,
        "Australia",
        55,
        58,
        "AUSTRALIAN GP: ALL DRIVERS, LAPS 55–58",
    )

    print("\nMIAMI DRIVER 63 — FULL STINT 2")
    print("-" * 110)

    driver_stint = modeling[
        (modeling["race_name"] == "Miami")
        & (modeling["driver_number"] == 63)
        & (modeling["stint_number"] == 2)
    ].copy()

    if driver_stint.empty:
        print("No matching modelling records found.")
    else:
        columns = [
            column for column in [
                "lap_number",
                "lap_duration",
                "tyre_age",
                "stint_lap_number",
                "stint_baseline_lap_time",
                "lap_time_delta",
                "compound",
                "lap_start",
                "lap_end",
            ]
            if column in driver_stint.columns
        ]

        print(driver_stint[columns].to_string(index=False))

        print("\nSTINT SUMMARY")
        print("-" * 110)
        print(
            driver_stint[
                ["lap_duration", "lap_time_delta", "tyre_age"]
            ].describe().round(3).to_string()
        )

    print("\n" + "=" * 110)
    print("RACE EVENT INVESTIGATION COMPLETED")
    print("=" * 110)


if __name__ == "__main__":
    main()
