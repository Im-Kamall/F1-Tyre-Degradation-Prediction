
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

LAPS_FILE = (
    ROOT / "data" / "processed"
    / "2024_multi_race_flagged.csv"
)

CONTROL_FILE = (
    ROOT / "data" / "raw"
    / "2024_multi_race_race_control.csv"
)

CHECKS = {
    "Australia": (55, 58),
    "Miami": (21, 23),
    "Saudi Arabia": (47, 49),
}


def main():
    laps = pd.read_csv(LAPS_FILE)
    control = pd.read_csv(CONTROL_FILE)

    laps["date_start"] = pd.to_datetime(
        laps["date_start"],
        utc=True,
        errors="coerce",
    )

    control["date"] = pd.to_datetime(
        control["date"],
        utc=True,
        errors="coerce",
    )

    for race, (first_lap, last_lap) in CHECKS.items():
        print("\n" + "=" * 100)
        print(f"{race.upper()} — LAP TIMING")
        print("=" * 100)

        race_laps = laps[
            (laps["race_name"] == race)
            & laps["lap_number"].between(first_lap, last_lap)
        ].copy()

        race_laps = race_laps.sort_values(
            ["lap_number", "date_start"]
        )

        print(
            race_laps[
                [
                    "driver_number",
                    "lap_number",
                    "date_start",
                    "lap_duration",
                    "is_pit_out_lap",
                    "is_pit_in_lap",
                    "exclude_from_model",
                ]
            ].to_string(
                index=False,
                max_rows=150,
            )
        )

        print("\n" + "-" * 100)
        print(f"{race.upper()} — RACE-CONTROL MESSAGES")
        print("-" * 100)

        messages = control[
            (control["race_name"] == race)
            & control["lap_number"].between(
                first_lap - 2,
                last_lap + 2,
            )
        ].copy()

        messages = messages.sort_values(
            ["date", "lap_number"]
        )

        print(
            messages[
                [
                    "date",
                    "lap_number",
                    "category",
                    "flag",
                    "scope",
                    "driver_number",
                    "message",
                ]
            ].to_string(
                index=False,
                max_rows=150,
            )
        )


if __name__ == "__main__":
    main()
