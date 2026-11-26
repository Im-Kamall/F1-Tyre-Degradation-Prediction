
from pathlib import Path

import pandas as pd
import requests


ROOT = Path(__file__).resolve().parents[1]

OUTPUT_FILE = (
    ROOT
    / "data"
    / "raw"
    / "2024_multi_race_race_control.csv"
)

SESSIONS = {
    "Australia": 9488,
    "Bahrain": 9472,
    "Japan": 9496,
    "Miami": 9507,
    "Saudi Arabia": 9480,
}


def fetch_race_control(race_name, session_key):
    print(f"Fetching {race_name}...")

    response = requests.get(
        "https://api.openf1.org/v1/race_control",
        params={"session_key": session_key},
        timeout=30,
    )

    response.raise_for_status()

    records = response.json()

    for record in records:
        record["race_name"] = race_name
        record["session_key"] = session_key

    print(f"  Messages: {len(records)}")

    return records


def main():
    all_records = []

    for race_name, session_key in SESSIONS.items():
        try:
            records = fetch_race_control(
                race_name,
                session_key,
            )

            all_records.extend(records)

        except requests.RequestException as error:
            print(f"  ERROR: {error}")

    if not all_records:
        raise RuntimeError(
            "No race-control messages were retrieved."
        )

    df = pd.DataFrame(all_records)

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce",
        utc=True,
    )

    df = df.sort_values(
        ["race_name", "date"]
    ).reset_index(drop=True)

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print("\n" + "=" * 80)
    print("RACE-CONTROL DATA SAVED")
    print("=" * 80)

    print(f"Output: {OUTPUT_FILE}")
    print(f"Total messages: {len(df)}")

    print("\nMessages by race:")
    print(
        df.groupby("race_name")
        .size()
        .to_string()
    )

    print("\nEvent categories:")
    print(
        df["category"]
        .value_counts(dropna=False)
        .to_string()
    )

    print("\nVerified Safety Car / VSC messages:")
    print(
        df[
            df["category"].isin(
                ["SafetyCar", "VirtualSafetyCar"]
            )
        ][
            [
                "race_name",
                "date",
                "lap_number",
                "category",
                "message",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
