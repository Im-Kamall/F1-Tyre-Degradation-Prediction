
import requests
import pandas as pd

SESSIONS = {
    "Australia": 9488,
    "Bahrain": 9472,
    "Japan": 9496,
    "Miami": 9507,
    "Saudi Arabia": 9480,
}

AREAS = {
    "Australia": (54, 59),
    "Miami": (27, 34),
    "Saudi Arabia": (8, 11),
}

BASE_URL = "https://api.openf1.org/v1/race_control"


def fetch_messages(race_name, session_key):
    print(f"\nFetching race-control messages: {race_name}")

    response = requests.get(
        BASE_URL,
        params={"session_key": session_key},
        timeout=30,
    )

    response.raise_for_status()
    messages = response.json()

    if not messages:
        print("No race-control messages returned.")
        return

    df = pd.DataFrame(messages)

    print(f"Total messages retrieved: {len(df)}")

    if race_name in AREAS and "lap_number" in df.columns:
        first_lap, last_lap = AREAS[race_name]

        df["lap_number"] = pd.to_numeric(
            df["lap_number"], errors="coerce"
        )

        df = df[
            df["lap_number"].between(first_lap, last_lap)
            | df["lap_number"].isna()
        ]

    preferred = [
        "date",
        "lap_number",
        "category",
        "flag",
        "scope",
        "sector",
        "message",
        "driver_number",
    ]

    columns = [c for c in preferred if c in df.columns]

    if df.empty:
        print("No messages in the selected lap range.")
    else:
        print(
            df[columns]
            .sort_values("date")
            .to_string(index=False)
        )


def main():
    print("=" * 90)
    print("OPENF1 RACE-CONTROL INVESTIGATION")
    print("=" * 90)

    for race_name, session_key in SESSIONS.items():
        try:
            fetch_messages(race_name, session_key)
        except Exception as error:
            print(f"ERROR for {race_name}: {error}")

    print("\n" + "=" * 90)
    print("INVESTIGATION COMPLETED")
    print("=" * 90)


if __name__ == "__main__":
    main()
