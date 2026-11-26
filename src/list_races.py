
from pathlib import Path

import requests
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

TARGET_RACES = [
    "Bahrain Grand Prix",
    "Saudi Arabian Grand Prix",
    "Australian Grand Prix",
    "Japanese Grand Prix",
    "Miami Grand Prix",
]

API = "https://api.openf1.org/v1"

def main():

    print("Fetching 2024 race meetings from OpenF1...")

    response = requests.get(
        f"{API}/meetings",
        params={"year": 2024},
        timeout=30,
    )
    response.raise_for_status()

    meetings = response.json()

    selected = [
        meeting
        for meeting in meetings
        if meeting.get("meeting_name") in TARGET_RACES
    ]

    if not selected:
        print("No target meetings found.")
        return

    race_data = []

    for meeting in selected:

        meeting_key = meeting["meeting_key"]

        print(f"\nChecking {meeting['meeting_name']}...")

        session_response = requests.get(
            f"{API}/sessions",
            params={"meeting_key": meeting_key},
            timeout=30,
        )

        session_response.raise_for_status()

        sessions = session_response.json()

        race_sessions = [
            session
            for session in sessions
            if session.get("session_type") == "Race"
        ]

        for session in race_sessions:

            race_data.append(
                {
                    "meeting_name": meeting["meeting_name"],
                    "location": meeting.get("location"),
                    "meeting_key": meeting_key,
                    "session_key": session["session_key"],
                    "session_name": session["session_name"],
                    "session_type": session["session_type"],
                    "date_start": session.get("date_start"),
                }
            )

    df = pd.DataFrame(race_data)

    if df.empty:
        print("No race sessions found.")
        return

    df = df.sort_values("date_start")

    output = ROOT / "reports" / "selected_race_sessions.csv"

    output.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(output, index=False)

    print("\n" + "=" * 80)
    print("VERIFIED RACE SESSION DETAILS")
    print("=" * 80)

    print(df.to_string(index=False))

    print("\nSaved:", output)


if __name__ == "__main__":
    main()
