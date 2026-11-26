
from pathlib import Path
import json

import pandas as pd
import requests


ROOT = Path(__file__).resolve().parents[1]

LAPS_FILE = ROOT / "data" / "raw" / "bahrain_2024_laps.json"
RACE_CONTROL_FILE = ROOT / "data" / "raw" / "bahrain_2024_race_control.json"
WEATHER_FILE = ROOT / "data" / "raw" / "bahrain_2024_weather.json"

SESSION_KEY = 9472
DRIVER_NUMBER = 2

TARGET_LAPS = [13, 14, 15, 54]


def fetch_weather():

    url = "https://api.openf1.org/v1/weather"

    print("\nDownloading weather data...")

    response = requests.get(
        url,
        params={"session_key": SESSION_KEY},
        timeout=30,
    )

    response.raise_for_status()

    records = response.json()

    with open(WEATHER_FILE, "w", encoding="utf-8") as file:
        json.dump(records, file, indent=2)

    print("Weather records:", len(records))

    return pd.DataFrame(records)


def show_context(title, data, driver_laps):

    print("\n" + "=" * 85)
    print(title)
    print("=" * 85)

    if data.empty or "date" not in data.columns:
        print("No usable records available.")
        return

    data = data.copy()

    data["date"] = pd.to_datetime(
        data["date"],
        utc=True,
        errors="coerce",
    )

    for _, lap in driver_laps.iterrows():

        lap_start = lap["date_start"]
        lap_end = lap_start + pd.Timedelta(
            seconds=float(lap["lap_duration"])
        )

        relevant = data[
            (data["date"] >= lap_start - pd.Timedelta(seconds=30))
            & (data["date"] <= lap_end + pd.Timedelta(seconds=30))
        ].copy()

        print(
            f"\nDriver {DRIVER_NUMBER} | Lap {lap['lap_number']}"
            f" | Lap time: {lap['lap_duration']:.3f} sec"
        )

        print("Time window:", lap_start, "to", lap_end)

        # Race-control events are session-wide.
        # Show their race lap number as additional context.
        if "lap_number" in relevant.columns:
            columns = [
                column for column in [
                    "date",
                    "lap_number",
                    "category",
                    "flag",
                    "scope",
                    "sector",
                    "message",
                ]
                if column in relevant.columns
            ]
        else:
            columns = list(relevant.columns)

        if relevant.empty:
            print("No records found in this time window.")
        else:
            print(
                relevant[columns].to_string(
                    index=False,
                    max_cols=20,
                )
            )


def main():

    print("=" * 85)
    print("BAHRAIN 2024 - RACE CONDITIONS INVESTIGATION")
    print("=" * 85)

    with open(LAPS_FILE, "r", encoding="utf-8") as file:
        laps = pd.DataFrame(json.load(file))

    with open(RACE_CONTROL_FILE, "r", encoding="utf-8") as file:
        race_control = pd.DataFrame(json.load(file))

    driver_laps = laps[
        (laps["driver_number"] == DRIVER_NUMBER)
        & (laps["lap_number"].isin(TARGET_LAPS))
    ].copy()

    driver_laps["date_start"] = pd.to_datetime(
        driver_laps["date_start"],
        utc=True,
        errors="coerce",
    )

    driver_laps = driver_laps.sort_values("lap_number")

    print("\nTarget laps:")
    print(
        driver_laps[
            ["lap_number", "date_start", "lap_duration"]
        ].to_string(index=False)
    )

    show_context(
        "RACE CONTROL EVENTS",
        race_control,
        driver_laps,
    )

    try:
        weather = fetch_weather()

        show_context(
            "WEATHER CONDITIONS",
            weather,
            driver_laps,
        )

    except requests.RequestException as error:
        print("\nWeather endpoint unavailable:", error)
        print("Race-control investigation is still available.")

    print("\n" + "=" * 85)
    print("RACE CONDITIONS INVESTIGATION COMPLETED")
    print("=" * 85)


if __name__ == "__main__":
    main()
