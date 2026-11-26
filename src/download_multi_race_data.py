
from pathlib import Path
import json
import requests
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"

API = "https://api.openf1.org/v1"

RACES = [
    {
        "name": "Bahrain",
        "location": "Sakhir",
        "session_key": 9472,
    },
    {
        "name": "Saudi Arabia",
        "location": "Jeddah",
        "session_key": 9480,
    },
    {
        "name": "Australia",
        "location": "Melbourne",
        "session_key": 9488,
    },
    {
        "name": "Japan",
        "location": "Suzuka",
        "session_key": 9496,
    },
    {
        "name": "Miami",
        "location": "Miami",
        "session_key": 9507,
    },
]

ENDPOINTS = ["laps", "stints"]


def download_endpoint(endpoint, session_key):

    url = f"{API}/{endpoint}"

    response = requests.get(
        url,
        params={"session_key": session_key},
        timeout=60,
    )

    response.raise_for_status()

    return response.json()


def main():

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    all_laps = []
    all_stints = []

    failures = []

    print("=" * 90)
    print("2024 F1 MULTI-RACE DATA DOWNLOAD")
    print("=" * 90)

    for race in RACES:

        name = race["name"]
        location = race["location"]
        session_key = race["session_key"]

        slug = name.lower().replace(" ", "_")

        print(f"\n{'=' * 80}")
        print(f"Race: {name}")
        print(f"Location: {location}")
        print(f"Session key: {session_key}")
        print("=" * 80)

        race_records = {}

        for endpoint in ENDPOINTS:

            print(f"\nDownloading {endpoint}...")

            try:

                records = download_endpoint(
                    endpoint,
                    session_key,
                )

                for record in records:

                    record["race_name"] = name
                    record["location"] = location

                race_records[endpoint] = records

                json_path = (
                    RAW_DIR
                    / f"2024_{slug}_{endpoint}_multi.json"
                )

                csv_path = (
                    RAW_DIR
                    / f"2024_{slug}_{endpoint}_multi.csv"
                )

                with open(
                    json_path,
                    "w",
                    encoding="utf-8",
                ) as file:

                    json.dump(
                        records,
                        file,
                        indent=2,
                    )

                pd.DataFrame(records).to_csv(
                    csv_path,
                    index=False,
                )

                print("Records:", len(records))
                print("JSON:", json_path.name)
                print("CSV:", csv_path.name)

            except Exception as error:

                print(
                    f"ERROR downloading {endpoint} "
                    f"for {name}: {error}"
                )

                failures.append(
                    {
                        "race": name,
                        "endpoint": endpoint,
                        "error": str(error),
                    }
                )

                race_records[endpoint] = None

        if race_records.get("laps") is not None:

            all_laps.extend(
                race_records["laps"]
            )

        if race_records.get("stints") is not None:

            all_stints.extend(
                race_records["stints"]
            )

    print("\n" + "=" * 90)
    print("SAVING COMBINED DATA")
    print("=" * 90)

    combined_laps = pd.DataFrame(all_laps)
    combined_stints = pd.DataFrame(all_stints)

    combined_laps_path = (
        RAW_DIR / "2024_multi_race_laps.csv"
    )

    combined_stints_path = (
        RAW_DIR / "2024_multi_race_stints.csv"
    )

    combined_laps.to_csv(
        combined_laps_path,
        index=False,
    )

    combined_stints.to_csv(
        combined_stints_path,
        index=False,
    )

    print("\nCombined lap records:", len(combined_laps))
    print("Combined stint records:", len(combined_stints))

    if not combined_laps.empty:

        print("\nLap records by race:")

        print(
            combined_laps.groupby("race_name")
            .size()
            .to_string()
        )

    if not combined_stints.empty:

        print("\nStint records by race:")

        print(
            combined_stints.groupby("race_name")
            .size()
            .to_string()
        )

    print("\nCombined files:")
    print(combined_laps_path)
    print(combined_stints_path)

    if failures:

        failures_path = (
            ROOT / "reports" / "multi_race_download_failures.csv"
        )

        pd.DataFrame(failures).to_csv(
            failures_path,
            index=False,
        )

        print("\nDownload failures:", len(failures))
        print("Failure report:", failures_path)

    else:

        print("\nAll downloads completed successfully.")

    print("\nMULTI-RACE DOWNLOAD COMPLETED")


if __name__ == "__main__":
    main()
