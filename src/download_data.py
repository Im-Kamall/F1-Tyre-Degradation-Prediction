
import json
from pathlib import Path

import pandas as pd
import requests


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

SESSION_KEY = 9472
MEETING_KEY = 1229

BASE_URL = "https://api.openf1.org/v1"

ENDPOINTS = {
    "laps": f"{BASE_URL}/laps",
    "stints": f"{BASE_URL}/stints",
}


# ============================================================
# DOWNLOAD FUNCTION
# ============================================================

def download_endpoint(name: str, url: str) -> pd.DataFrame:

    print(f"\nDownloading {name} data...")

    response = requests.get(
        url,
        params={"session_key": SESSION_KEY},
        timeout=60,
    )

    response.raise_for_status()

    records = response.json()

    if not records:
        raise ValueError(f"No records returned for {name}")

    # Preserve original API response
    json_path = RAW_DATA_DIR / f"bahrain_2024_{name}.json"

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(records, file, indent=4)

    # Create convenient CSV copy
    dataframe = pd.DataFrame(records)

    csv_path = RAW_DATA_DIR / f"bahrain_2024_{name}.csv"
    dataframe.to_csv(csv_path, index=False)

    print(f"Records downloaded: {len(dataframe)}")
    print(f"JSON saved: {json_path}")
    print(f"CSV saved: {csv_path}")

    return dataframe


# ============================================================
# MAIN PIPELINE
# ============================================================

def main():

    print("=" * 65)
    print("F1 TYRE DEGRADATION PREDICTION")
    print("BAHRAIN GRAND PRIX 2024 - RACE DATA DOWNLOAD")
    print("=" * 65)

    laps = download_endpoint("laps", ENDPOINTS["laps"])
    stints = download_endpoint("stints", ENDPOINTS["stints"])

    # Basic validation
    required_lap_columns = {
        "driver_number",
        "lap_number",
        "lap_duration",
        "is_pit_out_lap",
    }

    required_stint_columns = {
        "driver_number",
        "stint_number",
        "compound",
        "lap_start",
        "lap_end",
        "tyre_age_at_start",
    }

    missing_lap_columns = required_lap_columns - set(laps.columns)
    missing_stint_columns = required_stint_columns - set(stints.columns)

    if missing_lap_columns:
        raise ValueError(
            f"Missing lap columns: {missing_lap_columns}"
        )

    if missing_stint_columns:
        raise ValueError(
            f"Missing stint columns: {missing_stint_columns}"
        )

    print("\n" + "=" * 65)
    print("DATA VALIDATION SUMMARY")
    print("=" * 65)

    print(f"Session key: {SESSION_KEY}")
    print(f"Meeting key: {MEETING_KEY}")
    print(f"Lap records: {len(laps)}")
    print(f"Stint records: {len(stints)}")

    print(
        "Unique lap-data drivers:",
        laps["driver_number"].nunique(),
    )

    print(
        "Unique stint-data drivers:",
        stints["driver_number"].nunique(),
    )

    print(
        "Lap range:",
        f"{laps['lap_number'].min()} - {laps['lap_number'].max()}",
    )

    print("\nTyre compound distribution:")
    print(stints["compound"].value_counts().to_string())

    print("\n" + "=" * 65)
    print("RAW DATA DOWNLOAD COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
