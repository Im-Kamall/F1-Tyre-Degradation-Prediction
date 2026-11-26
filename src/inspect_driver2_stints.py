
from pathlib import Path

import json
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

FEATURES_FILE = ROOT / "data" / "processed" / "bahrain_2024_features.csv"
MERGED_FILE = ROOT / "data" / "processed" / "bahrain_2024_merged.csv"
STINTS_FILE = ROOT / "data" / "raw" / "bahrain_2024_stints.json"


def main():

    print("=" * 85)
    print("DRIVER 2 - STINT BASELINE INVESTIGATION")
    print("=" * 85)

    features = pd.read_csv(FEATURES_FILE)
    merged = pd.read_csv(MERGED_FILE)

    with open(STINTS_FILE, "r", encoding="utf-8") as file:
        stints = pd.DataFrame(json.load(file))

    driver_features = features[
        features["driver_number"] == 2
    ].copy()

    driver_merged = merged[
        merged["driver_number"] == 2
    ].copy()

    driver_stints = stints[
        stints["driver_number"] == 2
    ].sort_values("stint_number")

    print("\n1. ORIGINAL STINT METADATA")

    print(
        driver_stints[
            [
                "driver_number",
                "stint_number",
                "lap_start",
                "lap_end",
                "compound",
                "tyre_age_at_start",
            ]
        ].to_string(index=False)
    )

    for stint_number in sorted(
        driver_features["stint_number"].unique()
    ):

        group = driver_features[
            driver_features["stint_number"] == stint_number
        ].sort_values("lap_number")

        original = driver_merged[
            driver_merged["stint_number"] == stint_number
        ].sort_values("lap_number")

        print("\n" + "=" * 85)
        print(f"DRIVER 2 - STINT {stint_number}")
        print("=" * 85)

        print("\n2. CLEANED / FEATURE DATA")

        columns = [
            "lap_number",
            "stint_lap_number",
            "compound",
            "tyre_age",
            "lap_duration",
            "stint_baseline_lap_time",
            "lap_time_delta",
        ]

        print(
            group[columns].to_string(
                index=False,
                float_format=lambda value: f"{value:.3f}",
            )
        )

        print("\n3. ORIGINAL MERGED LAP RECORDS")

        original_columns = [
            "lap_number",
            "lap_duration",
            "is_pit_out_lap",
            "compound",
            "tyre_age",
            "stint_number",
        ]

        print(
            original[original_columns].to_string(
                index=False,
                float_format=lambda value: f"{value:.3f}",
            )
        )

        print("\n4. BASELINE CHECK")

        print(
            "Baseline:",
            round(group["stint_baseline_lap_time"].iloc[0], 3),
        )

        print(
            "First three available lap times:",
            group["lap_duration"].head(3).round(3).tolist(),
        )

        print(
            "Median of first three:",
            round(group["lap_duration"].head(3).median(), 3),
        )

    print("\n" + "=" * 85)
    print("DRIVER 2 INVESTIGATION COMPLETED")
    print("=" * 85)


if __name__ == "__main__":
    main()
