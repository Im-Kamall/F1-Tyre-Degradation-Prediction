
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = ROOT / "data" / "processed" / "bahrain_2024_features.csv"

AFFECTED_STINTS = [
    (24, 3),
    (77, 1),
    (77, 2),
    (11, 2),
    (81, 1),
]

COLUMNS = [
    "driver_number",
    "stint_number",
    "lap_number",
    "stint_lap_number",
    "compound",
    "tyre_age",
    "lap_duration",
    "stint_baseline_lap_time",
    "lap_time_delta",
]


def main():

    df = pd.read_csv(DATA_FILE)

    print("=" * 80)
    print("INVESTIGATION OF LARGEST MODEL PREDICTION ERRORS")
    print("=" * 80)

    for driver, stint in AFFECTED_STINTS:

        subset = df[
            (df["driver_number"] == driver)
            & (df["stint_number"] == stint)
        ].sort_values("lap_number")

        print(f"\nDRIVER {driver} | STINT {stint}")
        print("-" * 80)

        if subset.empty:
            print("No records found.")
            continue

        print(
            subset[COLUMNS].to_string(
                index=False,
                float_format=lambda value: f"{value:.3f}",
            )
        )

        print("\nStint summary:")
        print(f"Available laps: {len(subset)}")
        print(
            "Mean lap time:",
            round(subset["lap_duration"].mean(), 3),
        )
        print(
            "Minimum lap time:",
            round(subset["lap_duration"].min(), 3),
        )
        print(
            "Maximum lap time:",
            round(subset["lap_duration"].max(), 3),
        )


if __name__ == "__main__":
    main()
