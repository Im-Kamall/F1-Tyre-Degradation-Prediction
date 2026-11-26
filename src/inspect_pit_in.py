
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

df = pd.read_csv(
    ROOT / "data" / "processed" / "bahrain_2024_merged.csv"
)

print("=" * 70)
print("PIT-IN LAP INVESTIGATION")
print("=" * 70)

# Identify drivers with a subsequent stint
stints = (
    df[["driver_number", "stint_number", "lap_start", "lap_end"]]
    .drop_duplicates()
    .sort_values(["driver_number", "stint_number"])
)

pit_in_records = []

for driver, driver_stints in stints.groupby("driver_number"):

    driver_stints = driver_stints.sort_values("stint_number")
    records = driver_stints.to_dict("records")

    for i in range(len(records) - 1):

        current = records[i]
        next_stint = records[i + 1]

        # Current stint ends immediately before the next stint
        if next_stint["lap_start"] == current["lap_end"] + 1:

            pit_lap = df[
                (df["driver_number"] == driver)
                & (df["lap_number"] == current["lap_end"])
            ]

            if not pit_lap.empty:

                row = pit_lap.iloc[0]

                pit_in_records.append({
                    "driver_number": driver,
                    "lap_number": current["lap_end"],
                    "lap_duration": row["lap_duration"],
                    "compound": row["compound"],
                    "stint_number": current["stint_number"],
                    "is_pit_out_lap": row["is_pit_out_lap"],
                })

pit_in_df = pd.DataFrame(pit_in_records)

print("\nDetected stint-transition laps:")
print("Count:", len(pit_in_df))

if not pit_in_df.empty:
    print(pit_in_df.to_string(index=False))

print("\nSlow pit-in laps above 110 seconds:")

if not pit_in_df.empty:
    print(
        pit_in_df[
            pit_in_df["lap_duration"] > 110
        ].to_string(index=False)
    )

print("\n" + "=" * 70)
print("PIT-IN INVESTIGATION COMPLETED")
print("=" * 70)
