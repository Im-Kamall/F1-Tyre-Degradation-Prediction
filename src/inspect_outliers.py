
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

file_path = ROOT / "data" / "processed" / "bahrain_2024_merged.csv"

df = pd.read_csv(file_path)

print("=" * 75)
print("INVESTIGATION OF UNUSUALLY SLOW LAPS")
print("=" * 75)

slow_laps = df[df["lap_duration"] > 110].copy()

columns = [
    "driver_number",
    "lap_number",
    "lap_duration",
    "duration_sector_1",
    "duration_sector_2",
    "duration_sector_3",
    "compound",
    "stint_number",
    "tyre_age",
    "is_pit_out_lap",
]

print(f"\nLaps above 110 seconds: {len(slow_laps)}")

print("\nSlow laps:")
print(
    slow_laps[columns]
    .sort_values("lap_duration", ascending=False)
    .to_string(index=False)
)

print("\n" + "=" * 75)
print("SLOW NON-PIT-OUT LAPS")
print("=" * 75)

non_pit_slow = slow_laps[
    slow_laps["is_pit_out_lap"] == False
]

print(f"Count: {len(non_pit_slow)}")

print(
    non_pit_slow[columns]
    .sort_values("lap_duration", ascending=False)
    .to_string(index=False)
)

print("\n" + "=" * 75)
print("INVESTIGATION COMPLETED")
print("=" * 75)
