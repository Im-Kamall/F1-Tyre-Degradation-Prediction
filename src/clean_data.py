
from pathlib import Path
import pandas as pd


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT / "data" / "processed" / "bahrain_2024_merged.csv"

OUTPUT_FILE = ROOT / "data" / "processed" / "bahrain_2024_cleaned.csv"


# ============================================================
# LOAD DATA
# ============================================================

def main():

    print("=" * 70)
    print("F1 TYRE DEGRADATION - DATA CLEANING")
    print("=" * 70)

    df = pd.read_csv(INPUT_FILE)

    original_count = len(df)

    # ========================================================
    # IDENTIFY PIT-IN / STINT-TRANSITION LAPS
    # ========================================================

    stint_data = (
        df[
            ["driver_number", "stint_number", "lap_start", "lap_end"]
        ]
        .drop_duplicates()
        .sort_values(["driver_number", "stint_number"])
    )

    transition_laps = set()

    for driver, group in stint_data.groupby("driver_number"):

        records = group.sort_values("stint_number").to_dict("records")

        for i in range(len(records) - 1):

            current = records[i]
            following = records[i + 1]

            if following["lap_start"] == current["lap_end"] + 1:

                transition_laps.add(
                    (driver, current["lap_end"])
                )

    # ========================================================
    # CREATE CLEANING FLAGS
    # ========================================================

    df["is_pit_in_lap"] = [
        (driver, lap) in transition_laps
        for driver, lap in zip(
            df["driver_number"],
            df["lap_number"],
        )
    ]

    df["is_opening_lap"] = df["lap_number"] == 1

    df["is_valid_lap_time"] = (
        df["lap_duration"].notna()
        & (df["lap_duration"] > 0)
    )

    df["exclude_from_model"] = (
        df["is_pit_out_lap"]
        | df["is_pit_in_lap"]
        | df["is_opening_lap"]
        | ~df["is_valid_lap_time"]
    )

    # ========================================================
    # FILTER MODELLING DATA
    # ========================================================

    cleaned = df[
        ~df["exclude_from_model"]
    ].copy()

    # ========================================================
    # VALIDATION
    # ========================================================

    print("\nCLEANING SUMMARY")

    print(f"Original records: {original_count}")
    print(f"Pit-out laps: {df['is_pit_out_lap'].sum()}")
    print(f"Pit-in / transition laps: {df['is_pit_in_lap'].sum()}")
    print(f"Opening laps: {df['is_opening_lap'].sum()}")
    print(
        "Invalid lap times:",
        (~df["is_valid_lap_time"]).sum(),
    )

    print(f"\nCleaned records: {len(cleaned)}")
    print(f"Excluded records: {original_count - len(cleaned)}")

    print("\nRemaining compound distribution:")
    print(cleaned["compound"].value_counts().to_string())

    print("\nRemaining drivers:", cleaned["driver_number"].nunique())

    print("\nTyre age summary:")
    print(cleaned["tyre_age"].describe().to_string())

    # ========================================================
    # SAVE DATASET
    # ========================================================

    cleaned.to_csv(OUTPUT_FILE, index=False)

    print("\n" + "=" * 70)
    print("CLEANED DATASET SAVED")
    print("=" * 70)

    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()
