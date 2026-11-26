
from pathlib import Path

import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOAD RAW DATA
# ============================================================

def load_data():

    laps_path = RAW_DIR / "bahrain_2024_laps.json"
    stints_path = RAW_DIR / "bahrain_2024_stints.json"

    if not laps_path.exists() or not stints_path.exists():
        raise FileNotFoundError(
            "Raw lap or stint JSON file is missing. "
            "Run src/download_data.py first."
        )

    laps = pd.read_json(laps_path)
    stints = pd.read_json(stints_path)

    return laps, stints


# ============================================================
# MERGE LAP AND STINT DATA
# ============================================================

def merge_laps_and_stints(laps, stints):

    merged_parts = []

    for _, stint in stints.iterrows():

        driver_laps = laps[
            (laps["driver_number"] == stint["driver_number"])
            & (laps["lap_number"] >= stint["lap_start"])
            & (laps["lap_number"] <= stint["lap_end"])
        ].copy()

        if driver_laps.empty:
            continue

        driver_laps["stint_number"] = stint["stint_number"]
        driver_laps["compound"] = stint["compound"]
        driver_laps["lap_start"] = stint["lap_start"]
        driver_laps["lap_end"] = stint["lap_end"]

        driver_laps["tyre_age_at_start"] = (
            stint["tyre_age_at_start"]
        )

        driver_laps["tyre_age"] = (
            stint["tyre_age_at_start"]
            + driver_laps["lap_number"]
            - stint["lap_start"]
        )

        merged_parts.append(driver_laps)

    if not merged_parts:
        raise ValueError("No laps matched the tyre-stint records.")

    merged = pd.concat(merged_parts, ignore_index=True)

    merged = merged.sort_values(
        ["driver_number", "lap_number"]
    ).reset_index(drop=True)

    return merged


# ============================================================
# VALIDATE AND SAVE
# ============================================================

def main():

    print("=" * 65)
    print("F1 TYRE DEGRADATION - DATA PREPARATION")
    print("=" * 65)

    laps, stints = load_data()

    print(f"\nRaw lap records: {len(laps)}")
    print(f"Raw stint records: {len(stints)}")

    merged = merge_laps_and_stints(laps, stints)

    duplicate_laps = merged.duplicated(
        subset=["driver_number", "lap_number"]
    ).sum()

    unmatched_laps = len(laps) - merged[
        ["driver_number", "lap_number"]
    ].drop_duplicates().shape[0]

    print("\n" + "=" * 65)
    print("MERGE VALIDATION")
    print("=" * 65)

    print(f"Merged records: {len(merged)}")
    print(f"Unique drivers: {merged['driver_number'].nunique()}")
    print(f"Unique compounds: {merged['compound'].nunique()}")
    print(f"Duplicate driver-lap mappings: {duplicate_laps}")
    print(f"Unmatched raw lap records: {unmatched_laps}")

    print("\nCompound distribution:")
    print(merged["compound"].value_counts().to_string())

    print("\nTyre age summary:")
    print(merged["tyre_age"].describe().to_string())

    if duplicate_laps > 0:
        raise ValueError(
            "Duplicate driver-lap mappings detected. "
            "Inspect overlapping stint intervals before proceeding."
        )

    if (merged["tyre_age"] < 0).any():
        raise ValueError("Negative tyre ages detected.")

    output_path = (
        PROCESSED_DIR / "bahrain_2024_merged.csv"
    )

    merged.to_csv(output_path, index=False)

    print("\n" + "=" * 65)
    print("MERGED DATASET SAVED")
    print("=" * 65)

    print(output_path)

    print("\nFirst five merged records:")
    print(
        merged[
            [
                "driver_number",
                "lap_number",
                "lap_duration",
                "compound",
                "stint_number",
                "tyre_age",
            ]
        ].head().to_string(index=False)
    )


if __name__ == "__main__":
    main()
