
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

LAPS_FILE = ROOT / "data" / "raw" / "2024_multi_race_laps.csv"
STINTS_FILE = ROOT / "data" / "raw" / "2024_multi_race_stints.csv"


def main():

    print("=" * 90)
    print("2024 MULTI-RACE RAW DATA INTEGRITY AUDIT")
    print("=" * 90)

    laps = pd.read_csv(LAPS_FILE)
    stints = pd.read_csv(STINTS_FILE)

    print("\nDATASET SHAPES")
    print("-" * 80)

    print("Laps:", laps.shape)
    print("Stints:", stints.shape)

    print("\nLAP COLUMNS")
    print("-" * 80)

    print(laps.columns.tolist())

    print("\nSTINT COLUMNS")
    print("-" * 80)

    print(stints.columns.tolist())

    print("\nRACE DISTRIBUTION - LAPS")
    print("-" * 80)

    print(
        laps.groupby("race_name")
        .size()
        .to_string()
    )

    print("\nRACE DISTRIBUTION - STINTS")
    print("-" * 80)

    print(
        stints.groupby("race_name")
        .size()
        .to_string()
    )

    print("\nDRIVERS PER RACE")
    print("-" * 80)

    print(
        laps.groupby("race_name")["driver_number"]
        .nunique()
        .to_string()
    )

    print("\nLAP NUMBER RANGE PER RACE")
    print("-" * 80)

    lap_range = laps.groupby("race_name")["lap_number"].agg(
        ["min", "max", "count"]
    )

    print(lap_range.to_string())

    print("\nCOMPOUNDS PER RACE")
    print("-" * 80)

    print(
        stints.groupby(["race_name", "compound"])
        .size()
        .to_string()
    )

    print("\nMISSING VALUES - LAPS")
    print("-" * 80)

    print(
        laps.isna()
        .sum()
        .sort_values(ascending=False)
        .to_string()
    )

    print("\nMISSING VALUES - STINTS")
    print("-" * 80)

    print(
        stints.isna()
        .sum()
        .sort_values(ascending=False)
        .to_string()
    )

    print("\nDUPLICATE DRIVER-LAP MAPPINGS")
    print("-" * 80)

    duplicates = laps.duplicated(
        subset=["race_name", "driver_number", "lap_number"],
        keep=False,
    )

    print("Duplicate rows:", int(duplicates.sum()))

    if duplicates.any():

        print(
            laps.loc[duplicates]
            .sort_values(
                ["race_name", "driver_number", "lap_number"]
            )
            .to_string(index=False)
        )

    print("\nDUPLICATE STINT IDENTIFIERS")
    print("-" * 80)

    duplicate_stints = stints.duplicated(
        subset=["race_name", "driver_number", "stint_number"],
        keep=False,
    )

    print("Duplicate stint rows:", int(duplicate_stints.sum()))

    if duplicate_stints.any():

        print(
            stints.loc[duplicate_stints]
            .sort_values(
                ["race_name", "driver_number", "stint_number"]
            )
            .to_string(index=False)
        )

    print("\nSTINT BOUNDARY CHECK")
    print("-" * 80)

    invalid_stints = stints[
        (stints["lap_start"] > stints["lap_end"])
        | (stints["lap_start"] < 1)
    ]

    print("Invalid stint boundaries:", len(invalid_stints))

    if not invalid_stints.empty:

        print(invalid_stints.to_string(index=False))

    print("\nSESSION KEY CONSISTENCY")
    print("-" * 80)

    lap_sessions = (
        laps.groupby("race_name")["session_key"]
        .nunique()
    )

    stint_sessions = (
        stints.groupby("race_name")["session_key"]
        .nunique()
    )

    print("Lap session counts:")
    print(lap_sessions.to_string())

    print("\nStint session counts:")
    print(stint_sessions.to_string())

    print("\nAUDIT COMPLETED")


if __name__ == "__main__":
    main()
