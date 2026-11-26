
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

LAPS_FILE = ROOT / "data" / "raw" / "2024_multi_race_laps.csv"
STINTS_FILE = ROOT / "data" / "raw" / "2024_multi_race_stints.csv"

OUTPUT_FILE = ROOT / "data" / "processed" / "2024_multi_race_merged.csv"


def main():

    print("=" * 90)
    print("2024 MULTI-RACE LAP AND STINT DATA MERGING")
    print("=" * 90)

    laps = pd.read_csv(LAPS_FILE)
    stints = pd.read_csv(STINTS_FILE)

    print("\nRaw lap records:", len(laps))
    print("Raw stint records:", len(stints))

    merged_records = []

    for race_name in sorted(laps["race_name"].unique()):

        print("\n" + "=" * 80)
        print("Race:", race_name)
        print("=" * 80)

        race_laps = laps[
            laps["race_name"] == race_name
        ].copy()

        race_stints = stints[
            stints["race_name"] == race_name
        ].copy()

        race_mapping_count = 0

        for _, stint in race_stints.iterrows():

            driver_laps = race_laps[
                race_laps["driver_number"]
                == stint["driver_number"]
            ]

            matching_laps = driver_laps[
                (driver_laps["lap_number"] >= stint["lap_start"])
                & (driver_laps["lap_number"] <= stint["lap_end"])
            ]

            for _, lap in matching_laps.iterrows():

                record = lap.to_dict()

                record["stint_number"] = stint["stint_number"]
                record["compound"] = stint["compound"]
                record["lap_start"] = stint["lap_start"]
                record["lap_end"] = stint["lap_end"]
                record["tyre_age_at_start"] = stint["tyre_age_at_start"]

                record["tyre_age"] = (
                    stint["tyre_age_at_start"]
                    + lap["lap_number"]
                    - stint["lap_start"]
                )

                merged_records.append(record)

                race_mapping_count += 1

        print("Race lap records:", len(race_laps))
        print("Race stint records:", len(race_stints))
        print("Mapped lap records:", race_mapping_count)

    merged = pd.DataFrame(merged_records)

    if merged.empty:
        raise ValueError("Merged dataset is empty.")

    key_columns = [
        "race_name",
        "driver_number",
        "lap_number",
    ]

    duplicate_mappings = merged.duplicated(
        subset=key_columns,
        keep=False,
    )

    print("\n" + "=" * 90)
    print("MERGING VALIDATION")
    print("=" * 90)

    print("Merged records:", len(merged))

    print(
        "Duplicate mappings:",
        int(duplicate_mappings.sum()),
    )

    if duplicate_mappings.any():

        print("\nDuplicate mapped records:")

        print(
            merged.loc[duplicate_mappings]
            .sort_values(key_columns)
            .to_string(index=False)
        )

    original_keys = laps[key_columns].drop_duplicates()

    mapped_keys = merged[key_columns].drop_duplicates()

    unmatched_laps = original_keys.merge(
        mapped_keys,
        on=key_columns,
        how="left",
        indicator=True,
    )

    unmatched_laps = unmatched_laps[
        unmatched_laps["_merge"] == "left_only"
    ]

    print(
        "Unmatched raw lap records:",
        len(unmatched_laps),
    )

    if not unmatched_laps.empty:

        print("\nUnmatched laps:")

        print(
            unmatched_laps[key_columns]
            .sort_values(key_columns)
            .to_string(index=False)
        )

    missing_lap_times = merged["lap_duration"].isna().sum()

    print(
        "Missing lap durations in merged dataset:",
        int(missing_lap_times),
    )

    print("\nRACE DISTRIBUTION")

    print(
        merged.groupby("race_name")
        .size()
        .to_string()
    )

    print("\nCOMPOUND DISTRIBUTION")

    print(
        merged.groupby(["race_name", "compound"])
        .size()
        .to_string()
    )

    print("\nDRIVER COUNT")

    print(
        merged.groupby("race_name")["driver_number"]
        .nunique()
        .to_string()
    )

    print("\nTYRE AGE SUMMARY")

    print(
        merged["tyre_age"]
        .describe()
        .to_string()
    )

    merged = merged.sort_values(
        ["race_name", "driver_number", "lap_number"]
    ).reset_index(drop=True)

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    merged.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print("\nSaved merged dataset:")
    print(OUTPUT_FILE)

    print("\n" + "=" * 90)
    print("MULTI-RACE DATASET MERGING COMPLETED")
    print("=" * 90)


if __name__ == "__main__":
    main()
