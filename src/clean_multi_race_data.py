
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT / "data" / "processed" / "2024_multi_race_merged.csv"
)

OUTPUT_FILE = (
    ROOT / "data" / "processed" / "2024_multi_race_flagged.csv"
)


def main():

    print("=" * 90)
    print("2024 MULTI-RACE DATA CLEANING AND EXCLUSION AUDIT")
    print("=" * 90)

    df = pd.read_csv(INPUT_FILE)

    original_count = len(df)

    print("\nOriginal merged records:", original_count)

    # --------------------------------------------------
    # 1. Identify inferred pit-in / stint-transition laps
    # --------------------------------------------------

    df["is_pit_in_lap"] = False

    stint_groups = df[
        [
            "race_name",
            "driver_number",
            "stint_number",
            "lap_start",
            "lap_end",
        ]
    ].drop_duplicates()

    for (race, driver), group in stint_groups.groupby(
        ["race_name", "driver_number"]
    ):

        group = group.sort_values("stint_number")

        stint_records = group.to_dict("records")

        for index in range(len(stint_records) - 1):

            current_stint = stint_records[index]
            next_stint = stint_records[index + 1]

            if next_stint["lap_start"] == current_stint["lap_end"] + 1:

                pit_in_lap = current_stint["lap_end"]

                mask = (
                    (df["race_name"] == race)
                    & (df["driver_number"] == driver)
                    & (df["lap_number"] == pit_in_lap)
                    & (df["stint_number"] == current_stint["stint_number"])
                )

                df.loc[mask, "is_pit_in_lap"] = True

    # --------------------------------------------------
    # 2. Identify opening laps
    # --------------------------------------------------

    df["is_opening_lap"] = df["lap_number"] == 1

    # --------------------------------------------------
    # 3. Identify invalid lap durations
    # --------------------------------------------------

    df["is_valid_lap_time"] = (
        df["lap_duration"].notna()
        & (df["lap_duration"] > 0)
    )

    df["has_valid_lap_time"] = df["is_valid_lap_time"]

    # --------------------------------------------------
    # 4. Create exclusion flags
    # --------------------------------------------------

    df["exclude_from_model"] = (
        df["is_pit_out_lap"].fillna(False)
        | df["is_pit_in_lap"]
        | df["is_opening_lap"]
        | (~df["is_valid_lap_time"])
    )

    # --------------------------------------------------
    # 5. Print individual exclusion counts
    # --------------------------------------------------

    print("\nEXCLUSION FLAG COUNTS")
    print("-" * 80)

    flags = {
        "Pit-out laps": df["is_pit_out_lap"].fillna(False),
        "Inferred pit-in / transition laps": df["is_pit_in_lap"],
        "Opening laps": df["is_opening_lap"],
        "Missing or invalid lap durations": ~df["is_valid_lap_time"],
    }

    for label, flag in flags.items():

        print(f"{label}: {int(flag.sum())}")

    # --------------------------------------------------
    # 6. Unique exclusions and eligible records
    # --------------------------------------------------

    excluded_count = int(df["exclude_from_model"].sum())

    eligible_count = original_count - excluded_count

    print("\nUNIQUE RECORD COUNTS")
    print("-" * 80)

    print("Original records:", original_count)
    print("Excluded records:", excluded_count)
    print("Eligible records:", eligible_count)

    print(
        "Overlapping exclusion flags:",
        int(sum(flag.sum() for flag in flags.values()) - excluded_count),
    )

    # --------------------------------------------------
    # 7. Race-wise counts
    # --------------------------------------------------

    print("\nRACE-WISE CLEANING SUMMARY")
    print("-" * 80)

    summary = df.groupby("race_name").agg(
        original_records=("lap_number", "size"),
        pit_out_laps=("is_pit_out_lap", "sum"),
        pit_in_laps=("is_pit_in_lap", "sum"),
        opening_laps=("is_opening_lap", "sum"),
        invalid_lap_times=("is_valid_lap_time", lambda x: (~x).sum()),
        excluded_records=("exclude_from_model", "sum"),
    )

    summary["eligible_records"] = (
        summary["original_records"]
        - summary["excluded_records"]
    )

    print(summary.to_string())

    # --------------------------------------------------
    # 8. Eligible compound distribution
    # --------------------------------------------------

    eligible = df[
        ~df["exclude_from_model"]
    ].copy()

    print("\nELIGIBLE RECORDS BY COMPOUND")
    print("-" * 80)

    print(
        eligible.groupby(["race_name", "compound"])
        .size()
        .to_string()
    )

    # --------------------------------------------------
    # 9. Eligible driver and stint coverage
    # --------------------------------------------------

    print("\nELIGIBLE DATA COVERAGE")
    print("-" * 80)

    print(
        "Unique drivers:",
        eligible.groupby("race_name")["driver_number"].nunique().to_dict(),
    )

    print(
        "Unique driver-stints:",
        eligible.groupby("race_name")[
            ["driver_number", "stint_number"]
        ].apply(lambda group: len(group.drop_duplicates())).to_dict(),
    )

    # --------------------------------------------------
    # 10. Verify eligible records
    # --------------------------------------------------

    print("\nELIGIBILITY VALIDATION")
    print("-" * 80)

    print(
        "Eligible records with missing lap duration:",
        int(eligible["lap_duration"].isna().sum()),
    )

    print(
        "Eligible pit-out laps:",
        int(eligible["is_pit_out_lap"].fillna(False).sum()),
    )

    print(
        "Eligible inferred pit-in laps:",
        int(eligible["is_pit_in_lap"].sum()),
    )

    print(
        "Eligible opening laps:",
        int(eligible["is_opening_lap"].sum()),
    )

    # --------------------------------------------------
    # 11. Save flagged dataset without deleting records
    # --------------------------------------------------

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print("\nSaved flagged dataset:")
    print(OUTPUT_FILE)

    print("\n" + "=" * 90)
    print("MULTI-RACE CLEANING AUDIT COMPLETED")
    print("=" * 90)


if __name__ == "__main__":
    main()
