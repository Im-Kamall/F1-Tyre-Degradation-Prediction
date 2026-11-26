
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT / "data" / "processed" / "2024_multi_race_flagged.csv"
)

OUTPUT_FILE = (
    ROOT / "reports" / "multi_race_stint_eligibility.csv"
)


def main():

    print("=" * 90)
    print("MULTI-RACE STINT ELIGIBILITY AUDIT")
    print("=" * 90)

    df = pd.read_csv(INPUT_FILE)

    eligible = df[
        ~df["exclude_from_model"]
    ].copy()

    group_columns = [
        "race_name",
        "driver_number",
        "stint_number",
    ]

    stint_audit = (
        eligible.groupby(group_columns)
        .agg(
            eligible_laps=("lap_number", "size"),
            compound=("compound", "first"),
            first_lap=("lap_number", "min"),
            last_lap=("lap_number", "max"),
            minimum_tyre_age=("tyre_age", "min"),
            maximum_tyre_age=("tyre_age", "max"),
        )
        .reset_index()
    )

    stint_audit["has_future_prediction_laps"] = (
        stint_audit["eligible_laps"] >= 8
    )

    stint_audit["future_prediction_laps"] = (
        stint_audit["eligible_laps"] - 7
    ).clip(lower=0)

    print("\nOVERALL STINT COUNTS")
    print("-" * 80)

    print("Eligible driver-stints:", len(stint_audit))

    print(
        "Stints with at least 8 eligible laps:",
        int(stint_audit["has_future_prediction_laps"].sum()),
    )

    print(
        "Stints with fewer than 8 eligible laps:",
        int((~stint_audit["has_future_prediction_laps"]).sum()),
    )

    print(
        "Total future prediction observations:",
        int(stint_audit["future_prediction_laps"].sum()),
    )

    print("\nELIGIBLE LAP COUNT DISTRIBUTION")
    print("-" * 80)

    print(
        stint_audit["eligible_laps"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print("\nRACE-WISE STINT ELIGIBILITY")
    print("-" * 80)

    race_summary = (
        stint_audit.groupby("race_name")
        .agg(
            eligible_stints=("stint_number", "size"),
            usable_stints=("has_future_prediction_laps", "sum"),
            eligible_laps=("eligible_laps", "sum"),
            future_prediction_laps=("future_prediction_laps", "sum"),
        )
    )

    print(race_summary.to_string())

    print("\nCOMPOUND-WISE STINT ELIGIBILITY")
    print("-" * 80)

    compound_summary = (
        stint_audit.groupby("compound")
        .agg(
            total_stints=("stint_number", "size"),
            usable_stints=("has_future_prediction_laps", "sum"),
            eligible_laps=("eligible_laps", "sum"),
            future_prediction_laps=("future_prediction_laps", "sum"),
        )
    )

    print(compound_summary.to_string())

    print("\nSTINTS WITH FEWER THAN 8 ELIGIBLE LAPS")
    print("-" * 80)

    short_stints = stint_audit[
        ~stint_audit["has_future_prediction_laps"]
    ]

    if short_stints.empty:
        print("None")
    else:
        print(
            short_stints.sort_values(
                ["race_name", "driver_number", "stint_number"]
            ).to_string(index=False)
        )

    print("\nSAVING STINT AUDIT")
    print("-" * 80)

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    stint_audit.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print("Saved:", OUTPUT_FILE)

    print("\n" + "=" * 90)
    print("STINT ELIGIBILITY AUDIT COMPLETED")
    print("=" * 90)


if __name__ == "__main__":
    main()
