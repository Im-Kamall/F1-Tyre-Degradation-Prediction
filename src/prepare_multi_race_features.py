
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT / "data" / "processed" / "2024_multi_race_flagged.csv"
)

OUTPUT_FILE = (
    ROOT / "data" / "processed" / "2024_multi_race_modeling.csv"
)

BASELINE_OUTPUT = (
    ROOT / "reports" / "multi_race_stint_baselines.csv"
)

BASELINE_LAPS = 7


def main():

    print("=" * 90)
    print("MULTI-RACE FEATURE AND TARGET ENGINEERING")
    print("=" * 90)

    df = pd.read_csv(INPUT_FILE)

    eligible = df[
        ~df["exclude_from_model"]
    ].copy()

    eligible = eligible.sort_values(
        [
            "race_name",
            "driver_number",
            "stint_number",
            "lap_number",
        ]
    )

    group_columns = [
        "race_name",
        "driver_number",
        "stint_number",
    ]

    prediction_records = []
    baseline_records = []

    for keys, group in eligible.groupby(
        group_columns,
        sort=True,
    ):

        group = group.sort_values("lap_number").reset_index(drop=True)

        if len(group) <= BASELINE_LAPS:
            continue

        calibration = group.iloc[:BASELINE_LAPS]

        baseline = calibration["lap_duration"].median()

        race, driver, stint = keys

        baseline_records.append({
            "race_name": race,
            "driver_number": driver,
            "stint_number": stint,
            "compound": group.iloc[0]["compound"],
            "calibration_laps": len(calibration),
            "baseline_lap_time": baseline,
            "first_calibration_lap": calibration["lap_number"].min(),
            "last_calibration_lap": calibration["lap_number"].max(),
            "first_prediction_lap": group.iloc[BASELINE_LAPS]["lap_number"],
            "last_stint_lap": group["lap_number"].max(),
            "future_prediction_laps": len(group) - BASELINE_LAPS,
        })

        future = group.iloc[BASELINE_LAPS:].copy()

        future["stint_baseline_lap_time"] = baseline

        future["lap_time_delta"] = (
            future["lap_duration"] - baseline
        )

        future["stint_lap_number"] = (
            future["lap_number"] - future["lap_start"] + 1
        )

        future["tyre_age_squared"] = (
            future["tyre_age"] ** 2
        )

        future["calibration_laps_used"] = BASELINE_LAPS

        prediction_records.extend(
            future.to_dict("records")
        )

    if not prediction_records:
        raise ValueError("No future prediction records were created.")

    modeling = pd.DataFrame(prediction_records)

    baselines = pd.DataFrame(baseline_records)

    modeling = modeling.sort_values(
        [
            "race_name",
            "driver_number",
            "stint_number",
            "lap_number",
        ]
    ).reset_index(drop=True)

    # --------------------------------------------------
    # Validation
    # --------------------------------------------------

    print("\nDATASET SUMMARY")
    print("-" * 80)

    print("Eligible source laps:", len(eligible))
    print("Usable driver-stints:", len(baselines))
    print("Future prediction records:", len(modeling))
    print("Calibration laps per stint:", BASELINE_LAPS)

    print("\nRACE DISTRIBUTION")

    print(
        modeling.groupby("race_name")
        .size()
        .to_string()
    )

    print("\nCOMPOUND DISTRIBUTION")

    print(
        modeling.groupby("compound")
        .size()
        .to_string()
    )

    print("\nTARGET SUMMARY")

    print(
        modeling["lap_time_delta"]
        .describe()
        .to_string()
    )

    print("\nMISSING VALUES IN IMPORTANT FEATURES")

    important_columns = [
        "race_name",
        "driver_number",
        "stint_number",
        "compound",
        "lap_number",
        "tyre_age",
        "stint_lap_number",
        "tyre_age_squared",
        "stint_baseline_lap_time",
        "lap_time_delta",
    ]

    print(
        modeling[important_columns]
        .isna()
        .sum()
        .to_string()
    )

    print("\nDUPLICATE FUTURE LAP IDENTIFIERS")

    duplicates = modeling.duplicated(
        subset=[
            "race_name",
            "driver_number",
            "lap_number",
        ]
    )

    print("Duplicate records:", int(duplicates.sum()))

    print("\nRACE-WISE STINT COUNTS")

    print(
        baselines.groupby("race_name")
        .size()
        .to_string()
    )

    print("\nSAVING DATASETS")

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    BASELINE_OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    modeling.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    baselines.to_csv(
        BASELINE_OUTPUT,
        index=False,
    )

    print("\nModeling dataset:")
    print(OUTPUT_FILE)

    print("\nStint baseline audit:")
    print(BASELINE_OUTPUT)

    print("\n" + "=" * 90)
    print("MULTI-RACE FEATURE ENGINEERING COMPLETED")
    print("=" * 90)


if __name__ == "__main__":
    main()
