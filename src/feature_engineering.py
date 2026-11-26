
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT / "data" / "processed" / "bahrain_2024_cleaned.csv"
OUTPUT_FILE = ROOT / "data" / "processed" / "bahrain_2024_features.csv"


def main():

    print("=" * 70)
    print("F1 TYRE DEGRADATION - FEATURE ENGINEERING")
    print("=" * 70)

    df = pd.read_csv(INPUT_FILE)

    # --------------------------------------------------------
    # 1. SORT DATA
    # --------------------------------------------------------

    df = df.sort_values(
        ["driver_number", "stint_number", "lap_number"]
    ).copy()

    # --------------------------------------------------------
    # 2. CREATE STINT-RELATIVE LAP NUMBER
    # --------------------------------------------------------

    df["stint_lap_number"] = (
        df["lap_number"] - df["lap_start"] + 1
    )

    # --------------------------------------------------------
    # 3. CALCULATE STINT BASELINE
    # --------------------------------------------------------

    # Median of the first 3 available cleaned laps in each stint.
    # This is a reference pace, not a fresh-tyre benchmark.

    df["stint_baseline_lap_time"] = (
        df.groupby(
            ["driver_number", "stint_number"]
        )["lap_duration"]
        .transform(
            lambda series: series.head(3).median()
        )
    )

    # --------------------------------------------------------
    # 4. CREATE DEGRADATION PROXY TARGET
    # --------------------------------------------------------

    df["lap_time_delta"] = (
        df["lap_duration"] - df["stint_baseline_lap_time"]
    )

    # --------------------------------------------------------
    # 5. CREATE ADDITIONAL FEATURES
    # --------------------------------------------------------

    df["tyre_age_squared"] = df["tyre_age"] ** 2

    df["compound"] = df["compound"].astype("category")

    # --------------------------------------------------------
    # 6. VALIDATION
    # --------------------------------------------------------

    print("\nDATASET SUMMARY")

    print("Records:", len(df))
    print("Drivers:", df["driver_number"].nunique())
    print("Stints:", df[["driver_number", "stint_number"]].drop_duplicates().shape[0])

    print("\nNew feature columns:")

    new_columns = [
        "stint_lap_number",
        "stint_baseline_lap_time",
        "lap_time_delta",
        "tyre_age_squared",
    ]

    print(df[new_columns].head(10).to_string(index=False))

    print("\nDEGRADATION PROXY SUMMARY")

    print(df["lap_time_delta"].describe().to_string())

    print("\nMEAN LAP-TIME DELTA BY COMPOUND")

    print(
        df.groupby("compound", observed=True)["lap_time_delta"]
        .agg(["count", "mean", "median", "std"])
        .to_string()
    )

    print("\nMEAN LAP-TIME DELTA BY TYRE AGE")

    age_summary = (
        df.groupby(["compound", "tyre_age"], observed=True)
        ["lap_time_delta"]
        .mean()
        .reset_index()
    )

    print(age_summary.head(30).to_string(index=False))

    # --------------------------------------------------------
    # 7. CHECK MISSING VALUES
    # --------------------------------------------------------

    print("\nMISSING VALUES IN NEW FEATURES")

    print(
        df[new_columns].isna().sum().to_string()
    )

    # --------------------------------------------------------
    # 8. SAVE FEATURE DATASET
    # --------------------------------------------------------

    df.to_csv(OUTPUT_FILE, index=False)

    print("\nFeature dataset saved:")
    print(OUTPUT_FILE)

    print("\n" + "=" * 70)
    print("FEATURE ENGINEERING COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
