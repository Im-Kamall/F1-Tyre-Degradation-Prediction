
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT / "data" / "processed" / "bahrain_2024_features.csv"


def main():

    print("=" * 70)
    print("MODEL DATA VALIDATION")
    print("=" * 70)

    df = pd.read_csv(INPUT_FILE)

    # --------------------------------------------------------
    # 1. STINT-LEVEL VALIDATION
    # --------------------------------------------------------

    stint_summary = (
        df.groupby(
            ["driver_number", "stint_number", "compound"]
        )
        .agg(
            records=("lap_duration", "count"),
            min_tyre_age=("tyre_age", "min"),
            max_tyre_age=("tyre_age", "max"),
            min_stint_lap=("stint_lap_number", "min"),
            max_stint_lap=("stint_lap_number", "max"),
            target_std=("lap_time_delta", "std"),
        )
        .reset_index()
    )

    print("\n1. STINT SUMMARY")
    print("Total stints:", len(stint_summary))
    print("Stints with fewer than 5 observations:",
          (stint_summary["records"] < 5).sum())

    print("\nStint summary:")
    print(stint_summary.to_string(index=False))

    # --------------------------------------------------------
    # 2. TYRE AGE AND STINT LAP RELATIONSHIP
    # --------------------------------------------------------

    print("\n2. TYRE AGE VS STINT LAP NUMBER")

    df["tyre_age_minus_stint_lap"] = (
        df["tyre_age"] - df["stint_lap_number"]
    )

    print(
        df["tyre_age_minus_stint_lap"]
        .describe()
        .to_string()
    )

    print("\nDifferent tyre-age offsets:")
    print(
        df["tyre_age_minus_stint_lap"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    # --------------------------------------------------------
    # 3. TARGET DISTRIBUTION
    # --------------------------------------------------------

    print("\n3. TARGET DISTRIBUTION")

    print(df["lap_time_delta"].describe().to_string())

    print("\nTarget quantiles:")
    print(
        df["lap_time_delta"]
        .quantile([0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99])
        .to_string()
    )

    # --------------------------------------------------------
    # 4. CHECK DUPLICATES
    # --------------------------------------------------------

    print("\n4. DUPLICATE CHECK")

    duplicates = df.duplicated(
        subset=["driver_number", "lap_number"]
    ).sum()

    print("Duplicate driver-lap records:", duplicates)

    # --------------------------------------------------------
    # 5. CHECK FEATURES
    # --------------------------------------------------------

    print("\n5. FEATURE AVAILABILITY")

    columns = [
        "driver_number",
        "stint_number",
        "compound",
        "tyre_age",
        "lap_number",
        "stint_lap_number",
        "lap_time_delta",
    ]

    print(df[columns].isna().sum().to_string())

    print("\n" + "=" * 70)
    print("MODEL DATA VALIDATION COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
