
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = ROOT / "data" / "processed" / "bahrain_2024_features.csv"

OUTPUT_FILE = ROOT / "reports" / "baseline_sensitivity_analysis.csv"

BASELINE_WINDOWS = [3, 5, 7, 9]


def main():

    print("=" * 85)
    print("STINT BASELINE SENSITIVITY ANALYSIS")
    print("=" * 85)

    df = pd.read_csv(DATA_FILE)

    results = []

    group_columns = ["driver_number", "stint_number"]

    for (driver, stint), group in df.groupby(group_columns):

        group = group.sort_values("lap_number").copy()

        row = {
            "driver_number": driver,
            "stint_number": stint,
            "compound": group["compound"].iloc[0],
            "records": len(group),
            "original_baseline": group[
                "stint_baseline_lap_time"
            ].iloc[0],
        }

        for window in BASELINE_WINDOWS:

            if len(group) < window:
                row[f"baseline_{window}"] = None
                row[f"mean_delta_{window}"] = None
                row[f"std_delta_{window}"] = None
                continue

            baseline = group["lap_duration"].head(window).median()

            deltas = group["lap_duration"] - baseline

            row[f"baseline_{window}"] = baseline
            row[f"mean_delta_{window}"] = deltas.mean()
            row[f"std_delta_{window}"] = deltas.std()

        results.append(row)

    result_df = pd.DataFrame(results)

    print("\n1. DRIVER 2 BASELINE COMPARISON")

    driver2 = result_df[
        result_df["driver_number"] == 2
    ]

    columns = [
        "driver_number",
        "stint_number",
        "compound",
        "records",
        "original_baseline",
        "baseline_3",
        "baseline_5",
        "baseline_7",
        "baseline_9",
    ]

    print(
        driver2[columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}",
        )
    )

    print("\n2. ALL STINTS - BASELINE DIFFERENCES")

    for window in BASELINE_WINDOWS:

        column = f"baseline_{window}"

        differences = (
            result_df[column] - result_df["original_baseline"]
        ).dropna()

        print(f"\nFirst {window} available laps:")
        print("Stints compared:", len(differences))
        print("Mean baseline change:", round(differences.mean(), 4))
        print("Median baseline change:", round(differences.median(), 4))
        print("Maximum absolute change:", round(differences.abs().max(), 4))

    result_df.to_csv(OUTPUT_FILE, index=False)

    print("\nSaved:", OUTPUT_FILE)

    print("\n" + "=" * 85)
    print("BASELINE SENSITIVITY ANALYSIS COMPLETED")
    print("=" * 85)


if __name__ == "__main__":
    main()
