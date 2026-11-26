
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = ROOT / "data" / "processed" / "2024_multi_race_modeling.csv"


def main():
    df = pd.read_csv(INPUT_FILE)

    print("=" * 100)
    print("MULTI-RACE TARGET OUTLIER INVESTIGATION")
    print("=" * 100)

    print("\nTARGET DISTRIBUTION")
    print("-" * 100)

    thresholds = [2, 3, 5, 10, 15, 20, 30, 40, 50]

    for threshold in thresholds:
        count = (df["lap_time_delta"] > threshold).sum()
        print(
            f"Delta > {threshold:>2} seconds: "
            f"{count:>4} laps ({count / len(df) * 100:.2f}%)"
        )

    columns = [
        "race_name",
        "driver_number",
        "stint_number",
        "lap_number",
        "compound",
        "tyre_age",
        "stint_lap_number",
        "lap_duration",
        "stint_baseline_lap_time",
        "lap_time_delta",
    ]

    print("\nTOP 20 LARGEST POSITIVE TARGET VALUES")
    print("-" * 100)

    largest = df.nlargest(20, "lap_time_delta")[columns]
    print(largest.to_string(index=False))

    print("\nTOP 10 MOST NEGATIVE TARGET VALUES")
    print("-" * 100)

    smallest = df.nsmallest(10, "lap_time_delta")[columns]
    print(smallest.to_string(index=False))

    print("\nLARGEST POSITIVE TARGETS BY RACE")
    print("-" * 100)

    race_summary = (
        df.groupby("race_name")["lap_time_delta"]
        .agg(["count", "mean", "median", "max"])
        .round(3)
    )
    print(race_summary.to_string())

    print("\nTARGET VALUES ABOVE 10 SECONDS BY COMPOUND")
    print("-" * 100)

    extreme = df[df["lap_time_delta"] > 10]

    if extreme.empty:
        print("No observations above 10 seconds.")
    else:
        print(
            extreme.groupby("compound")
            .agg(
                extreme_laps=("lap_time_delta", "size"),
                maximum_delta=("lap_time_delta", "max"),
                mean_delta=("lap_time_delta", "mean"),
            )
            .round(3)
            .to_string()
        )

    output_file = ROOT / "reports" / "multi_race_target_outliers.csv"
    output_file.parent.mkdir(parents=True, exist_ok=True)

    largest.to_csv(output_file, index=False)

    print("\nSaved largest-target investigation:")
    print(output_file)

    print("\n" + "=" * 100)
    print("TARGET OUTLIER INVESTIGATION COMPLETED")
    print("=" * 100)


if __name__ == "__main__":
    main()
