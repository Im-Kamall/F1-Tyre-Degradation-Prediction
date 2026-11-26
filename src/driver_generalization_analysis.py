
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = ROOT / "data" / "processed" / "bahrain_2024_features.csv"
REPORT_DIR = ROOT / "reports"


def main():

    print("=" * 75)
    print("UNSEEN DRIVER GENERALIZATION ANALYSIS")
    print("=" * 75)

    df = pd.read_csv(DATA_FILE)

    groups = df["driver_number"]

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42,
    )

    train_idx, test_idx = next(
        splitter.split(df, groups=groups)
    )

    train = df.iloc[train_idx].copy()
    test = df.iloc[test_idx].copy()

    # 1. Driver-level statistics
    driver_stats = (
        df.groupby("driver_number")
        .agg(
            records=("lap_duration", "count"),
            stints=("stint_number", "nunique"),
            mean_lap_time=("lap_duration", "mean"),
            mean_tyre_age=("tyre_age", "mean"),
            mean_delta=("lap_time_delta", "mean"),
            std_delta=("lap_time_delta", "std"),
        )
        .reset_index()
    )

    driver_stats["dataset"] = driver_stats[
        "driver_number"
    ].apply(
        lambda driver: (
            "TEST"
            if driver in set(test["driver_number"])
            else "TRAIN"
        )
    )

    print("\n1. DRIVER DISTRIBUTION")

    print(
        driver_stats.sort_values(
            ["dataset", "driver_number"]
        ).to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}",
        )
    )

    # 2. Training versus testing statistics
    print("\n2. TRAINING VS TESTING DISTRIBUTION")

    for name, data in [
        ("TRAINING", train),
        ("TESTING", test),
    ]:

        print(f"\n{name}")

        print("Records:", len(data))
        print("Drivers:", data["driver_number"].nunique())
        print("Stints:", data["stint_number"].nunique())

        print(
            data[
                [
                    "tyre_age",
                    "lap_number",
                    "lap_time_delta",
                ]
            ].describe().round(3).to_string()
        )

        print("\nCompound distribution:")
        print(data["compound"].value_counts().to_string())

    # 3. Target distribution by driver
    print("\n3. TARGET MEAN BY DRIVER")

    print(
        driver_stats[
            ["driver_number", "dataset", "mean_delta", "std_delta"]
        ].sort_values("mean_delta", ascending=False).to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}",
        )
    )

    # 4. Save outputs
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    driver_stats.to_csv(
        REPORT_DIR / "driver_generalization_analysis.csv",
        index=False,
    )

    print("\nSaved:")
    print(REPORT_DIR / "driver_generalization_analysis.csv")

    print("\n" + "=" * 75)
    print("GENERALIZATION ANALYSIS COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
