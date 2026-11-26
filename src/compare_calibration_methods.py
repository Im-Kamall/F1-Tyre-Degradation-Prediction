
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

ORIGINAL_FILE = (
    ROOT / "data" / "processed"
    / "2024_multi_race_modeling.csv"
)

NORMAL_FILE = (
    ROOT / "data" / "processed"
    / "2024_multi_race_normal_calibration.csv"
)

OUTPUT_FILE = (
    ROOT / "reports"
    / "calibration_method_comparison.csv"
)

KEYS = [
    "race_name",
    "driver_number",
    "stint_number",
    "lap_number",
]


def main():
    original = pd.read_csv(ORIGINAL_FILE)
    normal = pd.read_csv(NORMAL_FILE)

    original = original[
        KEYS + [
            "lap_duration",
            "stint_baseline_lap_time",
            "lap_time_delta",
        ]
    ].copy()

    normal = normal[
        KEYS + [
            "lap_duration",
            "baseline_lap_time",
            "lap_time_delta",
        ]
    ].copy()

    original = original.rename(columns={
        "stint_baseline_lap_time": "original_baseline",
        "lap_time_delta": "original_delta",
    })

    normal = normal.rename(columns={
        "baseline_lap_time": "normal_baseline",
        "lap_time_delta": "normal_delta",
    })

    comparison = original.merge(
        normal,
        on=KEYS,
        how="inner",
        suffixes=("_original", "_normal"),
        validate="one_to_one",
    )

    if comparison.empty:
        raise ValueError("No common prediction laps found.")

    comparison["baseline_change"] = (
        comparison["normal_baseline"]
        - comparison["original_baseline"]
    )

    comparison["delta_change"] = (
        comparison["normal_delta"]
        - comparison["original_delta"]
    )

    comparison["absolute_delta_change"] = (
        comparison["delta_change"].abs()
    )

    comparison["original_absolute_error"] = (
        comparison["original_delta"].abs()
    )

    comparison["normal_absolute_error"] = (
        comparison["normal_delta"].abs()
    )

    comparison.to_csv(OUTPUT_FILE, index=False)

    print("=" * 85)
    print("CALIBRATION METHOD COMPARISON")
    print("=" * 85)

    print(f"Original prediction records: {len(original)}")
    print(f"Normal prediction records: {len(normal)}")
    print(f"Identical evaluated laps: {len(comparison)}")

    print(
        "\nOriginal-only prediction records:",
        len(original) - len(comparison),
    )

    print(
        "Normal-only prediction records:",
        len(normal) - len(comparison),
    )

    print("\n" + "=" * 85)
    print("COMMON-LAP TARGET COMPARISON")
    print("=" * 85)

    metrics = pd.DataFrame({
        "Original calibration": [
            comparison["original_delta"].mean(),
            comparison["original_delta"].std(),
            comparison["original_delta"].abs().mean(),
            np.sqrt(np.mean(comparison["original_delta"] ** 2)),
            comparison["original_delta"].min(),
            comparison["original_delta"].max(),
        ],
        "Normal calibration": [
            comparison["normal_delta"].mean(),
            comparison["normal_delta"].std(),
            comparison["normal_delta"].abs().mean(),
            np.sqrt(np.mean(comparison["normal_delta"] ** 2)),
            comparison["normal_delta"].min(),
            comparison["normal_delta"].max(),
        ],
    }, index=[
        "Mean delta",
        "Standard deviation",
        "Mean absolute delta",
        "Root mean squared delta",
        "Minimum delta",
        "Maximum delta",
    ])

    print(
        metrics.to_string(
            float_format=lambda value: f"{value:.4f}"
        )
    )

    print("\n" + "=" * 85)
    print("BASELINE CHANGE")
    print("=" * 85)

    print(
        comparison["baseline_change"].describe().to_string()
    )

    print("\nLargest absolute target changes by stint:")

    largest = (
        comparison.sort_values(
            "absolute_delta_change",
            ascending=False,
        )
        .drop_duplicates(
            ["race_name", "driver_number", "stint_number"]
        )
        .head(15)
    )

    print(
        largest[
            KEYS + [
                "original_baseline",
                "normal_baseline",
                "original_delta",
                "normal_delta",
                "delta_change",
            ]
        ].to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}",
        )
    )

    print("\n" + "=" * 85)
    print("COMMON-LAP COMPARISON BY RACE")
    print("=" * 85)

    race_summary = comparison.groupby("race_name").agg(
        common_laps=("lap_number", "count"),
        original_mae=(
            "original_delta",
            lambda values: values.abs().mean(),
        ),
        normal_mae=(
            "normal_delta",
            lambda values: values.abs().mean(),
        ),
        original_mean=("original_delta", "mean"),
        normal_mean=("normal_delta", "mean"),
    )

    print(
        race_summary.to_string(
            float_format=lambda value: f"{value:.4f}"
        )
    )

    print("\nSaved comparison:")
    print(OUTPUT_FILE)

    print("\nCOMPARISON COMPLETED")


if __name__ == "__main__":
    main()
