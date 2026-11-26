
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT / "reports" / "leave_one_driver_lap_errors.csv"
)

OUTPUT_FILE = (
    ROOT / "reports" / "high_error_stint_details.csv"
)

STINTS_TO_INSPECT = [
    (2, 2),
    (2, 4),
    (1, 3),
    (77, 3),
]


def main():

    print("=" * 90)
    print("HIGH-ERROR STINT LAP-BY-LAP INVESTIGATION")
    print("=" * 90)

    df = pd.read_csv(INPUT_FILE)

    all_details = []

    for driver, stint in STINTS_TO_INSPECT:

        subset = df[
            (df["driver_number"] == driver)
            & (df["stint_number"] == stint)
        ].copy()

        if subset.empty:
            print(
                f"\nNo data found for Driver {driver}, "
                f"Stint {stint}"
            )
            continue

        subset = subset.sort_values("lap_number")

        subset["prediction_error"] = (
            subset["actual"] - subset["predicted"]
        )

        subset["cumulative_mean_actual"] = (
            subset["actual"].expanding().mean()
        )

        all_details.append(subset)

        print("\n" + "=" * 90)
        print(f"DRIVER {driver} | STINT {stint}")
        print("=" * 90)

        print("Compound:", subset["compound"].iloc[0])
        print("Records:", len(subset))
        print(
            "Tyre age:",
            subset["tyre_age"].min(),
            "to",
            subset["tyre_age"].max(),
        )

        print(
            "Baseline:",
            round(subset["baseline"].iloc[0], 3),
        )

        print(
            "Mean actual:",
            round(subset["actual"].mean(), 3),
        )

        print(
            "Mean predicted:",
            round(subset["predicted"].mean(), 3),
        )

        print(
            "Stint MAE:",
            round(subset["absolute_error"].mean(), 3),
        )

        display_columns = [
            "lap_number",
            "tyre_age",
            "lap_duration",
            "baseline",
            "actual",
            "predicted",
            "prediction_error",
            "absolute_error",
            "cumulative_mean_actual",
        ]

        print(
            subset[display_columns].to_string(
                index=False,
                float_format=lambda value: f"{value:.3f}",
            )
        )

    if all_details:

        combined = pd.concat(
            all_details,
            ignore_index=True,
        )

        combined.to_csv(
            OUTPUT_FILE,
            index=False,
        )

        print("\nSaved:", OUTPUT_FILE)

    print("\n" + "=" * 90)
    print("HIGH-ERROR STINT INVESTIGATION COMPLETED")
    print("=" * 90)


if __name__ == "__main__":
    main()
