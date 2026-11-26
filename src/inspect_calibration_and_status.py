
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

FLAGGED_FILE = ROOT / "data" / "processed" / "2024_multi_race_flagged.csv"
BASELINE_FILE = ROOT / "reports" / "multi_race_stint_baselines.csv"


def main():
    df = pd.read_csv(FLAGGED_FILE)
    baselines = pd.read_csv(BASELINE_FILE)

    print("=" * 100)
    print("CALIBRATION AND RACE-STATUS INVESTIGATION")
    print("=" * 100)

    print("\nAVAILABLE RACE-STATUS / SEGMENT COLUMNS")
    print("-" * 100)

    status_columns = [
        column for column in df.columns
        if any(word in column.lower() for word in [
            "status", "segment", "flag", "safety", "yellow", "red"
        ])
    ]

    print(status_columns if status_columns else "No obvious race-status columns found.")

    print("\nMIAMI DRIVER 63 — BASELINE AUDIT")
    print("-" * 100)

    baseline = baselines[
        (baselines["race_name"] == "Miami")
        & (baselines["driver_number"] == 63)
        & (baselines["stint_number"] == 2)
    ]

    if baseline.empty:
        print("Baseline record not found.")
    else:
        print(baseline.to_string(index=False))

        stint = df[
            (df["race_name"] == "Miami")
            & (df["driver_number"] == 63)
            & (df["stint_number"] == 2)
        ].copy()

        eligible = stint[~stint["exclude_from_model"]].sort_values("lap_number")
        eligible["calibration_role"] = "Future prediction"

        eligible.loc[
            eligible.index[:7], "calibration_role"
        ] = "Calibration"

        columns = [
            "lap_number",
            "lap_duration",
            "tyre_age",
            "is_pit_out_lap",
            "is_pit_in_lap",
            "exclude_from_model",
            "calibration_role",
        ]
        columns += [c for c in status_columns if c not in columns]

        print("\nELIGIBLE STINT LAPS AND CALIBRATION ROLE")
        print(eligible[columns].to_string(index=False))

    print("\nSAUDI ARABIA — LAP 9")
    print("-" * 100)

    saudi = df[
        (df["race_name"] == "Saudi Arabia")
        & (df["lap_number"] == 9)
    ].copy()

    columns = [
        "driver_number", "lap_number", "lap_duration",
        "compound", "stint_number", "tyre_age",
        "is_pit_out_lap", "is_pit_in_lap", "exclude_from_model",
    ]
    columns += [c for c in status_columns if c not in columns]

    print(
        saudi[columns]
        .sort_values("driver_number")
        .to_string(index=False)
    )

    print("\nMIAMI — LAPS 28–32: STATUS FIELDS")
    print("-" * 100)

    miami = df[
        (df["race_name"] == "Miami")
        & (df["lap_number"].between(28, 32))
    ].copy()

    columns = [
        "driver_number", "lap_number", "lap_duration",
        "compound", "stint_number", "tyre_age",
        "is_pit_out_lap", "is_pit_in_lap", "exclude_from_model",
    ]
    columns += [c for c in status_columns if c not in columns]

    print(
        miami[columns]
        .sort_values(["lap_number", "driver_number"])
        .to_string(index=False)
    )

    print("\n" + "=" * 100)
    print("CALIBRATION AND STATUS INVESTIGATION COMPLETED")
    print("=" * 100)


if __name__ == "__main__":
    main()
