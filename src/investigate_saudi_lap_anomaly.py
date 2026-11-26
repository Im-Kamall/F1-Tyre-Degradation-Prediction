
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

LAPS_FILE = ROOT / "data" / "processed" / "2024_multi_race_timestamp_calibration.csv"
MESSAGES_FILE = ROOT / "data" / "raw" / "2024_multi_race_race_control.csv"


def main():
    laps = pd.read_csv(LAPS_FILE)
    messages = pd.read_csv(MESSAGES_FILE)

    print("=" * 100)
    print("SAUDI ARABIA LAP ANOMALY INVESTIGATION")
    print("=" * 100)

    print("\nLAP DATA COLUMNS")
    print(list(laps.columns))

    print("\nRACE CONTROL COLUMNS")
    print(list(messages.columns))

    saudi = laps[
        (laps["race_name"] == "Saudi Arabia")
        & (laps["lap_number"].between(35, 52))
    ].copy()

    saudi["date_start"] = pd.to_datetime(
        saudi["date_start"], utc=True, errors="coerce"
    )

    print("\n1. LAP 40 — ALL DRIVERS")
    print("-" * 100)

    lap40 = saudi[saudi["lap_number"] == 40].sort_values("driver_number")

    columns = [
        "driver_number",
        "stint_number",
        "compound",
        "tyre_age",
        "lap_duration",
        "baseline_lap_time",
        "lap_time_delta",
        "event_overlap_fraction",
        "event_exposure",
        "date_start",
    ]
    columns = [c for c in columns if c in lap40.columns]

    print(lap40[columns].to_string(index=False))

    print("\n2. SAUDI ARABIA — LAP-BY-LAP SUMMARY (35–52)")
    print("-" * 100)

    summary = (
        saudi.groupby("lap_number")
        .agg(
            drivers=("driver_number", "nunique"),
            mean_delta=("lap_time_delta", "mean"),
            median_delta=("lap_time_delta", "median"),
            mean_abs_delta=("lap_time_delta", lambda x: x.abs().mean()),
            min_delta=("lap_time_delta", "min"),
            max_delta=("lap_time_delta", "max"),
            event_exposed=("event_overlap_fraction", lambda x: (x > 0).sum()),
        )
        .reset_index()
    )

    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\n3. DRIVER/STINT SEQUENCES — LAPS 37–50")
    print("-" * 100)

    sequence = saudi[
        saudi["lap_number"].between(37, 50)
    ].sort_values(["driver_number", "lap_number"])

    sequence_columns = [
        "driver_number",
        "stint_number",
        "compound",
        "lap_number",
        "tyre_age",
        "lap_duration",
        "baseline_lap_time",
        "lap_time_delta",
        "event_overlap_fraction",
    ]
    sequence_columns = [
        c for c in sequence_columns if c in sequence.columns
    ]

    print(sequence[sequence_columns].to_string(index=False))

    print("\n4. RACE CONTROL MESSAGES DURING THE ANOMALY")
    print("-" * 100)

    if "date" in messages.columns:
        messages["date"] = pd.to_datetime(
            messages["date"], utc=True, errors="coerce"
        )
        valid_dates = saudi["date_start"].dropna()

        if not valid_dates.empty:
            start = valid_dates.min() - pd.Timedelta(minutes=5)
            end = valid_dates.max() + pd.Timedelta(minutes=5)

            relevant = messages[
                messages["date"].between(start, end)
            ].sort_values("date")

            print(f"Time window: {start} to {end}")

            if relevant.empty:
                print("No race-control messages found in this time window.")
            else:
                print(relevant.to_string(index=False))
        else:
            print("Saudi lap timestamps are unavailable.")
    else:
        print("No 'date' column found in race-control data.")

    print("\n5. LAP 40 DATA QUALITY CHECK")
    print("-" * 100)

    print("Lap 40 records:", len(lap40))
    print("Unique drivers:", lap40["driver_number"].nunique())
    print("Missing lap durations:", lap40["lap_duration"].isna().sum())
    print("Missing baselines:", lap40["baseline_lap_time"].isna().sum())
    print(
        "Event-exposed records:",
        (lap40["event_overlap_fraction"] > 0).sum(),
    )

    print("\nInvestigation completed.")


if __name__ == "__main__":
    main()
