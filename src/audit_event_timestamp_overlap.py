import pandas as pd
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parent.parent

LAPS_FILE = ROOT / "data" / "processed" / "2024_multi_race_flagged.csv"
RC_FILE = ROOT / "data" / "raw" / "2024_multi_race_race_control.csv"
OUTPUT_FILE = ROOT / "reports" / "event_timestamp_overlap_audit.csv"


def identify_events(race_messages):

    race_messages = race_messages.sort_values(
        "date"
    ).reset_index(drop=True)

    events = []
    used_end_indices = set()

    for i, row in race_messages.iterrows():

        message = str(row["message"]).upper()

        is_vsc_deploy = (
            "VIRTUAL SAFETY CAR DEPLOYED" in message
            or "VIRTUAL SAFETY CAR" in message
            and "DEPLOYED" in message
        )

        is_sc_deploy = (
            "SAFETY CAR DEPLOYED" in message
            and "VIRTUAL" not in message
        )

        if not (is_vsc_deploy or is_sc_deploy):
            continue

        event_type = "VSC" if is_vsc_deploy else "SAFETY_CAR"

        end_row = None
        end_index = None

        is_vsc = event_type == "VSC"

        for j in range(i + 1, len(race_messages)):

            if j in used_end_indices:
                continue

            candidate = race_messages.iloc[j]
            candidate_message = str(
                candidate["message"]
            ).upper()

            if is_vsc:

                valid_end = (
                    "VIRTUAL SAFETY CAR ENDING"
                    in candidate_message
                    or "CHEQUERED FLAG"
                    in candidate_message
                )

            else:

                valid_end = (
                    "SAFETY CAR IN THIS LAP"
                    in candidate_message
                    or "CHEQUERED FLAG"
                    in candidate_message
                )

            if valid_end:

                end_row = candidate
                end_index = j
                break

        if end_row is None:
            continue

        used_end_indices.add(end_index)

        start_time = pd.to_datetime(
            row["date"],
            utc=True
        )

        end_time = pd.to_datetime(
            end_row["date"],
            utc=True
        )

        if end_time <= start_time:
            continue

        events.append(
            {
                "event_type": event_type,
                "start_time": start_time,
                "end_time": end_time,
                "deploy_message": row["message"],
                "end_message": end_row["message"],
                "deploy_lap": row.get("lap_number"),
                "end_lap": end_row.get("lap_number"),
            }
        )

    return events


def calculate_overlap(lap_start, lap_end, event_start, event_end):

    overlap_start = max(lap_start, event_start)
    overlap_end = min(lap_end, event_end)

    if overlap_end <= overlap_start:
        return 0.0

    return (
        overlap_end - overlap_start
    ).total_seconds()


def main():

    print("=" * 90)
    print("TIMESTAMP-BASED EVENT OVERLAP AUDIT")
    print("=" * 90)

    laps = pd.read_csv(LAPS_FILE)
    race_control = pd.read_csv(RC_FILE)

    laps["date_start"] = pd.to_datetime(
        laps["date_start"],
        utc=True,
        errors="coerce"
    )

    laps["lap_duration"] = pd.to_numeric(
        laps["lap_duration"],
        errors="coerce"
    )

    race_control["date"] = pd.to_datetime(
        race_control["date"],
        utc=True,
        errors="coerce"
    )

    races = laps["race_name"].dropna().unique()

    all_events = []

    for race in races:

        race_messages = race_control[
            race_control["race_name"] == race
        ].copy()

        if race_messages.empty:
            continue

        race_messages = race_messages.dropna(
            subset=["date"]
        )

        events = identify_events(
            race_messages
        )

        for event in events:
            event["race_name"] = race

        all_events.extend(events)

    print("\nVERIFIED EVENT INTERVALS")
    print("-" * 90)

    for event in all_events:

        print(
            f"{event['race_name']:15} "
            f"{event['event_type']:15} "
            f"{event['start_time']} -> {event['end_time']}"
        )

        print(
            f"  Deploy lap: {event['deploy_lap']} | "
            f"End lap: {event['end_lap']}"
        )

    results = []

    for _, lap in laps.iterrows():

        lap_start = lap["date_start"]
        duration = lap["lap_duration"]

        if pd.isna(lap_start) or pd.isna(duration):
            continue

        lap_end = lap_start + pd.Timedelta(
            seconds=float(duration)
        )

        race_events = [
            event
            for event in all_events
            if event["race_name"] == lap["race_name"]
        ]

        overlaps = []

        for event in race_events:

            overlap_seconds = calculate_overlap(
                lap_start,
                lap_end,
                event["start_time"],
                event["end_time"]
            )

            if overlap_seconds > 0:

                overlaps.append(
                    {
                        "event_type": event["event_type"],
                        "overlap_seconds": overlap_seconds,
                        "event_start": event["start_time"],
                        "event_end": event["end_time"],
                    }
                )

        # Merge overlapping event intervals so overlapping
        # events cannot inflate total exposure duration.
        intervals = []

        for overlap in overlaps:

            intervals.append(
                (
                    max(
                        lap_start,
                        overlap["event_start"]
                    ),
                    min(
                        lap_end,
                        overlap["event_end"]
                    )
                )
            )

        intervals.sort()

        merged_intervals = []

        for interval in intervals:

            if not merged_intervals:

                merged_intervals.append(
                    list(interval)
                )

            else:

                previous = merged_intervals[-1]

                if interval[0] <= previous[1]:

                    previous[1] = max(
                        previous[1],
                        interval[1]
                    )

                else:

                    merged_intervals.append(
                        list(interval)
                    )

        total_overlap = sum(
            (
                interval[1] - interval[0]
            ).total_seconds()
            for interval in merged_intervals
        )

        total_overlap = min(
            total_overlap,
            float(duration)
        )

        overlap_fraction = (
            total_overlap / float(duration)
            if duration > 0
            else 0
        )

        event_types = sorted(
            set(
                overlap["event_type"]
                for overlap in overlaps
            )
        )

        results.append(
            {
                "race_name": lap["race_name"],
                "driver_number": lap["driver_number"],
                "lap_number": lap["lap_number"],
                "date_start": lap_start,
                "lap_duration": duration,
                "event_overlap_seconds": total_overlap,
                "event_overlap_fraction": overlap_fraction,
                "event_types": ",".join(event_types),
                "event_exposure": (
                    "NO_EVENT"
                    if overlap_fraction == 0
                    else "PARTIAL_EVENT"
                    if overlap_fraction < 0.50
                    else "MAJORITY_EVENT"
                ),
            }
        )

    audit = pd.DataFrame(results)

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    audit.to_csv(
        OUTPUT_FILE,
        index=False
    )

    event_records = audit[
        audit["event_overlap_seconds"] > 0
    ]

    print("\nOVERLAP SUMMARY")
    print("-" * 90)

    print(
        f"Total audited lap records: {len(audit)}"
    )

    print(
        f"Records with event overlap: {len(event_records)}"
    )

    print(
        f"Unique race-driver-lap overlap records: "
        f"{event_records.drop_duplicates(['race_name', 'driver_number', 'lap_number']).shape[0]}"
    )

    if not event_records.empty:

        print("\nRACE-WISE SUMMARY")
        print("-" * 90)

        summary = (
            event_records.groupby("race_name")
            .agg(
                records=("lap_number", "count"),
                drivers=("driver_number", "nunique"),
                mean_overlap_seconds=(
                    "event_overlap_seconds",
                    "mean"
                ),
                mean_overlap_fraction=(
                    "event_overlap_fraction",
                    "mean"
                ),
                max_overlap_fraction=(
                    "event_overlap_fraction",
                    "max"
                )
            )
        )

        print(
            summary.to_string()
        )

        print("\nEVENT LAP SUMMARY")
        print("-" * 90)

        lap_summary = (
            event_records.groupby(
                ["race_name", "lap_number"]
            )
            .agg(
                records=("driver_number", "count"),
                mean_overlap_pct=(
                    "event_overlap_fraction",
                    lambda x: x.mean() * 100
                ),
                max_overlap_pct=(
                    "event_overlap_fraction",
                    lambda x: x.max() * 100
                )
            )
            .reset_index()
        )

        print(
            lap_summary.to_string(
                index=False
            )
        )

    print("\nEXPOSURE CLASSIFICATION")
    print("-" * 90)

    print(
        audit["event_exposure"].value_counts().to_string()
    )

    print("\nSaved audit:")
    print(OUTPUT_FILE)

    print("\nAudit complete.")


if __name__ == "__main__":
    main()