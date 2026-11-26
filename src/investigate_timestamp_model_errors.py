from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent

PREDICTIONS_FILE = (
    ROOT / "reports" / "timestamp_loro_predictions.csv"
)

OUTPUT_DIR = ROOT / "reports"

OUTPUT_FILE = (
    OUTPUT_DIR / "timestamp_prediction_error_investigation.csv"
)


def main():

    print("=" * 110)
    print("TIMESTAMP MODEL ERROR AND TARGET OUTLIER INVESTIGATION")
    print("=" * 110)

    df = pd.read_csv(
        PREDICTIONS_FILE
    )

    df["lap_time_delta"] = pd.to_numeric(
        df["lap_time_delta"],
        errors="coerce"
    )

    df["prediction_error"] = pd.to_numeric(
        df["prediction_error"],
        errors="coerce"
    )

    df["absolute_error"] = pd.to_numeric(
        df["absolute_error"],
        errors="coerce"
    )

    df["event_overlap_fraction"] = pd.to_numeric(
        df["event_overlap_fraction"],
        errors="coerce"
    ).fillna(0)

    # One record per race-driver-stint-lap-model.
    df = df.dropna(
        subset=[
            "lap_time_delta",
            "prediction_error",
        ]
    ).copy()

    df["target_abs"] = (
        df["lap_time_delta"].abs()
    )

    df["target_category"] = np.select(
        [
            df["lap_time_delta"] > 5,
            df["lap_time_delta"] < -5,
        ],
        [
            "POSITIVE_GT_5S",
            "NEGATIVE_LT_MINUS_5S",
        ],
        default="WITHIN_5S",
    )

    df["event_group"] = np.select(
        [
            df["event_overlap_fraction"] == 0,
            df["event_overlap_fraction"] < 0.50,
        ],
        [
            "NO_EVENT",
            "PARTIAL_EVENT",
        ],
        default="MAJORITY_EVENT",
    )

    # ------------------------------------------------------------------
    # 1. Focus on Dummy benchmark predictions.
    # ------------------------------------------------------------------

    dummy = df[
        df["model"] == "Dummy"
    ].copy()

    print("\nTARGET OUTLIER COUNTS")
    print("-" * 110)

    for threshold in [2, 3, 5, 10, 20]:

        count = (
            dummy["target_abs"] > threshold
        ).sum()

        percentage = (
            count / len(dummy) * 100
        )

        print(
            f"|Delta| > {threshold:2} seconds: "
            f"{count:4} records "
            f"({percentage:.2f}%)"
        )

    # ------------------------------------------------------------------
    # 2. Target outliers stratified by event exposure.
    # ------------------------------------------------------------------

    print("\nOUTLIER DISTRIBUTION BY EVENT EXPOSURE")
    print("-" * 110)

    exposure_summary = (
        dummy.groupby("event_group")
        .agg(
            records=("lap_number", "count"),
            mean_abs_target=("target_abs", "mean"),
            median_abs_target=("target_abs", "median"),
            max_abs_target=("target_abs", "max"),
            target_gt_2s=(
                "target_abs",
                lambda x: int((x > 2).sum()),
            ),
            target_gt_5s=(
                "target_abs",
                lambda x: int((x > 5).sum()),
            ),
            target_gt_10s=(
                "target_abs",
                lambda x: int((x > 10).sum()),
            ),
        )
    )

    print(
        exposure_summary.to_string(
            float_format=lambda x: f"{x:.4f}"
        )
    )

    # ------------------------------------------------------------------
    # 3. Race-wise target outliers with no event exposure.
    # ------------------------------------------------------------------

    no_event = dummy[
        dummy["event_overlap_fraction"] == 0
    ].copy()

    print("\nNO-EVENT OUTLIERS BY RACE")
    print("-" * 110)

    race_summary = (
        no_event.groupby("race_name")
        .agg(
            records=("lap_number", "count"),
            mean_abs_target=("target_abs", "mean"),
            median_abs_target=("target_abs", "median"),
            max_abs_target=("target_abs", "max"),
            gt_2s=(
                "target_abs",
                lambda x: int((x > 2).sum()),
            ),
            gt_5s=(
                "target_abs",
                lambda x: int((x > 5).sum()),
            ),
            gt_10s=(
                "target_abs",
                lambda x: int((x > 10).sum()),
            ),
        )
    )

    print(
        race_summary.to_string(
            float_format=lambda x: f"{x:.4f}"
        )
    )

    # ------------------------------------------------------------------
    # 4. Largest positive and negative no-event target deviations.
    # ------------------------------------------------------------------

    columns = [
        "race_name",
        "driver_number",
        "stint_number",
        "compound",
        "lap_number",
        "lap_duration",
        "baseline_lap_time",
        "lap_time_delta",
        "prediction",
        "prediction_error",
        "absolute_error",
        "event_overlap_fraction",
        "event_exposure",
    ]

    print("\nTOP 20 POSITIVE NO-EVENT TARGET DEVIATIONS")
    print("-" * 110)

    positive = no_event.sort_values(
        "lap_time_delta",
        ascending=False
    )

    print(
        positive[columns]
        .head(20)
        .to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\nTOP 20 NEGATIVE NO-EVENT TARGET DEVIATIONS")
    print("-" * 110)

    negative = no_event.sort_values(
        "lap_time_delta",
        ascending=True
    )

    print(
        negative[columns]
        .head(20)
        .to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    # ------------------------------------------------------------------
    # 5. Largest no-event model errors.
    # ------------------------------------------------------------------

    print("\nTOP 20 NO-EVENT ABSOLUTE PREDICTION ERRORS")
    print("-" * 110)

    errors = no_event.sort_values(
        "absolute_error",
        ascending=False
    )

    print(
        errors[columns]
        .head(20)
        .to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    # ------------------------------------------------------------------
    # 6. Group anomalies by race and lap.
    # ------------------------------------------------------------------

    print("\nRACE-WIDE NO-EVENT LAP ANOMALY CHECK")
    print("-" * 110)

    lap_group = (
        no_event.groupby(
            ["race_name", "lap_number"]
        )
        .agg(
            drivers=("driver_number", "nunique"),
            mean_target=("lap_time_delta", "mean"),
            median_target=("lap_time_delta", "median"),
            mean_abs_target=("target_abs", "mean"),
            max_abs_target=("target_abs", "max"),
            gt_2s=(
                "target_abs",
                lambda x: int((x > 2).sum()),
            ),
            gt_5s=(
                "target_abs",
                lambda x: int((x > 5).sum()),
            ),
            gt_10s=(
                "target_abs",
                lambda x: int((x > 10).sum()),
            ),
        )
        .reset_index()
    )

    race_wide = lap_group[
        (
            lap_group["drivers"] >= 5
        )
        & (
            lap_group["mean_abs_target"] > 2
        )
    ].sort_values(
        [
            "mean_abs_target",
            "drivers",
        ],
        ascending=False
    )

    if race_wide.empty:

        print(
            "No laps met the selected screening criteria."
        )

    else:

        print(
            race_wide.head(30).to_string(
                index=False,
                float_format=lambda x: f"{x:.4f}"
            )
        )

    # ------------------------------------------------------------------
    # 7. Save investigation data.
    # ------------------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    dummy.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\nSaved investigation data:")
    print(OUTPUT_FILE)

    print("\nInvestigation completed.")


if __name__ == "__main__":
    main()