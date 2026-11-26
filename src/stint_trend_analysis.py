
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = ROOT / "data" / "processed" / "bahrain_2024_features.csv"
REPORT_FILE = ROOT / "reports" / "stint_trend_analysis.csv"


def calculate_trend(group):

    group = group.sort_values("tyre_age")

    correlation = group["tyre_age"].corr(
        group["lap_time_delta"]
    )

    slope = group["tyre_age"].cov(
        group["lap_time_delta"]
    ) / group["tyre_age"].var()

    return pd.Series({
        "records": len(group),
        "compound": group["compound"].iloc[0],
        "first_tyre_age": group["tyre_age"].min(),
        "last_tyre_age": group["tyre_age"].max(),
        "mean_delta": group["lap_time_delta"].mean(),
        "correlation": correlation,
        "trend_seconds_per_tyre_age_lap": slope,
    })


def main():

    print("=" * 75)
    print("STINT-LEVEL TYRE AGE / LAP-TIME TREND ANALYSIS")
    print("=" * 75)

    df = pd.read_csv(DATA_FILE)

    trends = (
        df.groupby(
            ["driver_number", "stint_number"],
            observed=True,
        )
        .apply(calculate_trend, include_groups=False)
        .reset_index()
    )

    trends = trends.sort_values(
        "trend_seconds_per_tyre_age_lap",
        ascending=False,
    )

    trends.to_csv(REPORT_FILE, index=False)

    print("\n1. HIGHEST POSITIVE STINT TRENDS")

    print(
        trends.head(10).to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\n2. LOWEST STINT TRENDS")

    print(
        trends.tail(10).to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\n3. OVERALL SUMMARY")

    print("Total stints:", len(trends))
    print(
        "Positive trends:",
        (trends["trend_seconds_per_tyre_age_lap"] > 0).sum(),
    )
    print(
        "Negative trends:",
        (trends["trend_seconds_per_tyre_age_lap"] < 0).sum(),
    )

    print("\nSaved:", REPORT_FILE)

    print("\n" + "=" * 75)
    print("STINT TREND ANALYSIS COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
