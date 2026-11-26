
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = ROOT / "data" / "processed" / "bahrain_2024_cleaned.csv"
FIGURE_DIR = ROOT / "reports" / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


def save_figure(filename):
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close()


def main():

    print("=" * 70)
    print("F1 TYRE DEGRADATION - EXPLORATORY DATA ANALYSIS")
    print("=" * 70)

    df = pd.read_csv(DATA_FILE)

    # --------------------------------------------------------
    # 1. BASIC DATASET SUMMARY
    # --------------------------------------------------------

    print("\n1. DATASET OVERVIEW")

    print("Shape:", df.shape)
    print("Drivers:", df["driver_number"].nunique())
    print("Stints:", df[["driver_number", "stint_number"]].drop_duplicates().shape[0])

    print("\nCompound distribution:")
    print(df["compound"].value_counts().to_string())

    # --------------------------------------------------------
    # 2. LAP TIME BY TYRE AGE
    # --------------------------------------------------------

    print("\n2. LAP TIME BY TYRE AGE")

    tyre_age_summary = (
        df.groupby(["compound", "tyre_age"])["lap_duration"]
        .agg(["count", "mean", "median", "std"])
        .reset_index()
    )

    print(tyre_age_summary.head(20).to_string(index=False))

    plt.figure(figsize=(11, 6))

    sns.lineplot(
        data=df,
        x="tyre_age",
        y="lap_duration",
        hue="compound",
        errorbar="sd",
    )

    plt.title("Lap Time vs Tyre Age by Compound")
    plt.xlabel("Tyre Age (Laps)")
    plt.ylabel("Lap Duration (Seconds)")

    save_figure("01_lap_time_vs_tyre_age.png")

    # --------------------------------------------------------
    # 3. COMPOUND COMPARISON
    # --------------------------------------------------------

    print("\n3. COMPOUND COMPARISON")

    compound_summary = (
        df.groupby("compound")["lap_duration"]
        .agg(["count", "mean", "median", "std", "min", "max"])
    )

    print(compound_summary.to_string())

    plt.figure(figsize=(9, 6))

    sns.boxplot(
        data=df,
        x="compound",
        y="lap_duration",
    )

    plt.title("Lap Time Distribution by Tyre Compound")
    plt.xlabel("Tyre Compound")
    plt.ylabel("Lap Duration (Seconds)")

    save_figure("02_compound_lap_time_distribution.png")

    # --------------------------------------------------------
    # 4. DRIVER-WISE PERFORMANCE
    # --------------------------------------------------------

    print("\n4. DRIVER-WISE LAP TIME SUMMARY")

    driver_summary = (
        df.groupby(["driver_number", "compound"])["lap_duration"]
        .agg(["count", "mean", "median"])
        .reset_index()
    )

    print(driver_summary.to_string(index=False))

    plt.figure(figsize=(13, 7))

    sns.barplot(
        data=df,
        x="driver_number",
        y="lap_duration",
        hue="compound",
        errorbar=None,
    )

    plt.title("Average Lap Time by Driver and Compound")
    plt.xlabel("Driver Number")
    plt.ylabel("Average Lap Duration (Seconds)")
    plt.xticks(rotation=45)

    save_figure("03_driver_compound_comparison.png")

    # --------------------------------------------------------
    # 5. TYRE AGE DISTRIBUTION
    # --------------------------------------------------------

    print("\n5. TYRE AGE DISTRIBUTION")

    print(df["tyre_age"].describe().to_string())

    plt.figure(figsize=(10, 6))

    sns.histplot(
        data=df,
        x="tyre_age",
        hue="compound",
        bins=20,
        multiple="stack",
    )

    plt.title("Distribution of Tyre Age")
    plt.xlabel("Tyre Age (Laps)")
    plt.ylabel("Number of Lap Records")

    save_figure("04_tyre_age_distribution.png")

    # --------------------------------------------------------
    # 6. DRIVER-STINT DEGRADATION PROFILE
    # --------------------------------------------------------

    print("\n6. DRIVER-STINT LAP TIME PROFILES")

    stint_summary = (
        df.groupby(
            ["driver_number", "stint_number", "compound"]
        )
        .agg(
            lap_count=("lap_duration", "count"),
            tyre_age_start=("tyre_age", "min"),
            tyre_age_end=("tyre_age", "max"),
            average_lap_time=("lap_duration", "mean"),
            median_lap_time=("lap_duration", "median"),
        )
        .reset_index()
    )

    print(stint_summary.head(25).to_string(index=False))

    plt.figure(figsize=(12, 7))

    sns.lineplot(
        data=df,
        x="tyre_age",
        y="lap_duration",
        hue="compound",
        units="driver_number",
        estimator=None,
        alpha=0.25,
        legend="brief",
    )

    plt.title("Individual Lap Time Profiles by Tyre Age")
    plt.xlabel("Tyre Age (Laps)")
    plt.ylabel("Lap Duration (Seconds)")

    save_figure("05_individual_tyre_age_profiles.png")

    # --------------------------------------------------------
    # 7. CORRELATION ANALYSIS
    # --------------------------------------------------------

    print("\n7. NUMERIC CORRELATIONS")

    numeric_columns = [
        "lap_duration",
        "tyre_age",
        "lap_number",
        "duration_sector_1",
        "duration_sector_2",
        "duration_sector_3",
    ]

    correlation = df[numeric_columns].corr()

    print(correlation.round(3).to_string())

    plt.figure(figsize=(9, 7))

    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        center=0,
    )

    plt.title("Feature Correlation Matrix")

    save_figure("06_correlation_matrix.png")

    # --------------------------------------------------------
    # COMPLETION
    # --------------------------------------------------------

    print("\nEDA FIGURES SAVED:")

    for file in sorted(FIGURE_DIR.glob("*.png")):
        print(file.name)

    print("\n" + "=" * 70)
    print("EDA COMPLETED SUCCESSFULLY")
    print("=" * 70)


if __name__ == "__main__":
    main()
