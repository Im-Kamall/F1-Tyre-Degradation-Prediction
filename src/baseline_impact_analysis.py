
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT / "reports" / "baseline_sensitivity_analysis.csv"

OUTPUT_FILE = ROOT / "reports" / "baseline_impact_analysis.csv"


def main():

    print("=" * 80)
    print("BASELINE IMPACT ANALYSIS")
    print("=" * 80)

    df = pd.read_csv(INPUT_FILE)

    windows = [5, 7, 9]

    for window in windows:

        baseline_column = f"baseline_{window}"

        df[f"change_{window}"] = (
            df[baseline_column] - df["original_baseline"]
        )

        changes = df[f"change_{window}"].dropna().abs()

        print(f"\nFIRST {window} AVAILABLE LAPS")
        print("-" * 50)

        print("Comparable stints:", len(changes))

        for threshold in [0.25, 0.50, 1.00]:

            count = (changes > threshold).sum()

            print(
                f"Stints changing by more than {threshold:.2f} sec:",
                count,
            )

        print("Median absolute change:", round(changes.median(), 4))
        print("Mean absolute change:", round(changes.mean(), 4))

    print("\nDRIVER 2 - BASELINE CHANGES")

    driver2 = df[df["driver_number"] == 2].copy()

    columns = [
        "driver_number",
        "stint_number",
        "compound",
        "original_baseline",
        "baseline_5",
        "baseline_7",
        "baseline_9",
        "change_5",
        "change_7",
        "change_9",
    ]

    print(
        driver2[columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}",
        )
    )

    print("\nLARGEST BASELINE CHANGES - 7 LAP METHOD")

    largest = df.dropna(subset=["change_7"]).copy()

    largest["absolute_change"] = largest["change_7"].abs()

    print(
        largest.sort_values(
            "absolute_change",
            ascending=False,
        )[
            [
                "driver_number",
                "stint_number",
                "compound",
                "original_baseline",
                "baseline_7",
                "change_7",
            ]
        ].head(10).to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}",
        )
    )

    df.to_csv(OUTPUT_FILE, index=False)

    print("\nSaved:", OUTPUT_FILE)

    print("\n" + "=" * 80)
    print("BASELINE IMPACT ANALYSIS COMPLETED")
    print("=" * 80)


if __name__ == "__main__":
    main()
