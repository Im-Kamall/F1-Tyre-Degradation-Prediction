
from pathlib import Path

import pandas as pd


# ============================================================
# LOAD DATA
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT / "data" / "processed" / "bahrain_2024_merged.csv"

df = pd.read_csv(INPUT_FILE)

print("=" * 70)
print("F1 TYRE DEGRADATION - DATA QUALITY AUDIT")
print("=" * 70)


# ============================================================
# 1. DATASET INFORMATION
# ============================================================

print("\n1. DATASET INFORMATION")

print("Shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())

print("\nData types:")
print(df.dtypes.to_string())


# ============================================================
# 2. MISSING VALUES
# ============================================================

print("\n2. MISSING VALUE ANALYSIS")

missing = df.isnull().sum()

missing_summary = pd.DataFrame({
    "missing_count": missing,
    "missing_percentage": (missing / len(df) * 100).round(2)
})

print(missing_summary.to_string())


# ============================================================
# 3. PIT-OUT LAP ANALYSIS
# ============================================================

print("\n3. PIT-OUT LAP ANALYSIS")

if "is_pit_out_lap" in df.columns:

    print(df["is_pit_out_lap"].value_counts(dropna=False).to_string())

else:
    print("Pit-out column not found.")


# ============================================================
# 4. LAP TIME ANALYSIS
# ============================================================

print("\n4. LAP TIME ANALYSIS")

df["lap_duration"] = pd.to_numeric(
    df["lap_duration"], errors="coerce"
)

print(df["lap_duration"].describe().to_string())

print("\nInvalid or missing lap durations:")
print(
    df["lap_duration"].isna().sum()
    + (df["lap_duration"] <= 0).sum()
)


# ============================================================
# 5. LAP TIME BY TYRE COMPOUND
# ============================================================

print("\n5. LAP TIME BY COMPOUND")

print(
    df.groupby("compound")["lap_duration"]
    .agg(["count", "mean", "median", "std", "min", "max"])
    .round(3)
    .to_string()
)


# ============================================================
# 6. EXTREME LAP TIME INSPECTION
# ============================================================

print("\n6. EXTREME LAP TIME INSPECTION")

print("\nSlowest 10 laps:")

print(
    df.nlargest(10, "lap_duration")[
        [
            "driver_number",
            "lap_number",
            "lap_duration",
            "compound",
            "tyre_age",
            "is_pit_out_lap",
        ]
    ].to_string(index=False)
)

print("\nFastest 10 laps:")

print(
    df.nsmallest(10, "lap_duration")[
        [
            "driver_number",
            "lap_number",
            "lap_duration",
            "compound",
            "tyre_age",
            "is_pit_out_lap",
        ]
    ].to_string(index=False)
)


# ============================================================
# 7. DRIVER AND STINT COVERAGE
# ============================================================

print("\n7. DRIVER AND STINT COVERAGE")

print("Unique drivers:", df["driver_number"].nunique())
print("Unique stints:", df[["driver_number", "stint_number"]]
      .drop_duplicates().shape[0])

print("\nRecords per compound:")
print(df["compound"].value_counts().to_string())


print("\n" + "=" * 70)
print("DATA QUALITY AUDIT COMPLETED")
print("=" * 70)
