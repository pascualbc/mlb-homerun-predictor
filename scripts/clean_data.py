"""Step 2 of the data pipeline.

Cleans the combined Statcast data: keeps only balls put in play that have a launch speed,
launch angle and result, and adds the target column is_home_run (1 = home run, 0 = not).
Output: data/processed/cleaned_statcast.csv.
"""
import pandas as pd
from pathlib import Path

base_dir = Path(__file__).resolve().parent.parent
data_dir = base_dir / "data" / "processed"

# Load combined dataset
df = pd.read_csv(data_dir / "combined_statcast.csv")

original_rows = len(df)

# Keep only balls put in play
df = df[df["type"] == "X"]

# Remove rows missing essential measurements
df = df.dropna(
    subset=["launch_speed", "launch_angle", "events"]
).copy()

# Create binary target
df["is_home_run"] = (df["events"] == "home_run").astype(int)

# Display summary
print(f"Original rows: {original_rows:,}")
print(f"Removed rows: {original_rows - len(df):,}")
print(f"Final rows: {len(df):,}")
print(f"Home runs: {df['is_home_run'].sum():,}")
print(f"Home run percentage: {df['is_home_run'].mean() * 100:.2f}%")

# Save cleaned dataset
df.to_csv(data_dir / "cleaned_statcast.csv", index=False)