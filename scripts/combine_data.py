"""Step 1 of the data pipeline.

Combines the monthly Statcast files downloaded from Baseball Savant (data/raw, March to
September of 2024 and 2025) into one file: data/processed/combined_statcast.csv.
"""
import pandas as pd
from pathlib import Path

# Directory containing the raw CSV files
base_dir = Path(__file__).resolve().parent.parent
data_dir = base_dir / "data" / "raw"

# Find all Statcast CSV files (park_dimensions.csv is added later by enrich_data.py)
csv_files = sorted(f for f in data_dir.glob("*.csv") if f.name != "park_dimensions.csv")

if not csv_files:
    raise FileNotFoundError(f"No CSV files found in {data_dir}")

# Loop and combine
frames = [
    pd.read_csv(f, encoding="utf-8-sig", low_memory=False)
    for f in csv_files
]

df = pd.concat(frames, ignore_index=True)

# Basic verification
print(f"Files combined: {len(csv_files)}")
print(f"Total rows: {len(df):,}")
print(f"Total columns: {len(df.columns)}")
print(df["game_year"].value_counts().sort_index())

# Save combined dataset
output_dir = base_dir / "data" / "processed"
output_dir.mkdir(parents=True, exist_ok=True)

output_path = output_dir / "combined_statcast.csv"
df.to_csv(output_path, index=False)