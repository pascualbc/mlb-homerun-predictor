"""Step 3 of the data pipeline.

Adds the stadium information from data/raw/park_dimensions.csv (fence distances and heights,
field area and elevation) to each batted ball, matched by home team and season.
Output: data/processed/enriched_statcast.csv.
"""
import pandas as pd
from pathlib import Path
base_dir = Path(__file__).resolve().parent.parent

# Load cleaned Statcast data
df = pd.read_csv(
    base_dir / "data/processed/cleaned_statcast.csv",
    low_memory=False
)

# Load stadium dimensions and elevation
stadiums = pd.read_csv(
    base_dir / "data/raw/park_dimensions.csv"
)

# Merge stadium information
df = df.merge(
    stadiums,
    on=["home_team", "game_year"],
    how="left",
    validate="many_to_one"
)

# Verify that stadium information was matched
print(f"Total observations: {len(df):,}")
print(f"Missing stadium information: {df['venue'].isna().sum():,}")
print(f"Missing elevation: {df['elevation_ft'].isna().sum():,}")

# Save enriched dataset
df.to_csv(
    base_dir / "data/processed/enriched_statcast.csv",
    index=False
)