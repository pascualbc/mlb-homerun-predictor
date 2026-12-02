# Physics-Inspired Machine Learning for MLB Home Run Prediction

CS 3654 project. We use MLB Statcast data from the 2024 and 2025 seasons to predict the probability that a batted ball becomes a home run.

## Objectives

- **Predictive objective:** Develop a ML model that accurately estimates the probability of a batted ball becoming a home run.
- **Research objective:** Investigate whether incorporating physics-derived features improves home run prediction compared to traditional ML approaches.

## Approach

We train a logistic regression, a random forest and an XGBoost model on three feature sets:

- **Feature set A:** launch speed and launch angle
- **Feature set B:** A + pitch speed and location, pitch type, batter side, bat direction at contact, stadium dimensions and elevation
- **Feature set C:** B + physics calculations (air drag at the stadium, simulated distance of the ball, and the margin between that distance and the fence, using both the average fence and the fence in the direction the ball was hit)

Feature sets B and C have the same raw information, so comparing them shows how much the physics calculations add.

We train on 80% of the 2024 season, compare the models on the other 20% (validation), and do the final test on the 2025 season. Home runs are only about 4.5% of batted balls, so we use average precision (PR-AUC) and the Brier score instead of accuracy.

## Results

Average precision on the 2025 season (higher is better; a random guess gets about 0.045):

| Model               | Feature set A | Feature set B | Feature set C |
| ------------------- | ------------- | ------------- | ------------- |
| Logistic regression | 0.403         | 0.428         | 0.830         |
| Random forest       | 0.767         | 0.798         | 0.831         |
| XGBoost             | 0.772         | 0.842         | 0.839         |

- The best model is XGBoost, with an average precision of 0.842 (B) and 0.839 (C) and a Brier score of about 0.016.
- The physics features help the simpler models a lot: logistic regression goes from 0.428 to 0.830 and the random forest from 0.798 to 0.831.
- XGBoost gets about the same with B and C, so it learns the same information from the raw data. The physics features let logistic regression get almost as good as XGBoost.

More details are in `notebooks/04_final_evaluation.ipynb`.

## Project structure

```
data/raw/           Statcast monthly files + park_dimensions.csv
data/processed/     files created by the scripts and notebook 02
scripts/            combine_data.py -> clean_data.py -> enrich_data.py
notebooks/
  01_eda.ipynb                 exploring the 2024 data
  02_physics_features.ipynb    physics calculations + train/validation/test split
  03_model_comparison.ipynb    9 models compared on the validation data
  04_final_evaluation.ipynb    final results on 2025
  project_milestone.ipynb      milestone report as submitted (before we added the bat direction and XGBoost)
archive/            our earlier working notebooks
```

## Scripts and data files

The scripts in `scripts/` build the dataset in three steps. Each step reads the file made by the step before it:

| Script | What it does | Output |
|---|---|---|
| `combine_data.py` | Combines the monthly Statcast files into one file | `combined_statcast.csv` |
| `clean_data.py` | Keeps only balls put in play with a launch speed, launch angle and result, and adds the target `is_home_run` | `cleaned_statcast.csv` |
| `enrich_data.py` | Adds the stadium information (fence distances and heights, field area, elevation), matched by home team and season | `enriched_statcast.csv` |

What each data file contains:

| File | Contents |
|---|---|
| `data/raw/<month>-<year>.csv` | Statcast data downloaded from Baseball Savant, one file per month (March-April to September, 2024 and 2025). One row per pitch put in play, with the pitch, the batted ball and the result. |
| `data/raw/park_dimensions.csv` | One row per stadium and season: venue name, fence distance and height at five spots (left field line, left gap, center, right gap, right field line), field area, average fence distance and height, and elevation. |
| `data/processed/combined_statcast.csv` | All the monthly files stacked into one. |
| `data/processed/cleaned_statcast.csv` | The combined data after cleaning, with the target column `is_home_run` (1 = home run, 0 = not). Used in notebook 01. |
| `data/processed/enriched_statcast.csv` | The cleaned data plus the stadium information. Used in notebook 02. |
| `data/processed/model_data.csv` | Created by notebook 02: the train/validation/test split, the target, and the features for sets A, B and C (including the physics features). Used in notebooks 03 and 04. |

## How to run

```bash
pip install -r requirements.txt

cd scripts
python combine_data.py
python clean_data.py
python enrich_data.py
```

Then run the notebooks in order (01 to 04). Notebook 02 creates `data/processed/model_data.csv`, which notebooks 03 and 04 use.

## Data sources

- Statcast batted-ball data from [Baseball Savant](https://baseballsavant.mlb.com/statcast_search) (2024 and 2025 regular seasons)
- `park_dimensions.csv`: fence distances, fence heights and field area of each stadium
- Stadium elevation from the [Open-Meteo elevation API](https://open-meteo.com/en/docs/elevation-api)
