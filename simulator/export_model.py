"""Export everything the interactive home run simulator needs into home_run_simulator.html.

- Physics: the version 3 flight simulation with lift depending on the launch angle (notebook 02)
- Stadiums: fence distances and heights, field area, elevation and air drag of the 30 stadiums in 2025
- Direction: the line that turns the bat's attack direction into the hit direction (notebook 02)
- Model: logistic regression on feature set C, trained on all of 2024 (same as notebook 04)

It also writes docs/simulator.html, the copy used by the project website.

Run from anywhere:  python simulator/export_model.py
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
HTML = Path(__file__).resolve().parent / "home_run_simulator.html"

df = pd.read_csv(ROOT / "data/processed/model_data.csv", low_memory=False)
parks = pd.read_csv(ROOT / "data/raw/park_dimensions.csv")

# ---------------------------------------------------------------- model (same as notebook 04)
numerical_features = [
    "launch_speed", "launch_angle", "release_speed", "plate_x", "plate_z", "attack_direction",
    "lf_line_dist", "lf_gap_dist", "cf_dist", "rf_gap_dist", "rf_line_dist",
    "lf_line_height", "lf_gap_height", "cf_height", "rf_gap_height", "rf_line_height",
    "field_area_sqft", "elevation_ft",
    "drag_coefficient_median", "v3_lift_distance", "margin", "dir_margin",
]
categorical_features = ["pitch_type", "stand"]

train = df[df["game_year"] == 2024]
model = Pipeline([
    ("preprocessor", ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
         numerical_features),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("encoder", OneHotEncoder(handle_unknown="ignore"))]), categorical_features),
    ])),
    ("classifier", LogisticRegression(max_iter=1000)),
])
model.fit(train[numerical_features + categorical_features], train["is_home_run"])

scaler = model.named_steps["preprocessor"].named_transformers_["num"].named_steps["scaler"]
encoder = model.named_steps["preprocessor"].named_transformers_["cat"].named_steps["encoder"]
classifier = model.named_steps["classifier"]
coef = classifier.coef_[0]

numeric = {name: {"mean": float(scaler.mean_[i]), "scale": float(scaler.scale_[i]), "coef": float(coef[i])}
           for i, name in enumerate(numerical_features)}
categorical = {}
position = len(numerical_features)
for name, categories in zip(categorical_features, encoder.categories_):
    categorical[name] = {str(c): float(coef[position + j]) for j, c in enumerate(categories)}
    position += len(categories)

# Typical pitch, since the simulator only asks about the batted ball
typical_pitch = {
    "release_speed": float(train["release_speed"].median()),
    "plate_x": float(train["plate_x"].median()),
    "plate_z": float(train["plate_z"].median()),
    "pitch_type": train["pitch_type"].mode()[0],
}

# ---------------------------------------------------------------- direction fit (same as notebook 02)
hit_coordinates = pd.read_csv(ROOT / "data/processed/enriched_statcast.csv", usecols=["hc_x", "hc_y"])
assert len(hit_coordinates) == len(df), "enriched_statcast.csv and model_data.csv should have the same rows"
fit_rows = df[df["split"] == "train"].copy()
fit_rows["spray_angle"] = np.clip(np.degrees(np.arctan2(hit_coordinates.loc[fit_rows.index, "hc_x"] - 125.42,
                                                        198.27 - hit_coordinates.loc[fit_rows.index, "hc_y"])), -45, 45)
fly = fit_rows[(fit_rows["launch_angle"] >= 10) & (fit_rows["launch_speed"] >= 95)
               & fit_rows["attack_direction"].notna() & fit_rows["spray_angle"].notna()]
direction_fit = {}
for side in ["R", "L"]:
    s = fly[fly["stand"] == side]
    slope = np.sign(s["attack_direction"].corr(s["spray_angle"])) * s["spray_angle"].std() / s["attack_direction"].std()
    direction_fit[side] = {"slope": float(slope),
                           "intercept": float(s["spray_angle"].mean() - slope * s["attack_direction"].mean())}

# ---------------------------------------------------------------- stadiums (2025)
# Air drag: the 2024 training median of each stadium (by home team, so renamed stadiums keep their value).
# The Athletics and the Rays moved to new stadiums in 2025, so they get the overall median, like in notebook 02.
drag_2024 = train[train["split"] == "train"].groupby("home_team")["drag_coefficient_median"].first()
drag_2025_in_data = df[df["game_year"] == 2025].groupby("home_team")["drag_coefficient_median"].first()
overall_median = float(drag_2025_in_data.loc["ATH"])
new_stadiums = ["ATH", "TB"]

print("Stadiums where model_data.csv uses a different 2025 drag than the 2024 median:")
for team in drag_2024.index:
    if team not in new_stadiums and not np.isclose(drag_2024[team], drag_2025_in_data[team]):
        print(f"  {team}: 2024 median {drag_2024[team]:.4f}, 2025 rows {drag_2025_in_data[team]:.4f}")

stadiums = []
for _, p in parks[parks["game_year"] == 2025].sort_values("home_team").iterrows():
    team = p["home_team"]
    stadiums.append({
        "team": team,
        "name": p["team_name"],
        "venue": p["venue"],
        "dist": [int(p[c]) for c in ["lf_line_dist", "lf_gap_dist", "cf_dist", "rf_gap_dist", "rf_line_dist"]],
        "height": [float(p[c]) for c in ["lf_line_height", "lf_gap_height", "cf_height", "rf_gap_height", "rf_line_height"]],
        "avg_fence_dist": float(p["avg_fence_dist"]),
        "field_area_sqft": float(p["field_area_sqft"]),
        "elevation_ft": float(p["elevation_ft"]),
        "drag": overall_median if team in new_stadiums else float(drag_2024[team]),
    })

params = {
    "physics": {"k": 1.35, "a": 0.16, "b": 0.004, "z0": 1.0, "dt": 0.01, "max_time": 10, "g": 9.81,
                # K = rho * A / (2 m) with rho = 1.2 kg/m^3, r = 0.0366 m, m = 0.145 kg (notebook 02)
                "K": 1.2 * np.pi * 0.0366 ** 2 / (2 * 0.145)},
    "direction_fit": direction_fit,
    "typical_pitch": typical_pitch,
    "model": {"intercept": float(classifier.intercept_[0]), "numeric": numeric, "categorical": categorical},
    "stadiums": stadiums,
}

# ---------------------------------------------------------------- write into the HTML
html = HTML.read_text(encoding="utf-8")
block = "/* PARAMS START */\nconst PARAMS = " + json.dumps(params, indent=1) + ";\n/* PARAMS END */"
html, n = re.subn(r"/\* PARAMS START \*/.*?/\* PARAMS END \*/", lambda _: block, html, flags=re.S)
assert n == 1, "could not find the PARAMS block in the HTML"
HTML.write_text(html, encoding="utf-8")

# ---------------------------------------------------------------- website copy (docs/simulator.html)
# The same page as a normal web page for GitHub Pages. Its title and intro go in the navy header band
# that the other pages of the site have, and it stays in light mode like the rest of the site.
SITE_TEMPLATE = """<!doctype html>
<html lang="en" data-theme="light">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Ccircle cx='16' cy='16' r='14' fill='white' stroke='%2314213d' stroke-width='2'/%3E%3Cpath d='M9 6c4 5 4 15 0 20M23 6c-4 5-4 15 0 20' fill='none' stroke='%23c1272d' stroke-width='2'/%3E%3C/svg%3E">
__HEAD__
<style>
body { margin: 0; }
.site-header { background: #14213d; color: #ffffff; border-bottom: 4px solid var(--accent); }
.band {
  max-width: 1080px;
  margin: 0 auto;
  padding-block: 24px 30px;
  padding-left: max(16px, env(safe-area-inset-left, 0px));
  padding-right: max(16px, env(safe-area-inset-right, 0px));
}
.back { font-size: 16px; color: #d5dbe7; text-decoration-color: var(--accent); text-decoration-thickness: 2px; text-underline-offset: 3px; }
.back:focus-visible { outline: 2px solid #ffffff; outline-offset: 3px; }
.course { color: #aeb8cc; font-size: 16px; margin: 18px 0 4px; }
.site-header .lede { color: #d5dbe7; margin: 10px 0 0; }
</style>
</head>
<body>
<header class="site-header">
<div class="band">
<a class="back" href="./">&larr; Back to the project page</a>
<p class="course">CS 3654 · Final Project</p>
__HEADER__
</div>
</header>
<div class="wrap">
__BODY__
</body>
</html>
"""
head, body = html.split('<div class="wrap">', 1)
head = head.replace('<meta name="claude:viewport-fit-sides" content="cover">\n', "")
header = re.search(r"\s*<header>(.*?)</header>", body, flags=re.S)
assert header, "could not find the <header> in the HTML"
body = body[: header.start()] + body[header.end():]
SITE = ROOT / "docs" / "simulator.html"
SITE.parent.mkdir(exist_ok=True)
site = (SITE_TEMPLATE.replace("__HEAD__", head.strip())
        .replace("__HEADER__", header.group(1).strip())
        .replace("__BODY__", body.strip()))
SITE.write_text(site, encoding="utf-8")

print(f"\nDirection fit: {direction_fit}")
print(f"Typical pitch: {typical_pitch}")
print(f"Wrote {len(stadiums)} stadiums and the model into {HTML.name} and docs/{SITE.name}")
