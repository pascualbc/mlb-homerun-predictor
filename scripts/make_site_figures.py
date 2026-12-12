"""Make the figures for the project website (docs/assets).

- pipeline.png: copy of figures/pipeline_diagram.png
- results.png: average precision on 2025, using the results saved in notebook 04
- physics_shapes.png: home run rate by launch angle and by margin (2024 training data)

Run from anywhere:  python scripts/make_site_figures.py
"""
import json
import re
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "docs" / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

INK, MUTED, GRID, ACCENT = "#14213d", "#6b7588", "#e3e7ee", "#1f3a68"  # site navy
plt.rcParams.update({
    "font.size": 10.5, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": MUTED,
    "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
})

# ---------------------------------------------------------------- pipeline diagram
shutil.copyfile(ROOT / "figures" / "pipeline_diagram.png", ASSETS / "pipeline.png")

# ---------------------------------------------------------------- results on 2025 (from notebook 04)
notebook = json.loads((ROOT / "notebooks" / "04_final_evaluation.ipynb").read_text(encoding="utf-8"))
text = next("".join(out["data"]["text/plain"])
            for cell in notebook["cells"] if cell["cell_type"] == "code" and "results.round(4)" in "".join(cell["source"])
            for out in cell["outputs"] if "text/plain" in out.get("data", {}))
rows = re.findall(r"^\s*\d+\s+([ABC])\s+(Logistic Regression|Random Forest|XGBoost)\s+([\d.]+)\s+([\d.]+)", text, re.M)
results = pd.DataFrame(rows, columns=["set", "model", "ap", "brier"]).astype({"ap": float, "brier": float})
assert len(results) == 9, "expected 9 results in notebook 04"
models = ["Logistic Regression", "Random Forest", "XGBoost"]
pivot = results.pivot(index="set", columns="model", values="ap")[models]

fig, ax = plt.subplots(figsize=(8, 4.2), dpi=200)
x = np.arange(3)
width = 0.26
for i, (model, color) in enumerate(zip(models, ["steelblue", "orange", "seagreen"])):  # same colors as notebook 04
    bars = ax.bar(x + (i - 1) * width, pivot[model], width=width * 0.92, color=color, label=model)
    ax.bar_label(bars, fmt="%.2f", fontsize=9.5, padding=3)
ax.axhline(0.045, color=MUTED, linestyle="--", linewidth=1, label="Random guess (0.045)")
ax.set_xticks(x, ["Feature set A\nlaunch speed + angle", "Feature set B\nA + pitch, batter, stadium",
                  "Feature set C\nB + physics features"])
ax.set_ylabel("Average precision on 2025")
ax.set_ylim(0, 1)
ax.yaxis.grid(True, color=GRID)
ax.set_axisbelow(True)
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4, frameon=False, fontsize=9.5)
fig.tight_layout()
fig.savefig(ASSETS / "results.png", facecolor="white")
plt.close(fig)

# ---------------------------------------------------------------- launch angle vs. margin
df = pd.read_csv(ROOT / "data" / "processed" / "model_data.csv", usecols=["split", "is_home_run", "launch_angle", "margin"])
train = df[df["split"] == "train"]

def home_run_rate(column, edges, min_balls=50):
    bins = pd.cut(train[column], edges)
    rate = train.groupby(bins, observed=True)["is_home_run"].agg(["mean", "size"])
    rate = rate[rate["size"] >= min_balls]
    return [interval.mid for interval in rate.index], rate["mean"] * 100

fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.6), dpi=200)
centers, rate = home_run_rate("launch_angle", np.arange(-30, 81, 5))
left.bar(centers, rate, width=4.2, color=ACCENT)
left.set_title("By launch angle", loc="left", fontweight="bold")
left.set_xlabel("launch angle (degrees)")
left.set_ylabel("home run rate (%)")

centers, rate = home_run_rate("margin", np.arange(-150, 81, 10))
right.bar(centers, rate, width=8.4, color=ACCENT)
right.axvline(0, color=MUTED, linestyle="--", linewidth=1)
right.set_title("By margin", loc="left", fontweight="bold")
right.set_xlabel("simulated distance − fence distance (ft)")

for axis in (left, right):
    axis.yaxis.grid(True, color=GRID)
    axis.set_axisbelow(True)
fig.tight_layout()
fig.savefig(ASSETS / "physics_shapes.png", facecolor="white")
plt.close(fig)

print("Wrote", ", ".join(p.name for p in sorted(ASSETS.glob("*.png"))))
print(pivot.round(3).to_string())
