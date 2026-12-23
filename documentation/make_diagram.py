"""Generate documentation/data-flow-diagram.png  (python documentation/make_diagram.py)"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

steps = [
    ("Raw Dataset", "data/raw/\nautomobileEDA_dirty_training.csv", "#9E9E9E", "EXTRACT"),
    ("Load Data", "load_data()\npd.read_csv", "#42A5F5", "EXTRACT"),
    ("Data Inspection", "inspect_data()\nshape, dtypes, NaN,\nduplicates, uniques", "#FFA726", "TRANSFORM"),
    ("Data Cleaning", "clean_data()\nstrip/lower, dedup,\ndates, dtypes, impute", "#FFA726", "TRANSFORM"),
    ("Data Transformation", "transform_data()\nMin-Max, one-hot,\nordinal, frequency", "#FFA726", "TRANSFORM"),
    ("Processed Dataset", "save_data()\ndata/processed/\nautomobileEDA_processed.csv", "#66BB6A", "LOAD"),
]

fig, ax = plt.subplots(figsize=(18, 4.2))
ax.set_xlim(0, 18)
ax.set_ylim(0, 4.2)
ax.axis("off")

w, h, gap, y = 2.5, 2.0, 0.5, 0.9
for i, (title, sub, color, stage) in enumerate(steps):
    x = 0.25 + i * (w + gap)
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.05",
            fc=color,
            ec="#333333",
            lw=1.5,
            alpha=0.92,
        )
    )
    ax.text(x + w / 2, y + h - 0.35, title, ha="center", fontsize=11, weight="bold")
    ax.text(x + w / 2, y + 0.75, sub, ha="center", va="center", fontsize=8.5)
    ax.text(x + w / 2, y + h + 0.3, stage, ha="center", fontsize=9, color="#555555", weight="bold")
    if i < len(steps) - 1:
        ax.annotate(
            "",
            xy=(x + w + gap - 0.05, y + h / 2),
            xytext=(x + w + 0.05, y + h / 2),
            arrowprops=dict(arrowstyle="-|>", lw=2, color="#333333"),
        )

ax.text(
    9,
    0.3,
    "src/pipeline.py  —  run_pipeline()  (End-to-End ETL Pipeline)",
    ha="center",
    fontsize=10,
    style="italic",
)

out = Path(__file__).with_name("data-flow-diagram.png")
fig.savefig(out, dpi=150, bbox_inches="tight")
print("Diagram tersimpan di:", out)
