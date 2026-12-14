from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT / "event_counts.csv"
OUT = ROOT.parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Load event counts
df = pd.read_csv(CSV_PATH)

# Keep only training events
train_df = df[df["split"] == "train"]

# Combine informative and not-informative counts
counts = train_df.groupby("event_c2")["n"].sum()

# Set event order
events = ["harvey", "irma", "maria", "iraq_iran", "sri_lanka"]
counts = counts.reindex(events)

event_names = ["Harvey", "Irma", "Maria", "Iraq-Iran", "Sri Lanka"]

# Calculate original and expected balanced distributions
original = counts.to_numpy() / counts.sum() * 100
balanced = np.full(len(events), 100 / len(events))

# Plot configuration
x = np.arange(len(events))
width = 0.35

fig, ax = plt.subplots(figsize=(8, 4.5))

# Grouped bars
bars_original = ax.bar(
    x - width / 2,
    original,
    width,
    label="Ordinary sampling",
    color="#4878A8"
)

bars_balanced = ax.bar(
    x + width / 2,
    balanced,
    width,
    label="Event-balanced sampling (expected)",
    color="#E5A34E"
)

# Percentage labels above each bar
ax.bar_label(bars_original, fmt="%.1f%%", padding=3, fontsize=9)
ax.bar_label(bars_balanced, fmt="%.1f%%", padding=3, fontsize=9)

# Axis labels
ax.set_ylabel("Proportion of samples per epoch (%)")
ax.set_xlabel("Training disaster event")
ax.set_xticks(x)
ax.set_xticklabels(event_names)
ax.set_ylim(0, 40)

# Styling
ax.legend(loc="upper center", frameon=False, ncol=2)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(axis="y", linestyle="--", alpha=0.25)
ax.set_axisbelow(True)

fig.tight_layout()

# Save figures
fig.savefig(OUT / "event_distribution.png", dpi=300, bbox_inches="tight")
fig.savefig(OUT / "event_distribution.pdf", bbox_inches="tight")

plt.show()