import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.colors import ListedColormap, BoundaryNorm

# -----------------------------
# Data (per ton cargo, in kg/ton)
# -----------------------------
modes = ["Rocket (Falcon Heavy)", "Space Elevator"]
pollutants = ["CO2e", "NOx", "SO2", "PM2.5", "POCP"]

per_ton = {
    "Rocket (Falcon Heavy)": {"CO2e": 9288, "NOx": 2.53, "SO2": 0.92, "PM2.5": 105.2, "POCP": 2.53},
    "Space Elevator": {"CO2e": 7598, "NOx": 13.07, "SO2": 24.47, "PM2.5": 6.54, "POCP": 13.07},
}

# -----------------------------
# Figure A/B (Heatmap + 100% stacked bar) — STYLE UPDATED, DATA UNCHANGED
# -----------------------------

# Your palette (use as colormap)
PALETTE = [
    "#ECF5FC",  # Color 10
    "#D2E3F1",  # Color 20
    "#B8D0E7",  # Color 30
    "#9EBEDC",  # Color 40
    "#84ABD1",  # Color 50
    "#6999C7",  # Color 60
    "#4F86BC",  # Color 70
    "#3574B1",  # Color 80
    "#1B61A7",  # Color 90
    "#014F9C",  # Color 100
]

cmap = ListedColormap(PALETTE)

# Heatmap values (unchanged)
heat_values = np.array([[per_ton[m][p] for p in pollutants] for m in modes], dtype=float)

# Log scale for color (unchanged logic)
floor = 1e-6
log_vals = np.log10(np.maximum(heat_values, floor))

fig2, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(13.5, 5.8),
    constrained_layout=True,
    gridspec_kw={"width_ratios": [1.15, 0.95]}
)

# -----------------------------
# LEFT: Heatmap (match style like your example: crisp borders, white labels, neat colorbar)
# -----------------------------
# Discretize colors across palette to get a cleaner, "blocky" look
vmin, vmax = float(log_vals.min()), float(log_vals.max())
bounds = np.linspace(vmin, vmax, len(PALETTE) + 1)
norm = BoundaryNorm(bounds, cmap.N)

# pcolormesh lets us draw black borders per cell
n_rows, n_cols = log_vals.shape
x = np.arange(n_cols + 1)
y = np.arange(n_rows + 1)

mesh = ax1.pcolormesh(
    x, y, log_vals,
    cmap=cmap, norm=norm,
    edgecolors="black", linewidth=0.9,
    shading="flat"
)

# Put ticks at cell centers
ax1.set_xticks(np.arange(n_cols) + 0.5)
ax1.set_yticks(np.arange(n_rows) + 0.5)
ax1.set_xticklabels(pollutants, fontsize=11)
ax1.set_yticklabels(modes, fontsize=11)

# Keep "heatmap" orientation (row 0 at top)
ax1.set_ylim(n_rows, 0)

# White numeric annotations in each cell (as requested)
for i in range(n_rows):
    for j in range(n_cols):
        v = heat_values[i, j]
        txt = f"{v:.2f}" if v < 1000 else f"{v:.0f}"
        ax1.text(j + 0.5, i + 0.5, txt, ha="center", va="center", fontsize=11, color="black")

ax1.set_title(
    "A. Unit transport intensity (per ton cargo)\nColor = log10(value), Text = original",
    fontsize=12, pad=10
)

# Clean frame like the example
for spine in ax1.spines.values():
    spine.set_visible(False)
ax1.tick_params(length=0)

# Colorbar (left plot)
cbar = fig2.colorbar(mesh, ax=ax1, fraction=0.046, pad=0.04)
cbar.set_label("log10(kg per t-cargo)", fontsize=10)
cbar.outline.set_edgecolor("black")
cbar.outline.set_linewidth(0.8)

# -----------------------------
# RIGHT: 100% stacked bar (match your 2nd image style: Proportion %, many stacked segments, boxed legend)
# -----------------------------
weight_sets = {
    "Balanced":              {"CO2e": 0.20, "NOx": 0.20, "SO2": 0.20, "PM2.5": 0.20, "POCP": 0.20},
    "Climate-priority":      {"CO2e": 0.50, "NOx": 0.12, "SO2": 0.13, "PM2.5": 0.13, "POCP": 0.12},
    "Health-priority":       {"CO2e": 0.15, "NOx": 0.20, "SO2": 0.15, "PM2.5": 0.30, "POCP": 0.20},
    "Smog-priority":         {"CO2e": 0.15, "NOx": 0.20, "SO2": 0.15, "PM2.5": 0.10, "POCP": 0.40},
    "Acidification-priority":{"CO2e": 0.15, "NOx": 0.20, "SO2": 0.35, "PM2.5": 0.15, "POCP": 0.15},
}

labels_ws = list(weight_sets.keys())
stack_order = ["CO2e", "NOx", "SO2", "PM2.5", "POCP"]

# Use your palette for the stacks too (content unchanged, only styling)
stack_colors = {
    "CO2e":  PALETTE[0],
    "NOx":   PALETTE[2],
    "SO2":   PALETTE[3],
    "PM2.5": PALETTE[4],
    "POCP":  PALETTE[7],
}

bottom = np.zeros(len(labels_ws))
for p in stack_order:
    vals = np.array([weight_sets[k][p] for k in labels_ws], dtype=float) * 100.0  # show as percent
    ax2.bar(
        labels_ws, vals, bottom=bottom,
        color=stack_colors[p],
        edgecolor="black", linewidth=0.8,
        label=p
    )
    bottom += vals

ax2.set_ylim(0, 100)
ax2.set_ylabel("Proportion (%)", fontsize=11)
ax2.set_xlabel("Scenario", fontsize=11)
ax2.set_title("B. Weight-set scenarios (100% stacked)", fontsize=12, pad=10)

# Grid + clean spines (like the example)
ax2.yaxis.grid(True, linestyle="--", linewidth=0.7, alpha=0.6)
ax2.set_axisbelow(True)
for spine in ax2.spines.values():
    spine.set_visible(False)

ax2.tick_params(axis="x", labelrotation=25)

leg = ax2.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=True, title="Components")
leg.get_frame().set_edgecolor("black")
leg.get_frame().set_linewidth(0.8)

plt.savefig("FigureAB_heatmap_stacked_custompalette.png", dpi=220, bbox_inches="tight")
plt.close()
