import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.colors import LinearSegmentedColormap

# Plot 3 deps
import geopandas as gpd
from shapely.geometry import Point
import contextily as cx


# =========================
# Config
# =========================
CSV_PATH = "2026-2200.csv"   # <- change if needed
OUT_DIR = Path("figs")
OUT_DIR.mkdir(exist_ok=True)

# Basemap provider options (toggle here)
#   "voyager"  -> rich road/terrain feel (close to “google-like”)
#   "osm"      -> classic OSM
#   "positron" -> clean paper-style
BASEMAP_PROVIDER = "voyager"   # <- switch: "voyager" | "osm" | "positron"

# US sites to annotate
US_SITES = ["Alaska", "California", "Florida", "Texas", "Virginia"]

# Approximate coordinates (lon, lat)
US_COORDS = {
    "Alaska": (-152.3, 57.4),
    "California": (-120.6, 34.7),
    "Florida": (-80.6, 28.5),
    "Texas": (-97.16, 25.99),
    "Virginia": (-75.5, 37.9),
}

# Key year slices for 3D plot
KEY_YEARS = [2030, 2050, 2100, 2200]

# Palette from your provided RGB codes
PALETTE_RGB = [
    (78, 98, 171),   # deep blue
    (70, 158, 180),  # teal
    (135, 207, 164), # mint
    (203, 233, 157), # light green
    (245, 251, 177), # pale yellow
    (254, 232, 154), # warm yellow
    (253, 185, 106)  # orange
]
PALETTE = [tuple(np.array(c) / 255.0) for c in PALETTE_RGB]


# =========================
# Helpers
# =========================
def pick_basemap(name: str):
    name = name.lower().strip()
    if name == "voyager":
        return cx.providers.CartoDB.Voyager
    if name == "positron":
        return cx.providers.CartoDB.Positron
    if name == "osm":
        return cx.providers.OpenStreetMap.Mapnik
    raise ValueError("BASEMAP_PROVIDER must be one of: voyager | osm | positron")


def gradient_fill(ax, x, y, y0=0.0, colors=((0, 0, 0), (1, 1, 1)), alpha=1.0, zorder=1):
    """
    Vertical gradient fill under curve y(x) down to baseline y0.
    Implemented via imshow + clip_path.
    """
    cmap = LinearSegmentedColormap.from_list("grad_custom", list(colors))
    x = np.asarray(x)
    y = np.asarray(y)

    verts = np.concatenate([
        np.column_stack([x, y]),
        np.column_stack([x[::-1], np.full_like(x, y0)])
    ])
    path = MplPath(verts)
    patch = PathPatch(path, facecolor="none")
    ax.add_patch(patch)

    ymin = min(y0, float(np.min(y)))
    ymax = float(np.max(y))

    grad = np.linspace(0, 1, 512).reshape(512, 1)
    im = ax.imshow(
        grad,
        extent=[float(x.min()), float(x.max()), ymin, ymax],
        origin="lower",
        aspect="auto",
        cmap=cmap,
        alpha=alpha,
        zorder=zorder
    )
    im.set_clip_path(patch)
    return im


def smooth_series(x, y, smoothness=2000):
    """
    Prefer spline smoothing; fallback to interpolation if scipy not available.
    """
    try:
        from scipy.interpolate import UnivariateSpline
        spline = UnivariateSpline(x, y, s=smoothness)
        xfine = np.linspace(x.min(), x.max(), 2400)
        yfine = spline(xfine)
        return xfine, yfine
    except Exception:
        xfine = np.linspace(x.min(), x.max(), 2400)
        yfine = np.interp(xfine, x, y)
        return xfine, yfine


# =========================
# Load data
# =========================
df = pd.read_csv(CSV_PATH)

site_cols = [c for c in df.columns if c.endswith("_Pred") and c != "Total_Pred_SumSites"]
sites = [c.replace("_Pred", "") for c in site_cols]
years = df["Year"].to_numpy()
Z = df[site_cols].to_numpy()  # (n_years, n_sites)


# =========================
# Plot 1: 3D Surface + Wireframe + Year Slices
# =========================
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

x = np.arange(len(sites))
X, Y = np.meshgrid(x, years)
Zgrid = Z

fig = plt.figure(figsize=(14.0, 6.8))
ax = fig.add_subplot(111, projection="3d")

# surface (semi-transparent)
surf = ax.plot_surface(X, Y, Zgrid, cmap=cm.viridis, linewidth=0, antialiased=True, alpha=0.55)

# wireframe overlay
ax.plot_wireframe(X, Y, Zgrid, rstride=6, cstride=1, color=PALETTE[0], linewidth=0.55, alpha=0.90)

# year slice lines
for ky in KEY_YEARS:
    if ky in df["Year"].values:
        idx = int(np.where(years == ky)[0][0])
        ax.plot(x, np.full_like(x, ky), Zgrid[idx, :], color=PALETTE[6], linewidth=2.4, alpha=0.98)
        ax.plot(x, np.full_like(x, ky), np.zeros_like(x), color=PALETTE[6], linewidth=1.0, alpha=0.30)

ax.set_title("Predicted Launch Attempts (2026–2200): Surface + Wireframe + Year Slices")
ax.set_xlabel("Site")
ax.set_ylabel("Year")
ax.set_zlabel("Predicted Attempts")

ax.set_xticks(x)
ax.set_xticklabels(sites, rotation=28, ha="right", fontsize=8)
fig.colorbar(surf, ax=ax, shrink=0.62, pad=0.08, label="Predicted Attempts")

plt.tight_layout()
plt.savefig(OUT_DIR / "plot_1_3d_surface_wire_slices.png", dpi=260)
plt.close(fig)


# =========================
# Plot 2: Global 2005–2200 Smooth Curve + 3-Stop Gradient Fill
# =========================
hist = pd.DataFrame({
    "Year": [2005,2006,2007,2008,2009,2010,2011,2012,2013,2014,2015,2016,2017,2018,2019,2020,2021,2022,2023,2024,2025],
    "Global": [55,67,68,69,78,74,84,78,81,93,86,85,91,114,102,114,145,186,222,259,324]
})
future = df[["Year", "Total_Pred_SumSites"]].rename(columns={"Total_Pred_SumSites": "Global"})
global_df = pd.concat([hist, future], ignore_index=True)

xg = global_df["Year"].to_numpy(dtype=float)
yg = global_df["Global"].to_numpy(dtype=float)

xfine, yfine = smooth_series(xg, yg, smoothness=2000)

fig, ax = plt.subplots(figsize=(13.2, 5.4))
gradient_fill(ax, xfine, yfine, y0=0, colors=(PALETTE[0], PALETTE[3], PALETTE[6]), alpha=0.88, zorder=1)
ax.plot(xfine, yfine, linewidth=2.8, color=PALETTE[0], zorder=3)
ax.scatter(xg, yg, s=18, color=PALETTE[0], alpha=0.35, zorder=4)

ax.set_title("Global Attempts (2005–2200): Smoothed Curve with 3-Stop Gradient Fill")
ax.set_xlabel("Year")
ax.set_ylabel("Global Attempts")
ax.set_xlim(2005, 2200)
ax.set_ylim(0, max(float(yg.max()), float(np.max(yfine))) * 1.05)
ax.grid(True, alpha=0.25)

plt.tight_layout()
plt.savefig(OUT_DIR / "plot_2_global_gradient.png", dpi=260)
plt.close(fig)


# =========================
# Plot 3: US Basemap (tiles) + Rectangular Bars for 2050
# =========================
# Extract 2050 values for selected sites
row2050 = df[df["Year"] == 2050].iloc[0]
vals2050 = {s: float(row2050[f"{s}_Pred"]) for s in US_SITES}

# Build GeoDataFrame (WGS84 -> Web Mercator)
gdf = gpd.GeoDataFrame(
    {
        "site": US_SITES,
        "value": [vals2050[s] for s in US_SITES],
        "lon": [US_COORDS[s][0] for s in US_SITES],
        "lat": [US_COORDS[s][1] for s in US_SITES],
    },
    geometry=[Point(US_COORDS[s][0], US_COORDS[s][1]) for s in US_SITES],
    crs="EPSG:4326",
).to_crs(epsg=3857)  # meters

basemap = pick_basemap(BASEMAP_PROVIDER)

fig, ax = plt.subplots(figsize=(13.0, 8.2))

# set view bounds with padding
xmin, ymin, xmax, ymax = gdf.total_bounds
pad_x = (xmax - xmin) * 0.35 + 150000
pad_y = (ymax - ymin) * 0.35 + 150000
ax.set_xlim(xmin - pad_x, xmax + pad_x)
ax.set_ylim(ymin - pad_y, ymax + pad_y)

# add basemap tiles
cx.add_basemap(ax, source=basemap, zoom=4, alpha=1.0)

maxv = max(vals2050.values())

# Make bars larger and clearer (meters)
bar_width_m = 500000   # thicker
max_bar_h_m = 5000000  # taller
base_offset_m = 20000

for i, row in gdf.iterrows():
    x0 = row.geometry.x
    y0 = row.geometry.y
    v = float(row["value"])
    h = max_bar_h_m * (v / maxv)

    rect = Rectangle(
        (x0 - bar_width_m / 2, y0 + base_offset_m),
        bar_width_m,
        h,
        facecolor=PALETTE[i % len(PALETTE)],
        edgecolor="black",
        linewidth=1.5,
        alpha=0.95,
        zorder=6,
    )
    ax.add_patch(rect)

    ax.scatter([x0], [y0], s=70, color="black", zorder=7)

    ax.text(
        x0 + bar_width_m * 0.70,
        y0 + base_offset_m + h * 0.5,
        f"{row['site']}\n{v:.1f}",
        fontsize=10,
        va="center",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", alpha=0.82),
        zorder=8,
    )

ax.set_title(f"US Launch Sites (2050): Predicted Attempts with Basemap + Bars ({BASEMAP_PROVIDER})")
ax.set_axis_off()

plt.tight_layout()
plt.savefig(OUT_DIR / "plot_3_us_basemap_bars_2050.png", dpi=300)
plt.close(fig)

print(f"Done. Figures saved to: {OUT_DIR.resolve()}")
