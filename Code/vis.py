# combine_ABC_layout.py
# -*- coding: utf-8 -*-
"""
Combine three plots into one figure with layout:
Row 0: A (left) | C (right)
Row 1: Legend (left) | B map (right)

Legend placed in the lower-left cell (spanning left half), arranged with ncol=3 (three columns per row).
B (map) placed on the lower-right cell and kept reasonably large.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.gridspec import GridSpec
import matplotlib.patches as mpatches
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

# ---------------------------
# Config
# ---------------------------
DEFAULT_CSV = "2005-2200.csv"  # change if needed
OUT_DIR = Path("figs")
OUT_DIR.mkdir(exist_ok=True)

# Simple color mapping helper (adjust as you like)
SITE_PALETTE = [
    "#3b556f", "#6fa0c8", "#a0d6a0", "#f3e8b5", "#f7c94a",
    "#f2992a", "#d66d00", "#d9534f", "#f57c00", "#8e44ad"
]


def build_site_colors(sites):
    """Return dict mapping site->color (cycle if more sites than palette)."""
    palette = SITE_PALETTE
    out = {}
    for i, s in enumerate(sites):
        out[s] = palette[i % len(palette)]
    return out


def load_data(csv_path):
    df = pd.read_csv(csv_path)
    if "Year" not in df.columns:
        raise ValueError("CSV must contain 'Year' column.")
    # detect site columns ending with _Pred
    site_cols = [c for c in df.columns if c.endswith("_Pred")]
    if len(site_cols) == 0:
        raise ValueError("No site columns found. Expect columns ending with '_Pred'.")
    years = pd.to_numeric(df["Year"], errors="coerce").astype(int).to_numpy()
    vals = df[site_cols].to_numpy(dtype=float)  # (n_years, n_sites)
    sites = [c.replace("_Pred", "") for c in site_cols]
    # total (if exists) else compute
    if "Total_Pred_SumSites" in df.columns:
        total = pd.to_numeric(df["Total_Pred_SumSites"], errors="coerce").to_numpy(dtype=float)
    else:
        total = vals.sum(axis=1)
    return years, sites, vals, total


def plot_combined(csv_path: str, out_dir: str, dpi: int = 200):
    years, sites, vals, total = load_data(csv_path)
    site_colors = build_site_colors(sites)

    # reorder sites for stacked area so that small stacks are at bottom (visual niceness)
    cum = vals.sum(axis=0)
    order_idx = np.argsort(cum)  # ascending
    ordered_sites = [sites[i] for i in order_idx]
    ordered_vals = vals[:, order_idx]
    ordered_colors = [site_colors[s] for s in ordered_sites]

    # Figure + GridSpec:
    # 2 rows x 4 cols, with:
    # Row0: A at cols 0:2, C at cols 2:4
    # Row1: Legend at cols 0:2, B at cols 2:4
    fig = plt.figure(figsize=(16.5, 11.0))
    # Give more width to the right half to keep B large: width_ratios left to right
    gs = GridSpec(nrows=2, ncols=4, figure=fig,
                  width_ratios=[1.0, 1.0, 1.3, 1.3],
                  height_ratios=[1.2, 1.0],
                  wspace=0.28, hspace=0.32)

    # ---------------------------
    # A: Stacked area (top-left, spans 2 cols)
    # ---------------------------
    axA = fig.add_subplot(gs[0, 0:2])
    axA.stackplot(years, ordered_vals.T, colors=ordered_colors, edgecolor='none', alpha=0.96)
    axA.plot(years, total, color="k", lw=1.1, alpha=0.8, zorder=5)
    axA.set_title("A  Stacked area — Annual launches by site (2005–2200)", pad=8)
    axA.set_xlabel("Year")
    axA.set_ylabel("Launches / year")
    axA.grid(axis="y", linestyle="--", linewidth=0.35, alpha=0.45)
    axA.spines["top"].set_visible(False)
    axA.spines["right"].set_visible(False)
    axA.set_xlim(years.min(), years.max() + 6)
    # choose xticks reasonably spaced
    tick_candidates = [2005, 2025, 2050, 2100, 2150, 2200]
    axA.set_xticks([t for t in tick_candidates if years.min() <= t <= years.max()])
    # avoid label overlap
    for lbl in axA.get_xticklabels():
        lbl.set_rotation(12)
        lbl.set_ha("right")

    # ---------------------------
    # C: 3D Surface (top-right, spans 2 cols)
    # ---------------------------
    axC = fig.add_subplot(gs[0, 2:4], projection="3d")
    x = np.arange(len(sites))
    X, Y = np.meshgrid(x, years)
    Z = vals  # shape (nyears, nsites)
    # surface
    surf = axC.plot_surface(X, Y, Z, cmap=cm.viridis, linewidth=0, antialiased=True, alpha=0.7, rcount=100, ccount=100)
    # wireframe (sparse)
    try:
        axC.plot_wireframe(X, Y, Z, rstride=max(1, int(len(years)/8)), cstride=1, color="#2f4f7f", linewidth=0.5, alpha=0.75)
    except Exception:
        pass
    # year slices highlight (if present)
    KEY_YEARS = [2030, 2050, 2100, 2200]
    for ky in KEY_YEARS:
        if ky in years:
            idx = int(np.where(years == ky)[0][0])
            axC.plot(x, np.full_like(x, ky), Z[idx, :], color="#fdba74", linewidth=1.8, alpha=0.9)
    axC.set_title("C  Predicted Launch Attempts (surface) — Sites vs Year vs Attempts", pad=6)
    #axC.set_xlabel("Site")
    #axC.set_ylabel("Year")
    #axC.set_zlabel("Predicted Attempts")
    axC.set_xticks(x)
    axC.set_xticklabels(sites, rotation=22, ha="right", fontsize=8)
    axC.view_init(elev=22, azim=-60)
    cbar = fig.colorbar(surf, ax=axC, shrink=0.6, pad=0.06, fraction=0.06)
    cbar.set_label("Predicted Attempts")

    # ---------------------------
    # Legend panel (bottom-left, spans 2 cols)
    # We'll create a dedicated axes for legend (no visible axes) to the left of B.
    # ---------------------------
    axLeg = fig.add_subplot(gs[1, 0:2])
    axLeg.axis("off")  # hide axes - only used to host legend

    # build legend handles in the original site order (or ordered_sites)
    # choose to show in ordered_sites so colors match stacked area
    handles = [mpatches.Patch(color=site_colors[s], label=s) for s in ordered_sites]
    # place legend inside this axes, centered
    # ncol=3 => "上一行三个" (three columns per legend row)
    leg = axLeg.legend(handles=handles, loc="center", ncol=3, frameon=False, title="Sites (palette)")
    # Increase title font size a little
    if leg and leg.get_title():
        leg.get_title().set_fontsize(10)

    # ---------------------------
    # B: Map panel (bottom-right, spans 2 cols)
    # Note: to keep B large, we've given it the same two-column width as C above.
    # ---------------------------
    axB = fig.add_subplot(gs[1, 2:4])
    # For map markers we need coordinates. Provide a fallback mapping; if your CSV has coordinates, adapt accordingly.
    # Example coords (lon, lat) for a number of sites (adjust names to match your site names)
    coords = {
        "Florida": (-80.6, 28.5),
        "California": (-120.6, 34.7),
        "Texas": (-97.16, 25.99),
        "Virginia": (-75.5, 37.9),
        "Alaska": (-152.3, 57.4),
        "New Zealand": (170.0, -45.0),
        "Kazakhstan": (63.3, 45.6),
        "French": (-52.8, 5.2),
        "India": (78.0, 17.0),
        "China(Taiyuan)": (111.6, 38.8),
    }

    # compute cumulative shares for sizing
    cum_by_site = vals.sum(axis=0)
    # align cum_by_site with sites order
    # build mapping site->cum
    site_to_cum = {s: cum_by_site[i] for i, s in enumerate(sites)}
    # sizes scaled
    cum_vals = np.array([site_to_cum.get(s, 0.0) for s in sites])
    if cum_vals.max() > 0:
        sizes = 80 + 1200 * (cum_vals / cum_vals.max())
    else:
        sizes = np.full(len(sites), 100.0)

    # plot markers for sites that have coords known
    for i, s in enumerate(sites):
        lonlat = coords.get(s)
        if lonlat is None:
            continue
        lon, lat = lonlat
        axB.scatter(lon, lat, s=sizes[i], color=site_colors.get(s, "#777777"),
                    edgecolors="white", linewidths=0.7, alpha=0.95, zorder=4)
        # small offset label to avoid overlap
        axB.annotate(s, (lon, lat), xytext=(8, 6), textcoords="offset points",
                     fontsize=8.5, ha="left", va="center",
                     bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.85))

    axB.set_title("B  Site map — marker size ∝ cumulative contribution (2005–2200)")
    axB.set_xlabel("Longitude")
    axB.set_ylabel("Latitude")
    axB.grid(True, linestyle="--", linewidth=0.32, alpha=0.32)
    axB.set_xlim(-170, 180)
    axB.set_ylim(-60, 75)
    axB.spines["top"].set_visible(False)
    axB.spines["right"].set_visible(False)

    # ---------------------------
    # Final adjustments & save
    # ---------------------------
    fig.suptitle("Global rocket launch capacity evolution & contributions (2005–2200)  — Layout: A | C (top), legend | B (bottom)",
                 fontsize=13, y=0.98)
    # tighten and ensure no overlaps
    fig.subplots_adjust(top=0.92, bottom=0.08, left=0.04, right=0.98)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    png = out_path / "combined_ABC_layout.png"
    pdf = out_path / "combined_ABC_layout.pdf"
    fig.savefig(png, bbox_inches="tight", dpi=dpi)
    fig.savefig(pdf, bbox_inches="tight", dpi=dpi)
    plt.close(fig)
    print("Saved:", png)
    print("Saved:", pdf)


# ---------------------------
# CLI
# ---------------------------
if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Combine A,B,C with custom layout (A & C top; legend & B bottom).")
    p.add_argument("--csv", default=DEFAULT_CSV, help="CSV input path (must contain Year and *_Pred columns)")
    p.add_argument("--out", default=str(OUT_DIR), help="Output directory")
    p.add_argument("--dpi", type=int, default=200, help="dpi for saved figures")
    args = p.parse_args()
    plot_combined(args.csv, args.out, dpi=args.dpi)
