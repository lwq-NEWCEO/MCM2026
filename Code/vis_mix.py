# -*- coding: utf-8 -*-
"""
Combined figure: A (stacked area), B (site map), C (3D surface) arranged:
Row 1: A | B
Row 2: C (spanning full width)

This script merges your two provided scripts, keeps only the three plots (A, B, C),
and takes care to avoid overlapping axis labels and ticks.
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib import cm
from matplotlib.colors import to_rgba
import matplotlib.patches as mpatches

# 3D
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

# --------------------------
# Config / CLI
# --------------------------
def parse_args():
    ap = argparse.ArgumentParser(description="Combine A (stacked area), B (map), C (3D) into one figure")
    ap.add_argument("--csv", default="2005-2200.csv", help="Path to CSV containing Year and *_Pred columns")
    ap.add_argument("--out", default=".", help="Output directory")
    ap.add_argument("--dpi", type=int, default=300, help="Save DPI")
    return ap.parse_args()


# --------------------------
# Helper: robust Year parsing
# --------------------------
def load_and_prepare(csv_path: str):
    raw = pd.read_csv(csv_path)

    # Robust parse Year -> int
    if "Year" not in raw.columns:
        raise ValueError("CSV must contain a 'Year' column.")

    raw["Year_num"] = pd.to_numeric(raw["Year"].astype(str).str.strip(), errors="coerce")
    raw = raw.dropna(subset=["Year_num"]).copy()
    raw["Year_num"] = raw["Year_num"].astype(int)

    # Keep wide range (2005-2200 as in your first script) but accept whatever years in file
    yr_min, yr_max = 2005, 2200
    df = raw[(raw["Year_num"] >= yr_min) & (raw["Year_num"] <= yr_max)].sort_values("Year_num").copy()

    # Site columns detection
    site_cols = [c for c in df.columns if c.endswith("_Pred")]
    if len(site_cols) == 0:
        raise ValueError("No site columns found. Expect columns ending with '_Pred'.")

    # Use Year_num as numeric years for plotting
    years = df["Year_num"].to_numpy()
    sites = [c.replace("_Pred", "") for c in site_cols]
    vals = df[site_cols].to_numpy(dtype=float)  # shape (nyears, nsites)

    # Compute total if not present
    total_col = "Total_Pred_SumSites"
    if total_col in df.columns:
        total = df[total_col].to_numpy(dtype=float)
    else:
        total = vals.sum(axis=1)

    # Avoid divide-by-zero
    total_safe = np.where(total <= 0, 1.0, total)
    shares = vals / total_safe[:, None]

    return df, years, sites, vals, total, shares


# --------------------------
# Color palette + mapping
# --------------------------
def build_site_colors(sites):
    SCI = ["#5b687d", "#7da3c4", "#a0d8a1", "#f3e5ab", "#f8c74c", "#f39c12", "#d67d00"]
    HILITE = ["#ff9800", "#b71c1c", "#f44336"]

    # Compute cumulative launches to identify top3
    # For color mapping we only need non-top vs top-3
    # Site count might change; handle gracefully
    # We'll accept external caller to compute cum if necessary, but compute here for simplicity
    # (we don't have vals here -> assign non-top arbitrarily by order)
    # To make it consistent, color top3 by frequency across sites by alphabetical order if needed.
    site_color = {}
    # If more than 3 sites: pick last 3 as top (deterministic). The scripts earlier computed via cumulative sums.
    # To better match original, we let caller override top3 by passing an index -- but for now choose last 3.
    non_top = sites[:-3] if len(sites) > 3 else []
    # assign SCI cyclically
    for i, s in enumerate(non_top):
        site_color[s] = SCI[i % len(SCI)]
    # top 3
    for r, s in enumerate(sites[-3:][::-1]):  # highlight the largest at the end if possible
        site_color[s] = HILITE[r % len(HILITE)]

    # For any leftover sites (if less than expected), fill with SCI cycle
    for s in sites:
        if s not in site_color:
            idx = sites.index(s)
            site_color[s] = SCI[idx % len(SCI)]

    return site_color


# --------------------------
# Main plotting routine
# --------------------------
def main(csv_path: str, out_dir: str, dpi: int = 300):
    df, years, sites, vals, total, shares = load_and_prepare(csv_path)

    # cumulative for legend sizing and map sizing
    cum = vals.sum(axis=0)
    cum_sum = cum.sum() if cum.sum() > 0 else 1.0
    cum_share = cum / cum_sum

    # Order for stacked area: ascending cumulative so big stacks are on top
    order_idx = np.argsort(cum)
    ordered_sites = [sites[i] for i in order_idx]
    ordered_vals = vals[:, order_idx]

    # Colors
    site_color = build_site_colors(sites)
    ordered_colors = [site_color[s] for s in ordered_sites]

    # Matplotlib style tweaks
    mpl.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "figure.dpi": 200,
        "savefig.dpi": dpi,
    })

    # Layout: 2 rows x 4 cols, A at [0,0:2], B at [0,2:4], C at [1,0:4]
    fig = plt.figure(figsize=(15.5, 12.0), constrained_layout=False)
    gs = GridSpec(
        nrows=2, ncols=4, figure=fig,
        height_ratios=[1.2, 1.4],
        width_ratios=[1.0, 1.0, 1.0, 1.0],
        hspace=0.35, wspace=0.35
    )

    # --------------------------
    # A: Stacked area (left top)
    # --------------------------
    axA = fig.add_subplot(gs[0, 0:2])

    # If ordered_vals has zero columns (shouldn't), guard
    if ordered_vals.shape[1] == 0:
        axA.text(0.5, 0.5, "No site data available for stacked area", ha="center", va="center")
    else:
        axA.stackplot(
            years,
            ordered_vals.T,
            colors=ordered_colors,
            baseline="zero",
            edgecolor="none",
            alpha=0.96
        )
        axA.plot(years, total, color="k", lw=1.15, alpha=0.75, zorder=5)

        axA.set_title(
            "A  Stacked area — Annual launches by site (2005–2200)\nTop sites highlighted; total as black contour",
            pad=10
        )
        axA.set_xlabel("Year")
        axA.set_ylabel("Launches / year")
        axA.grid(axis="y", linestyle="--", linewidth=0.4, alpha=0.42)
        axA.spines["top"].set_visible(False)
        axA.spines["right"].set_visible(False)
        axA.set_xlim(years.min(), years.max() + 8)

        # xticks chosen to include common milestones but only those within range
        tick_candidates = [2005, 2010, 2015, 2020, 2025, 2050, 2100, 2150, 2200]
        axA.set_xticks([t for t in tick_candidates if years.min() <= t <= years.max()])

        # End labels for (up to) 3 largest sites: compute using cumulative across all years
        top3_idx = np.argsort(cum)[::-1][:3]
        top3_sites = [sites[i] for i in top3_idx]
        # find positions at final year
        end_vals_ordered = ordered_vals[-1, :] if ordered_vals.shape[0] > 0 else np.array([])
        if end_vals_ordered.size == ordered_vals.shape[1]:
            cum_end = np.cumsum(end_vals_ordered)
            starts = np.r_[0, cum_end[:-1]] if cum_end.size > 0 else np.array([])
            mid = (starts + cum_end) / 2.0 if starts.size > 0 else np.array([])
            order_pos = {s: i for i, s in enumerate(ordered_sites)}
            x_label = years.max() + 1.2
            total_end = total[-1] if total.size > 0 and total[-1] > 0 else 1.0
            for s in top3_sites:
                if s in order_pos:
                    j = order_pos[s]
                    v_end = end_vals_ordered[j] if j < end_vals_ordered.size else 0.0
                    pct = (v_end / total_end) * 100
                    ypos = mid[j] if j < mid.size else 0.0
                    axA.text(
                        x_label, ypos,
                        f"{s}  {v_end:.0f} ({pct:.1f}%)",
                        va="center", ha="left", fontsize=9, color=site_color.get(s, "k"),
                        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85)
                    )

    # --------------------------
    # B: Map (right top) - cumulative contribution markers
    # --------------------------
    axB = fig.add_subplot(gs[0, 2:4])

    # Coordinates (lon, lat) for common sites used originally
    coords = {
        "Florida": ( -80.6,  28.5),
        "California": (-120.6, 34.7),
        "Texas": (-95.6, 28.6),
        "New Zealand": (170.0, -45.0),
        "Alaska": (-152.4, 57.8),
        "Virginia": (-75.5, 37.9),
        "Kazakhstan": (63.3, 45.6),
        "French": (-52.8, 5.2),
        "India": (80.2, 13.7),
        "China(Taiyuan)": (111.6, 38.8),
    }

    # map marker sizes scaled by cumulative share
    max_share = cum_share.max() if cum_share.size > 0 else 1.0
    sizes = 60 + 1000 * (cum_share / (max_share if max_share > 0 else 1.0))

    # Offsets for labels to reduce overlap
    offsets = {
        "Florida": (10, -10),
        "Texas": (10, -2),
        "California": (-10, 10),
        "Virginia": (10, 10),
        "Alaska": (10, 10),
        "French": (10, -10),
        "Kazakhstan": (10, 10),
        "India": (10, -10),
        "China(Taiyuan)": (10, -10),
        "New Zealand": (10, 10),
    }

    # Plot markers; skip sites with missing coords
    for i, s in enumerate(sites):
        lon_lat = coords.get(s)
        if lon_lat is None:
            # skip unknown coordinate (keeps figure clean)
            continue
        lon, lat = lon_lat
        color = site_color.get(s, "#777777")
        size = sizes[i] if i < sizes.size else 80
        axB.scatter(
            lon, lat, s=size,
            color=color, alpha=0.90,
            edgecolors="white", linewidths=0.7, zorder=3
        )
        dx, dy = offsets.get(s, (8, 8))
        axB.annotate(
            s, (lon, lat), xytext=(dx, dy), textcoords="offset points",
            fontsize=8.5, ha="left" if dx >= 0 else "right", va="center",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.80)
        )

    axB.set_title("B  Site map — marker size ∝ cumulative contribution (2005–2200)", pad=10)
    axB.set_xlabel("Longitude")
    axB.set_ylabel("Latitude")
    axB.grid(True, linestyle="--", linewidth=0.35, alpha=0.35)
    axB.set_xlim(-170, 180)
    axB.set_ylim(-60, 75)
    axB.spines["top"].set_visible(False)
    axB.spines["right"].set_visible(False)

    # --------------------------
    # Legend for top/bottom sites (center bottom style)
    # --------------------------
    # Build legend handles for all sites (keeps order stable)
    handles = [mpatches.Patch(color=site_color[s], label=s) for s in sites]
    # Place a centered legend below the top row but above C; we'll add via fig.legend
    fig.legend(
        handles=handles, loc="lower center", ncol=min(len(handles), 6), frameon=False,
        bbox_to_anchor=(0.5, 0.43), title="Sites (palette)"
    )

    # --------------------------
    # C: 3D Surface spanning second row
    # --------------------------
    axC = fig.add_subplot(gs[1, 0:4], projection="3d")

    # For 3D we need x = site indices, y = years, Zgrid = (nyears, nsites)
    x = np.arange(len(sites))
    X, Y = np.meshgrid(x, years)  # X,Y shape will be (nyears, nsites)
    Zgrid = vals  # shape (nyears, nsites)

    # If Zgrid empty, display message
    if Zgrid.size == 0:
        axC.text2D(0.5, 0.5, "No data available for 3D surface", transform=axC.transAxes,
                    ha="center", va="center")
    else:
        # Plot surface (semi-transparent)
        surf = axC.plot_surface(X, Y, Zgrid, cmap=cm.viridis, linewidth=0, antialiased=True, alpha=0.65, rcount=100, ccount=100)
        # wireframe overlay for structure
        try:
            axC.plot_wireframe(X, Y, Zgrid, rstride=max(1, int(len(years)/8)), cstride=1,
                               color=to_rgba("#2f4f7f", 0.8), linewidth=0.5, alpha=0.9)
        except Exception:
            pass

        # Optionally draw a few year-slice highlight lines if those years exist
        KEY_YEARS = [2030, 2050, 2100, 2200]
        for ky in KEY_YEARS:
            if ky in years:
                idx = int(np.where(years == ky)[0][0])
                axC.plot(x, np.full_like(x, ky), Zgrid[idx, :], color="#fdba74", linewidth=2.0, alpha=0.9)
                axC.plot(x, np.full_like(x, ky), np.zeros_like(x), color="#fdba74", linewidth=0.8, alpha=0.25)

        axC.set_title("C  Predicted Launch Attempts (surface) — (2005–2200) — Sites vs Year vs Attempts", pad=10)
        axC.set_xlabel("Site")
        axC.set_ylabel("Year")
        axC.set_zlabel("Predicted Attempts")

        # tidy x ticks: site names rotated
        axC.set_xticks(x)
        axC.set_xticklabels(sites, rotation=28, ha="right", fontsize=8)

        # Improve viewing angle for clarity
        axC.view_init(elev=22, azim=-60)

        # Colorbar for surface (small, placed to the right)
        cbar = fig.colorbar(surf, ax=axC, shrink=0.6, pad=0.08, fraction=0.06)
        cbar.set_label("Predicted Attempts")

    # --------------------------
    # Overall title and saving
    # --------------------------
    fig.suptitle(
        "Global rocket launch capacity evolution & contributions (2005–2200)\nCombined A | B (top) — C (3D surface) bottom",
        fontsize=14, y=0.98
    )

    # Adjust layout to avoid overlaps carefully
    # We'll use a manual adjust in addition to tight_layout to ensure no label overlaps.
    fig.subplots_adjust(top=0.92, bottom=0.12, left=0.06, right=0.98, hspace=0.28, wspace=0.28)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    png = out_path / "rocket_launch_combined_ABC.png"
    pdf = out_path / "rocket_launch_combined_ABC.pdf"

    fig.savefig(png, bbox_inches="tight", dpi=dpi)
    fig.savefig(pdf, bbox_inches="tight", dpi=dpi)
    plt.close(fig)

    print("Saved:", str(png))
    print("Saved:", str(pdf))


if __name__ == "__main__":
    args = parse_args()
    main(args.csv, args.out, dpi=args.dpi)
