# -*- coding: utf-8 -*-
"""
v5 — 2005–2200
A/C keep same (extend x-axis, use real data).
E replaced with YEARLY rose-style share timeline:
  angle = site, radius = year, opacity = share (per year).
Shows two segments: 2005–2025 and 2050–2200, with a visible gap.

Fixes:
- robust Year parsing
- guard against empty segments (prevents the savefig ValueError)
"""

import argparse, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.gridspec import GridSpec
from matplotlib.colors import to_rgba


def main(csv_path: str, out_dir: str):
    # --------------------------
    # Load (robust Year parsing)
    # --------------------------
    raw = pd.read_csv(csv_path)

    # Robust parse Year -> int (strip, to_numeric)
    raw["Year_num"] = pd.to_numeric(raw["Year"].astype(str).str.strip(), errors="coerce")
    raw = raw.dropna(subset=["Year_num"]).copy()
    raw["Year_num"] = raw["Year_num"].astype(int)

    # Keep 2005–2200
    df = raw[(raw["Year_num"] >= 2005) & (raw["Year_num"] <= 2200)].sort_values("Year_num").copy()

    # Site cols + total
    site_cols = [c for c in df.columns if c.endswith("_Pred")]
    total_col = "Total_Pred_SumSites"

    if len(site_cols) == 0:
        raise ValueError("No site columns found. Expect columns ending with '_Pred'.")

    years = df["Year_num"].to_numpy()
    sites = [c.replace("_Pred", "") for c in site_cols]
    vals = df[site_cols].to_numpy(dtype=float)

    # If total column missing, compute it
    if total_col in df.columns:
        total = df[total_col].to_numpy(dtype=float)
    else:
        total = vals.sum(axis=1)

    # Avoid div-by-zero
    total_safe = np.where(total <= 0, 1.0, total)
    shares = vals / total_safe[:, None]  # (nyears, nsites)

    # --------------------------
    # Top-3 by cumulative launches (2005–2200)
    # --------------------------
    cum = vals.sum(axis=0)
    cum_sum = cum.sum() if cum.sum() > 0 else 1.0
    cum_share = cum / cum_sum

    top3_idx = np.argsort(cum)[::-1][:3]
    top3_sites = [sites[i] for i in top3_idx]

    # Asc order for stacking
    order_idx = np.argsort(cum)
    ordered_sites = [sites[i] for i in order_idx]
    ordered_vals = vals[:, order_idx]

    # --------------------------
    # Palette (your provided hex)
    # --------------------------
    SCI = ["#5b687d", "#7da3c4", "#a0d8a1", "#f3e5ab", "#f8c74c", "#f39c12", "#d67d00"]
    HILITE = ["#ff9800", "#b71c1c", "#f44336"]

    # Color mapping: non-top -> SCI (7), top-3 -> HILITE (3)
    site_color = {}
    non_top = [s for s in sites if s not in top3_sites]
    if len(non_top) != 7:
        # Still handle (in case site count changes)
        for i, s in enumerate(non_top):
            site_color[s] = SCI[i % len(SCI)]
    else:
        for s, col in zip(non_top, SCI):
            site_color[s] = col

    for r, s in enumerate(top3_sites):
        site_color[s] = HILITE[r % len(HILITE)]

    ordered_colors = [site_color[s] for s in ordered_sites]

    # --------------------------
    # Matplotlib style
    # --------------------------
    mpl.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "figure.dpi": 200,
        "savefig.dpi": 300,
    })

    # --------------------------
    # Layout
    # --------------------------
    fig = plt.figure(figsize=(15.5, 10.8))
    gs = GridSpec(
        nrows=2, ncols=4, figure=fig,
        height_ratios=[1.2, 1.55],
        width_ratios=[1.0, 1.0, 1.0, 1.0],
        hspace=0.35, wspace=0.35
    )

    # ==========================================================
    # A) Stacked area (2005–2200)
    # ==========================================================
    axA = fig.add_subplot(gs[0, 0:2])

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
        "A  Stacked area — Annual launches by site (2005–2200)\nTop-3 highlighted; total as black contour",
        pad=10
    )
    axA.set_xlabel("Year")
    axA.set_ylabel("Launches / year")
    axA.grid(axis="y", linestyle="--", linewidth=0.4, alpha=0.42)
    axA.spines["top"].set_visible(False)
    axA.spines["right"].set_visible(False)
    axA.set_xlim(years.min(), years.max() + 8)
    axA.set_box_aspect(1)

    # ticks include 2005–2025 and 2050 etc
    tick_candidates = [2005, 2025, 2050, 2100, 2150, 2200]
    axA.set_xticks([t for t in tick_candidates if years.min() <= t <= years.max()])

    # End labels for top-3 at final year (2200)
    end_vals_ordered = ordered_vals[-1, :]
    cum_end = np.cumsum(end_vals_ordered)
    starts = np.r_[0, cum_end[:-1]]
    mid = (starts + cum_end) / 2.0
    order_pos = {s: i for i, s in enumerate(ordered_sites)}

    x_label = years.max() + 1.2
    total_end = total[-1] if total[-1] > 0 else 1.0
    for s in top3_sites:
        j = order_pos[s]
        v_end = end_vals_ordered[j]
        pct = (v_end / total_end) * 100
        axA.text(
            x_label, mid[j],
            f"{s}  {v_end:.0f} ({pct:.1f}%)",
            va="center", ha="left", fontsize=9, color=site_color[s]
        )

    # ==========================================================
    # C) Map inset (2005–2200 cumulative)
    # ==========================================================
    axC = fig.add_subplot(gs[0, 2:4])

    coords = {
        "Florida": (28.5, -80.6),
        "California": (34.7, -120.6),
        "Texas": (28.6, -95.6),
        "New Zealand": (-45.0, 170.0),
        "Alaska": (57.8, -152.4),
        "Virginia": (37.9, -75.5),
        "Kazakhstan": (45.6, 63.3),
        "French": (5.2, -52.8),
        "India": (13.7, 80.2),
        "China(Taiyuan)": (38.8, 111.6),
    }

    sizes = 60 + 1000 * (cum_share / (cum_share.max() if cum_share.max() > 0 else 1.0))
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

    for i, s in enumerate(sites):
        lat, lon = coords.get(s, (np.nan, np.nan))
        axC.scatter(
            lon, lat, s=sizes[i],
            color=site_color[s], alpha=0.90,
            edgecolors="white", linewidths=0.7, zorder=3
        )
        dx, dy = offsets.get(s, (8, 8))
        axC.annotate(
            s, (lon, lat), xytext=(dx, dy), textcoords="offset points",
            fontsize=8.5, ha="left" if dx >= 0 else "right", va="center",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.75)
        )

    axC.set_title("C  Site map — marker size ∝ cumulative contribution (2005–2200)", pad=10)
    axC.set_xlabel("Longitude")
    axC.set_ylabel("Latitude")
    axC.grid(True, linestyle="--", linewidth=0.35, alpha=0.35)
    axC.set_xlim(-170, 180)
    axC.set_ylim(-60, 75)
    axC.set_box_aspect(1)
    axC.spines["top"].set_visible(False)
    axC.spines["right"].set_visible(False)

    # ==========================================================
    # E) Four single-year contribution roses (share by site)
    # Colors MUST match the legend (site_color).
    # Years: 2005, 2025, 2050, 2200
    # ==========================================================
    years_targets = [2005, 2025, 2050, 2200]

    # Bottom row: split into 1x4 polar axes
    subE = gs[1, :].subgridspec(1, 4, wspace=0.35)

    theta = np.linspace(0, 2 * np.pi, len(sites), endpoint=False)
    width = 2 * np.pi / len(sites) * 0.88

    def get_year_row_idx(target_year: int) -> int:
        """Return index of the closest available year in the data."""
        return int(np.argmin(np.abs(years - target_year)))

    # (Optional) Use a consistent radial limit for all four plots
    # so comparisons are visually fair.
    # Compute max share among these 4 target years.
    max_share = 0.0
    for y in years_targets:
        idx = get_year_row_idx(y)
        max_share = max(max_share, float(np.max(shares[idx, :])))

    # Add a little headroom
    rmax = min(1.0, max_share * 1.15 if max_share > 0 else 1.0)

    for k, y in enumerate(years_targets):
        ax = fig.add_subplot(subE[0, k], projection="polar")

        idx = get_year_row_idx(y)
        s = shares[idx, :]  # (nsites,) share in [0,1]

        # Rose bars: radius = share, color = site_color
        for j, site in enumerate(sites):
            ax.bar(
                theta[j],
                s[j],
                width=width,
                bottom=0.0,
                color=site_color[site],  # <<< matches legend
                edgecolor="white",
                linewidth=0.6,
                align="center",
                alpha=0.95
            )

        # styling
        ax.set_title(f"{y}", pad=10, fontsize=10)
        ax.set_ylim(0, rmax)
        ax.set_yticks([])

        # keep site labels minimal (too crowded if all shown)
        # Option 1: show none (clean)
        ax.set_xticks([])

        # Option 2 (if you want labels): show only top-3 sites that year
        # top_idx = np.argsort(s)[::-1][:3]
        # ax.set_xticks(theta[top_idx])
        # ax.set_xticklabels([sites[i] for i in top_idx], fontsize=8)

        ax.grid(True, linestyle="--", linewidth=0.35, alpha=0.35)
        ax.spines["polar"].set_visible(False)

    # Add one shared title for the whole E panel
    fig.text(
        0.5, 0.54,  # you may tweak this slightly depending on your layout
        "E  Snapshot contribution roses — share of global launches by site",
        ha="center", va="center", fontsize=11
    )

    # ==========================================================
    # Legend
    # ==========================================================
    handles = [mpl.patches.Patch(color=site_color[s], label=s) for s in sites]
    fig.legend(
        handles=handles, loc="lower center", ncol=5, frameon=False,
        bbox_to_anchor=(0.5, 0.02), title="Sites (SCI + Yellow Sunset palette)"
    )

    fig.suptitle(
        "Global rocket launch capacity evolution & contributions (2005–2200) — Real data",
        fontsize=14, y=0.985
    )

    # Output
    os.makedirs(out_dir, exist_ok=True)
    png = os.path.join(out_dir, "rocket_launch_composite_2005-2200_v5.png")
    pdf = os.path.join(out_dir, "rocket_launch_composite_2005-2200_v5.pdf")

    fig.savefig(png, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)

    print("Saved:", png)
    print("Saved:", pdf)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="2005-2200.csv", help="Path to 2005-2200.csv")
    ap.add_argument("--out", default=".", help="Output directory")
    args = ap.parse_args()
    main(args.csv, args.out)
