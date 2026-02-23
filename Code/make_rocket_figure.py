# -*- coding: utf-8 -*-
"""
v3 — Move E label upward to avoid covering the bottom radial mini-plots.
Palette: SCI + Yellow Sunset (provided hex codes).
"""
import argparse, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.gridspec import GridSpec

def main(csv_path: str, out_dir: str):
    raw = pd.read_csv(csv_path)
    raw["Year_num"] = pd.to_numeric(raw["Year"], errors="coerce")
    raw = raw.dropna(subset=["Year_num"]).copy()
    raw["Year_num"] = raw["Year_num"].astype(int)

    df = raw[(raw["Year_num"]>=2050) & (raw["Year_num"]<=2200)].sort_values("Year_num").copy()
    site_cols = [c for c in df.columns if c.endswith("_Pred")]
    total_col = "Total_Pred_SumSites"

    years = df["Year_num"].to_numpy()
    sites = [c.replace("_Pred","") for c in site_cols]
    vals = df[site_cols].to_numpy(dtype=float)
    total = df[total_col].to_numpy(dtype=float)

    cum = vals.sum(axis=0)
    cum_share = cum / cum.sum()
    top3_idx = np.argsort(cum)[::-1][:3]
    top3_sites = [sites[i] for i in top3_idx]

    order_idx = np.argsort(cum)  # ascending
    ordered_sites = [sites[i] for i in order_idx]
    ordered_vals = vals[:, order_idx]

    # --- Palette (from your images) ---
    SCI = ["#b71c1c","#469EB4","#FA5C5C","#CBE99D","#F5FBB1","#FEE89A","#FDB96A"]
    HILITE = ["#ff9800","#fb8c00","#f57c00"]

    site_color = {}
    non_top = [s for s in sites if s not in top3_sites]
    for s, col in zip(non_top, SCI):
        site_color[s] = col
    for r, s in enumerate(top3_sites):
        site_color[s] = HILITE[r]
    ordered_colors = [site_color[s] for s in ordered_sites]

    mpl.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "figure.dpi": 200,
        "savefig.dpi": 300,
    })

    fig = plt.figure(figsize=(15.5, 10.8))
    gs = GridSpec(nrows=3, ncols=4, figure=fig,
                  height_ratios=[1.20, 1.05, 1.55],
                  width_ratios=[1.0, 1.0, 1.0, 1.0],
                  hspace=0.42, wspace=0.35)

    # A) Stacked area (NOT streamgraph)
    axA = fig.add_subplot(gs[0, 0:2])

    # --- stacked area: bottom filled, top envelope = total ---
    axA.stackplot(
        years,
        ordered_vals.T,
        colors=ordered_colors,
        baseline="zero",  # <<< 핵심：从0起堆叠，非wiggle
        edgecolor="none",
        alpha=0.96
    )

    # total contour (top boundary)
    axA.plot(years, total, color="k", lw=1.15, alpha=0.75, zorder=5)

    axA.set_title(
        "A  Stacked area — Annual launches by site (2050–2200)\nTop-3 highlighted; total as black contour",
        pad=10
    )
    axA.set_xlabel("Year")
    axA.set_ylabel("Launches / year")
    axA.grid(axis="y", linestyle="--", linewidth=0.4, alpha=0.42)
    axA.spines["top"].set_visible(False)
    axA.spines["right"].set_visible(False)
    axA.set_xlim(years.min(), years.max() + 8)
    axA.set_box_aspect(1)

    # --- End labels for top-3 (consistent with ordered stacking) ---
    end_vals_ordered = ordered_vals[-1, :]  # shape: (n_sites,)
    cum_end = np.cumsum(end_vals_ordered)
    starts = np.r_[0, cum_end[:-1]]
    mid = (starts + cum_end) / 2.0

    # map site -> index in ordered arrays
    order_idx = {s: i for i, s in enumerate(ordered_sites)}

    x_label = years.max() + 1.2
    total_2200 = total[-1] if total[-1] > 0 else 1.0

    for s in top3_sites:
        j = order_idx[s]  # use ordered index
        v_end = end_vals_ordered[j]
        pct = (v_end / total_2200) * 100
        axA.text(
            x_label,
            mid[j],
            f"{s}  {v_end:.0f} ({pct:.1f}%)",
            va="center",
            ha="left",
            fontsize=9,
            color=site_color[s]
        )

    # C) Map inset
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
    sizes = 60 + 1000*(cum_share / cum_share.max())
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
        axC.scatter(lon, lat, s=sizes[i], color=site_color[s], alpha=0.90,
                    edgecolors="white", linewidths=0.7, zorder=3)
        dx, dy = offsets.get(s, (8, 8))
        axC.annotate(s, (lon, lat), xytext=(dx, dy), textcoords="offset points",
                     fontsize=8.5, ha="left" if dx >= 0 else "right", va="center",
                     bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.75))
    axC.set_title("C  Site map — marker size ∝ cumulative contribution (2050–2200)", pad=10)
    axC.set_xlabel("Longitude")
    axC.set_ylabel("Latitude")
    axC.grid(True, linestyle="--", linewidth=0.35, alpha=0.35)
    axC.set_xlim(-170, 180)
    axC.set_ylim(-60, 75)
    axC.set_box_aspect(1)
    axC.spines["top"].set_visible(False)
    axC.spines["right"].set_visible(False)


    # E) Radial decade profiles (within-site distribution)
    sub = gs[2, :].subgridspec(2, 5, wspace=0.35, hspace=0.55)
    dec_bins = np.arange(2050, 2210, 10)
    dec_labels = [f"{b}s" for b in dec_bins[:-1]]
    dec_idx = pd.cut(years, bins=dec_bins, labels=dec_labels, include_lowest=True, right=False)
    dec_counts = pd.DataFrame(0.0, index=sites, columns=dec_labels)
    for yi in range(len(years)):
        lab = dec_idx[yi]
        if pd.isna(lab):
            continue
        dec_counts.loc[:, lab] += vals[yi, :]

    for k, s in enumerate(sites):
        ax = fig.add_subplot(sub[k//5, k%5], projection="polar")
        v = dec_counts.loc[s].to_numpy()
        vn = (v / v.sum()) if v.sum() > 0 else v
        theta_centers = np.linspace(0, 2*np.pi, len(vn), endpoint=False)
        width = 2*np.pi/len(vn) * 0.92
        radii = 0.18 + 0.78*vn / (vn.max() if vn.max() > 0 else 1)
        ax.bar(theta_centers, radii, width=width, bottom=0.0,
               color=site_color[s], alpha=0.92, edgecolor="none")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(s, fontsize=9, pad=7)
        ax.text(0.0, 0.02, "2050s→", transform=ax.transAxes, fontsize=7, ha="left", va="bottom", alpha=0.75)

    # IMPORTANT: label moved UP to avoid covering plots
    fig.text(0.5, 0.395,
             "E  Radial decade profiles — within-site distribution across decades (each ring shows how a site's launches are spread over 2050s…2190s)",
             ha="center", va="center", fontsize=10)

    handles = [mpl.patches.Patch(color=site_color[s], label=s) for s in sites]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, 0.03), title="Sites (SCI + Yellow Sunset palette)")

    fig.suptitle("Global rocket launch capacity evolution & contributions (2050–2200) — Real data", fontsize=14, y=0.985)

    os.makedirs(out_dir, exist_ok=True)
    png = os.path.join(out_dir, "rocket_launch_composite_2050-2200_v3.png")
    pdf = os.path.join(out_dir, "rocket_launch_composite_2050-2200_v3.pdf")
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
