"""Step 1f - Quick-look maps to check the integrated GIS database (outputs/maps/*.png)."""
from __future__ import annotations

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

from config import GPKG, GRID_SIZES_FT, MAPS, log

SEV_COLORS = {"O": "#bdbdbd", "C": "#fdd49e", "B": "#fc8d59", "A": "#d7301f", "K": "#000000"}
FAC_COLORS = {"off_street": "#1b7837", "protected": "#5aae61", "buffered": "#2166ac",
              "painted": "#67a9cf", "greenway": "#c2a5cf", "shared": "#f4a582"}


def base_ax(boundary, title):
    fig, ax = plt.subplots(figsize=(7, 9))
    boundary.boundary.plot(ax=ax, color="#555", lw=0.6)
    ax.set_title(title, fontsize=11)
    ax.set_axis_off()
    return fig, ax


def save(fig, name):
    fig.savefig(MAPS / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    log(f"   {name}")


def main() -> None:
    boundary = gpd.read_file(GPKG, layer="boundary")
    cr = gpd.read_file(GPKG, layer="crashes")
    seg = gpd.read_file(GPKG, layer="segments")

    fig, ax = base_ax(boundary, f"Bicycle crashes 2018-2025 by cyclist injury (KABCO), n = {len(cr):,}")
    seg.plot(ax=ax, color="#e5e5e5", lw=0.2)
    for k in ["O", "C", "B", "A", "K"]:
        sub = cr[cr.kabco == k]
        sub.plot(ax=ax, color=SEV_COLORS[k], markersize=1.5 if k in "OCB" else 4, label=f"{k} ({len(sub):,})")
    ax.legend(loc="lower left", fontsize=8, markerscale=3, frameon=False)
    save(fig, "01_crashes_kabco.png")

    fig, ax = base_ax(boundary, "Cyclist exposure: routed Divvy trips per year on each segment")
    s = seg[seg.divvy_trips_yr > 0].sort_values("divvy_trips_yr")
    s.plot(ax=ax, column="divvy_trips_yr", cmap="viridis", norm=LogNorm(vmin=10, vmax=s.divvy_trips_yr.max()),
           lw=np.clip(np.log10(s.divvy_trips_yr + 1) / 2, 0.2, 2.5), legend=True,
           legend_kwds={"shrink": 0.5, "label": "trips / year (log)"})
    save(fig, "02_divvy_exposure.png")

    fig, ax = base_ax(boundary, "Bike facilities (current, City + OSM)")
    seg.plot(ax=ax, color="#e5e5e5", lw=0.2)
    for f, col in FAC_COLORS.items():
        sub = seg[seg.fac_current == f]
        if len(sub):
            sub.plot(ax=ax, color=col, lw=1.0, label=f"{f} ({sub.length_ft.sum() / 5280:,.0f} mi)")
    ax.legend(loc="lower left", fontsize=8, frameon=False)
    save(fig, "03_bike_facilities.png")

    hexes = gpd.read_file(GPKG, layer="h3_r8")
    fig, axes = plt.subplots(1, 2, figsize=(12, 8))
    for ax, col, title in ((axes[0], "crashes", "Crash count (what the term paper mapped)"),
                           (axes[1], "crashes_per_m_bikemi", "Crashes per million Divvy bike-miles")):
        boundary.boundary.plot(ax=ax, color="#555", lw=0.6)
        hexes.plot(ax=ax, column=col, cmap="magma_r", scheme="quantiles", k=5, legend=True,
                   missing_kwds={"color": "#f0f0f0", "label": "too little exposure"},
                   legend_kwds={"loc": "lower left", "fontsize": 7, "frameon": False})
        ax.set_title(title, fontsize=11)
        ax.set_axis_off()
    fig.suptitle("Counts vs exposure-adjusted rates on H3 resolution-8 hexagons", fontsize=12)
    save(fig, "04_count_vs_rate_h3.png")

    fig, axes = plt.subplots(1, len(GRID_SIZES_FT), figsize=(4 * len(GRID_SIZES_FT), 6))
    for ax, size in zip(axes, GRID_SIZES_FT):
        g = gpd.read_file(GPKG, layer=f"grid_{size}ft")
        boundary.boundary.plot(ax=ax, color="#555", lw=0.5)
        g.plot(ax=ax, column="crashes_per_sqmi_yr", cmap="Reds", scheme="quantiles", k=5)
        ax.set_title(f"{size} ft grid ({len(g):,} cells)", fontsize=10)
        ax.set_axis_off()
    fig.suptitle("Scale sensitivity (MAUP): crash density per sq mi per year", fontsize=12)
    save(fig, "05_grid_sensitivity.png")


if __name__ == "__main__":
    main()
