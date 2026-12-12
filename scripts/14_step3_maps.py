"""Step 3 maps from the GeoPackage layers written by 10-11.

b1  BYM2 area risk after design + exposure: posterior relative risk and P(RR > 1), both site types
b2  Network hotspots: hot segments/intersections (network Gi*, FDR) and the top 15 corridors
"""
from __future__ import annotations

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

from config import GPKG, OUTPUTS, log

MAPS = OUTPUTS / "step3" / "maps"
MAPS.mkdir(parents=True, exist_ok=True)


def bym2() -> None:
    boundary = gpd.read_file(GPKG, layer="boundary")
    fig, axes = plt.subplots(2, 2, figsize=(10, 12))
    for row, site in enumerate(("intersections", "segments")):
        g = gpd.read_file(GPKG, layer=f"h3_r8_bym2_{site}")
        ax = axes[row, 0]
        g.plot(ax=ax, column="rr_mean", cmap="RdBu_r", norm=LogNorm(vmin=1 / 4, vmax=4), legend=True,
               legend_kwds={"shrink": 0.6, "label": "posterior mean relative risk"}, edgecolor="white", lw=0.1)
        boundary.boundary.plot(ax=ax, color="#555", lw=0.6)
        ax.set_title(f"{site}: area relative risk (BYM2)", fontsize=10)
        ax.set_axis_off()
        ax = axes[row, 1]
        g.plot(ax=ax, column="p_rr_gt1", cmap="RdBu_r", vmin=0, vmax=1, legend=True,
               legend_kwds={"shrink": 0.6, "label": "P(RR > 1)"}, edgecolor="white", lw=0.1)
        is_hot, is_cold = g["class"].str.startswith("hot"), g["class"].str.startswith("cold")
        g[is_hot | is_cold].boundary.plot(ax=ax, color="k", lw=0.5)
        boundary.boundary.plot(ax=ax, color="#555", lw=0.6)
        hot, cold = int(is_hot.sum()), int(is_cold.sum())
        ax.set_title(f"exceedance probability ({hot} hot, {cold} cold at 0.95; outlined)", fontsize=10)
        ax.set_axis_off()
    fig.suptitle("Crash risk left after road design and exposure, H3 r8 hexagons, 2023-25\n"
                 "(includes cycling volume that Divvy does not measure)", fontsize=11)
    fig.savefig(MAPS / "b1_bym2_relative_risk.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def network() -> None:
    boundary = gpd.read_file(GPKG, layer="boundary")
    seg = gpd.read_file(GPKG, layer="segments_network_gi", columns=["net_gi_class", "geometry"])
    inter = gpd.read_file(GPKG, layer="intersections_network_gi", columns=["net_gi_class", "geometry"])
    cor = gpd.read_file(GPKG, layer="hot_corridors").sort_values("rank").head(15)
    fig, ax = plt.subplots(figsize=(8, 11))
    boundary.boundary.plot(ax=ax, color="#555", lw=0.6)
    seg.plot(ax=ax, color="#dddddd", lw=0.15)
    seg[seg.net_gi_class == "hot"].plot(ax=ax, color="#d7301f", lw=0.8)
    inter[inter.net_gi_class == "hot"].plot(ax=ax, color="#7f0000", markersize=2)
    cor.plot(ax=ax, color="#000000", lw=2.2)
    for _, r in cor.iterrows():
        p = r.geometry.representative_point()
        ax.annotate(f"{int(r['rank'])}", (p.x, p.y), fontsize=7, xytext=(4, 4), textcoords="offset points",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
    ax.set_title("Network Gi* on EB observed/expected (FDR 0.05), 2023-25\n"
                 "red: hot segments; dark dots: hot intersections; black: top 15 corridors by excess crashes",
                 fontsize=9)
    ax.set_axis_off()
    txt = "\n".join(f"{int(r['rank'])}. {r['name'] or 'unnamed'} ({r['length_mi']:.1f} mi, +{r['psi']:.1f})"
                    for _, r in cor.iterrows())
    ax.text(0.01, 0.01, txt, transform=ax.transAxes, fontsize=6.5, va="bottom",
            bbox=dict(fc="white", ec="#999", alpha=0.9))
    fig.savefig(MAPS / "b2_network_hot_corridors.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    bym2()
    network()
    log("maps written")
