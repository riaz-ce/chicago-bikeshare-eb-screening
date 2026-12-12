"""Step 2c - Put the model results back into the GIS database and map them.

New GeoPackage layers
  crashes_severity     crash points + spatial-CV predicted P(KA) + SHAP of the GIS variables
  h3_r8_severity       per hexagon: crashes, observed KA share, mean predicted KA, mean SHAP of GIS vars
  h3_r8_screening      per hexagon: observed crashes, NB expected, EB, PSI (segments + intersections)
Maps in outputs/step2/maps
"""
from __future__ import annotations

import json

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import GPKG, OUTPUTS, PROCESSED, log

OUT = OUTPUTS / "step2"
MAPS = OUT / "maps"
MAPS.mkdir(parents=True, exist_ok=True)
MIN_CRASHES = 15  # hexagons with fewer crashes are not mapped for severity


def save(fig, name):
    fig.savefig(MAPS / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    log(f"   {name}")


def hex_map(ax, boundary, hexes, col, title, cmap="viridis", diverging=False):
    boundary.boundary.plot(ax=ax, color="#555", lw=0.6)
    kw = {}
    if diverging:
        v = np.nanpercentile(np.abs(hexes[col]), 95)
        kw = {"vmin": -v, "vmax": v}
    hexes.plot(ax=ax, column=col, cmap=cmap, legend=True, legend_kwds={"shrink": 0.5}, **kw,
               missing_kwds={"color": "#f0f0f0"})
    ax.set_title(title, fontsize=10)
    ax.set_axis_off()


def severity_layers(boundary, hexes) -> dict:
    cr = gpd.read_file(GPKG, layer="crashes")[["crash_record_id", "kabco", "y_ka", "h3_r8", "location_type",
                                               "bike_facility_at_crash", "geometry"]]
    pred = pd.read_parquet(PROCESSED / "severity_y_ka_predictions.parquet")
    cr = cr.merge(pred, on="crash_record_id", how="inner")
    cr.to_file(GPKG, layer="crashes_severity", driver="GPKG")
    shap_cols = [c for c in pred.columns if c.startswith("shap_y_ka_")]
    agg = cr.groupby("h3_r8").agg(crashes=("y_ka", "size"), ka_observed=("y_ka", "mean"),
                                  ka_predicted=("p_y_ka_spatialcv", "mean"),
                                  **{c.replace("shap_y_ka_", "shap_"): (c, "mean") for c in shap_cols})
    agg = agg[agg.crashes >= MIN_CRASHES]
    h = hexes[["cell_id", "geometry"]].merge(agg, left_on="cell_id", right_index=True, how="inner")
    h.to_file(GPKG, layer="h3_r8_severity", driver="GPKG")

    fig, axes = plt.subplots(1, 2, figsize=(11, 7.5))
    hex_map(axes[0], boundary, h, "ka_observed", "Observed share of fatal/serious (KA)", "Reds")
    hex_map(axes[1], boundary, h, "ka_predicted", "Mean predicted P(KA), spatial CV", "Reds")
    fig.suptitle(f"Cyclist injury severity by H3 r8 hexagon (cells with >= {MIN_CRASHES} crashes)")
    save(fig, "s1_severity_observed_vs_predicted.png")

    imp = pd.read_csv(OUT / "severity_y_ka_shap_importance.csv", index_col=0)
    gis_top = [v for v in imp[imp.source == "GIS"].index[:4] if f"shap_{v}" in h]
    fig, axes = plt.subplots(1, len(gis_top), figsize=(4.2 * len(gis_top), 6))
    for ax, v in zip(np.atleast_1d(axes), gis_top):
        hex_map(ax, boundary, h, f"shap_{v}", f"mean SHAP: {v}", "RdBu_r", diverging=True)
    fig.suptitle("Mean SHAP of GIS variables per hexagon: where their values raise (red) or lower (blue) predicted KA risk\n(descriptive; spatially varying effects are tested in Step 3)")
    save(fig, "s2_severity_shap_gis_maps.png")
    return {"hexes_mapped": len(h), "corr_obs_pred": float(h[["ka_observed", "ka_predicted"]].corr().iloc[0, 1])}


def screening_layers(boundary, hexes) -> dict:
    seg = gpd.read_file(GPKG, layer="segments_screening")
    inter = gpd.read_file(GPKG, layer="intersections_screening")
    cols = ["crashes_2023_25", "mu_nb", "eb", "psi"]
    pieces = []
    for g in (seg, inter):
        pts = g[cols + ["geometry"]].copy()
        pts["geometry"] = pts.geometry.representative_point()
        pieces.append(gpd.sjoin(pts, hexes[["cell_id", "geometry"]], predicate="within"))
    j = pd.concat(pieces)
    agg = j.groupby("cell_id")[cols].sum()
    h = hexes[["cell_id", "road_mi", "geometry"]].merge(agg, left_on="cell_id", right_index=True, how="left").fillna(0)
    h.to_file(GPKG, layer="h3_r8_screening", driver="GPKG")

    k = int(0.1 * len(h))
    top_count = set(h.nlargest(k, "crashes_2023_25").cell_id)
    top_psi = set(h.nlargest(k, "psi").cell_id)
    jacc = len(top_count & top_psi) / len(top_count | top_psi)

    fig, axes = plt.subplots(1, 2, figsize=(11, 7.5))
    hex_map(axes[0], boundary, h, "crashes_2023_25", "Observed crashes 2023-25 (count hotspots)", "Reds")
    hex_map(axes[1], boundary, h, "psi", "Excess crashes (EB - expected): PSI", "RdBu_r", diverging=True)
    fig.suptitle(f"Counts vs exposure-adjusted excess; top-10% hexagon overlap (Jaccard) = {jacc:.2f}")
    save(fig, "f1_count_vs_psi_h3.png")

    fig, ax = plt.subplots(figsize=(7, 9))
    boundary.boundary.plot(ax=ax, color="#555", lw=0.6)
    seg.plot(ax=ax, color="#e0e0e0", lw=0.15)
    seg[seg.screen_top1pct == 1].plot(ax=ax, color="#d7301f", lw=1.6, label="top 1% segments by PSI")
    inter[inter.screen_top1pct == 1].plot(ax=ax, color="#08519c", markersize=6, label="top 1% intersections by PSI")
    ax.legend(loc="lower left", fontsize=8, frameon=False)
    ax.set_title("Network screening: sites with the largest Empirical-Bayes excess (2023-25)", fontsize=10)
    ax.set_axis_off()
    save(fig, "f2_network_screening_top1pct.png")
    return {"jaccard_top10pct_count_vs_psi": jacc}


def main() -> None:
    boundary = gpd.read_file(GPKG, layer="boundary")
    hexes = gpd.read_file(GPKG, layer="h3_r8")
    summary = {"severity": severity_layers(boundary, hexes), "screening": screening_layers(boundary, hexes)}
    (OUT / "gis_outputs_summary.json").write_text(json.dumps(summary, indent=2))
    log(json.dumps(summary))


if __name__ == "__main__":
    main()
