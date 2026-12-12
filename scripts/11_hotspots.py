"""Step 3b - Hotspots redone properly: counts vs exposure-adjusted risk, six scales, FDR, network Gi*.

Areal units: square grids 500/1000/2000/4000 ft and H3 r8/r9 (cells with streets only).
For each unit two variables are tested with Getis-Ord Gi* and Local Moran's I (999 permutations):
  count   all bicycle crashes 2018-2025 (what the term paper mapped)
  sir_eb  Empirical-Bayes-smoothed standardised ratio  observed / expected, 2023-2025, where
          expected = NB_full predictions (exposure, road design) summed over the unit's sites
Significance: raw p < 0.05 and Benjamini-Hochberg false-discovery-rate control (q = 0.05).

Scale sensitivity (MAUP): every crash carries the id of its cell at every scale, so agreement
between scales is measured at crash level (share of crashes in hot cells, Cohen's kappa).

Network hotspots: Gi* on the site EB ratio (EB / expected, i.e. a smoothed SIR) with network contiguity (segments that share a node;
intersections joined by a street), then contiguous hot segments are merged into corridors.
"""
from __future__ import annotations

import json
import warnings

import esda
import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from esda.smoothing import Empirical_Bayes
from libpysal.weights import W, Queen
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import cohen_kappa_score

from config import GPKG, GRID_SIZES_FT, H3_RESOLUTIONS, OUTPUTS, PROCESSED, log

warnings.filterwarnings("ignore")
OUT = OUTPUTS / "step3"
MAPS = OUT / "maps"
MAPS.mkdir(parents=True, exist_ok=True)
PERM = 999
SEED = 42
UNITS = [f"grid_{s}ft" for s in GRID_SIZES_FT] + [f"h3_r{r}" for r in H3_RESOLUTIONS]


def classify_gi(gi, q=0.05, analytical=False):
    # Permutation p-values cannot reach FDR significance when there are ~10^5 tests (min p = 1/(perm+1)),
    # so the network tests use the analytical normal p-values (as in ArcGIS Hot Spot Analysis).
    p = gi.p_norm if analytical else gi.p_sim
    thr_fdr = esda.fdr(p, q)
    hot_raw = (gi.Zs > 0) & (p < 0.05)
    hot_fdr = (gi.Zs > 0) & (p <= thr_fdr)
    cold_fdr = (gi.Zs < 0) & (p <= thr_fdr)
    cls = np.select([hot_fdr, cold_fdr], ["hot", "cold"], "ns")
    return cls, hot_raw, hot_fdr


def classify_lisa(lm, q=0.05):
    thr = esda.fdr(lm.p_sim, q)
    lab = {1: "HH", 2: "LH", 3: "LL", 4: "HL"}
    return np.where(lm.p_sim <= thr, pd.Series(lm.q).map(lab).values, "ns")


def site_points(layer: str, cols: list) -> gpd.GeoDataFrame:
    g = gpd.read_file(GPKG, layer=layer)[cols + ["geometry"]]
    g["geometry"] = g.geometry.representative_point()
    return g


def areal(sites: gpd.GeoDataFrame) -> tuple[pd.DataFrame, dict]:
    rows, flags = [], {}
    cr = pd.read_parquet(PROCESSED / "crash_level.parquet")
    for unit in UNITS:
        g = gpd.read_file(GPKG, layer=unit)[["cell_id", "crashes", "road_mi", "geometry"]]
        j = gpd.sjoin(sites, g[["cell_id", "geometry"]], predicate="within")
        agg = j.groupby("cell_id").agg(obs_23_25=("crashes_2023_25", "sum"), exp_23_25=("mu_nb", "sum"))
        g = g.merge(agg, left_on="cell_id", right_index=True, how="left").fillna({"obs_23_25": 0, "exp_23_25": 0})
        g = g[(g.road_mi > 0) & (g.exp_23_25 > 0)].reset_index(drop=True)
        w = Queen.from_dataframe(g, use_index=False, silence_warnings=True)
        g["sir_raw"] = g.obs_23_25 / g.exp_23_25
        g["sir_eb"] = np.asarray(Empirical_Bayes(g.obs_23_25.values, g.exp_23_25.values).r).ravel()
        res = {"unit": unit, "cells": len(g)}
        for var in ("crashes", "sir_eb"):
            y = g[var].values.astype(float)
            gi = esda.G_Local(y, w, star=True, transform="B", permutations=PERM, seed=SEED)
            g[f"gi_{var}_z"], g[f"gi_{var}_p"] = gi.Zs, gi.p_sim
            g[f"gi_{var}_class"], hot_raw, hot_fdr = classify_gi(gi)
            w.transform = "r"
            lm = esda.Moran_Local(y, w, permutations=PERM, seed=SEED)
            g[f"lisa_{var}"] = classify_lisa(lm)
            res[f"{var}_hot_p05"] = int(hot_raw.sum())
            res[f"{var}_hot_fdr"] = int(hot_fdr.sum())
            res[f"{var}_HH_fdr"] = int((g[f"lisa_{var}"] == "HH").sum())
            hot_ids = set(g.cell_id[hot_fdr])
            col = unit
            flags[(unit, var)] = cr[col].isin(hot_ids).values
            res[f"{var}_share_crashes_in_hot"] = float(flags[(unit, var)].mean())
        both = (g.gi_crashes_class == "hot") & (g.gi_sir_eb_class == "hot")
        either = (g.gi_crashes_class == "hot") | (g.gi_sir_eb_class == "hot")
        res["jaccard_hot_count_vs_sir"] = float(both.sum() / max(either.sum(), 1))
        rows.append(res)
        g.to_file(GPKG, layer=f"hotspots_{unit}", driver="GPKG")
        log(f"   {unit}: {len(g):,} cells | count hot {res['crashes_hot_p05']} (p<.05) -> {res['crashes_hot_fdr']} (FDR)"
            f" | SIR hot {res['sir_eb_hot_fdr']} (FDR) | Jaccard {res['jaccard_hot_count_vs_sir']:.2f}")
    return pd.DataFrame(rows), flags


def scale_agreement(flags: dict) -> pd.DataFrame:
    out = []
    for var in ("crashes", "sir_eb"):
        for a in UNITS:
            for b in UNITS:
                out.append({"variable": var, "unit_a": a, "unit_b": b,
                            "kappa": cohen_kappa_score(flags[(a, var)], flags[(b, var)])})
    return pd.DataFrame(out)


def network_gi(layer: str, key: str, value: str) -> gpd.GeoDataFrame:
    g = gpd.read_file(GPKG, layer=layer).reset_index(drop=True)
    # Gi* needs a non-negative variable: the EB ratio (EB / expected) is the site-level smoothed SIR
    g["eb_ratio"] = g.eb / g.mu_nb
    if layer.startswith("segments"):
        seg = gpd.read_file(GPKG, layer="segments", ignore_geometry=True)[["edge_id", "u", "v"]]
        g = g.merge(seg, on="edge_id", how="left")
        ends = pd.concat([g[["u"]].rename(columns={"u": "node"}).assign(i=g.index),
                          g[["v"]].rename(columns={"v": "node"}).assign(i=g.index)])
        pairs = ends.merge(ends, on="node")
    else:
        e = gpd.read_file(GPKG, layer="segments", ignore_geometry=True)[["u", "v"]]
        pos = pd.Series(g.index, index=g.node_id)
        e = e[e.u.isin(pos.index) & e.v.isin(pos.index)]
        pairs = pd.DataFrame({"i_x": pos[e.u].values, "i_y": pos[e.v].values})
        pairs = pd.concat([pairs, pairs.rename(columns={"i_x": "i_y", "i_y": "i_x"})])
    pairs = pairs[pairs.i_x != pairs.i_y].drop_duplicates(["i_x", "i_y"])
    neigh = pairs.groupby("i_x").i_y.apply(list).to_dict()
    neigh = {i: neigh.get(i, []) for i in g.index}
    w = W(neigh, silence_warnings=True)
    y = g[value].values.astype(float)
    gi = esda.G_Local(y, w, star=True, transform="B", permutations=0)
    g["net_gi_z"], g["net_gi_p"] = gi.Zs, gi.p_norm
    g["net_gi_class"], _, _ = classify_gi(gi, analytical=True)
    return g, pairs


def corridors(seg: gpd.GeoDataFrame, pairs: pd.DataFrame) -> gpd.GeoDataFrame:
    hot = seg.net_gi_class.eq("hot").values
    p = pairs[hot[pairs.i_x.values] & hot[pairs.i_y.values]]
    n = len(seg)
    A = coo_matrix((np.ones(len(p)), (p.i_x, p.i_y)), shape=(n, n))
    _, lab = connected_components(A, directed=False)
    s = seg[hot].assign(corridor=lab[hot])
    c = s.dissolve("corridor", aggfunc={"length_ft": "sum", "crashes_2023_25": "sum", "mu_nb": "sum", "psi": "sum",
                                        "name": lambda x: x.dropna().mode().iloc[0] if x.notna().any() else None})
    c = c[c.length_ft >= 1000].sort_values("psi", ascending=False).reset_index()
    c["length_mi"] = c.length_ft / 5280
    c["rank"] = np.arange(1, len(c) + 1)
    return c


def maps(summary: pd.DataFrame, kappa: pd.DataFrame) -> None:
    boundary = gpd.read_file(GPKG, layer="boundary")
    for unit in ("grid_4000ft", "h3_r8"):
        g = gpd.read_file(GPKG, layer=f"hotspots_{unit}")
        fig, axes = plt.subplots(1, 2, figsize=(11, 7.5))
        for ax, var, title in ((axes[0], "crashes", "Gi* on crash counts 2018-25 (term-paper method)"),
                               (axes[1], "sir_eb", "Gi* on EB observed/expected 2023-25")):
            boundary.boundary.plot(ax=ax, color="#555", lw=0.6)
            col = g[f"gi_{var}_class"].map({"hot": "#d7301f", "cold": "#2166ac", "ns": "#eeeeee"})
            g.plot(ax=ax, color=col, edgecolor="white", lw=0.1)
            ax.set_title(title, fontsize=10)
            ax.set_axis_off()
        fig.suptitle(f"{unit}: FDR-controlled hotspots (red) and coldspots (blue)")
        fig.savefig(MAPS / f"h1_gi_count_vs_sir_{unit}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, var in zip(axes, ("crashes", "sir_eb")):
        m = kappa[kappa.variable == var].pivot(index="unit_a", columns="unit_b", values="kappa").loc[UNITS, UNITS]
        im = ax.imshow(m.values, vmin=0, vmax=1, cmap="viridis")
        ax.set_xticks(range(len(UNITS)), UNITS, rotation=45, ha="right", fontsize=7)
        ax.set_yticks(range(len(UNITS)), UNITS, fontsize=7)
        for i in range(len(UNITS)):
            for j in range(len(UNITS)):
                ax.text(j, i, f"{m.values[i, j]:.2f}", ha="center", va="center", fontsize=6, color="w")
        ax.set_title(f"Crash-level agreement of hotspot membership ({var})", fontsize=9)
    fig.colorbar(im, ax=axes, shrink=0.7, label="Cohen's kappa")
    fig.savefig(MAPS / "h2_scale_agreement_kappa.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    log("areal hotspots")
    sites = pd.concat([site_points("segments_screening", ["crashes_2023_25", "mu_nb"]),
                       site_points("intersections_screening", ["crashes_2023_25", "mu_nb"])], ignore_index=True)
    summary, flags = areal(sites)
    summary.to_csv(OUT / "hotspots_areal_summary.csv", index=False)
    kappa = scale_agreement(flags)
    kappa.to_csv(OUT / "hotspots_scale_kappa.csv", index=False)

    log("network Gi* on EB excess")
    seg, pairs = network_gi("segments_screening", "edge_id", "eb_ratio")
    seg.to_file(GPKG, layer="segments_network_gi", driver="GPKG")
    cor = corridors(seg, pairs)
    cor.to_file(GPKG, layer="hot_corridors", driver="GPKG")
    cor.drop(columns="geometry").head(30).to_csv(OUT / "hot_corridors_top30.csv", index=False)
    inter, _ = network_gi("intersections_screening", "node_id", "eb_ratio")
    inter.to_file(GPKG, layer="intersections_network_gi", driver="GPKG")
    net = {"segments_hot_fdr": int((seg.net_gi_class == "hot").sum()),
           "segments_hot_miles": float(seg.loc[seg.net_gi_class == "hot", "length_ft"].sum() / 5280),
           "corridors_ge_1000ft": len(cor),
           "intersections_hot_fdr": int((inter.net_gi_class == "hot").sum())}
    (OUT / "hotspots_network_summary.json").write_text(json.dumps(net, indent=2))
    log(f"   {json.dumps(net)}")
    log("   top corridors: " + "; ".join(f"{r['name']} ({r['length_mi']:.1f} mi, excess {r['psi']:.1f})"
                                       for _, r in cor.head(8).iterrows()))
    maps(summary, kappa)
    log("done")


if __name__ == "__main__":
    main()
