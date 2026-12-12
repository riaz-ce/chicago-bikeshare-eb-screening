"""Step 3d - Sensitivity analyses for the crash-frequency results.

A. Intersection radius: a crash is an intersection crash if within R ft of a street junction,
   R = 50 / 75 (base) / 100 / 150. NB_full is refitted; key IRRs and the stability of the top-1%
   screening list (Jaccard vs base) are reported.
B. Exposure routing: Divvy trips routed on plain shortest paths instead of the cyclist-preference
   cost (run 04_divvy_exposure.py with EXPOSURE_VARIANT=shortest first).
C. Longer window with time-varying bike facilities: segment-year panel 2018-2025, facility taken
   from the City snapshot in force each year.
     C1 pooled NB with year fixed effects
     C2 conditional (fixed-effects) Poisson: compares each segment with itself before/after its
        facility changed, so everything constant about the segment (exposure, design, location)
        drops out. The closest this data gets to a before/after evaluation.
"""
from __future__ import annotations

import importlib
import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.discrete.conditional_models import ConditionalPoisson

from config import FACILITY_RANK, GPKG, INTERIM, OUTPUTS, PROCESSED, SEGMENT_MAX_SNAP_FT, log

warnings.filterwarnings("ignore")
freq = importlib.import_module("08_frequency_model")
OUT = OUTPUTS / "step3"
KEY_VARS = {"segments": ["log_divvy", "log_aadt", "fac_protected", "fac_buffered", "fac_painted", "fac_greenway"],
            "intersections": ["log_divvy", "log_aadt", "signal", "legs_4", "legs_5p", "bus_stops_250ft"]}
SNAP_OF_YEAR = {2018: "fac_2019", 2019: "fac_2019", 2020: "fac_2020", 2021: "fac_2021", 2022: "fac_2022",
                2023: "fac_2023plus", 2024: "fac_2023plus", 2025: "fac_2023plus"}


def assign_locations(radius: float) -> pd.DataFrame:
    cr = gpd.read_file(GPKG, layer="crashes")[["crash_record_id", "year", "y_ka", "geometry"]]
    junc = gpd.read_file(GPKG, layer="intersections")[["node_id", "geometry"]]
    seg = gpd.read_file(GPKG, layer="segments")[["edge_id", "geometry"]]
    jn = gpd.sjoin_nearest(cr, junc, how="left", max_distance=radius)
    jn = jn[~jn.index.duplicated()]
    je = gpd.sjoin_nearest(cr, seg, how="left", max_distance=SEGMENT_MAX_SNAP_FT)
    je = je[~je.index.duplicated()]
    out = pd.DataFrame(cr.drop(columns="geometry"))
    out["node_id"], out["edge_id"] = jn.node_id, je.edge_id
    out["location_type"] = np.select([out.node_id.notna(), out.edge_id.notna()], ["intersection", "segment"], "unmatched")
    return out


def fit_and_screen(site, gdf, X, cr) -> tuple[dict, set]:
    key = "edge_id" if site == "segments" else "node_id"
    loc = "segment" if site == "segments" else "intersection"
    y = freq.crash_counts(cr[cr.location_type == loc], key, freq.YEARS).reindex(gdf[key].values).fillna(0).y.values
    offset = gdf.log_len_mi.values + np.log(len(freq.YEARS))
    res = freq.fit_nb(X, y, offset)
    mu = freq.predict_nb(res, X, offset)
    psi = freq.eb(y, mu, float(res.params.iloc[-1])) - mu
    top = set(gdf[key].values[np.argsort(-psi)[: int(0.01 * len(psi))]])
    ci = res.conf_int()
    row = {"crashes": int(y.sum()), "alpha": float(res.params.iloc[-1])}
    for v in KEY_VARS[site]:
        if v in res.params:
            row[v] = f"{np.exp(res.params[v]):.3f} [{np.exp(ci.loc[v, 0]):.3f}-{np.exp(ci.loc[v, 1]):.3f}]"
    return row, top


def radius_and_routing() -> pd.DataFrame:
    rows = []
    loaded = {s: (freq.load_segments if s == "segments" else freq.load_intersections)(None)[:2]
              for s in ("segments", "intersections")}
    base_top = {}
    for radius in (75, 50, 100, 150):
        cr = assign_locations(radius)
        for site, (gdf, X) in loaded.items():
            row, top = fit_and_screen(site, gdf, X, cr)
            if radius == 75:
                base_top[site] = top
            row.update({"analysis": f"radius {radius} ft", "site": site,
                        "jaccard_top1pct_vs_base": len(top & base_top[site]) / len(top | base_top[site])})
            rows.append(row)
            log(f"   radius {radius:3d} {site:13s} crashes {row['crashes']:,}  Jaccard {row['jaccard_top1pct_vs_base']:.2f}  "
                + "  ".join(f"{k} {row[k]}" for k in KEY_VARS[site][:3] if k in row))

    alt = INTERIM / "divvy_edge_exposure_shortest.parquet"
    if alt.exists():
        cr = assign_locations(75)
        ex = pd.read_parquet(alt).set_index("edge_id").divvy_trips_yr
        edges = gpd.read_file(INTERIM / "network.gpkg", layer="edges", ignore_geometry=True)[["edge_id", "u", "v"]]
        edges["trips"] = edges.edge_id.map(ex).fillna(0)
        entering = pd.concat([edges[["u", "trips"]].rename(columns={"u": "n"}),
                              edges[["v", "trips"]].rename(columns={"v": "n"})]).groupby("n").trips.sum() / 2
        for site, (gdf, X) in loaded.items():
            X2 = X.copy()
            t = (gdf.edge_id.map(ex) if site == "segments" else gdf.node_id.map(entering)).fillna(0).values
            X2["log_divvy"], X2["no_divvy"] = np.log1p(t), (t == 0).astype(float)
            row, top = fit_and_screen(site, gdf, X2, cr)
            row.update({"analysis": "shortest-path exposure", "site": site,
                        "jaccard_top1pct_vs_base": len(top & base_top[site]) / len(top | base_top[site])})
            rows.append(row)
            log(f"   shortest-path {site:13s} Jaccard {row['jaccard_top1pct_vs_base']:.2f}  "
                + "  ".join(f"{k} {row[k]}" for k in KEY_VARS[site][:3] if k in row))
    else:
        log("   (shortest-path exposure file missing: run EXPOSURE_VARIANT=shortest 04_divvy_exposure.py)")
    return pd.DataFrame(rows)


def panel() -> pd.DataFrame:
    log("C. segment-year panel 2018-2025 with time-varying facilities")
    gdf, X, _ = freq.load_segments(None)
    seg = gpd.read_file(GPKG, layer="segments", ignore_geometry=True).set_index("edge_id")
    cr = pd.read_parquet(PROCESSED / "crash_level.parquet")
    cr = cr[cr.location_type == "segment"]
    counts = cr.groupby(["edge_id", "year"]).size()
    static = X.drop(columns=[c for c in X if c.startswith("fac_")])
    years = range(2018, 2026)
    frames = []
    for yr in years:
        fac = gdf.edge_id.map(seg[SNAP_OF_YEAR[yr]]).fillna("none")
        osm_off = gdf.edge_id.map(seg.fac_osm).eq("off_street")
        fac[osm_off & (fac.map(FACILITY_RANK) < FACILITY_RANK["off_street"])] = "off_street"
        f = static.copy()
        f["edge_id"], f["year"], f["fac"] = gdf.edge_id.values, yr, fac.values
        f["log_len_mi"] = gdf.log_len_mi.values
        f["y"] = [counts.get((e, yr), 0) for e in gdf.edge_id.values]
        frames.append(f)
    P = pd.concat(frames, ignore_index=True)
    fac_d = pd.get_dummies(P.fac, prefix="fac", dtype=float).drop(columns="fac_none")
    yr_d = pd.get_dummies(P.year, prefix="yr", dtype=float).drop(columns="yr_2018")
    changed = P.groupby("edge_id").fac.nunique().gt(1)
    log(f"   {len(P):,} segment-years, {int(P.y.sum()):,} crashes; {int(changed.sum()):,} segments changed facility")

    rows = []
    Xp = pd.concat([P[static.columns], fac_d, yr_d], axis=1)
    r1 = freq.fit_nb(Xp, P.y.values.astype(float), P.log_len_mi.values)
    ci = r1.conf_int()
    for v in fac_d.columns:
        rows.append({"analysis": "C1 pooled NB 2018-25, year FE", "term": v, "IRR": np.exp(r1.params[v]),
                     "lo": np.exp(ci.loc[v, 0]), "hi": np.exp(ci.loc[v, 1]), "p": r1.pvalues[v]})
    # C2: within-segment estimate; only segments with >= 1 crash carry information
    keep = P.edge_id.isin(P.loc[P.y > 0, "edge_id"].unique())
    Xc = pd.concat([fac_d[keep], yr_d[keep]], axis=1)
    Xc = Xc.loc[:, Xc.std() > 0]
    r2 = ConditionalPoisson(P.y[keep].values, Xc.values, groups=P.edge_id[keep].values).fit(disp=0)
    params = pd.Series(r2.params, index=Xc.columns)
    ci2 = pd.DataFrame(r2.conf_int(), index=Xc.columns)
    pv = pd.Series(r2.pvalues, index=Xc.columns)
    for v in [c for c in Xc if c.startswith("fac_")]:
        n_switch = int(P[keep & P.edge_id.isin(changed[changed].index)].groupby("edge_id").fac.apply(
            lambda s, f=v[4:]: (s == f).any() and (s != f).any()).sum())
        rows.append({"analysis": "C2 conditional FE Poisson (within segment)", "term": v,
                     "IRR": np.exp(params[v]), "lo": np.exp(ci2.loc[v, 0]), "hi": np.exp(ci2.loc[v, 1]),
                     "p": pv[v], "segments_identifying": n_switch})
    out = pd.DataFrame(rows).round(4)
    for _, r in out.iterrows():
        log(f"   {r['analysis'][:3]} {r['term']:16s} IRR {r['IRR']:.2f} [{r['lo']:.2f}-{r['hi']:.2f}] p={r['p']:.3f}"
            + (f"  (n switching {int(r['segments_identifying'])})" if pd.notna(r.get("segments_identifying")) else ""))
    return out


def main() -> None:
    log("A/B. radius and exposure-routing sensitivity")
    radius_and_routing().to_csv(OUT / "sensitivity_radius_routing.csv", index=False)
    panel().to_csv(OUT / "sensitivity_panel_facilities.csv", index=False)
    log("done")


if __name__ == "__main__":
    main()
